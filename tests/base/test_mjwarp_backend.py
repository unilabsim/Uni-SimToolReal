"""Integration checks against the real manager, native GPU data and MuJoCo kinematics."""

import mujoco as mj
import numpy as np
import pytest
import torch
import warp as wp

from simtoolreal_unilab.mjwarp.catalog import OBJECT, PALM, TIPS
from simtoolreal_unilab.mjwarp.environment import EnvironmentConfig, ToolEnvironment, read_frame

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA MJWarp"),
]


def check_native_frame(g):
    t = g.task
    h = g.env.backend.mjwarp_native_handles()
    f = read_frame(g.env, t)
    q = wp.to_torch(h.device_data.qpos)
    v = wp.to_torch(h.device_data.qvel)
    torch.testing.assert_close(f.q, q[:, :29])
    torch.testing.assert_close(f.v, v[:, :29])
    torch.testing.assert_close(f.obj[:, :7], q[:, 29:])
    # Compare with MJWarp's own post-integration body, not only the read plan.
    idx = h.cpu_model.body(OBJECT).id
    torch.testing.assert_close(wp.to_torch(h.device_data.xpos)[:, idx], q[:, 29:32])
    torch.testing.assert_close(wp.to_torch(h.device_data.xquat)[:, idx], q[:, 32:36])
    torch.testing.assert_close(wp.to_torch(h.device_data.mocap_pos)[:, 0, 2], t.table_z)
    pos, quat = g.env.backend.get_playback_mocap_state(0)
    np.testing.assert_array_equal(pos[0], [0, 0, float(t.table_z[0])])
    np.testing.assert_array_equal(quat[0], [1, 0, 0, 0])
    # Use one independently compiled matching CPU world per layout. Recompute at
    # the integrated q,v, not at the beginning of the last physics substep.
    m = mj.MjModel.from_xml_path(str(g.bucket.sources[g.bucket.assignment[0]]))
    d = mj.MjData(m)
    d.qpos[:] = q[0].cpu().numpy()
    d.qvel[:] = v[0].cpu().numpy()
    mj.mj_forward(m, d)
    for name, state in ((PALM, f.palm), (OBJECT, f.obj)):
        body = m.body(name).id
        angular, linear = np.split(d.cvel[body], 2)
        velocity = linear + np.cross(angular, d.xipos[body] - d.subtree_com[m.body_rootid[body]])
        expected = np.concatenate((d.xpos[body], d.xquat[body], velocity, angular))
        np.testing.assert_allclose(state[0].cpu().numpy(), expected, rtol=1e-5, atol=4e-6)
    for j, name in enumerate(TIPS):
        body = m.body(name).id
        np.testing.assert_allclose(
            f.fingers[0, j].cpu().numpy(),
            np.concatenate((d.xpos[body], d.xquat[body])),
            rtol=1e-5,
            atol=4e-6,
        )
    return f


def check_observations(env):
    b = env.batch
    for g in env.groups:
        t = g.task
        f = check_native_frame(g)
        critic = b.critic[g.rows]
        q = (2 * (f.q - t.lower) / (t.upper - t.lower) - 1).clamp(-10, 10)
        torch.testing.assert_close(critic[:, :29], q)
        torch.testing.assert_close(critic[:, 29:58], f.v.clamp(-10, 10))
        torch.testing.assert_close(critic[:, 58:87], t.targets)
        torch.testing.assert_close(critic[:, 94:100], f.palm[:, 7:].clamp(-10, 10))
        torch.testing.assert_close(critic[:, 100:104], f.obj[:, [4, 5, 6, 3]])
        torch.testing.assert_close(critic[:, 104:110], f.obj[:, 7:].clamp(-10, 10))
        torch.testing.assert_close(critic[:, -1], (0.01 * t.reward).clamp(-10, 10))
        torch.testing.assert_close(critic[:, 149:152], t.scale)
        if not t.spec.evaluation:
            torch.testing.assert_close(t.object_history.queue[:, 0], f.obj)
            delay = t.draw.delay[:, 1]
            expected = t.policy_history.queue[t.rows, delay]
            torch.testing.assert_close(b.policy[g.rows], expected.clamp(-10, 10))
        else:
            torch.testing.assert_close(b.policy[g.rows, :94], critic[:, :94])


def test_partial_reset_after_transition_with_grouped_layouts():
    with ToolEnvironment(EnvironmentConfig(num_envs=24)) as env:
        assert len(env.groups) == 3
        b = env.reset()
        assert not b.done.any()
        check_observations(env)
        u = torch.linspace(-1, 1, 24 * 29, device=env.device).reshape(24, -1)
        for i in range(7):
            old = {}
            expected = torch.zeros_like(b.done)
            for g in env.groups:
                t = g.task
                mask = (g.rows % 3 == 1) if i == 3 else torch.full_like(t.first, i == 5)
                t.progress[mask] = t.spec.timeout - 1
                t.successes[mask] = 4
                expected[g.rows] = mask
                old[g.bucket.name] = (
                    t.table_z.clone(),
                    t.object_history.queue.clone(),
                    t.policy_history.queue.clone(),
                    t.goal.clone(),
                )
            b = env.step(u * ((-1) ** i))
            env.validate()
            assert torch.equal(expected, b.truncated)
            assert torch.equal(expected, b.done)
            assert not b.terminated.any()
            assert torch.equal(b.final_critic[~expected], b.critic[~expected])
            assert torch.equal(b.final_policy[~expected], b.policy[~expected])
            if expected.any():
                assert ((b.final_critic[expected] - b.critic[expected]).abs().amax(1) > 1e-3).all()
                assert (b.previous[expected] == 4).all()
                assert (b.critic[expected, -3:-1] == 0).all()
                assert (b.final_critic[expected, -3] > 4).all()
            for g in env.groups:
                t = g.task
                z, objects, policy, goal = old[g.bucket.name]
                keep = ~expected[g.rows]
                torch.testing.assert_close(b.reward[g.rows], t.reward)
                torch.testing.assert_close(t.table_z[keep], z[keep])
                torch.testing.assert_close(t.goal[keep], goal[keep])
                assert torch.equal(t.object_history.queue[keep, 1:], objects[keep, :-1])
                assert torch.equal(t.policy_history.queue[keep, 1:], policy[keep, :-1])
                for queue in (t.object_history.queue, t.policy_history.queue):
                    assert (queue[~keep] == queue[~keep, :1]).all()
                if keep.any():
                    ctrl = wp.to_torch(g.env.backend.mjwarp_native_handles().device_data.ctrl)
                    torch.testing.assert_close(ctrl[keep], t.targets[keep])
            check_observations(env)
            for g in env.groups:
                assert g.env.step_counter == g.env.common_step_counter == i + 1
                if g.graph is not None:
                    assert g.graph.replays == max(0, i - 1)
                    assert int(g.env.step_counter_tensor) == int(env.clock.frame)
                    assert g.env.backend._solver_capacity._host_steps == i + 1


@pytest.mark.parametrize("contacts,constraints", [(1, 512), (512, 8)])
def test_real_capacity_fault_never_reaches_learner(contacts, constraints):
    from unisim.backend.mjwarp.solver_capacity import MjwarpCapacityError

    from simtoolreal_unilab.mjwarp.physics import Capacity

    cfg = EnvironmentConfig(
        num_envs=24, capacity=Capacity(contacts, constraints, ccd=None, sparse=None)
    )
    with pytest.raises(MjwarpCapacityError, match="overflow"):
        with ToolEnvironment(cfg) as env:
            env.reset()
            u = torch.zeros((24, 29), device=env.device)
            for _ in range(4):
                for _ in range(16):
                    env.step(u)
                env.validate()


def test_nonfinite_observation_latched_before_learning():
    with pytest.raises((ValueError, FloatingPointError), match="NaN|Inf|non-finite|Nonfinite"):
        with ToolEnvironment(EnvironmentConfig(num_envs=12)) as env:
            env.reset()
            env.groups[0].task.goal[0, 0] = float("nan")
            action = torch.zeros((12, 29), device=env.device)
            env.step(action)
            # A full reset and subsequent valid observations must not clear
            # an invalid observation from a previous control in this rollout.
            env.groups[0].task.progress.fill_(env.spec.timeout - 1)
            env.step(action)
            env.step(action)
            env.validate()
            pytest.fail("Invalid data crossed the pre-learning barrier")


def test_pre_reset_overflow_survives_clean_controls():
    from mujoco_warp import OverflowType
    from unisim.backend.mjwarp.solver_capacity import MjwarpCapacityError

    with ToolEnvironment(EnvironmentConfig(num_envs=12)) as env:
        env.reset()
        action = torch.zeros((12, 29), device=env.device)
        group = env.groups[0]
        sim = group.env.backend
        live = wp.to_torch(sim.mjwarp_native_handles().device_data.overflow)
        for _ in range(4):
            env.step(action)
        assert group.graph.replays == 2
        assert env.streams.steps == 1
        assert len({s.cuda_stream for _, s, _ in env.streams.workers}) == len(env.groups)
        for g in env.groups:
            assert len(g.epa_shapes) == 2 and all(width == 48 for _, width in g.epa_shapes)
            assert g.model.block_dim.convex_ccd == 32
            assert g.env.action_manager.get_term("joint").target_ids == tuple(range(29))
        # Synthesize a transient native bit separately from the real capacity
        # overruns above. Reset must erase the live bit but keep the snapshot.
        live[0] = int(OverflowType.EPA_HORIZON)
        group.task.progress[0] = env.spec.timeout - 1
        b = env.step(action)
        assert b.truncated[group.rows[0]]
        assert not int(live[0]) & int(OverflowType.EPA_HORIZON)
        env.step(action)
        with pytest.raises(MjwarpCapacityError, match="EPA_HORIZON"):
            env.validate()
