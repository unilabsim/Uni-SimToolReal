import pytest
import torch

from simtoolreal_unilab.mjwarp.catalog import Catalog, _evaluation_source
from simtoolreal_unilab.tasks.simtoolreal.geometry import Frame, body_state
from simtoolreal_unilab.tasks.simtoolreal.task import TRAIN_TIMEOUT, Curriculum, TaskSpec, ToolTask


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    return Catalog(tmp_path_factory.mktemp("assets"))


def new_task(catalog, spec=TaskSpec(), n=6):
    task = ToolTask(catalog.robot, catalog.tools[:n], spec, "cpu", 42)
    task.sample()
    p = task.reset(torch.ones(n, dtype=torch.bool))
    obj = p.object_state
    obj[:, :3] = torch.tensor([0.0, 0.0, 0.65])
    obj[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    tips = obj[:, None, :7].expand(-1, 5, -1).clone()
    task.goal.copy_(obj[:, :7])
    return task, Frame(p.joint_pos, torch.zeros_like(p.joint_vel), obj.clone(), tips, obj)


def test_boundary_order(assets):
    t, f = new_task(assets)
    assert t.spec.timeout == 601
    t.progress[:3] = TRAIN_TIMEOUT - 1
    t.successes[2] = 49
    t.near_steps[[0, 2]] = 9
    t.initial_z.fill_(0.5)
    t.lifted.fill_(True)
    t.best_key.fill_(0.09)
    t.goal[:, 0] = torch.tensor([0.01, 0.19, 0.01, 0.15, 0.2, 0.01])
    f.obj[3, 2] = 0.09
    f.fingers[4, 0, 0] = 1.51
    done, timeout = t.transition(f, torch.tensor(0.075))
    assert done.tolist() == [False, False, True, True, True, False]
    assert timeout.tolist() == [False, True, False, False, False, False]
    torch.testing.assert_close(t.reward, torch.tensor([100.0, 0.0, 100.0, 0.0, 0.0, 116.0]))
    assert t.best_key[0] == -1 and t.lifted[0] and t.successes[0] == 1
    assert not t.first[0]
    assert t.near_steps[5] == 1
    t.goal[5, 0] = 0.3
    t.transition(f, torch.tensor(0.075))
    assert t.near_steps[5] == 1
    t.progress[3] = TRAIN_TIMEOUT - 1
    t.transition(f, torch.tensor(0.075))
    assert t.terminated[3] and t.truncated[3]


def test_reset_isolation_and_critic_reward(assets):
    t, f = new_task(assets)
    t.initial_z.fill_(0.5)
    t.progress.fill_(6)
    t.successes.fill_(11)
    t.transition(f, torch.tensor(0.075))
    t.control(torch.ones(6, 29))
    t.observe(f)
    t.commit_observation()
    old = {k: x.clone() for k, x in t.state_dict().items()}
    mask = torch.tensor([1, 0, 0, 1, 0, 1], dtype=torch.bool)
    t.sample()
    p = t.reset(mask)
    for k, x in t.state_dict().items():
        if k != "generator":
            torch.testing.assert_close(old[k][~mask], x[~mask], rtol=0, atol=0)
    assert t.previous[mask].eq(11).all()
    assert t.first[mask].all() and (~t.lifted[mask]).all()
    assert (p.object_state[mask, 2] - p.table_pose[mask, 2] - 0.25).abs().max() <= 0.020001
    assert t.prob[mask].amin() >= 0.001 and t.prob[mask].amax() <= 0.1
    _, critic = t.observe(f)
    torch.testing.assert_close(critic[:, -1], (0.01 * old["reward"]).clamp(-10, 10))


def test_delay_single_commit_and_fixed_draws(assets):
    t, f = new_task(assets)
    t.draw.object_delay.fill_(9)
    t.draw.delay.fill_(2)
    t.draw.noise_xyz.zero_()
    t.draw.noise_angle.fill_(0.5)
    t.draw.speed.zero_()
    history = []
    for k in range(14):
        t.progress.fill_(k)
        f.obj[:, 0] = k * 0.01
        f.v.fill_(k * 0.1)
        t.control(torch.full_like(f.q, k * 0.04))
        actor, critic = t.observe(f)
        repeat = t.observe(f)
        torch.testing.assert_close(actor, repeat[0], rtol=0, atol=0)
        torch.testing.assert_close(critic, repeat[1], rtol=0, atol=0)
        history.append(t.policy_history.pending.clone())
        t.commit_observation()
        torch.testing.assert_close(actor, history[max(0, k - 2)])
        torch.testing.assert_close(actor[:, 29], torch.full((6,), max(0, k - 2) * 0.1))
        torch.testing.assert_close(critic[:, 29], f.v[:, 0])
        torch.testing.assert_close(
            actor[:, 113], torch.full((6,), max(0, k - 11) * 0.01) + t.offsets[:, 0, 0]
        )
    assert t.action_history.queue[0, :, 0].tolist() == pytest.approx([0.52, 0.48, 0.44])


def test_curriculum_exact_participation_and_retry():
    c = Curriculum("cpu")
    c.frame.fill_(2999)
    previous = torch.tensor([0] * 19 + [10] * 5)
    c.advance(previous)
    assert c.last.item() == 0
    previous[0] = 22
    c.advance(previous)
    assert c.last.item() == 3001 and c.tolerance.item() == pytest.approx(0.0675)
    c.advance(previous)
    assert c.last.item() == 3001
    for _ in range(30):
        c.frame.add_(3000)
        c.advance(previous)
    assert c.tolerance.item() == 0.01


def test_dex_overrides_and_goal_sequence(assets):
    entry = _evaluation_source("hammer/claw_hammer/swing_down")
    t, f = new_task(assets, TaskSpec.dex(entry))
    p = t.reset(torch.ones(t.n, dtype=torch.bool))
    assert p.joint_vel.count_nonzero() == 0
    assert t.goal[0].tolist() == pytest.approx(entry["goals"][0])
    assert t.initial_z[0].item() == pytest.approx(entry["start"][2] + 0.03)
    t.control(torch.zeros_like(f.q))
    assert not t.wrench.any()
    f.obj[:, :7] = t.goal
    t.transition(f, torch.tensor(0.01))
    assert t.successes.eq(1).all()
    assert t.goal[0].tolist() == pytest.approx(entry["goals"][1])
    t.successes.fill_(len(entry["goals"]) - 1)
    f.obj[:, :7] = t.goal
    t.transition(f, torch.tensor(0.01))
    assert t.terminated.all() and t.reasons[:, 1].all()
    assert t.goal[0].tolist() == pytest.approx(entry["goals"][-1])


def test_offset_velocity():
    pos = torch.zeros(1, 3)
    quat = torch.tensor([[2**-0.5, 0.0, 0.0, 2**-0.5]])
    state = body_state(
        pos, quat, pos, torch.tensor([[0.0, 0.0, 2.0]]), torch.tensor([0.08, 0.0, 0.0])
    )
    torch.testing.assert_close(state[:, 7:10], torch.tensor([[-0.16, 0.0, 0.0]]))


def test_fires_and_torques_are_independent(assets):
    t, f = new_task(assets)
    t.lifted.fill_(True)
    t.lifted[0] = False
    t.draw.fire.fill_(1.0)
    t.draw.fire[:2, 0] = 0
    t.draw.fire[2, 1] = 0
    t.draw.wrench.fill_(1)
    _, w = t.control(f.q)
    assert w[0].abs().sum() == 0
    assert w[1, :3].eq(t.mass[1] * 20.0).all() and w[1, 3:].eq(0).all()
    assert w[2, 3:].eq(t.mass[2] * 2.0).all() and w[2, :3].eq(0).all()
    t.draw.fire.fill_(1.0)
    assert not t.control(f.q)[1].any()
