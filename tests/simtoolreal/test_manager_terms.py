from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from unilab.managers import TerminationTermCfg
from simtoolreal_rl_unilab.tasks.simtoolreal import (
    SimToolRealLifecycleTerm,
    SimToolRealRuntime,
    simtoolreal_autoreset,
    simtoolreal_fall,
    simtoolreal_hand_far,
    simtoolreal_max_success,
    simtoolreal_observation,
    simtoolreal_reward_term,
    simtoolreal_timeout,
)

N = 2
D = 29


class _EntityData:
    def __init__(self, *, joint_vel=None, joint_pos=None, pos=None, quat=None, vel=None):
        self.joint_vel = np.zeros((N, D), dtype=np.float32) if joint_vel is None else joint_vel
        self.joint_pos = np.zeros((N, D), dtype=np.float32) if joint_pos is None else joint_pos
        self.root_link_pos_w = np.zeros((N, 3), dtype=np.float32) if pos is None else pos
        self.root_link_quat_w = (
            np.tile([1.0, 0.0, 0.0, 0.0], (N, 1)).astype(np.float32) if quat is None else quat
        )
        velocity = np.zeros((N, 3), dtype=np.float32) if vel is None else vel
        self.root_link_lin_vel_w = velocity
        self.root_link_ang_vel_w = velocity.copy()
        self.body_link_pos_w = np.zeros((N, 5, 3), dtype=np.float32)
        self.body_link_quat_w = np.tile([1.0, 0.0, 0.0, 0.0], (N, 5, 1)).astype(np.float32)
        self.soft_joint_pos_limits = np.stack(
            (np.full(D, -1.0, dtype=np.float32), np.full(D, 1.0, dtype=np.float32)), axis=-1
        )


def _env(*, object_z: float = 0.5, object_x: float = 0.0):
    runtime = SimToolRealRuntime.create(N, dtype=np.float32)
    runtime.goal_pos[:] = [object_x, 0.0, object_z]
    runtime.object_init_z[:] = 0.5
    runtime.object_scales[:] = [1.0, 1.0, 1.0]
    object_pos = np.tile([object_x, 0.0, object_z], (N, 1)).astype(np.float32)
    runtime_obj = _EntityData(pos=object_pos)
    palm_pos = np.tile([0.0, 0.0, 0.4], (N, 1)).astype(np.float32)
    palm = _EntityData(pos=palm_pos)
    robot = _EntityData()
    fingertips = _EntityData()
    fingertips.body_link_pos_w[:] = palm_pos[:, None, :]
    action = SimpleNamespace(target=np.zeros((N, D), dtype=np.float32))
    env = SimpleNamespace(
        num_envs=N,
        step_counter=0,
        episode_length_buf=np.asarray([1, 600], dtype=np.int64),
        simtoolreal_runtime=runtime,
        scene={
            "robot": SimpleNamespace(data=robot),
            "object": SimpleNamespace(data=runtime_obj),
            "palm": SimpleNamespace(data=palm),
            "fingertips": SimpleNamespace(data=fingertips),
        },
        action_manager=SimpleNamespace(get_term=lambda name: action),
        rng=np.random.default_rng(7),
        state=SimpleNamespace(info={"steps": np.asarray([1, 600], dtype=np.uint32)}),
    )
    return env


def _lifecycle(env, *, success_steps: int = 1, sampler=None):
    cfg = TerminationTermCfg(
        func=SimToolRealLifecycleTerm,
        params={
            "fixed_size": (0.141, 0.03025, 0.0271),
            "keypoint_scale": 1.5,
            "success_tolerance": 0.075,
            "success_steps": success_steps,
            "goal_sampler": sampler,
        },
    )
    return SimToolRealLifecycleTerm(cfg, env)


def test_lifecycle_refreshes_dstar_and_success_advances_goal_and_counter() -> None:
    env = _env()

    def sampler(env, ids, previous_pos, previous_quat):
        del env, previous_quat
        return previous_pos + [0.1, 0.0, 0.0], np.tile([1.0, 0.0, 0.0, 0.0], (len(ids), 1))

    term = _lifecycle(env, sampler=sampler)
    result = term(env)

    np.testing.assert_array_equal(result, False)
    np.testing.assert_array_equal(env.simtoolreal_runtime.successes, [1, 1])
    np.testing.assert_array_equal(env.simtoolreal_runtime.goal_index, [1, 1])
    np.testing.assert_allclose(env.simtoolreal_runtime.goal_pos[:, 0], 0.1)
    np.testing.assert_array_equal(env.simtoolreal_runtime.near_goal_steps, 0)
    np.testing.assert_array_equal(env.simtoolreal_runtime.dstar, -1.0)
    np.testing.assert_array_equal(env.episode_length_buf, [0, 0])
    env.state.info["steps"] += 1
    np.testing.assert_array_equal(env.state.info["steps"], 0)


def test_lifecycle_default_goal_sampler_advances_absolute_goal_without_callable() -> None:
    env = _env()
    cfg = TerminationTermCfg(
        func=SimToolRealLifecycleTerm,
        params={
            "fixed_size": (0.141, 0.03025, 0.0271),
            "keypoint_scale": 1.5,
            "success_tolerance": 0.075,
            "success_steps": 1,
            "goal_sampling_type": "absolute",
            "goal_mins": (0.2, 0.1, 0.8),
            "goal_maxs": (0.2, 0.1, 0.8),
            "goal_region_scale": 1.0,
            "delta_goal_distance": 0.1,
            "delta_rotation_degrees": 0.0,
        },
    )
    term = SimToolRealLifecycleTerm(cfg, env)

    term(env)

    np.testing.assert_array_equal(env.simtoolreal_runtime.goal_index, [1, 1])
    np.testing.assert_allclose(env.simtoolreal_runtime.goal_pos, [[0.2, 0.1, 0.8], [0.2, 0.1, 0.8]])


def test_lifecycle_advances_only_successful_trajectory_rows() -> None:
    env = _env()
    runtime = env.simtoolreal_runtime
    runtime.fixed_trajectory_pos = np.asarray(
        [[[0.1, 0.0, 0.5], [0.2, 0.0, 0.5]], [[0.3, 0.0, 0.5], [0.4, 0.0, 0.5]]],
        dtype=np.float32,
    )
    runtime.fixed_trajectory_quat = np.broadcast_to(
        np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (2, 2, 4)
    ).copy()
    runtime.trajectory_ids[:] = [0, 1]
    runtime.trajectory_steps[:] = [0, 0]
    runtime.goal_pos[:] = runtime.fixed_trajectory_pos[runtime.trajectory_ids, 0]
    runtime.object_pos[:] = runtime.goal_pos
    env.scene["object"].data.root_link_pos_w[:] = runtime.goal_pos
    runtime.object_init_z[:] = runtime.object_pos[:, 2]
    env.episode_length_buf[:] = [10, 20]
    term = _lifecycle(env, success_steps=1)

    term(env)

    np.testing.assert_array_equal(runtime.trajectory_steps, [1, 1])
    np.testing.assert_allclose(runtime.goal_pos[:, 0], [0.2, 0.4])
    np.testing.assert_array_equal(env.episode_length_buf, [0, 0])


def test_observation_scales_object_geometry_by_reset_multiplier() -> None:
    env = _env()
    runtime = env.simtoolreal_runtime
    runtime.object_scales[:] = [1.0, 1.0, 1.0]
    runtime.object_scale_multiplier[:] = [2.0, 2.0, 2.0]
    env.scene["object"].data.root_link_pos_w[:] = [0.2, 0.0, 0.5]
    env.scene["palm"].data.root_link_pos_w[:] = [0.0, 0.0, 0.5]

    scaled = simtoolreal_observation(
        env,
        "object_scales",
        mode="critic",
        use_object_state_delay_noise=False,
    )

    np.testing.assert_allclose(scaled, 2.0)


def test_lifecycle_curriculum_shrinks_tolerance_from_completed_episode_stats() -> None:
    env = _env()
    env.simtoolreal_runtime.previous_episode_successes[:] = 3
    cfg = TerminationTermCfg(
        func=SimToolRealLifecycleTerm,
        params={
            "fixed_size": (0.141, 0.03025, 0.0271),
            "keypoint_scale": 1.5,
            "success_tolerance": 0.075,
            "target_success_tolerance": 0.01,
            "success_steps": 10,
            "tolerance_curriculum_increment": 0.9,
            "tolerance_curriculum_interval": 1,
            "tolerance_curriculum_success_threshold": 3.0,
        },
    )
    term = SimToolRealLifecycleTerm(cfg, env)

    term(env)

    assert term.current_success_tolerance == pytest.approx(0.0675)


def test_reward_updates_dstar_minima_after_delta_reward() -> None:
    env = _env(object_z=0.7)
    lifecycle = _lifecycle(env, success_steps=10)
    lifecycle(env)
    runtime = env.simtoolreal_runtime
    runtime.lifted[:] = True
    runtime.dstar[:] = 0.5
    runtime.dstar_fingertips[:] = 1.0
    runtime.keypoints_max_dist[:] = 0.2
    runtime.fingertip_distances[:] = 0.4

    simtoolreal_reward_term(env, "keypoint_rew")

    np.testing.assert_allclose(runtime.dstar, 0.2)
    np.testing.assert_allclose(runtime.dstar_fingertips, 0.4)


def test_reward_cache_uses_each_manager_term_override() -> None:
    env = _env(object_z=0.7)
    lifecycle = _lifecycle(env, success_steps=10)
    lifecycle(env)
    env.reward_manager = SimpleNamespace(
        cfg={
            "lifting_rew": SimpleNamespace(params={"term_name": "lifting_rew"}),
            "keypoint_rew": SimpleNamespace(
                params={"term_name": "keypoint_rew", "keypoint_rew_scale": 10.0}
            ),
        }
    )
    env.simtoolreal_runtime.lifted[:] = True
    env.simtoolreal_runtime.dstar[:] = 0.5
    env.simtoolreal_runtime.keypoints_max_dist[:] = 0.2

    simtoolreal_reward_term(env, "lifting_rew")
    keypoint = simtoolreal_reward_term(env, "keypoint_rew")

    np.testing.assert_allclose(keypoint, 3.0)


def test_reward_cache_does_not_cross_apply_same_named_parameters() -> None:
    env = _env(object_z=0.59)
    env.simtoolreal_runtime.object_init_z[:] = 0.5
    _lifecycle(env, success_steps=10)(env)
    env.reward_manager = SimpleNamespace(
        cfg={
            "lifting_rew": SimpleNamespace(
                params={"term_name": "lifting_rew", "lifting_rew_scale": 2.0}
            ),
            "lift_bonus_rew": SimpleNamespace(
                params={"term_name": "lift_bonus_rew", "lifting_rew_scale": 100.0}
            ),
        }
    )

    lifting = simtoolreal_reward_term(env, "lifting_rew")

    np.testing.assert_allclose(lifting, 0.28, rtol=1e-6)


def test_actor_observation_applies_object_state_noise_once_for_keypoints() -> None:
    env = _env()
    env.scene["object"].data.root_link_pos_w[:, 0] = 0.2

    actor = simtoolreal_observation(
        env,
        "keypoints_rel_goal",
        mode="actor",
        use_obs_delay=False,
        object_state_xyz_noise_std=0.5,
        object_state_rotation_noise_degrees=0.0,
        joint_velocity_obs_noise_std=0.0,
    )
    critic = simtoolreal_observation(env, "keypoints_rel_goal", mode="critic")

    assert not np.allclose(actor, critic)


def test_actor_observation_uses_one_delay_for_all_policy_fields() -> None:
    env = _env()
    env.scene["palm"].data.root_link_pos_w[:] = 0.0
    simtoolreal_observation(
        env,
        "palm_pos",
        mode="actor",
        use_obs_delay=True,
        obs_delay_min_lag=1,
        obs_delay_max_lag=2,
        use_object_state_delay_noise=False,
        joint_velocity_obs_noise_std=0.0,
    )
    env.step_counter = 1
    env.scene["palm"].data.root_link_pos_w[:, 0] = 1.0
    delayed = simtoolreal_observation(
        env,
        "palm_pos",
        mode="actor",
        use_obs_delay=True,
        obs_delay_min_lag=1,
        obs_delay_max_lag=2,
        use_object_state_delay_noise=False,
        joint_velocity_obs_noise_std=0.0,
    )
    critic = simtoolreal_observation(env, "palm_pos", mode="critic")

    np.testing.assert_allclose(delayed[:, 0], 0.0)
    np.testing.assert_allclose(critic[:, 0], 1.0)


def test_success_does_not_trigger_timeout_on_same_manager_step() -> None:
    env = _env()
    lifecycle = _lifecycle(env, success_steps=1)
    lifecycle(env)
    np.testing.assert_array_equal(simtoolreal_timeout(env, 600), [False, False])
    env.state.info["steps"] += 1
    np.add(env.state.info["steps"], 1, out=env.episode_length_buf)
    np.testing.assert_array_equal(env.episode_length_buf, [1, 1])


def test_failure_terms_are_independent_of_success_term() -> None:
    env = _env(object_z=0.05)
    lifecycle = _lifecycle(env, success_steps=10)
    lifecycle(env)
    np.testing.assert_array_equal(simtoolreal_fall(env, 0.1), [True, True])
    np.testing.assert_array_equal(simtoolreal_max_success(env, 50), [False, False])
    env.simtoolreal_runtime.fingertip_distances[:, 0] = 2.0
    np.testing.assert_array_equal(simtoolreal_hand_far(env, 1.5), [True, True])


def test_reward_terms_update_lift_latch_and_expose_reward_feature() -> None:
    env = _env(object_z=0.7)
    lifecycle = _lifecycle(env, success_steps=10)
    lifecycle(env)
    env.step_counter = 0
    bonus = simtoolreal_reward_term(env, "lift_bonus_rew")
    assert np.all(bonus == 300.0)
    np.testing.assert_array_equal(env.simtoolreal_runtime.lifted, [True, True])
    total = simtoolreal_reward_term(env, "total_reward")
    np.testing.assert_array_equal(env.simtoolreal_runtime.reward, total)
    env.action_manager.get_term("robot").target[:] = 3.0
    obs = simtoolreal_observation(env, "reward")
    np.testing.assert_allclose(obs, (total * 0.01)[:, None])


def test_observation_progress_uses_manager_episode_length_buf() -> None:
    env = _env()
    lifecycle = _lifecycle(env, success_steps=10)
    lifecycle(env)
    env.episode_length_buf[:] = [0, 10]
    progress = simtoolreal_observation(env, "progress")[:, 0]
    np.testing.assert_allclose(progress, np.log(np.asarray([1.0, 2.0])))


def test_observation_refreshes_reset_sensor_cache_before_first_frame() -> None:
    env = _env()
    env.simtoolreal_runtime.sensor_state_step = -1

    palm_pos = simtoolreal_observation(env, "palm_pos")

    np.testing.assert_allclose(palm_pos[:, 0], 0.0)
    np.testing.assert_allclose(palm_pos[:, 1], -0.02)
    np.testing.assert_allclose(palm_pos[:, 2], 0.56)


def test_unknown_manager_field_is_rejected() -> None:
    with pytest.raises(KeyError, match="unknown SimToolReal observation field"):
        simtoolreal_observation(_env(), "missing")


def test_autoreset_term_latches_mask_and_reseeds_only_affected_runtime_cache() -> None:
    env = _env()
    runtime = env.simtoolreal_runtime
    runtime.dstar[:] = 2.0
    runtime.dstar_fingertips[:] = 3.0
    runtime.lifted[:] = True
    runtime.wrench_force[:] = 4.0
    runtime.wrench_torque[:] = 5.0
    env.scene["object"].data.root_link_pos_w[1] = [0.0, 0.0, 0.7]
    env.simtoolreal_backend = SimpleNamespace(
        get_step_autoreset_mask=lambda: np.asarray([False, True], dtype=np.bool_)
    )

    result = simtoolreal_autoreset(env)

    np.testing.assert_array_equal(result, [False, True])
    np.testing.assert_array_equal(runtime.autoreset, [False, True])
    np.testing.assert_array_equal(runtime.dstar, [2.0, -1.0])
    np.testing.assert_array_equal(runtime.dstar_fingertips[0], 3.0)
    np.testing.assert_array_equal(runtime.dstar_fingertips[1], -1.0)
    np.testing.assert_array_equal(runtime.lifted, [True, False])
    np.testing.assert_array_equal(runtime.wrench_force[0], 4.0)
    np.testing.assert_array_equal(runtime.wrench_force[1], 0.0)
    np.testing.assert_array_equal(runtime.wrench_torque[0], 5.0)
    np.testing.assert_array_equal(runtime.wrench_torque[1], 0.0)
    np.testing.assert_allclose(runtime.object_init_z, [0.5, 0.7])
    assert env.simtoolreal_autoreset_count == 1
