from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from simtoolreal_rl_unilab.tasks.simtoolreal.entities import SIMTOOLREAL_CANONICAL_JOINT_NAMES
from simtoolreal_rl_unilab.tasks.simtoolreal.reset import (
    simtoolreal_reset_event,
    simtoolreal_reset_pose_event,
)
from simtoolreal_rl_unilab.tasks.simtoolreal.runtime import SimToolRealRuntime


class _ResetQueue:
    def __init__(self) -> None:
        self.calls: list[np.ndarray] = []

    def reset(self, *, batch_ids: np.ndarray) -> None:
        self.calls.append(batch_ids.copy())


def test_reset_event_resets_physics_and_only_selected_task_rows() -> None:
    queue = _ResetQueue()
    runtime = SimToolRealRuntime.create(3, delay_queues={"action": queue})
    runtime.goal_pos[:] = 4.0
    runtime.goal_index[:] = 7
    runtime.dstar[:] = 2.0
    runtime.lifted[:] = True
    calls: list[tuple[np.ndarray, str]] = []
    env = SimpleNamespace(
        num_envs=3,
        simtoolreal_runtime=runtime,
        scene=SimpleNamespace(
            reset_to_default=lambda env_ids, term_name: calls.append((env_ids.copy(), term_name))
        ),
    )

    simtoolreal_reset_event(env, np.asarray([1], dtype=np.int32))

    np.testing.assert_array_equal(calls[0][0], [1])
    assert calls[0][1] == "simtoolreal_reset"
    np.testing.assert_array_equal(runtime.goal_pos[:, 0], [4.0, 0.0, 4.0])
    np.testing.assert_array_equal(runtime.goal_index, [7, 0, 7])
    np.testing.assert_array_equal(runtime.dstar, [2.0, -1.0, 2.0])
    np.testing.assert_array_equal(runtime.lifted, [True, False, True])
    np.testing.assert_array_equal(queue.calls[0], [1])


class _ResetEntityData:
    def __init__(self, num_envs: int, width: int = 29) -> None:
        self.default_joint_pos = np.full((num_envs, width), 0.25, dtype=np.float32)
        self.soft_joint_pos_limits = np.stack(
            (
                np.full(width, -1.0, dtype=np.float32),
                np.full(width, 1.0, dtype=np.float32),
            ),
            axis=-1,
        )


class _ResetEntity:
    def __init__(self, num_envs: int) -> None:
        self.joint_names = SIMTOOLREAL_CANONICAL_JOINT_NAMES
        self.data = _ResetEntityData(num_envs)
        self.joint_writes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.pose_writes: list[tuple[np.ndarray, np.ndarray]] = []
        self.velocity_writes: list[tuple[np.ndarray, np.ndarray]] = []

    def write_joint_state_to_sim(
        self, position: np.ndarray, velocity: np.ndarray, *, env_ids: np.ndarray
    ) -> None:
        self.joint_writes.append((position.copy(), velocity.copy(), env_ids.copy()))

    def write_root_link_pose_to_sim(self, pose: np.ndarray, *, env_ids: np.ndarray) -> None:
        self.pose_writes.append((pose.copy(), env_ids.copy()))

    def write_root_link_velocity_to_sim(self, velocity: np.ndarray, *, env_ids: np.ndarray) -> None:
        self.velocity_writes.append((velocity.copy(), env_ids.copy()))


class _ResetScene(dict):
    def __init__(self, robot: _ResetEntity, obj: _ResetEntity) -> None:
        super().__init__(robot=robot, object=obj)
        self.default_reset_ids: list[np.ndarray] = []

    def reset_to_default(self, env_ids: np.ndarray, *, term_name: str) -> None:
        del term_name
        self.default_reset_ids.append(env_ids.copy())


@pytest.mark.parametrize("noise", [0.0, 0.1, 1.0])
def test_start_arm_higher_offsets_named_default_before_randomization(noise: float) -> None:
    robot = _ResetEntity(3)
    obj = _ResetEntity(3)
    env = SimpleNamespace(
        rng=np.random.default_rng(7),
        simtoolreal_runtime=SimToolRealRuntime.create(3),
        scene=_ResetScene(robot, obj),
    )
    for enabled in (False, True):
        env.rng = np.random.default_rng(7)
        simtoolreal_reset_pose_event(
            env,
            np.asarray([1], dtype=np.int32),
            start_arm_higher=enabled,
            reset_dof_pos_random_interval_arm=noise,
            fixed_start_pose=(0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0),
        )
    ordinary, raised = robot.joint_writes
    expected_delta = np.zeros((1, 29), dtype=np.float32)
    expected_delta[0, 1] = -np.deg2rad(10.0) * (1.0 - noise)
    expected_delta[0, 3] = np.deg2rad(10.0) * (1.0 - noise)
    np.testing.assert_allclose(raised[0] - ordinary[0], expected_delta, atol=3e-8)
    np.testing.assert_array_equal(raised[2], [1])
    np.testing.assert_array_equal(robot.data.default_joint_pos, 0.25)
    np.testing.assert_array_equal(obj.pose_writes[0][0], obj.pose_writes[1][0])


def test_reset_pose_event_samples_fixed_pose_and_goal_for_selected_rows() -> None:
    runtime = SimToolRealRuntime.create(3)
    runtime.goal_index[:] = 9
    robot = _ResetEntity(3)
    obj = _ResetEntity(3)
    scene = _ResetScene(robot, obj)
    env = SimpleNamespace(
        num_envs=3,
        rng=np.random.default_rng(7),
        simtoolreal_runtime=runtime,
        scene=scene,
    )

    simtoolreal_reset_event(env, np.asarray([1], dtype=np.int32))
    simtoolreal_reset_pose_event(
        env,
        np.asarray([1], dtype=np.int32),
        fixed_start_pose=(0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0),
        fixed_goal_pose=(0.4, 0.5, 0.6, 1.0, 0.0, 0.0, 0.0),
        reset_dof_pos_random_interval_arm=0.0,
        reset_dof_pos_random_interval_fingers=0.0,
        reset_dof_vel_random_interval=0.0,
    )

    joint_pos, joint_vel, joint_ids = robot.joint_writes[0]
    np.testing.assert_array_equal(joint_ids, [1])
    np.testing.assert_allclose(joint_pos, 0.25)
    np.testing.assert_allclose(joint_vel, 0.0)
    object_pose, object_ids = obj.pose_writes[0]
    np.testing.assert_array_equal(object_ids, [1])
    np.testing.assert_allclose(object_pose, [[0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]])
    object_velocity, velocity_ids = obj.velocity_writes[0]
    np.testing.assert_array_equal(velocity_ids, [1])
    np.testing.assert_allclose(object_velocity, 0.0)
    np.testing.assert_allclose(runtime.object_init_z, [0.0, 0.3, 0.0])
    np.testing.assert_allclose(
        runtime.goal_pos, [[0.0, 0.0, 0.0], [0.4, 0.5, 0.6], [0.0, 0.0, 0.0]]
    )
    np.testing.assert_array_equal(runtime.goal_index, [9, 0, 9])
    np.testing.assert_array_equal(scene.default_reset_ids[0], [1])


def test_reset_pose_event_selects_first_goal_from_loaded_trajectory_pool() -> None:
    runtime = SimToolRealRuntime.create(2)
    runtime.fixed_trajectory_pos = np.asarray(
        [[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], [[1.1, 1.2, 1.3], [1.4, 1.5, 1.6]]],
        dtype=np.float32,
    )
    runtime.fixed_trajectory_quat = np.asarray(
        [
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        ],
        dtype=np.float32,
    )
    robot = _ResetEntity(2)
    obj = _ResetEntity(2)
    env = SimpleNamespace(
        num_envs=2,
        rng=np.random.default_rng(0),
        simtoolreal_runtime=runtime,
        scene=_ResetScene(robot, obj),
    )

    simtoolreal_reset_pose_event(
        env,
        np.asarray([1], dtype=np.int32),
        reset_dof_pos_random_interval_arm=0.0,
        reset_dof_pos_random_interval_fingers=0.0,
        reset_dof_vel_random_interval=0.0,
    )

    np.testing.assert_array_equal(runtime.trajectory_steps, [0, 0])
    np.testing.assert_allclose(runtime.goal_pos[1], [1.1, 1.2, 1.3])
    np.testing.assert_allclose(runtime.goal_quat_wxyz[1], [0.0, 0.0, 1.0, 0.0])


def test_reset_pose_event_resamples_object_scale_multiplier_per_selected_rows() -> None:
    runtime = SimToolRealRuntime.create(2)
    robot = _ResetEntity(2)
    obj = _ResetEntity(2)
    env = SimpleNamespace(
        num_envs=2,
        rng=np.random.default_rng(3),
        simtoolreal_runtime=runtime,
        scene=_ResetScene(robot, obj),
    )

    simtoolreal_reset_pose_event(
        env,
        np.asarray([1], dtype=np.int32),
        fixed_start_pose=(0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0),
        fixed_goal_pose=(0.4, 0.5, 0.6, 1.0, 0.0, 0.0, 0.0),
        object_scale_noise_multiplier_range=(2.0, 2.0),
        reset_dof_pos_random_interval_arm=0.0,
        reset_dof_pos_random_interval_fingers=0.0,
        reset_dof_vel_random_interval=0.0,
    )

    np.testing.assert_allclose(runtime.object_scale_multiplier, [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
