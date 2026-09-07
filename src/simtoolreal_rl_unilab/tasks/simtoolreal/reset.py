"""Reset events owned by the Manager-Based SimToolReal task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .entities import SIMTOOLREAL_CANONICAL_JOINT_NAMES

if TYPE_CHECKING:
    from simtoolreal_rl_unilab.tasks.simtoolreal.variants import SimToolRealManagerBasedEnv


def simtoolreal_reset_event(
    env: SimToolRealManagerBasedEnv,
    env_ids: np.ndarray,
) -> None:
    """Reset selected physics rows and task-owned episode state.

    ``EntityScene.reset_to_default`` stages the backend default state in the
    reset transaction opened by :class:`ManagerBasedRlEnv`.  Runtime state is
    cleared after the physical reset has been staged so both sides observe the
    same selected environment IDs.
    """
    env.scene.reset_to_default(env_ids, term_name="simtoolreal_reset")
    env.simtoolreal_runtime.reset(env_ids)


def _sample_uniform_quaternions(rng: np.random.Generator, count: int) -> np.ndarray:
    """Sample uniformly distributed unit quaternions in MuJoCo ``wxyz`` order."""
    values = rng.random((count, 3), dtype=np.float32)
    quaternion = np.empty((count, 4), dtype=np.float32)
    quaternion[:, 0] = np.sqrt(values[:, 0]) * np.cos(2.0 * np.pi * values[:, 2])
    quaternion[:, 1] = np.sqrt(1.0 - values[:, 0]) * np.sin(2.0 * np.pi * values[:, 1])
    quaternion[:, 2] = np.sqrt(1.0 - values[:, 0]) * np.cos(2.0 * np.pi * values[:, 1])
    quaternion[:, 3] = np.sqrt(values[:, 0]) * np.sin(2.0 * np.pi * values[:, 2])
    return quaternion


def _sample_yaw_quaternions(rng: np.random.Generator, count: int) -> np.ndarray:
    yaw = rng.uniform(-np.pi, np.pi, count).astype(np.float32)
    quaternion = np.zeros((count, 4), dtype=np.float32)
    quaternion[:, 0] = np.cos(0.5 * yaw)
    quaternion[:, 3] = np.sin(0.5 * yaw)
    return quaternion


def _scaled_bounds(
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    lower = np.asarray(mins, dtype=np.float32)
    upper = np.asarray(maxs, dtype=np.float32)
    if lower.shape != (3,) or upper.shape != (3,) or np.any(upper < lower):
        raise ValueError("SimToolReal goal bounds must be ordered three-vectors")
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError("SimToolReal goal bounds must be finite")
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("SimToolReal goal region scale must be finite and positive")
    center = 0.5 * (lower + upper)
    half = 0.5 * (upper - lower) * float(scale)
    return center - half, center + half


def _fixed_pose(value: tuple[float, ...] | None, *, name: str, count: int) -> np.ndarray | None:
    if value is None:
        return None
    pose = np.asarray(value, dtype=np.float32)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError(f"SimToolReal {name} must be a finite seven-vector")
    return np.broadcast_to(pose, (count, 7)).copy()


def simtoolreal_reset_pose_event(
    env: SimToolRealManagerBasedEnv,
    env_ids: np.ndarray,
    *,
    fixed_start_pose: tuple[float, ...] | None = None,
    object_pose_mode: str = "source_random",
    reset_position_noise_x: float = 0.1,
    reset_position_noise_y: float = 0.1,
    reset_position_noise_z: float = 0.02,
    horizontal_near_table_z: float = 0.575,
    table_reset_z: float = 0.38,
    object_spawn_z_reference_range: float = 0.0,
    table_object_z_offset: float = 0.25,
    reset_dof_pos_random_interval_arm: float = 0.1,
    reset_dof_pos_random_interval_fingers: float = 0.1,
    reset_dof_vel_random_interval: float = 0.5,
    start_arm_higher: bool = False,
    fixed_goal_pose: tuple[float, ...] | None = None,
    object_scale_noise_multiplier_range: tuple[float, float] = (1.0, 1.0),
    goal_mins: tuple[float, float, float] = (-0.35, -0.2, 0.6),
    goal_maxs: tuple[float, float, float] = (0.35, 0.2, 0.95),
    target_volume_region_scale: float = 1.0,
) -> None:
    """Sample and stage the initial robot, object, and goal state.

    This term is intended to run after :func:`simtoolreal_reset_event` in the
    same Manager-Based reset transaction.  The bridge clears episode trackers;
    this term only supplies the sampled pose values and seeds the runtime cache
    needed by reset-time observation terms.

    ``start_arm_higher`` offsets the default arm pose before clipping and
    position randomization. ``fixed_start_pose`` only overrides the object.
    """
    ids = np.asarray(env_ids, dtype=np.int32)
    count = int(ids.size)
    if count == 0:
        return
    rng = env.rng
    robot = env.scene["robot"]
    obj = env.scene["object"]

    default = np.asarray(robot.data.default_joint_pos[ids], dtype=np.float32)
    limits = np.asarray(robot.data.soft_joint_pos_limits, dtype=np.float32)
    if default.ndim != 2 or limits.shape != (default.shape[1], 2):
        raise ValueError("SimToolReal robot reset data has an incompatible shape")
    if start_arm_higher:
        # The task-owned EntityCfg declares this canonical order during
        # construction; keep name/asset metadata out of the reset hot path.
        default = default.copy()
        default[:, SIMTOOLREAL_CANONICAL_JOINT_NAMES.index("iiwa14_joint_2")] -= np.deg2rad(10.0)
        default[:, SIMTOOLREAL_CANONICAL_JOINT_NAMES.index("iiwa14_joint_4")] += np.deg2rad(10.0)
        default = np.clip(default, limits[:, 0], limits[:, 1])
    if not 0.0 <= reset_dof_pos_random_interval_arm <= 1.0:
        raise ValueError("arm reset position interval must be in [0, 1]")
    if not 0.0 <= reset_dof_pos_random_interval_fingers <= 1.0:
        raise ValueError("finger reset position interval must be in [0, 1]")
    if reset_dof_vel_random_interval < 0.0:
        raise ValueError("reset velocity interval must be non-negative")
    scale = np.full(default.shape[1], reset_dof_pos_random_interval_fingers, dtype=np.float32)
    scale[:7] = reset_dof_pos_random_interval_arm
    lower = np.broadcast_to(limits[:, 0], default.shape)
    upper = np.broadcast_to(limits[:, 1], default.shape)
    sampled = rng.uniform(lower, upper).astype(np.float32)
    joint_pos = np.clip(default * (1.0 - scale) + sampled * scale, lower, upper)
    joint_vel = rng.uniform(
        -reset_dof_vel_random_interval,
        reset_dof_vel_random_interval,
        size=default.shape,
    ).astype(np.float32)
    robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=ids)

    start_pose = _fixed_pose(fixed_start_pose, name="fixed_start_pose", count=count)
    if start_pose is not None:
        object_pose = start_pose
    elif object_pose_mode == "horizontal_near_table":
        object_pos = np.zeros((count, 3), dtype=np.float32)
        object_pos[:, :2] = rng.uniform(-1.0, 1.0, (count, 2)).astype(np.float32)
        object_pos[:, 0] *= float(reset_position_noise_x)
        object_pos[:, 1] *= float(reset_position_noise_y)
        object_pos[:, 2] = float(horizontal_near_table_z)
        object_pose = np.concatenate((object_pos, _sample_yaw_quaternions(rng, count)), axis=-1)
    elif object_pose_mode == "source_random":
        z_reference = float(table_reset_z) + rng.uniform(
            -object_spawn_z_reference_range,
            object_spawn_z_reference_range,
            count,
        ).astype(np.float32)
        noise = rng.uniform(-1.0, 1.0, (count, 3)).astype(np.float32)
        object_pos = np.stack(
            (
                noise[:, 0] * float(reset_position_noise_x),
                noise[:, 1] * float(reset_position_noise_y),
                z_reference
                + float(table_object_z_offset)
                + noise[:, 2] * float(reset_position_noise_z),
            ),
            axis=-1,
        )
        object_pose = np.concatenate((object_pos, _sample_uniform_quaternions(rng, count)), axis=-1)
    else:
        raise ValueError(
            "SimToolReal object_pose_mode must be 'source_random' or 'horizontal_near_table'"
        )
    obj.write_root_link_pose_to_sim(object_pose, env_ids=ids)
    obj.write_root_link_velocity_to_sim(np.zeros((count, 6), dtype=np.float32), env_ids=ids)

    runtime = env.simtoolreal_runtime
    goal_pose = _fixed_pose(fixed_goal_pose, name="fixed_goal_pose", count=count)
    trajectory_pos = runtime.fixed_trajectory_pos
    trajectory_quat = runtime.fixed_trajectory_quat
    if goal_pose is None and trajectory_pos is not None and trajectory_quat is not None:
        runtime.trajectory_ids[ids] = rng.integers(0, trajectory_pos.shape[0], size=count)
        runtime.trajectory_steps[ids] = 0
        trajectory_ids = runtime.trajectory_ids[ids]
        goal_pose = np.concatenate(
            (trajectory_pos[trajectory_ids, 0], trajectory_quat[trajectory_ids, 0]), axis=-1
        )
    if goal_pose is None:
        goal_lower, goal_upper = _scaled_bounds(goal_mins, goal_maxs, target_volume_region_scale)
        goal_pos = rng.uniform(goal_lower, goal_upper, (count, 3)).astype(np.float32)
        goal_pose = np.concatenate((goal_pos, _sample_uniform_quaternions(rng, count)), axis=-1)
    lo, hi = object_scale_noise_multiplier_range
    if lo <= 0.0 or lo > hi:
        raise ValueError("object_scale_noise_multiplier_range must be positive and ordered")
    runtime.object_scale_multiplier[ids] = rng.uniform(lo, hi, (count, 3)).astype(np.float32)
    runtime.object_init_z[ids] = object_pose[:, 2]
    runtime.object_pos[ids] = object_pose[:, :3]
    runtime.object_quat_wxyz[ids] = object_pose[:, 3:]
    runtime.object_vel[ids] = 0.0
    runtime.goal_pos[ids] = goal_pose[:, :3]
    runtime.goal_quat_wxyz[ids] = goal_pose[:, 3:]


__all__ = ["simtoolreal_reset_event", "simtoolreal_reset_pose_event"]
