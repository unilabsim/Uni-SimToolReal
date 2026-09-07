"""Task-owned state for the Manager-Based SimToolReal task.

The runtime owns state shared by manager terms.  It deliberately contains no
MuJoCo model/data handles and performs no asset or name resolution.  Entity
names and backend IDs are materialized by :class:`unilab.base.entity.EntityScene`
before this runtime is used on a step path.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

import numpy as np


class ResettableQueue(Protocol):
    """Minimal reset surface required from a task delay queue."""

    def reset(self, *, batch_ids: np.ndarray) -> None: ...


def _normalize_env_ids(num_envs: int, env_ids: np.ndarray | list[int] | slice | None) -> np.ndarray:
    if env_ids is None:
        ids = np.arange(num_envs, dtype=np.int32)
    elif isinstance(env_ids, slice):
        ids = np.arange(num_envs, dtype=np.int32)[env_ids]
    else:
        values = np.asarray(env_ids)
        if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
            raise TypeError("env_ids must be a one-dimensional integer array or slice")
        ids = np.asarray(values, dtype=np.int32).copy()
    if np.any(ids < 0) or np.any(ids >= num_envs):
        raise IndexError(f"env_ids must be in [0, {num_envs}), got {ids.tolist()}")
    if np.unique(ids).size != ids.size:
        raise ValueError(f"env_ids must not contain duplicates, got {ids.tolist()}")
    return ids


class SimToolRealRuntime:
    """Mutable, batched task state shared by SimToolReal manager terms."""

    def __init__(
        self,
        *,
        num_envs: int,
        dtype: np.dtype,
        goal_pos: np.ndarray,
        goal_quat_wxyz: np.ndarray,
        goal_index: np.ndarray,
        object_init_z: np.ndarray,
        dstar: np.ndarray,
        near_goal: np.ndarray,
        near_goal_steps: np.ndarray,
        successes: np.ndarray,
        previous_episode_successes: np.ndarray,
        is_success: np.ndarray,
        lifted: np.ndarray,
        autoreset: np.ndarray,
        wrench_force: np.ndarray,
        wrench_torque: np.ndarray,
        delay_queues: Mapping[str, ResettableQueue],
        dstar_fingertips: np.ndarray,
        object_pos: np.ndarray,
        object_quat_wxyz: np.ndarray,
        object_vel: np.ndarray,
        palm_pos: np.ndarray,
        palm_quat_wxyz: np.ndarray,
        palm_vel: np.ndarray,
        fingertip_pos: np.ndarray,
        fingertip_quat_wxyz: np.ndarray,
        fingertip_distances: np.ndarray,
        keypoints_max_dist: np.ndarray,
        object_scales: np.ndarray,
        object_scale_multiplier: np.ndarray,
        joint_vel: np.ndarray,
        reward: np.ndarray,
    ) -> None:
        self.num_envs = num_envs
        self.dtype = dtype
        self.goal_pos = goal_pos
        self.goal_quat_wxyz = goal_quat_wxyz
        self.goal_index = goal_index
        self.object_init_z = object_init_z
        self.dstar = dstar
        self.near_goal = near_goal
        self.near_goal_steps = near_goal_steps
        self.successes = successes
        self.previous_episode_successes = previous_episode_successes
        self.is_success = is_success
        self.lifted = lifted
        self.autoreset = autoreset
        self.wrench_force = wrench_force
        self.wrench_torque = wrench_torque
        self.delay_queues = dict(delay_queues or {})
        self.dstar_fingertips = dstar_fingertips
        self.object_pos = object_pos
        self.object_quat_wxyz = object_quat_wxyz
        self.object_vel = object_vel
        self.palm_pos = palm_pos
        self.palm_quat_wxyz = palm_quat_wxyz
        self.palm_vel = palm_vel
        self.fingertip_pos = fingertip_pos
        self.fingertip_quat_wxyz = fingertip_quat_wxyz
        self.fingertip_distances = fingertip_distances
        self.keypoints_max_dist = keypoints_max_dist
        self.object_scales = object_scales
        self.object_scale_multiplier = object_scale_multiplier
        self.joint_vel = joint_vel
        self.reward = reward
        self.reward_terms: dict[str, np.ndarray] = {}
        self.reward_step = -1
        self.just_lifted = np.zeros(num_envs, dtype=np.bool_)
        self.sensor_state_step = -1
        self.observation_base_step = -1
        self.observation_base_fields: dict[str, np.ndarray] = {}
        self.observation_actor_step = -1
        self.observation_actor_fields: dict[str, np.ndarray] = {}
        self.fixed_trajectory_pos: np.ndarray | None = None
        self.fixed_trajectory_quat: np.ndarray | None = None
        self.trajectory_ids = np.zeros(num_envs, dtype=np.int64)
        self.trajectory_steps = np.zeros(num_envs, dtype=np.int64)

    @classmethod
    def create(
        cls,
        num_envs: int,
        *,
        dtype: np.dtype | type[np.floating] = np.float32,
        delay_queues: Mapping[str, ResettableQueue] | None = None,
    ) -> SimToolRealRuntime:
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs <= 0:
            raise ValueError(f"num_envs must be a positive integer, got {num_envs!r}")
        float_dtype = np.dtype(dtype)
        if float_dtype.kind != "f":
            raise TypeError(f"dtype must be a floating NumPy dtype, got {float_dtype}")
        identity = np.zeros((num_envs, 4), dtype=float_dtype)
        identity[:, 0] = 1.0
        return cls(
            num_envs=num_envs,
            dtype=float_dtype,
            goal_pos=np.zeros((num_envs, 3), dtype=float_dtype),
            goal_quat_wxyz=identity,
            goal_index=np.zeros(num_envs, dtype=np.int64),
            object_init_z=np.zeros(num_envs, dtype=float_dtype),
            dstar=np.full(num_envs, -1.0, dtype=float_dtype),
            near_goal=np.zeros(num_envs, dtype=np.bool_),
            near_goal_steps=np.zeros(num_envs, dtype=np.int64),
            successes=np.zeros(num_envs, dtype=np.int64),
            previous_episode_successes=np.zeros(num_envs, dtype=np.int64),
            is_success=np.zeros(num_envs, dtype=np.bool_),
            lifted=np.zeros(num_envs, dtype=np.bool_),
            autoreset=np.zeros(num_envs, dtype=np.bool_),
            wrench_force=np.zeros((num_envs, 3), dtype=float_dtype),
            wrench_torque=np.zeros((num_envs, 3), dtype=float_dtype),
            delay_queues=delay_queues or {},
            dstar_fingertips=np.full((num_envs, 5), -1.0, dtype=float_dtype),
            object_pos=np.zeros((num_envs, 3), dtype=float_dtype),
            object_quat_wxyz=identity.copy(),
            object_vel=np.zeros((num_envs, 6), dtype=float_dtype),
            palm_pos=np.zeros((num_envs, 3), dtype=float_dtype),
            palm_quat_wxyz=identity.copy(),
            palm_vel=np.zeros((num_envs, 6), dtype=float_dtype),
            fingertip_pos=np.zeros((num_envs, 5, 3), dtype=float_dtype),
            fingertip_quat_wxyz=np.broadcast_to(identity[:, None, :], (num_envs, 5, 4)).copy(),
            fingertip_distances=np.zeros((num_envs, 5), dtype=float_dtype),
            keypoints_max_dist=np.zeros(num_envs, dtype=float_dtype),
            object_scales=np.ones((num_envs, 3), dtype=float_dtype),
            object_scale_multiplier=np.ones((num_envs, 3), dtype=float_dtype),
            joint_vel=np.zeros((num_envs, 29), dtype=float_dtype),
            reward=np.zeros(num_envs, dtype=float_dtype),
        )

    def reset(self, env_ids: np.ndarray | list[int] | slice | None = None) -> np.ndarray:
        """Clear task-owned state for all or selected environments."""
        ids = _normalize_env_ids(self.num_envs, env_ids)
        self.goal_pos[ids] = 0.0
        self.goal_quat_wxyz[ids] = (1.0, 0.0, 0.0, 0.0)
        self.goal_index[ids] = 0
        self.object_init_z[ids] = 0.0
        self.dstar[ids] = -1.0
        self.near_goal[ids] = False
        self.near_goal_steps[ids] = 0
        self.previous_episode_successes[ids] = self.successes[ids]
        self.successes[ids] = 0
        self.is_success[ids] = False
        self.lifted[ids] = False
        self.autoreset[ids] = False
        self.wrench_force[ids] = 0.0
        self.wrench_torque[ids] = 0.0
        self.dstar_fingertips[ids] = -1.0
        self.object_pos[ids] = 0.0
        self.object_quat_wxyz[ids] = (1.0, 0.0, 0.0, 0.0)
        self.object_vel[ids] = 0.0
        self.palm_pos[ids] = 0.0
        self.palm_quat_wxyz[ids] = (1.0, 0.0, 0.0, 0.0)
        self.palm_vel[ids] = 0.0
        self.fingertip_pos[ids] = 0.0
        self.fingertip_quat_wxyz[ids] = (1.0, 0.0, 0.0, 0.0)
        self.fingertip_distances[ids] = 0.0
        self.keypoints_max_dist[ids] = 0.0
        self.object_scale_multiplier[ids] = 1.0
        self.trajectory_ids[ids] = 0
        self.trajectory_steps[ids] = 0
        self.joint_vel[ids] = 0.0
        self.reward[ids] = 0.0
        self.just_lifted[ids] = False
        self.sensor_state_step = -1
        self.observation_base_step = -1
        self.observation_base_fields = {}
        self.observation_actor_step = -1
        self.observation_actor_fields = {}
        self.reward_step = -1
        for queue in self.delay_queues.values():
            queue.reset(batch_ids=ids.copy())
        return ids


__all__ = ["ResettableQueue", "SimToolRealRuntime"]
