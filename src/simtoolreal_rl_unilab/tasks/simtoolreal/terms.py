"""Lifecycle, reward, and observation terms for Manager-Based SimToolReal.

The lifecycle term is intentionally the first termination term in the owner
configuration.  It refreshes shared geometry and advances a goal on success,
then returns an all-false mask.  Failure and timeout terms can therefore read
the refreshed runtime state while success remains an intra-episode transition.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np

from unilab.managers import ManagerTermBase
from unilab.utils.rotation import np_quat_apply, np_quat_from_angle_axis, np_quat_mul

if TYPE_CHECKING:
    from unilab.managers._types import ManagerBasedRlEnv


NUM_ARM_JOINTS = 7
NUM_JOINTS = 29
NUM_FINGERTIPS = 5
NUM_KEYPOINTS = 4
_CORNERS = np.asarray(((1, 1, 1), (1, 1, -1), (-1, -1, 1), (-1, -1, -1)), dtype=np.float32)
_ACTOR_FIELDS = (
    "joint_pos",
    "joint_vel",
    "prev_action_targets",
    "palm_pos",
    "palm_rot",
    "object_rot",
    "fingertip_pos_rel_palm",
    "keypoints_rel_palm",
    "keypoints_rel_goal",
    "object_scales",
)


class _RollingObservationDelay:
    """Source-compatible shared delay queue for the complete actor vector."""

    def __init__(
        self,
        num_envs: int,
        width: int,
        max_lag: int,
        rng: np.random.Generator,
        min_lag: int = 0,
    ):
        self._min_lag = int(min_lag)
        self._max_lag = max(int(max_lag), self._min_lag + 1)
        self._values = np.zeros((num_envs, max(1, self._max_lag), width), dtype=np.float32)
        self._rng = rng

    def reset(self, *, batch_ids: np.ndarray) -> None:
        self._values[np.asarray(batch_ids, dtype=np.intp)] = 0.0

    def push_and_sample(self, value: np.ndarray, *, flush: np.ndarray) -> np.ndarray:
        if np.any(flush):
            self._values[flush] = value[flush, None, :]
        self._values = np.roll(self._values, shift=1, axis=1)
        self._values[:, 0, :] = value
        indices = self._rng.integers(
            self._min_lag,
            self._max_lag,
            size=value.shape[0],
        )
        return self._values[np.arange(value.shape[0]), indices]

    def push_and_sample_rows(
        self, value: np.ndarray, rows: np.ndarray, *, flush: np.ndarray
    ) -> np.ndarray:
        ids = np.asarray(rows, dtype=np.intp)
        if np.any(flush):
            self._values[ids[flush]] = value[ids[flush], None, :]
        self._values[ids] = np.roll(self._values[ids], shift=1, axis=1)
        self._values[ids, 0, :] = value[ids]
        indices = self._rng.integers(
            self._min_lag,
            self._max_lag,
            size=ids.shape[0],
        )
        result = value.copy()
        result[ids] = self._values[ids, indices]
        return result


def _runtime(env: ManagerBasedRlEnv):
    try:
        return cast(Any, env).simtoolreal_runtime
    except AttributeError as exc:
        raise RuntimeError("SimToolReal term requires env.simtoolreal_runtime") from exc


def simtoolreal_autoreset(env: ManagerBasedRlEnv) -> np.ndarray:
    """Return and consume MuJoCo engine autoresets for the current step.

    MuJoCo's pool may reset a diverged row during ``backend.step``.  The public
    backend mask is read before lifecycle geometry/reward terms, so stale d*,
    lifting, and wrench state cannot leak into the terminal transition.  The
    ordinary Manager-Based reset path then flushes delay queues and samples the
    next episode for the returned done rows.
    """
    runtime = _runtime(env)
    task_env = cast(Any, env)
    mask = task_env.simtoolreal_backend.get_step_autoreset_mask()
    if mask is None:
        runtime.autoreset.fill(False)
        return np.zeros(env.num_envs, dtype=np.bool_)
    autoreset = np.asarray(mask, dtype=np.bool_)
    if autoreset.shape != (env.num_envs,):
        raise ValueError(
            "SimToolReal backend autoreset mask must have shape "
            f"({env.num_envs},), got {autoreset.shape}"
        )
    runtime.autoreset[:] = autoreset
    ids = np.flatnonzero(autoreset)
    if ids.size == 0:
        return runtime.autoreset

    task_env.simtoolreal_autoreset_count = int(
        getattr(task_env, "simtoolreal_autoreset_count", 0)
    ) + int(ids.size)
    runtime.dstar[ids] = -1.0
    runtime.dstar_fingertips[ids] = -1.0
    runtime.near_goal[ids] = False
    runtime.near_goal_steps[ids] = 0
    runtime.lifted[ids] = False
    runtime.wrench_force[ids] = 0.0
    runtime.wrench_torque[ids] = 0.0

    object_data = cast(Any, env.scene["object"]).data
    object_pos = np.asarray(object_data.root_link_pos_w, dtype=np.float32)
    object_quat = np.asarray(object_data.root_link_quat_w, dtype=np.float32)
    runtime.object_pos[ids] = object_pos[ids]
    runtime.object_quat_wxyz[ids] = object_quat[ids]
    runtime.object_vel[ids] = np.concatenate(
        (object_data.root_link_lin_vel_w[ids], object_data.root_link_ang_vel_w[ids]),
        axis=-1,
    )
    runtime.object_init_z[ids] = object_pos[ids, 2]
    return runtime.autoreset


def _offsets(size: Any, scale: float) -> np.ndarray:
    values = np.asarray(size, dtype=np.float32)
    if values.shape != (3,) or not np.isfinite(values).all() or np.any(values <= 0.0):
        raise ValueError("SimToolReal keypoint size must be a positive finite three-vector")
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("SimToolReal keypoint scale must be finite and positive")
    return _CORNERS * (0.5 * float(scale) * values)[None, :]


def _world_keypoints(pos: np.ndarray, quat: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    offsets = np.asarray(offsets, dtype=np.float32)
    if offsets.ndim == 2:
        offsets = np.broadcast_to(offsets, (pos.shape[0], *offsets.shape))
    if offsets.ndim != 3 or offsets.shape[0] != pos.shape[0] or offsets.shape[-1] != 3:
        raise ValueError("SimToolReal keypoint offsets must have shape (4, 3) or (N, 4, 3)")
    num_points = offsets.shape[1]
    rotated = np_quat_apply(
        np.repeat(np.asarray(quat, dtype=np.float32), num_points, axis=0),
        offsets.reshape(-1, 3),
    ).reshape(pos.shape[0], num_points, 3)
    return np.asarray(pos[:, None, :] + rotated, dtype=np.float32)


def _refresh_runtime_sensor_state(env: ManagerBasedRlEnv) -> None:
    """Copy materialized Entity state into the task cache for this step."""
    runtime = _runtime(env)
    robot = cast(Any, env.scene["robot"])
    obj = cast(Any, env.scene["object"])
    palm = cast(Any, env.scene["palm"])
    fingertips = cast(Any, env.scene["fingertips"])

    runtime.joint_vel[:] = np.asarray(robot.data.joint_vel, dtype=np.float32)
    runtime.object_pos[:] = np.asarray(obj.data.root_link_pos_w, dtype=np.float32)
    runtime.object_quat_wxyz[:] = np.asarray(obj.data.root_link_quat_w, dtype=np.float32)
    runtime.object_vel[:] = np.concatenate(
        (obj.data.root_link_lin_vel_w, obj.data.root_link_ang_vel_w), axis=-1
    )
    runtime.palm_pos[:] = np.asarray(palm.data.root_link_pos_w, dtype=np.float32)
    runtime.palm_quat_wxyz[:] = np.asarray(palm.data.root_link_quat_w, dtype=np.float32)
    runtime.palm_vel[:] = np.concatenate(
        (palm.data.root_link_lin_vel_w, palm.data.root_link_ang_vel_w), axis=-1
    )
    runtime.fingertip_pos[:] = np.asarray(fingertips.data.body_link_pos_w, dtype=np.float32)
    runtime.fingertip_quat_wxyz[:] = np.asarray(fingertips.data.body_link_quat_w, dtype=np.float32)
    runtime.fingertip_distances[:] = np.linalg.norm(
        runtime.fingertip_pos - runtime.object_pos[:, None, :], axis=-1
    )
    runtime.sensor_state_step = int(cast(Any, env).step_counter)


def _refresh_geometry(env: ManagerBasedRlEnv, offsets: np.ndarray) -> None:
    runtime = _runtime(env)
    _refresh_runtime_sensor_state(env)

    object_keypoints = _world_keypoints(runtime.object_pos, runtime.object_quat_wxyz, offsets)
    goal_keypoints = _world_keypoints(runtime.goal_pos, runtime.goal_quat_wxyz, offsets)
    runtime.keypoints_max_dist[:] = np.linalg.norm(object_keypoints - goal_keypoints, axis=-1).max(
        axis=-1
    )
    np.copyto(runtime.dstar, runtime.keypoints_max_dist, where=runtime.dstar < 0.0)
    np.copyto(
        runtime.dstar_fingertips,
        runtime.fingertip_distances,
        where=runtime.dstar_fingertips < 0.0,
    )


class SimToolRealLifecycleTerm(ManagerTermBase):
    """Refresh geometry, update success state, and advance successful goals."""

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        params = cfg.params
        self._offsets = _offsets(
            params.get("fixed_size", (0.141, 0.03025, 0.0271)), params.get("keypoint_scale", 1.5)
        )
        self._tolerance = float(params.get("success_tolerance", 0.075))
        self._keypoint_scale = float(params.get("keypoint_scale", 1.5))
        self._success_steps = int(params.get("success_steps", 10))
        self._force_consecutive = bool(params.get("force_consecutive_near_goal_steps", False))
        self._goal_sampler = params.get("goal_sampler")
        self._goal_sampling_type = str(params.get("goal_sampling_type", "delta"))
        self._delta_goal_distance = float(params.get("delta_goal_distance", 0.1))
        self._delta_rotation_degrees = float(params.get("delta_rotation_degrees", 90.0))
        self._goal_mins = tuple(params.get("goal_mins", (-0.35, -0.2, 0.6)))
        self._goal_maxs = tuple(params.get("goal_maxs", (0.35, 0.2, 0.95)))
        self._goal_region_scale = float(params.get("goal_region_scale", 1.0))
        self._fixed_goal_pose = params.get("fixed_goal_pose")
        self._target_success_tolerance = float(params.get("target_success_tolerance", 0.01))
        self._tolerance_curriculum_increment = float(
            params.get("tolerance_curriculum_increment", 0.9)
        )
        self._tolerance_curriculum_interval = int(params.get("tolerance_curriculum_interval", 3000))
        self._tolerance_curriculum_success_threshold = float(
            params.get("tolerance_curriculum_success_threshold", 3.0)
        )
        self._eval_success_tolerance = params.get("eval_success_tolerance")
        self._frame_counter = 0
        self._last_curriculum_update = 0
        self._current_success_tolerance = self._tolerance
        reset_cfg = getattr(getattr(env, "_cfg", None), "reset", None)
        if self._fixed_goal_pose is None and reset_cfg is not None:
            self._fixed_goal_pose = getattr(reset_cfg, "fixed_goal_pose", None)
        if self._success_steps <= 0 or self._tolerance <= 0.0:
            raise ValueError("SimToolReal lifecycle success settings must be positive")
        if self._goal_sampling_type not in {"delta", "absolute"}:
            raise ValueError("SimToolReal goal_sampling_type must be 'delta' or 'absolute'")
        if self._delta_goal_distance < 0.0 or self._delta_rotation_degrees < 0.0:
            raise ValueError("SimToolReal goal deltas must be non-negative")
        if self._goal_region_scale <= 0.0:
            raise ValueError("SimToolReal goal_region_scale must be positive")
        if self._target_success_tolerance <= 0.0:
            raise ValueError("SimToolReal target_success_tolerance must be positive")
        if not 0.0 < self._tolerance_curriculum_increment <= 1.0:
            raise ValueError("SimToolReal tolerance curriculum increment must be in (0, 1]")
        if self._tolerance_curriculum_interval <= 0:
            raise ValueError("SimToolReal tolerance curriculum interval must be positive")

    @property
    def current_success_tolerance(self) -> float:
        return self._current_success_tolerance

    def _update_tolerance_curriculum(self, runtime: Any) -> None:
        self._frame_counter += 1
        if (
            self._frame_counter - self._last_curriculum_update
            >= self._tolerance_curriculum_interval
            and runtime.previous_episode_successes.size > 0
            and float(np.mean(runtime.previous_episode_successes))
            >= self._tolerance_curriculum_success_threshold
        ):
            self._current_success_tolerance = max(
                min(
                    self._current_success_tolerance * self._tolerance_curriculum_increment,
                    self._tolerance,
                ),
                self._target_success_tolerance,
            )
            self._last_curriculum_update = self._frame_counter
        if self._eval_success_tolerance is not None:
            self._current_success_tolerance = float(self._eval_success_tolerance)

    @staticmethod
    def _sample_uniform_quaternions(rng: np.random.Generator, count: int) -> np.ndarray:
        values = rng.random((count, 3), dtype=np.float32)
        quat = np.empty((count, 4), dtype=np.float32)
        quat[:, 0] = np.sqrt(values[:, 0]) * np.cos(2.0 * np.pi * values[:, 2])
        quat[:, 1] = np.sqrt(1.0 - values[:, 0]) * np.sin(2.0 * np.pi * values[:, 1])
        quat[:, 2] = np.sqrt(1.0 - values[:, 0]) * np.cos(2.0 * np.pi * values[:, 1])
        quat[:, 3] = np.sqrt(values[:, 0]) * np.sin(2.0 * np.pi * values[:, 2])
        return quat

    def _sample_next_goal(
        self,
        env: ManagerBasedRlEnv,
        success_ids: np.ndarray,
        previous_pos: np.ndarray,
        previous_quat: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._fixed_goal_pose is not None:
            fixed = np.asarray(self._fixed_goal_pose, dtype=np.float32)
            if fixed.shape != (7,):
                raise ValueError("SimToolReal fixed_goal_pose must have shape (7,)")
            return (
                np.broadcast_to(fixed[:3], previous_pos.shape).copy(),
                np.broadcast_to(fixed[3:], previous_quat.shape).copy(),
            )
        runtime = _runtime(env)
        if runtime.fixed_trajectory_pos is not None and runtime.fixed_trajectory_quat is not None:
            runtime.trajectory_steps[success_ids] += 1
            step = np.minimum(
                runtime.trajectory_steps[success_ids],
                runtime.fixed_trajectory_pos.shape[1] - 1,
            )
            trajectory_ids = runtime.trajectory_ids[success_ids]
            return (
                runtime.fixed_trajectory_pos[trajectory_ids, step].copy(),
                runtime.fixed_trajectory_quat[trajectory_ids, step].copy(),
            )
        if self._goal_sampler is not None:
            sampled = self._goal_sampler(env, success_ids, previous_pos, previous_quat)
            return np.asarray(sampled[0], dtype=np.float32), np.asarray(
                sampled[1], dtype=np.float32
            )
        rng = env.rng
        mins = np.asarray(self._goal_mins, dtype=np.float32)
        maxs = np.asarray(self._goal_maxs, dtype=np.float32)
        center = 0.5 * (mins + maxs)
        half = 0.5 * (maxs - mins) * self._goal_region_scale
        lower, upper = center - half, center + half
        if self._goal_sampling_type == "absolute":
            position = lower + (upper - lower) * rng.random((len(success_ids), 3), dtype=np.float32)
            quaternion = self._sample_uniform_quaternions(rng, len(success_ids))
            return position, quaternion

        position = np.clip(
            previous_pos
            + (rng.random(previous_pos.shape, dtype=np.float32) * 2.0 - 1.0)
            * self._delta_goal_distance,
            lower,
            upper,
        )
        axis = rng.normal(size=previous_pos.shape).astype(np.float32)
        axis /= np.linalg.norm(axis, axis=-1, keepdims=True).clip(min=1e-8)
        angle = (
            (rng.random(len(success_ids), dtype=np.float32) * 2.0 - 1.0)
            * self._delta_rotation_degrees
            * (np.pi / 180.0)
        )
        return position, np_quat_mul(np_quat_from_angle_axis(angle, axis), previous_quat)

    def __call__(self, env: ManagerBasedRlEnv, **params: Any) -> np.ndarray:
        del params
        runtime = _runtime(env)
        self._update_tolerance_curriculum(runtime)
        _refresh_geometry(env, self._offsets)
        near = runtime.keypoints_max_dist <= self._current_success_tolerance * self._keypoint_scale
        runtime.near_goal[:] = near
        if self._force_consecutive:
            runtime.near_goal_steps[:] = (
                runtime.near_goal_steps + near.astype(np.int64)
            ) * near.astype(np.int64)
        else:
            runtime.near_goal_steps[:] += near.astype(np.int64)
        runtime.is_success[:] = runtime.near_goal_steps >= self._success_steps
        success_ids = np.flatnonzero(runtime.is_success)
        if success_ids.size:
            runtime.successes[success_ids] += 1
            runtime.goal_index[success_ids] += 1
            next_pos, next_quat = self._sample_next_goal(
                env,
                success_ids,
                runtime.goal_pos[success_ids].copy(),
                runtime.goal_quat_wxyz[success_ids].copy(),
            )
            runtime.goal_pos[success_ids] = next_pos
            runtime.goal_quat_wxyz[success_ids] = next_quat
            runtime.dstar[success_ids] = -1.0
            runtime.dstar_fingertips[success_ids] = -1.0
            runtime.near_goal_steps[success_ids] = 0
            env.episode_length_buf[success_ids] = 0
            state = cast(Any, env).state
            if state is not None:
                # ManagerBasedRlEnv's outer NpEnv step increments this counter
                # once after the read phase.  Rewind by one in its native
                # unsigned dtype so the next manager read starts at step 1,
                # while the returned transition still reports step 0.
                steps = state.info["steps"]
                if np.issubdtype(steps.dtype, np.unsignedinteger):
                    steps[success_ids] = np.iinfo(steps.dtype).max
                else:
                    steps[success_ids] = -1
        return np.zeros(env.num_envs, dtype=np.bool_)


def simtoolreal_fall(env: ManagerBasedRlEnv, drop_z: float = 0.1) -> np.ndarray:
    return _runtime(env).object_pos[:, 2] < float(drop_z)


def simtoolreal_hand_far(env: ManagerBasedRlEnv, max_distance: float = 1.5) -> np.ndarray:
    return _runtime(env).fingertip_distances.max(axis=-1) > float(max_distance)


def simtoolreal_max_success(env: ManagerBasedRlEnv, max_successes: int = 50) -> np.ndarray:
    if max_successes <= 0:
        return np.zeros(env.num_envs, dtype=np.bool_)
    return _runtime(env).successes >= int(max_successes)


def simtoolreal_timeout(env: ManagerBasedRlEnv, max_episode_steps: int) -> np.ndarray:
    """Timeout authority for Manager-Based steps, after lifecycle bridge writes."""
    if max_episode_steps <= 0:
        raise ValueError("max_episode_steps must be positive")
    return np.asarray(env.episode_length_buf >= int(max_episode_steps), dtype=np.bool_)


def _compute_reward_terms(
    env: ManagerBasedRlEnv,
    params: dict[str, Any],
    term_params: dict[str, dict[str, Any]] | None = None,
) -> dict[str, np.ndarray]:
    def configured(name: str) -> dict[str, Any]:
        values = dict(params)
        if term_params is not None:
            values.update(term_params.get(name, {}))
        return values

    runtime = _runtime(env)
    rew = {
        "lifting_rew": np.zeros(env.num_envs, dtype=np.float32),
        "lift_bonus_rew": np.zeros(env.num_envs, dtype=np.float32),
        "fingertip_delta_rew": np.zeros(env.num_envs, dtype=np.float32),
        "keypoint_rew": np.zeros(env.num_envs, dtype=np.float32),
        "kuka_actions_penalty": np.zeros(env.num_envs, dtype=np.float32),
        "hand_actions_penalty": np.zeros(env.num_envs, dtype=np.float32),
        "bonus_rew": np.zeros(env.num_envs, dtype=np.float32),
    }
    lifting_params = configured("lifting_rew")
    lift_bonus_params = configured("lift_bonus_rew")
    fingertip_params = configured("fingertip_delta_rew")
    keypoint_params = configured("keypoint_rew")
    kuka_params = configured("kuka_actions_penalty")
    hand_params = configured("hand_actions_penalty")
    bonus_params = configured("bonus_rew")
    z_lift = 0.05 + runtime.object_pos[:, 2] - runtime.object_init_z
    lifted_now = (
        z_lift > float(lift_bonus_params.get("lifting_bonus_threshold", 0.15))
    ) | runtime.lifted
    runtime.just_lifted[:] = lifted_now & ~runtime.lifted
    runtime.lifted[:] = lifted_now
    rew["lifting_rew"] = (
        np.clip(z_lift, 0.0, 0.5)
        * (~lifted_now)
        * float(lifting_params.get("lifting_rew_scale", 20.0))
    )
    rew["lift_bonus_rew"] = runtime.just_lifted.astype(np.float32) * float(
        lift_bonus_params.get("lifting_bonus", 300.0)
    )

    ft_delta = np.clip(runtime.dstar_fingertips - runtime.fingertip_distances, 0.0, 10.0)
    rew["fingertip_delta_rew"] = (
        ft_delta.sum(axis=-1)
        * (~runtime.lifted)
        * float(fingertip_params.get("distance_delta_rew_scale", 50.0))
    )
    kp_delta = np.clip(runtime.dstar - runtime.keypoints_max_dist, 0.0, 100.0)
    rew["keypoint_rew"] = (
        kp_delta * runtime.lifted * float(keypoint_params.get("keypoint_rew_scale", 200.0))
    )
    rew["kuka_actions_penalty"] = -np.abs(runtime.joint_vel[:, :NUM_ARM_JOINTS]).sum(
        axis=-1
    ) * float(kuka_params.get("kuka_actions_penalty_scale", 0.03))
    rew["hand_actions_penalty"] = -np.abs(runtime.joint_vel[:, NUM_ARM_JOINTS:]).sum(
        axis=-1
    ) * float(hand_params.get("hand_actions_penalty_scale", 0.003))
    force_consecutive = bool(bonus_params.get("force_consecutive_near_goal_steps", False))
    if force_consecutive:
        rew["bonus_rew"] = runtime.is_success.astype(np.float32) * float(
            bonus_params.get("reach_goal_bonus", 1000.0)
        )
    else:
        rew["bonus_rew"] = runtime.near_goal.astype(np.float32) * (
            float(bonus_params.get("reach_goal_bonus", 1000.0))
            / int(bonus_params.get("success_steps", 10))
        )
    runtime.dstar_fingertips[:] = np.minimum(runtime.dstar_fingertips, runtime.fingertip_distances)
    runtime.dstar[:] = np.minimum(runtime.dstar, runtime.keypoints_max_dist)
    rew["total_reward"] = np.sum(np.stack(tuple(rew.values()), axis=0), axis=0)
    runtime.reward_terms = rew
    runtime.reward[:] = rew["total_reward"]
    return rew


def simtoolreal_reward_term(env: ManagerBasedRlEnv, term_name: str, **params: Any) -> np.ndarray:
    runtime = _runtime(env)
    step = int(cast(Any, env).step_counter)
    if runtime.reward_step != step:
        merged_params = dict(params)
        configured_params: dict[str, dict[str, Any]] = {}
        try:
            manager_cfg = cast(Any, env).reward_manager.cfg
        except AttributeError:
            manager_cfg = None
        if isinstance(manager_cfg, dict):
            for term_cfg in manager_cfg.values():
                term_params = getattr(term_cfg, "params", None)
                if isinstance(term_params, dict):
                    configured_name = str(term_params.get("term_name", ""))
                    if configured_name:
                        configured_params[configured_name] = dict(term_params)
        _compute_reward_terms(env, merged_params, configured_params)
        runtime.reward_step = step
    try:
        return runtime.reward_terms[term_name]
    except KeyError as exc:
        raise KeyError(f"unknown SimToolReal reward term {term_name!r}") from exc


def _wxyz_to_xyzw(value: np.ndarray) -> np.ndarray:
    return np.concatenate((value[..., 1:], value[..., :1]), axis=-1)


def _previous_targets(env: ManagerBasedRlEnv, action_term_name: str) -> np.ndarray:
    term = env.action_manager.get_term(action_term_name)
    target = np.asarray(cast(Any, term).target, dtype=np.float32)
    if target.shape != (env.num_envs, NUM_JOINTS):
        raise ValueError("SimToolReal action target must have shape (num_envs, 29)")
    return target


def _perturb_observation_quaternion(
    quaternion: np.ndarray, max_degrees: float, rng: np.random.Generator
) -> np.ndarray:
    count = quaternion.shape[0]
    axis = rng.normal(size=(count, 3)).astype(np.float32)
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True).clip(min=1e-8)
    angle = rng.uniform(-max_degrees, max_degrees, count).astype(np.float32)
    angle *= np.float32(np.pi / 180.0)
    return np.asarray(
        np_quat_mul(np_quat_from_angle_axis(angle, axis), quaternion), dtype=np.float32
    )


def _manager_observation(
    env: ManagerBasedRlEnv,
    field_name: str,
    *,
    action_term_name: str,
    joint_lower: tuple[float, ...] | None,
    joint_upper: tuple[float, ...] | None,
    palm_offset: tuple[float, float, float],
    fingertip_offset: tuple[float, float, float],
    object_base_size: float,
    keypoint_scale: float,
    mode: str,
    use_obs_delay: bool,
    obs_delay_min_lag: int,
    obs_delay_max_lag: int,
    use_object_state_delay_noise: bool,
    object_state_delay_max: int,
    object_state_xyz_noise_std: float,
    object_state_rotation_noise_degrees: float,
    joint_velocity_obs_noise_std: float,
    observation_clip: float,
) -> np.ndarray:
    runtime = _runtime(env)
    step = int(cast(Any, env).step_counter)
    if mode == "critic":
        simtoolreal_observation(
            env,
            field_name,
            action_term_name=action_term_name,
            joint_lower=joint_lower,
            joint_upper=joint_upper,
            palm_offset=palm_offset,
            fingertip_offset=fingertip_offset,
            object_base_size=object_base_size,
            keypoint_scale=keypoint_scale,
            mode="clean",
        )
        try:
            return np.clip(
                np.asarray(runtime.observation_base_fields[field_name], dtype=np.float32),
                -observation_clip,
                observation_clip,
            )
        except KeyError as exc:
            raise KeyError(f"unknown SimToolReal observation field {field_name!r}") from exc

    if runtime.observation_actor_step != step:
        simtoolreal_observation(
            env,
            field_name,
            action_term_name=action_term_name,
            joint_lower=joint_lower,
            joint_upper=joint_upper,
            palm_offset=palm_offset,
            fingertip_offset=fingertip_offset,
            object_base_size=object_base_size,
            keypoint_scale=keypoint_scale,
            mode="clean",
        )
        base = dict(runtime.observation_base_fields)
        if "joint_pos" not in base:
            robot = cast(Any, env.scene["robot"])
            robot_pos = np.asarray(robot.data.joint_pos, dtype=np.float32)
            limits = np.asarray(robot.data.soft_joint_pos_limits, dtype=np.float32)
            base["joint_pos"] = (
                2.0 * (robot_pos - limits[:, 0]) / (limits[:, 1] - limits[:, 0]) - 1.0
            )

        noisy_object_pos = np.array(runtime.object_pos, copy=True)
        noisy_object_quat = np.array(runtime.object_quat_wxyz, copy=True)
        noisy_object_vel = np.array(runtime.object_vel, copy=True)
        reset_ids = getattr(cast(Any, env), "simtoolreal_observation_reset_ids", None)
        if use_object_state_delay_noise:
            queue = runtime.delay_queues.get("object_state")
            if queue is None:
                queue = _RollingObservationDelay(
                    env.num_envs, 13, object_state_delay_max, cast(Any, env).rng
                )
                runtime.delay_queues["object_state"] = queue
            frame = np.concatenate(
                (runtime.object_pos, runtime.object_quat_wxyz, runtime.object_vel), axis=-1
            )
            flush = (np.asarray(env.episode_length_buf) == 0) & (runtime.successes == 0)
            if reset_ids is None:
                delayed = queue.push_and_sample(frame, flush=flush)
            else:
                rows = np.asarray(reset_ids, dtype=np.intp)
                delayed = queue.push_and_sample_rows(
                    frame, rows, flush=np.ones(rows.shape[0], dtype=np.bool_)
                )
            if reset_ids is None:
                noisy_object_pos = delayed[:, :3] + cast(Any, env).rng.normal(
                    0.0, object_state_xyz_noise_std, size=(env.num_envs, 3)
                ).astype(np.float32)
                noisy_object_quat = _perturb_observation_quaternion(
                    delayed[:, 3:7], object_state_rotation_noise_degrees, cast(Any, env).rng
                )
                noisy_object_vel = delayed[:, 7:13]
            else:
                rows = np.asarray(reset_ids, dtype=np.intp)
                noisy_object_pos[rows] = delayed[rows, :3] + cast(Any, env).rng.normal(
                    0.0, object_state_xyz_noise_std, size=(rows.size, 3)
                ).astype(np.float32)
                noisy_object_quat[rows] = _perturb_observation_quaternion(
                    delayed[rows, 3:7], object_state_rotation_noise_degrees, cast(Any, env).rng
                )
                noisy_object_vel[rows] = delayed[rows, 7:13]

        effective_scales = runtime.object_scales * runtime.object_scale_multiplier
        offsets = _CORNERS[None, :, :] * (
            0.5 * float(keypoint_scale) * effective_scales[:, None, :] * object_base_size
        )
        noisy_object_keypoints = _world_keypoints(noisy_object_pos, noisy_object_quat, offsets)
        palm_center = base["palm_pos"]
        goal_keypoints = _world_keypoints(runtime.goal_pos, runtime.goal_quat_wxyz, offsets)
        actor = dict(base)
        actor["object_rot"] = _wxyz_to_xyzw(noisy_object_quat)
        actor["object_vel"] = noisy_object_vel
        actor["keypoints_rel_palm"] = (noisy_object_keypoints - palm_center[:, None, :]).reshape(
            env.num_envs, -1
        )
        actor["keypoints_rel_goal"] = (noisy_object_keypoints - goal_keypoints).reshape(
            env.num_envs, -1
        )
        if joint_velocity_obs_noise_std > 0.0:
            noise = np.zeros_like(actor["joint_vel"])
            if reset_ids is None:
                noise = (
                    cast(Any, env)
                    .rng.normal(0.0, joint_velocity_obs_noise_std, size=noise.shape)
                    .astype(np.float32)
                )
            else:
                rows = np.asarray(reset_ids, dtype=np.intp)
                noise[rows] = (
                    cast(Any, env)
                    .rng.normal(0.0, joint_velocity_obs_noise_std, size=(rows.size, noise.shape[1]))
                    .astype(np.float32)
                )
            actor["joint_vel"] = actor["joint_vel"] + noise

        vector = np.concatenate(
            [
                np.asarray(actor[name], dtype=np.float32).reshape(env.num_envs, -1)
                for name in _ACTOR_FIELDS
            ],
            axis=-1,
        )
        if use_obs_delay:
            queue = runtime.delay_queues.get("observation")
            if queue is None:
                queue = _RollingObservationDelay(
                    env.num_envs,
                    vector.shape[1],
                    obs_delay_max_lag,
                    cast(Any, env).rng,
                    min_lag=obs_delay_min_lag,
                )
                runtime.delay_queues["observation"] = queue
            flush = (np.asarray(env.episode_length_buf) == 0) & (runtime.successes == 0)
            if reset_ids is None:
                vector = queue.push_and_sample(vector, flush=flush)
            else:
                rows = np.asarray(reset_ids, dtype=np.intp)
                vector = queue.push_and_sample_rows(
                    vector, rows, flush=np.ones(rows.shape[0], dtype=np.bool_)
                )
        vector = np.clip(vector, -observation_clip, observation_clip)
        offset = 0
        for name in _ACTOR_FIELDS:
            width = int(np.asarray(actor[name]).reshape(env.num_envs, -1).shape[1])
            runtime.observation_actor_fields[name] = vector[:, offset : offset + width]
            offset += width
        runtime.observation_actor_step = step

    try:
        return np.asarray(runtime.observation_actor_fields[field_name], dtype=np.float32)
    except KeyError as exc:
        raise KeyError(f"unknown SimToolReal observation field {field_name!r}") from exc


def simtoolreal_observation(
    env: ManagerBasedRlEnv,
    field_name: str,
    action_term_name: str = "robot",
    joint_lower: tuple[float, ...] | None = None,
    joint_upper: tuple[float, ...] | None = None,
    palm_offset: tuple[float, float, float] = (0.0, -0.02, 0.16),
    fingertip_offset: tuple[float, float, float] = (0.02, 0.002, 0.0),
    object_base_size: float = 0.04,
    keypoint_scale: float = 1.5,
    mode: str = "clean",
    use_obs_delay: bool = True,
    obs_delay_min_lag: int = 0,
    obs_delay_max_lag: int = 3,
    use_object_state_delay_noise: bool = True,
    object_state_delay_max: int = 10,
    object_state_xyz_noise_std: float = 0.01,
    object_state_rotation_noise_degrees: float = 5.0,
    joint_velocity_obs_noise_std: float = 0.1,
    observation_clip: float = 10.0,
) -> np.ndarray:
    """Return one named actor/critic field from the shared runtime geometry."""
    if mode not in {"clean", "actor", "critic"}:
        raise ValueError("SimToolReal observation mode must be clean, actor, or critic")
    if mode != "clean":
        return _manager_observation(
            env,
            field_name,
            action_term_name=action_term_name,
            joint_lower=joint_lower,
            joint_upper=joint_upper,
            palm_offset=palm_offset,
            fingertip_offset=fingertip_offset,
            object_base_size=object_base_size,
            keypoint_scale=keypoint_scale,
            mode=mode,
            use_obs_delay=use_obs_delay,
            obs_delay_min_lag=obs_delay_min_lag,
            obs_delay_max_lag=obs_delay_max_lag,
            use_object_state_delay_noise=use_object_state_delay_noise,
            object_state_delay_max=object_state_delay_max,
            object_state_xyz_noise_std=object_state_xyz_noise_std,
            object_state_rotation_noise_degrees=object_state_rotation_noise_degrees,
            joint_velocity_obs_noise_std=joint_velocity_obs_noise_std,
            observation_clip=observation_clip,
        )
    runtime = _runtime(env)
    step = int(cast(Any, env).step_counter)
    if runtime.observation_base_step == step and field_name in runtime.observation_base_fields:
        return runtime.observation_base_fields[field_name]
    if runtime.sensor_state_step != step:
        _refresh_runtime_sensor_state(env)
    dtype = np.float32
    palm_center = runtime.palm_pos + np_quat_apply(
        runtime.palm_quat_wxyz,
        np.broadcast_to(np.asarray(palm_offset, dtype=dtype), runtime.palm_pos.shape),
    )
    fingertip_center = runtime.fingertip_pos + np_quat_apply(
        runtime.fingertip_quat_wxyz.reshape(-1, 4),
        np.broadcast_to(
            np.asarray(fingertip_offset, dtype=dtype), (env.num_envs * NUM_FINGERTIPS, 3)
        ),
    ).reshape(env.num_envs, NUM_FINGERTIPS, 3)
    object_size = runtime.object_scales * runtime.object_scale_multiplier * float(object_base_size)
    offsets = _CORNERS[None, :, :] * (0.5 * float(keypoint_scale) * object_size[:, None, :])
    obj_kp = _world_keypoints(runtime.object_pos, runtime.object_quat_wxyz, offsets)
    goal_kp = _world_keypoints(runtime.goal_pos, runtime.goal_quat_wxyz, offsets)
    fields: dict[str, np.ndarray] = {
        "joint_vel": runtime.joint_vel,
        "palm_pos": palm_center,
        "palm_rot": _wxyz_to_xyzw(runtime.palm_quat_wxyz),
        "palm_vel": runtime.palm_vel,
        "object_rot": _wxyz_to_xyzw(runtime.object_quat_wxyz),
        "object_vel": runtime.object_vel,
        "fingertip_pos_rel_palm": fingertip_center - palm_center[:, None, :],
        "keypoints_rel_palm": obj_kp - palm_center[:, None, :],
        "keypoints_rel_goal": obj_kp - goal_kp,
        "object_scales": runtime.object_scales * runtime.object_scale_multiplier,
        "closest_keypoint_max_dist": runtime.dstar[:, None],
        "closest_fingertip_dist": runtime.dstar_fingertips,
        "lifted_object": runtime.lifted[:, None].astype(dtype),
        "progress": np.log(runtime_step_count(env) / 10.0 + 1.0)[:, None],
        "successes": np.log(runtime.successes.astype(dtype) + 1.0)[:, None],
        "reward": runtime.reward[:, None] * np.float32(0.01),
        "prev_action_targets": _previous_targets(env, action_term_name),
    }
    # Manager-Based observation groups concatenate term outputs along their
    # final axis.  Preserve the SimToolReal field order while flattening
    # structured fingertip/keypoint tensors at this boundary (the old direct
    # observation stack applied the same ``reshape(N, -1)`` operation).
    for name in ("fingertip_pos_rel_palm", "keypoints_rel_palm", "keypoints_rel_goal"):
        fields[name] = fields[name].reshape(env.num_envs, -1)
    if field_name == "joint_pos":
        if joint_lower is None or joint_upper is None:
            raise ValueError("joint_pos observation requires joint_lower and joint_upper")
        lower = np.asarray(joint_lower, dtype=dtype)
        upper = np.asarray(joint_upper, dtype=dtype)
        position = np.asarray(cast(Any, env.scene["robot"]).data.joint_pos, dtype=dtype)
        fields[field_name] = 2.0 * (position - lower) / (upper - lower) - 1.0
    runtime.observation_base_step = step
    runtime.observation_base_fields = fields
    try:
        return np.asarray(fields[field_name], dtype=dtype)
    except KeyError as exc:
        raise KeyError(f"unknown SimToolReal observation field {field_name!r}") from exc


def runtime_step_count(env: ManagerBasedRlEnv) -> np.ndarray:
    return np.asarray(env.episode_length_buf, dtype=np.float32)


__all__ = [
    "SimToolRealLifecycleTerm",
    "simtoolreal_fall",
    "simtoolreal_hand_far",
    "simtoolreal_max_success",
    "simtoolreal_observation",
    "simtoolreal_reward_term",
    "simtoolreal_timeout",
]
