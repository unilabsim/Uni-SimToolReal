"""Manager-Based action term for the MuJoCo SimToolReal task.

The term keeps the policy-facing canonical joint order.  The ordered joint and
actuator bindings are materialized once by :class:`Entity`; applying a target
therefore performs the canonical-to-backend mapping without reading model names
on the step path.

The optional wrench block is deliberately owned by this pre-physics term.  It
uses the public Entity wrench surface, which stages MuJoCo's pending
``xfrc_applied`` values for the upcoming batched physics step.  It is not a
post-physics EventManager event and consequently has no one-step delay.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np

from unilab.dtype_config import get_global_dtype
from unilab.managers import ActionTerm, ActionTermCfg

from .entities import SIMTOOLREAL_CANONICAL_JOINT_NAMES

if TYPE_CHECKING:
    from unilab.managers._types import ManagerBasedRlEnv


NUM_ARM_JOINTS = 7
NUM_JOINTS = len(SIMTOOLREAL_CANONICAL_JOINT_NAMES)


def _real(name: str, value: Any, *, minimum: float | None = None) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"SimToolRealAction {name} must be a real number")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"SimToolRealAction {name} must be finite")
    if minimum is not None and result < minimum:
        raise ValueError(f"SimToolRealAction {name} must be >= {minimum}")
    return result


def _pair(name: str, value: Any, *, positive: bool = False) -> tuple[float, float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)) or len(value) != 2:
        raise TypeError(f"SimToolRealAction {name} must be a two-value range")
    lower = _real(f"{name}[0]", value[0], minimum=1e-12 if positive else 0.0)
    upper = _real(f"{name}[1]", value[1], minimum=1e-12 if positive else 0.0)
    if lower > upper:
        raise ValueError(f"SimToolRealAction {name} lower bound exceeds upper bound")
    return lower, upper


class _ActionDelay(Protocol):
    def reset(self, *, batch_ids: np.ndarray) -> None: ...

    def push_and_sample(self, new: np.ndarray, *, flush: np.ndarray) -> np.ndarray: ...


class _RollingActionDelay:
    """Source-compatible stochastic action queue with partial-reset support."""

    def __init__(self, num_envs: int, length: int, width: int, rng: np.random.Generator) -> None:
        self._values = np.zeros((num_envs, length, width), dtype=get_global_dtype())
        self._rng = rng

    def reset(self, *, batch_ids: np.ndarray) -> None:
        self._values[np.asarray(batch_ids, dtype=np.intp)] = 0.0

    def push_and_sample(self, new: np.ndarray, *, flush: np.ndarray) -> np.ndarray:
        if np.any(flush):
            self._values[flush] = new[flush, None, :]
        self._values = np.roll(self._values, shift=1, axis=1)
        self._values[:, 0, :] = new
        indices = self._rng.integers(0, self._values.shape[1], size=self._values.shape[0])
        return self._values[np.arange(self._values.shape[0]), indices]


@dataclass(kw_only=True)
class SimToolRealWrenchCfg:
    """Pre-physics random object wrench settings.

    ``object_mass`` is a cold-path value.  A future model-pool owner can pass a
    per-environment vector here after materializing the selected model; this
    term never looks up mass from a backend model during ``apply_actions``.
    """

    enabled: bool = False
    entity_name: str = "object"
    body_names: tuple[str, ...] = ("object",)
    object_mass: float | tuple[float, ...] = 1.0
    force_scale: float = 20.0
    force_prob_range: tuple[float, float] = (0.001, 0.1)
    force_decay: float = 0.0
    force_decay_interval: float = 0.08
    force_only_when_lifted: bool = True
    torque_scale: float = 2.0
    torque_prob_range: tuple[float, float] = (0.001, 0.1)
    torque_decay: float = 0.0
    torque_decay_interval: float = 0.08
    torque_only_when_lifted: bool = True


@dataclass(kw_only=True)
class SimToolRealActionCfg(ActionTermCfg):
    """Canonical 29-DoF action configuration from the SimToolReal contract."""

    joint_names: tuple[str, ...] = SIMTOOLREAL_CANONICAL_JOINT_NAMES
    actuator_names: tuple[str, ...] = tuple(
        f"{name}_ctrl" for name in SIMTOOLREAL_CANONICAL_JOINT_NAMES
    )
    clip_actions: float = 1.0
    dof_speed_scale: float = 1.5
    arm_moving_average: float = 0.1
    hand_moving_average: float = 0.1
    use_action_delay: bool = True
    action_delay_max: int = 3
    wrench: SimToolRealWrenchCfg | None = None

    def build(self, env: ManagerBasedRlEnv) -> SimToolRealAction:
        return SimToolRealAction(self, env)


class SimToolRealAction(ActionTerm):
    """Apply the source-validated arm/hand target law before MuJoCo physics."""

    cfg: SimToolRealActionCfg

    def __init__(self, cfg: SimToolRealActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        entity = cast(Any, self._entity)
        term = type(self).__name__
        if cfg.clip is not None:
            raise NotImplementedError(f"{term} does not support actuator-name clip")
        if not isinstance(cfg.joint_names, (tuple, list)) or not isinstance(
            cfg.actuator_names, (tuple, list)
        ):
            raise TypeError(f"{term} joint_names and actuator_names must be ordered sequences")
        if len(cfg.joint_names) != NUM_JOINTS or len(cfg.actuator_names) != NUM_JOINTS:
            raise ValueError(f"{term} requires exactly {NUM_JOINTS} joints and actuators")

        joint_ids: list[int] = []
        actuator_ids: list[int] = []
        for joint_name, actuator_name in zip(cfg.joint_names, cfg.actuator_names, strict=True):
            if not isinstance(joint_name, str) or not joint_name:
                raise ValueError(f"{term} joint names must be non-empty strings")
            if not isinstance(actuator_name, str) or not actuator_name:
                raise ValueError(f"{term} actuator names must be non-empty strings")
            found_joints, _ = self._entity.find_joints((joint_name,), preserve_order=True)
            found_actuators, _ = self._entity.find_actuators((actuator_name,), preserve_order=True)
            if len(found_joints) != 1 or len(found_actuators) != 1:
                raise ValueError(
                    f"{term} joint/actuator pair {joint_name!r}/{actuator_name!r} "
                    "must each resolve exactly once"
                )
            joint_ids.append(found_joints[0])
            actuator_ids.append(found_actuators[0])
        if len(set(joint_ids)) != NUM_JOINTS or len(set(actuator_ids)) != NUM_JOINTS:
            raise ValueError(f"{term} joint and actuator mappings must be one-to-one")

        self._joint_ids = np.asarray(joint_ids, dtype=np.intp)
        self._actuator_ids = np.asarray(actuator_ids, dtype=np.intp)
        self._joint_ids.setflags(write=False)
        self._actuator_ids.setflags(write=False)

        ranges = np.asarray(entity.data.actuator_ctrl_range, dtype=get_global_dtype())
        if ranges.ndim != 2 or ranges.shape[1] != 2 or np.any(~np.isfinite(ranges)):
            raise ValueError(f"{term} entity actuator control ranges must be finite (n, 2)")
        selected_ranges = ranges[self._actuator_ids]
        if selected_ranges.shape != (NUM_JOINTS, 2) or np.any(
            selected_ranges[:, 0] >= selected_ranges[:, 1]
        ):
            raise ValueError(f"{term} actuator control ranges must have lower < upper")
        self._lower = np.array(selected_ranges[:, 0], copy=True)
        self._upper = np.array(selected_ranges[:, 1], copy=True)

        self._clip_actions = _real("clip_actions", cfg.clip_actions, minimum=0.0)
        if self._clip_actions <= 0.0:
            raise ValueError("SimToolRealAction clip_actions must be > 0")
        self._speed = _real("dof_speed_scale", cfg.dof_speed_scale, minimum=0.0)
        if self._speed <= 0.0:
            raise ValueError("SimToolRealAction dof_speed_scale must be > 0")
        self._arm_ema = _real("arm_moving_average", cfg.arm_moving_average)
        self._hand_ema = _real("hand_moving_average", cfg.hand_moving_average)
        if not 0.0 <= self._arm_ema <= 1.0 or not 0.0 <= self._hand_ema <= 1.0:
            raise ValueError("SimToolRealAction moving averages must be in [0, 1]")
        if not isinstance(cfg.use_action_delay, bool):
            raise TypeError(f"{term} use_action_delay must be bool")
        if isinstance(cfg.action_delay_max, bool) or not isinstance(cfg.action_delay_max, int):
            raise TypeError(f"{term} action_delay_max must be a non-negative integer")
        if cfg.action_delay_max < 0:
            raise ValueError(f"{term} action_delay_max must be non-negative")

        dtype = get_global_dtype()
        self._raw_action = np.zeros((env.num_envs, NUM_JOINTS), dtype=dtype)
        self._clipped_action = np.zeros_like(self._raw_action)
        default = np.asarray(entity.data.default_joint_pos, dtype=dtype)
        if default.shape != (env.num_envs, entity.num_joints):
            raise ValueError(f"{term} entity default joint position shape is {default.shape}")
        self._target = np.array(default[:, self._joint_ids], copy=True)

        self._runtime = None
        self._delay_queue: _ActionDelay | None = None
        if cfg.use_action_delay and cfg.action_delay_max > 0:
            self._runtime = self._require_runtime(env)
            queue = self._runtime.delay_queues.get("action")
            if queue is None:
                queue = _RollingActionDelay(env.num_envs, cfg.action_delay_max, NUM_JOINTS, env.rng)
                self._runtime.delay_queues["action"] = queue
            self._delay_queue = queue

        self._wrench = cfg.wrench
        self._wrench_body_ids: np.ndarray | None = None
        self._wrench_object: Any | None = None
        self._wrench_mass: np.ndarray | None = None
        self._force_probability: np.ndarray | None = None
        self._torque_probability: np.ndarray | None = None
        self._force_prob_range: tuple[float, float] | None = None
        self._torque_prob_range: tuple[float, float] | None = None
        if self._wrench is not None and self._wrench.enabled:
            self._runtime = self._runtime or self._require_runtime(env)
            self._init_wrench(env)

    @staticmethod
    def _require_runtime(env: ManagerBasedRlEnv):
        try:
            return cast(Any, env).simtoolreal_runtime
        except AttributeError as exc:
            raise RuntimeError(
                "SimToolRealAction requires env.simtoolreal_runtime to be materialized"
            ) from exc

    def _init_wrench(self, env: ManagerBasedRlEnv) -> None:
        assert self._wrench is not None and self._runtime is not None
        cfg = self._wrench
        if not isinstance(cfg.entity_name, str) or not cfg.entity_name:
            raise ValueError("SimToolRealAction wrench entity_name must be non-empty")
        if not cfg.body_names:
            raise ValueError("SimToolRealAction wrench body_names must not be empty")
        if (
            isinstance(cfg.force_only_when_lifted, bool) is False
            or isinstance(cfg.torque_only_when_lifted, bool) is False
        ):
            raise TypeError("SimToolRealAction wrench lift gates must be bool")
        force_scale = _real("wrench.force_scale", cfg.force_scale, minimum=0.0)
        torque_scale = _real("wrench.torque_scale", cfg.torque_scale, minimum=0.0)
        force_decay = _real("wrench.force_decay", cfg.force_decay, minimum=0.0)
        torque_decay = _real("wrench.torque_decay", cfg.torque_decay, minimum=0.0)
        if force_decay > 1.0 or torque_decay > 1.0:
            raise ValueError("SimToolRealAction wrench decay must be <= 1")
        force_interval = _real("wrench.force_decay_interval", cfg.force_decay_interval)
        torque_interval = _real("wrench.torque_decay_interval", cfg.torque_decay_interval)
        if force_interval <= 0.0 or torque_interval <= 0.0:
            raise ValueError("SimToolRealAction wrench decay intervals must be > 0")
        force_range = _pair("wrench.force_prob_range", cfg.force_prob_range, positive=True)
        torque_range = _pair("wrench.torque_prob_range", cfg.torque_prob_range, positive=True)
        if force_range[1] > 1.0 or torque_range[1] > 1.0:
            raise ValueError("SimToolRealAction wrench probabilities must be <= 1")
        self._force_scale = force_scale
        self._torque_scale = torque_scale
        self._force_decay = force_decay
        self._torque_decay = torque_decay
        self._force_decay_interval = force_interval
        self._torque_decay_interval = torque_interval
        self._force_prob_range = force_range
        self._torque_prob_range = torque_range
        object_mass = np.asarray(cfg.object_mass, dtype=get_global_dtype())
        if object_mass.ndim == 0:
            object_mass = np.full(env.num_envs, float(object_mass), dtype=get_global_dtype())
        if object_mass.shape != (env.num_envs,) or np.any(~np.isfinite(object_mass)):
            raise ValueError("SimToolRealAction wrench object_mass must be scalar or (num_envs,)")
        if np.any(object_mass <= 0.0):
            raise ValueError("SimToolRealAction wrench object_mass must be > 0")
        self._wrench_mass = np.array(object_mass, copy=True)
        self._force_probability = np.exp(
            env.rng.uniform(np.log(force_range[0]), np.log(force_range[1]), env.num_envs)
        ).astype(get_global_dtype())
        self._torque_probability = np.exp(
            env.rng.uniform(np.log(torque_range[0]), np.log(torque_range[1]), env.num_envs)
        ).astype(get_global_dtype())
        wrench_object = cast(Any, env.scene[cfg.entity_name])
        self._wrench_object = wrench_object
        local_body_ids, body_names = wrench_object.find_bodies(cfg.body_names, preserve_order=True)
        if len(local_body_ids) != len(cfg.body_names) or tuple(body_names) != tuple(cfg.body_names):
            raise ValueError(f"{type(self).__name__} wrench body_names must resolve one-to-one")
        _, body_ids = wrench_object.bind_body_wrench(
            local_body_ids,
            torque=True,
            term_name=type(self).__name__,
        )
        self._wrench_body_ids = np.asarray(body_ids, dtype=np.int32)
        self._wrench_body_ids.setflags(write=False)

    @property
    def action_dim(self) -> int:
        return NUM_JOINTS

    @property
    def raw_action(self) -> np.ndarray:
        return self._raw_action

    @property
    def target(self) -> np.ndarray:
        return self._target

    @property
    def joint_ids(self) -> np.ndarray:
        """Entity-local joint IDs in policy canonical order."""
        return self._joint_ids

    def process_actions(self, actions: np.ndarray) -> None:
        if not isinstance(actions, np.ndarray):
            raise TypeError(f"SimToolRealAction expected np.ndarray, got {type(actions).__name__}")
        if actions.shape != self._raw_action.shape:
            raise ValueError(
                f"SimToolRealAction expected shape {self._raw_action.shape}, got {actions.shape}"
            )
        if not np.isfinite(actions).all():
            raise ValueError("SimToolRealAction received NaN or Inf actions")
        np.copyto(self._raw_action, actions)
        np.clip(actions, -self._clip_actions, self._clip_actions, out=self._clipped_action)

        effective = self._clipped_action
        if self._delay_queue is not None:
            assert self._runtime is not None
            steps = np.asarray(self._env.episode_length_buf, dtype=np.int64)
            flush = (steps == 0) & (self._runtime.successes == 0)
            effective = self._delay_queue.push_and_sample(effective, flush=flush)

        previous = self._target
        arm_raw = (
            previous[:, :NUM_ARM_JOINTS]
            + self._speed * float(self._env.step_dt) * effective[:, :NUM_ARM_JOINTS]
        )
        arm_raw = np.clip(arm_raw, self._lower[:NUM_ARM_JOINTS], self._upper[:NUM_ARM_JOINTS])
        arm_target = self._arm_ema * arm_raw + (1.0 - self._arm_ema) * previous[:, :NUM_ARM_JOINTS]
        arm_target = np.clip(arm_target, self._lower[:NUM_ARM_JOINTS], self._upper[:NUM_ARM_JOINTS])

        hand_raw = self._lower[NUM_ARM_JOINTS:] + 0.5 * (effective[:, NUM_ARM_JOINTS:] + 1.0) * (
            self._upper[NUM_ARM_JOINTS:] - self._lower[NUM_ARM_JOINTS:]
        )
        hand_target = (
            self._hand_ema * hand_raw + (1.0 - self._hand_ema) * previous[:, NUM_ARM_JOINTS:]
        )
        hand_target = np.clip(
            hand_target, self._lower[NUM_ARM_JOINTS:], self._upper[NUM_ARM_JOINTS:]
        )
        self._target[:, :NUM_ARM_JOINTS] = arm_target
        self._target[:, NUM_ARM_JOINTS:] = hand_target

    def apply_actions(self) -> None:
        cast(Any, self._entity).set_joint_position_target(self._target, joint_ids=self._joint_ids)
        if self._wrench is not None and self._wrench.enabled:
            self._stage_wrench()

    def _stage_wrench(self) -> None:
        assert self._wrench is not None
        assert self._runtime is not None
        assert self._wrench_mass is not None
        assert self._force_probability is not None and self._torque_probability is not None
        assert self._wrench_object is not None and self._wrench_body_ids is not None
        dt = float(self._env.step_dt)
        if self._force_decay > 0.0:
            self._runtime.wrench_force *= self._force_decay ** (dt / self._force_decay_interval)
        else:
            self._runtime.wrench_force[:] = 0.0
        if self._torque_decay > 0.0:
            self._runtime.wrench_torque *= self._torque_decay ** (dt / self._torque_decay_interval)
        else:
            self._runtime.wrench_torque[:] = 0.0

        force_fire = self._env.rng.random(self.num_envs) < self._force_probability
        torque_fire = self._env.rng.random(self.num_envs) < self._torque_probability
        mass = self._wrench_mass[:, None]
        new_force = (
            self._env.rng.standard_normal((self.num_envs, 3)).astype(get_global_dtype())
            * mass
            * self._force_scale
        )
        new_torque = (
            self._env.rng.standard_normal((self.num_envs, 3)).astype(get_global_dtype())
            * mass
            * self._torque_scale
        )
        self._runtime.wrench_force[:] = np.where(
            force_fire[:, None], new_force, self._runtime.wrench_force
        )
        self._runtime.wrench_torque[:] = np.where(
            torque_fire[:, None], new_torque, self._runtime.wrench_torque
        )
        if self._wrench.force_only_when_lifted:
            self._runtime.wrench_force *= self._runtime.lifted[:, None]
        if self._wrench.torque_only_when_lifted:
            self._runtime.wrench_torque *= self._runtime.lifted[:, None]
        self._wrench_object.apply_body_wrench_to_sim(
            self._runtime.wrench_force[:, None, :],
            self._runtime.wrench_torque[:, None, :],
            self._wrench_body_ids,
            term_name=type(self).__name__,
        )

    def reset(self, env_ids: np.ndarray | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._raw_action[ids] = 0.0
        self._clipped_action[ids] = 0.0
        self._target[ids] = cast(Any, self._entity).data.joint_pos[ids][:, self._joint_ids]
        if self._delay_queue is not None:
            concrete = (
                np.arange(self.num_envs, dtype=np.int32)[ids]
                if isinstance(ids, slice)
                else np.asarray(ids, dtype=np.int32)
            )
            self._delay_queue.reset(batch_ids=concrete)
        if self._runtime is not None:
            self._runtime.wrench_force[ids] = 0.0
            self._runtime.wrench_torque[ids] = 0.0
        if self._force_probability is not None and self._torque_probability is not None:
            concrete = (
                np.arange(self.num_envs, dtype=np.int32)[ids]
                if isinstance(ids, slice)
                else np.asarray(ids, dtype=np.int32)
            )
            assert self._force_prob_range is not None and self._torque_prob_range is not None
            force_lo, force_hi = self._force_prob_range
            torque_lo, torque_hi = self._torque_prob_range
            self._force_probability[concrete] = np.exp(
                self._env.rng.uniform(np.log(force_lo), np.log(force_hi), concrete.size)
            ).astype(get_global_dtype())
            self._torque_probability[concrete] = np.exp(
                self._env.rng.uniform(np.log(torque_lo), np.log(torque_hi), concrete.size)
            ).astype(get_global_dtype())


__all__ = ["SimToolRealAction", "SimToolRealActionCfg", "SimToolRealWrenchCfg"]
