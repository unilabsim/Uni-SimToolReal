"""Cold-path model-pool assembly for MuJoCo SimToolReal."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence, cast

import numpy as np
from unilab.base.backend_factory import create_backend, env_backend_kwargs
from unilab.base.entity import EntityCfg
from unilab.envs.manager_based_rl_env import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from unilab.managers import EventTermCfg
from unisim.dr.types import InitRandomizationPlan, ModelVariantSpec

from .reset import simtoolreal_reset_event, simtoolreal_reset_pose_event
from .runtime import SimToolRealRuntime
from .terms import simtoolreal_autoreset
from .tool_assets import MaterializedToolScenes, materialize_tool_scenes
from .tool_catalog import ToolSpec, build_tool_catalog

if TYPE_CHECKING:
    from unisim.backend.base import SimBackend


_MODEL_POOL_EVENT_NAME = "simtoolreal_model_pool_startup"
_RESET_EVENT_NAME = "simtoolreal_reset"
_RESET_POSE_EVENT_NAME = "simtoolreal_reset_pose"
_RESET_POSE_PARAM_NAMES = (
    "start_arm_higher",
    "fixed_start_pose",
    "object_pose_mode",
    "reset_position_noise_x",
    "reset_position_noise_y",
    "reset_position_noise_z",
    "horizontal_near_table_z",
    "table_reset_z",
    "object_spawn_z_reference_range",
    "table_object_z_offset",
    "reset_dof_pos_random_interval_arm",
    "reset_dof_pos_random_interval_fingers",
    "reset_dof_vel_random_interval",
    "fixed_goal_pose",
)
_SIMTOOLREAL_REWARD_LOG_TERMS = (
    "lifting_rew",
    "lift_bonus_rew",
    "fingertip_delta_rew",
    "keypoint_rew",
    "kuka_actions_penalty",
    "hand_actions_penalty",
    "bonus_rew",
    "total_reward",
)


def load_simtoolreal_fixed_trajectory(
    trajectory_file: str | Path,
    *,
    trajectory_count: int = 0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Load the optional goal trajectory pool on the environment cold path."""
    if not str(trajectory_file).strip():
        return None
    path = Path(trajectory_file).expanduser()
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    positions = np.asarray(payload["pos"], dtype=np.float32)
    quaternions = np.asarray(payload["quat_wxyz"], dtype=np.float32)
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError(f"invalid trajectory position shape in {path}: {positions.shape}")
    if quaternions.shape != (*positions.shape[:2], 4):
        raise ValueError(f"invalid trajectory quaternion shape in {path}: {quaternions.shape}")
    if not np.isfinite(positions).all() or not np.isfinite(quaternions).all():
        raise ValueError(f"trajectory values in {path} must be finite")
    count = int(trajectory_count) or positions.shape[0]
    if count <= 0 or count > positions.shape[0]:
        raise ValueError(
            f"fixed_trajectory_count={count} is outside pool size {positions.shape[0]} in {path}"
        )
    return positions[:count].copy(), quaternions[:count].copy()


@dataclass(frozen=True)
class MaterializedSimToolRealModelPool:
    """Cold-path tool catalog, source scenes, and backend startup plan."""

    tool_specs: tuple[ToolSpec, ...]
    scenes: MaterializedToolScenes
    plan: InitRandomizationPlan


def validate_simtoolreal_variant_entity_contract(
    pool: MaterializedSimToolRealModelPool,
    entities: Mapping[str, EntityCfg],
) -> None:
    """Check that every cold-generated MuJoCo model has identical entity IDs."""
    import mujoco

    mujoco_api = cast(Any, mujoco)

    expected_signature: tuple[tuple[tuple[str, int], ...], tuple[int, int, int]] | None = None
    object_kinds = {
        "root_body_name": mujoco_api.mjtObj.mjOBJ_BODY,
        "body_names": mujoco_api.mjtObj.mjOBJ_BODY,
        "joint_names": mujoco_api.mjtObj.mjOBJ_JOINT,
        "actuator_names": mujoco_api.mjtObj.mjOBJ_ACTUATOR,
    }
    for variant_index, model_file in enumerate(pool.scenes.model_files):
        model = mujoco_api.MjModel.from_xml_path(model_file)
        names: list[tuple[str, int]] = []
        for entity_name, entity_cfg in entities.items():
            if not isinstance(entity_cfg, EntityCfg):
                raise TypeError(
                    f"SimToolReal scene entity '{entity_name}' must be EntityCfg, "
                    f"got {type(entity_cfg).__name__}"
                )
            for field_name, obj_kind in object_kinds.items():
                values = getattr(entity_cfg, field_name)
                if values is None:
                    continue
                if field_name == "root_body_name":
                    values = (values,)
                for name in values:
                    identifier = int(mujoco_api.mj_name2id(model, obj_kind, name))
                    if identifier < 0:
                        raise ValueError(
                            f"SimToolReal variant {variant_index} is missing entity "
                            f"'{entity_name}' {field_name} name '{name}'"
                        )
                    names.append((f"{entity_name}.{field_name}.{name}", identifier))
        signature = (tuple(names), (int(model.nq), int(model.nv), int(model.nu)))
        if expected_signature is None:
            expected_signature = signature
        elif signature != expected_signature:
            raise ValueError(
                f"SimToolReal variant {variant_index} entity IDs or dimensions differ from "
                "variant 0"
            )


def simtoolreal_model_pool_startup(
    env: SimToolRealManagerBasedEnv,
    env_ids: np.ndarray | None,
) -> None:
    """Apply the task's immutable model plan during Manager-Based startup."""
    if env_ids is not None:
        raise ValueError("SimToolReal model-pool startup does not accept environment IDs")
    if env.simtoolreal_model_pool_applied:
        return
    apply_simtoolreal_model_pool(env.simtoolreal_model_pool, env.simtoolreal_backend)
    env.simtoolreal_model_pool_applied = True


class SimToolRealManagerBasedEnv(ManagerBasedRlEnv):
    """Task-owned Manager-Based lifecycle for MuJoCo model variants.

    The generic ManagerBasedRlEnv remains unchanged.  This owner injects one
    startup event that applies the frozen model plan before the inherited
    materialize hook, and owns the generated XML directory until ``close``.
    """

    simtoolreal_backend: SimBackend
    simtoolreal_model_pool: MaterializedSimToolRealModelPool
    simtoolreal_model_pool_applied: bool

    def __init__(
        self,
        cfg: ManagerBasedRlEnvCfg,
        backend: SimBackend,
        num_envs: int,
        model_pool: MaterializedSimToolRealModelPool,
    ) -> None:
        if not isinstance(model_pool, MaterializedSimToolRealModelPool):
            raise TypeError(
                "SimToolRealManagerBasedEnv model_pool must be a "
                f"MaterializedSimToolRealModelPool, got {type(model_pool).__name__}"
            )
        self.simtoolreal_backend = backend
        self.simtoolreal_model_pool = model_pool
        self.simtoolreal_model_pool_applied = False
        self._simtoolreal_pool_cleaned = False
        self.simtoolreal_runtime = SimToolRealRuntime.create(num_envs)
        reset_cfg = getattr(cfg, "reset", None)
        if reset_cfg is not None:
            trajectory = load_simtoolreal_fixed_trajectory(
                getattr(reset_cfg, "fixed_trajectory_file", ""),
                trajectory_count=getattr(reset_cfg, "fixed_trajectory_count", 0),
            )
            if trajectory is not None:
                self.simtoolreal_runtime.fixed_trajectory_pos = trajectory[0]
                self.simtoolreal_runtime.fixed_trajectory_quat = trajectory[1]
        if model_pool.tool_specs:
            assignments = np.asarray(model_pool.plan.model_assignments, dtype=np.intp)
            if assignments.shape != (num_envs,):
                raise ValueError(
                    "SimToolReal model assignments must match runtime batch size; "
                    f"got {assignments.shape} for {num_envs}"
                )
            scales = np.asarray(
                [model_pool.tool_specs[index].object_scale for index in assignments],
                dtype=np.float32,
            )
            if (
                scales.shape != (num_envs, 3)
                or not np.isfinite(scales).all()
                or np.any(scales <= 0.0)
            ):
                raise ValueError(
                    "SimToolReal model-pool object scales must be positive finite (N, 3)"
                )
            self.simtoolreal_runtime.object_scales[:] = scales
        if model_pool.tool_specs:
            mass_by_env = np.asarray(
                [model_pool.tool_specs[index].mass for index in model_pool.plan.model_assignments],
                dtype=np.float32,
            )
        else:
            mass_by_env = np.ones(num_envs, dtype=np.float32)
        if (
            mass_by_env.shape != (num_envs,)
            or not np.isfinite(mass_by_env).all()
            or np.any(mass_by_env <= 0.0)
        ):
            raise ValueError("SimToolReal model-pool masses must be positive finite (N,)")
        self.simtoolreal_autoreset_count = 0
        events = dict(cfg.events)
        for event_name in (_MODEL_POOL_EVENT_NAME, _RESET_EVENT_NAME, _RESET_POSE_EVENT_NAME):
            if event_name in events:
                raise ValueError(f"SimToolReal reserves event name '{event_name}'")
        reset_params = {}
        if reset_cfg is not None:
            reset_params = {
                name: getattr(reset_cfg, name)
                for name in _RESET_POSE_PARAM_NAMES
                if hasattr(reset_cfg, name)
            }
        domain_randomization = getattr(cfg, "domain_randomization", None)
        if domain_randomization is not None:
            reset_params["object_scale_noise_multiplier_range"] = (
                domain_randomization.object_scale_noise_multiplier_range
            )
        events = {
            _RESET_EVENT_NAME: EventTermCfg(func=simtoolreal_reset_event, mode="reset"),
            _RESET_POSE_EVENT_NAME: EventTermCfg(
                func=simtoolreal_reset_pose_event,
                mode="reset",
                params=reset_params,
            ),
            **events,
        }
        events[_MODEL_POOL_EVENT_NAME] = EventTermCfg(
            func=simtoolreal_model_pool_startup,
            mode="startup",
        )
        actions = dict(cfg.actions)
        robot_action = actions.get("robot")
        if robot_action is not None and getattr(robot_action, "wrench", None) is not None:
            wrench_cfg = replace(
                robot_action.wrench, object_mass=tuple(float(value) for value in mass_by_env)
            )
            actions["robot"] = replace(robot_action, wrench=wrench_cfg)
        owner_cfg = replace(cfg, actions=actions, events=events)
        try:
            super().__init__(owner_cfg, backend, num_envs)
        except Exception:
            model_pool.scenes.cleanup.cleanup()
            self._simtoolreal_pool_cleaned = True
            raise

    def _cleanup_simtoolreal_pool(self) -> None:
        """Release generated scenes exactly once under task ownership."""
        if self.__dict__.get("_simtoolreal_pool_cleaned", False):
            return
        self._simtoolreal_pool_cleaned = True
        self.simtoolreal_model_pool.scenes.cleanup.cleanup()

    def _materialize_backend(self) -> None:
        if not self.simtoolreal_model_pool_applied:
            raise RuntimeError(
                "SimToolReal model-pool startup must apply before backend materialization"
            )
        super()._materialize_backend()

    def _invalidate_simtoolreal_observation_cache(self) -> None:
        """Force task observations to reread state after a physics transition."""
        runtime = self.simtoolreal_runtime
        runtime.sensor_state_step = -1
        runtime.observation_base_step = -1
        runtime.observation_actor_step = -1

    def reset(self, env_indices=None, *, seed=None, env_ids=None, options=None):
        """Expose reset rows to task-owned observation queues during backfill."""
        ids = self._normalize_reset_ids(env_indices, env_ids)
        marker = object()
        previous = self.__dict__.get("simtoolreal_observation_reset_ids", marker)
        self.simtoolreal_observation_reset_ids = ids
        try:
            return super().reset(
                env_indices=env_indices,
                seed=seed,
                env_ids=env_ids,
                options=options,
            )
        finally:
            if previous is marker:
                delattr(self, "simtoolreal_observation_reset_ids")
            else:
                self.simtoolreal_observation_reset_ids = previous

    def _update_state_in_read_phase(self, state):
        """Clear MuJoCo engine-reset caches before manager terms read geometry."""
        # Reset observations are computed while ``step_counter`` is still zero.
        # The first post-physics transition has that same counter value, so the
        # task-owned observation cache would otherwise be reused for one frame.
        self._invalidate_simtoolreal_observation_cache()
        autoreset = simtoolreal_autoreset(self)
        autoreset_ids = np.flatnonzero(autoreset)
        if autoreset_ids.size:
            self.action_manager.get_term("robot").reset(env_ids=autoreset_ids)
        updated = super()._update_state_in_read_phase(state)
        runtime = self.simtoolreal_runtime
        log = updated.info.setdefault("log", {})

        def scalar(name: str, value: Any) -> None:
            numeric = float(np.mean(value))
            if not np.isfinite(numeric):
                raise ValueError(f"SimToolReal log metric {name!r} is non-finite")
            log[name] = numeric

        for term_name in _SIMTOOLREAL_REWARD_LOG_TERMS:
            scalar(f"reward/{term_name}", runtime.reward_terms[term_name])
        scalar("success/step_rate", runtime.is_success)
        scalar("success/episode_mean", runtime.successes)
        scalar("success/prev_episode_mean", runtime.previous_episode_successes)
        lifecycle = self.termination_manager.get_term_cfg("lifecycle").func
        scalar("success/current_tolerance", lifecycle.current_success_tolerance)
        scalar("object/lifted_rate", runtime.lifted)
        scalar("object/keypoints_max_dist", runtime.keypoints_max_dist)
        if np.any(autoreset):
            np.logical_or(self.reset_terminated, autoreset, out=self.reset_terminated)
            np.logical_or(self.reset_buf, autoreset, out=self.reset_buf)
            np.logical_or(updated.terminated, autoreset, out=updated.terminated)
        return updated

    def close(self) -> None:
        try:
            super().close()
        finally:
            self._cleanup_simtoolreal_pool()


def _resolve_simtoolreal_backend_inputs(cfg: ManagerBasedRlEnvCfg) -> tuple[str, bool]:
    """Resolve backend construction inputs from the task's declared entities."""
    assert cfg.scene is not None
    roots: list[tuple[str, str]] = []
    body_state_required = False
    for entity_name, entity_cfg in cfg.scene.entities.items():
        if not isinstance(entity_cfg, EntityCfg):
            raise TypeError(
                f"SimToolReal scene entity '{entity_name}' must be EntityCfg, "
                f"got {type(entity_cfg).__name__}"
            )
        if entity_cfg.root_body_name is not None:
            roots.append((entity_name, entity_cfg.root_body_name))
            body_state_required = True
        if entity_cfg.body_names is not None:
            body_state_required = True
    if not roots:
        raise ValueError("SimToolReal scene requires an entity with root_body_name")
    robot_root = next((root for name, root in roots if name == "robot"), None)
    if robot_root is None and len(roots) > 1:
        raise ValueError("SimToolReal scene requires a conventional 'robot' root entity")
    return (robot_root or roots[0][1]), body_state_required


def make_simtoolreal_manager_based_env(
    cfg: ManagerBasedRlEnvCfg,
    *,
    model_pool: MaterializedSimToolRealModelPool,
    num_envs: int = 1,
    backend_type: str = "mujoco",
) -> SimToolRealManagerBasedEnv:
    """Construct the MuJoCo SimToolReal owner around a materialized model pool."""
    if backend_type != "mujoco":
        raise NotImplementedError("SimToolReal model variants currently support only MuJoCo")
    if not isinstance(model_pool, MaterializedSimToolRealModelPool):
        raise TypeError(
            "make_simtoolreal_manager_based_env model_pool must be a "
            f"MaterializedSimToolRealModelPool, got {type(model_pool).__name__}"
        )
    if not model_pool.scenes.model_files:
        raise ValueError("SimToolReal model pool must contain at least one materialized model")
    if cfg.scene is None:
        raise ValueError("SimToolReal Manager-Based env requires cfg.scene")
    cfg.validate()
    if model_pool.plan.model_assignments.shape != (num_envs,):
        raise ValueError(
            "SimToolReal model-pool assignments must match num_envs; "
            f"got {model_pool.plan.model_assignments.shape} for {num_envs}"
        )

    scene = replace(cfg.scene, model_file=model_pool.scenes.model_files[0])
    owner_cfg = replace(cfg, scene=scene)
    assert owner_cfg.scene is not None
    try:
        validate_simtoolreal_variant_entity_contract(
            model_pool,
            cast(Mapping[str, EntityCfg], owner_cfg.scene.entities),
        )
        base_name, body_state_required = _resolve_simtoolreal_backend_inputs(owner_cfg)
        backend_kwargs = env_backend_kwargs(owner_cfg)
        backend_kwargs["base_name"] = base_name
        backend = create_backend(
            backend_type,
            scene,
            num_envs,
            owner_cfg.sim_dt,
            body_state_required=body_state_required,
            **backend_kwargs,
        )
    except Exception:
        model_pool.scenes.cleanup.cleanup()
        raise
    try:
        return SimToolRealManagerBasedEnv(owner_cfg, backend, num_envs, model_pool)
    except Exception:
        backend.cleanup_scene_assets()
        raise


def apply_simtoolreal_model_pool(
    pool: MaterializedSimToolRealModelPool,
    backend: Any,
) -> None:
    """Apply the frozen startup plan through the public SimBackend surface.

    The caller must invoke this before ``backend.materialize()``.  No model
    names, XML, or variant metadata are read after this function returns.
    """
    if backend.backend_type != "mujoco":
        raise NotImplementedError(
            "SimToolReal model variants are supported only by the MuJoCo owner"
        )
    backend.apply_init_randomization(pool.plan)


def build_simtoolreal_init_plan(
    source_model_files: Sequence[str | Path],
    *,
    model_assignments: Sequence[int] | np.ndarray | None,
    num_envs: int,
) -> InitRandomizationPlan:
    """Resolve model sources and freeze deterministic env assignments."""
    if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs <= 0:
        raise ValueError(f"num_envs must be a positive integer, got {num_envs!r}")
    if isinstance(source_model_files, (str, bytes)):
        raise TypeError("source_model_files must be a sequence of paths")

    paths: list[str] = []
    for index, value in enumerate(source_model_files):
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise TypeError(f"source_model_files[{index}] must be a non-empty path")
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"SimToolReal model variant source does not exist: {path}")
        paths.append(str(path))
    if not paths:
        raise ValueError("source_model_files must contain at least one model")

    if model_assignments is None:
        assignments = np.arange(num_envs, dtype=np.int32) % len(paths)
    else:
        raw = np.asarray(model_assignments)
        if raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer):
            raise TypeError("model_assignments must be a one-dimensional integer sequence")
        if raw.shape != (num_envs,):
            raise ValueError(f"model_assignments must have shape ({num_envs},), got {raw.shape}")
        assignments = np.asarray(raw, dtype=np.int32).copy()
    if np.any(assignments < 0) or np.any(assignments >= len(paths)):
        raise ValueError(
            f"model_assignments must be in [0, {len(paths) - 1}], got {assignments.tolist()}"
        )
    assignments.setflags(write=False)

    return InitRandomizationPlan(
        model_assignments=assignments,
        model_variants=tuple(ModelVariantSpec(source_model_file=path) for path in paths),
    )


def materialize_simtoolreal_model_pool(
    common_scene_file: str | Path,
    *,
    handle_head_types: Sequence[str],
    num_assets_per_type: int,
    seed: int,
    shuffle: bool,
    num_envs: int,
    temp_root: str | Path | None = None,
) -> MaterializedSimToolRealModelPool:
    """Build the complete procedural pool and freeze its startup assignment.

    Catalog sampling and MJCF writing are deliberately kept together on the
    environment-construction path.  The returned temporary directory must be
    retained until the backend has materialized and is no longer using the XML
    sources.
    """
    specs = build_tool_catalog(
        tuple(handle_head_types),
        num_per_type=num_assets_per_type,
        seed=seed,
        shuffle=shuffle,
    )
    scenes = materialize_tool_scenes(
        str(common_scene_file),
        specs,
        temp_root=temp_root,
    )
    try:
        plan = build_simtoolreal_init_plan(
            scenes.model_files,
            model_assignments=None,
            num_envs=num_envs,
        )
    except Exception:
        scenes.cleanup.cleanup()
        raise
    return MaterializedSimToolRealModelPool(tool_specs=specs, scenes=scenes, plan=plan)


__all__ = [
    "MaterializedSimToolRealModelPool",
    "SimToolRealManagerBasedEnv",
    "apply_simtoolreal_model_pool",
    "build_simtoolreal_init_plan",
    "make_simtoolreal_manager_based_env",
    "materialize_simtoolreal_model_pool",
    "load_simtoolreal_fixed_trajectory",
    "validate_simtoolreal_variant_entity_contract",
    "simtoolreal_model_pool_startup",
]
