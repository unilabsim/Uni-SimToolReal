"""Cold-path DexBench manifest contract for the SimToolReal task owner.

The manifest is the only production interface for DexBench assets.  This module
does not load assets from the original SimToolReal checkout and does not
materialize a scene; those operations belong to later playback/evaluation
work.  Validation is deliberately strict so a downloaded package cannot
silently select a different object, mesh, or trajectory.
"""

from __future__ import annotations

import hashlib
import json
import math
import ntpath
import posixpath
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Final, cast

import numpy as np

# Stable DexToolBench catalog from the original repository.  MappingProxyType
# prevents task code from mutating the catalog at runtime; tuples make task
# order part of the asset contract.
DEXTOOLBENCH_DATA_STRUCTURE: Mapping[str, Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "hammer": MappingProxyType(
            {
                "claw_hammer": ("swing_down", "swing_side"),
                "mallet_hammer": ("swing_down", "swing_side"),
            }
        ),
        "marker": MappingProxyType(
            {
                "sharpie_marker": ("draw_smile", "write_c"),
                "staples_marker": ("draw_smile", "write_c"),
            }
        ),
        "eraser": MappingProxyType(
            {
                "flat_eraser": ("wipe_smile", "wipe_c"),
                "handle_eraser": ("wipe_smile", "wipe_c"),
            }
        ),
        "brush": MappingProxyType(
            {
                "blue_brush": ("sweep_forward", "sweep_right"),
                "red_brush": ("sweep_forward", "sweep_right"),
            }
        ),
        "spatula": MappingProxyType(
            {
                "flat_spatula": ("serve_plate", "flip_over"),
                "spoon_spatula": ("serve_plate", "flip_over"),
            }
        ),
        "screwdriver": MappingProxyType(
            {
                "long_screwdriver": ("spin_vertical", "spin_horizontal"),
                "short_screwdriver": ("spin_vertical", "spin_horizontal"),
            }
        ),
    }
)

# Policy-normalized grasp boxes from the original ``dextoolbench.objects``.
# These are metadata, not physical mesh scales.
DEXTOOLBENCH_OBJECT_SCALES: Mapping[str, tuple[float, float, float]] = MappingProxyType(
    {
        "mallet_hammer": (6.0, 0.75, 0.5),
        "claw_hammer": (2.5, 0.5625, 0.375),
        "long_screwdriver": (2.5, 0.75, 0.75),
        "short_screwdriver": (1.75, 0.875, 0.875),
        "handle_eraser": (2.25, 0.8, 0.25),
        "flat_eraser": (2.5, 0.7, 1.25),
        "flat_spatula": (5.0, 0.375, 0.1875),
        "spoon_spatula": (3.0, 0.5, 0.5),
        "sharpie_marker": (2.125, 0.55, 0.55),
        "staples_marker": (3.0, 0.45, 0.45),
        "red_brush": (2.5, 0.5, 0.375),
        "blue_brush": (3.0, 0.875, 0.5),
    }
)

MANIFEST_SCHEMA: Final[str] = "unilab_dextoolbench_manifest_v1"
MATERIALIZER_VERSION: Final[str] = "unilab_dextoolbench_mjcf_v1"
DEXTOOLBENCH_COUNTS: Final[tuple[int, int, int]] = (6, 12, 24)


@dataclass(frozen=True)
class DexBenchTaskAssets:
    """Immutable, manifest-resolved paths for one DexBench task."""

    source_root: Path
    category: str
    object_name: str
    task_name: str
    object_urdf: Path
    decomposed_urdf: Path
    table_urdf: Path
    trajectory: Path
    object_scale: tuple[float, float, float]
    stable_id: str
    manifest_path: Path
    mass: float = 1.0
    com: tuple[float, float, float] = (0.0, 0.0, 0.0)
    full_inertia: tuple[float, float, float, float, float, float] = (
        1.0,
        1.0,
        1.0,
        0.0,
        0.0,
        0.0,
    )
    materialized_mjcf: Path | None = None
    input_sha256: str | None = None


@dataclass(frozen=True)
class DexBenchTrajectory:
    """Validated trajectory in UniLab's position + quaternion convention."""

    start_pose_wxyz: tuple[float, float, float, float, float, float, float]
    goal_pos: np.ndarray
    goal_quat_wxyz: np.ndarray


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_ids() -> tuple[set[str], set[str]]:
    object_ids = {
        f"{category}/{object_name}"
        for category, objects in DEXTOOLBENCH_DATA_STRUCTURE.items()
        for object_name in objects
    }
    task_ids = {
        f"{category}/{object_name}/{task_name}"
        for category, objects in DEXTOOLBENCH_DATA_STRUCTURE.items()
        for object_name, task_names in objects.items()
        for task_name in task_names
    }
    return object_ids, task_ids


def _manifest_relative(root: Path, value: object, *, stable_id: str, field: str) -> Path:
    """Resolve one manifest path while enforcing the package-root boundary."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{stable_id}: manifest field {field} must be a relative path")
    normalized = value.replace("\\", "/")
    if (
        posixpath.isabs(normalized)
        or ntpath.isabs(value)
        or ntpath.splitdrive(value)[0]
        or any(part == ".." for part in PurePosixPath(normalized).parts)
    ):
        raise ValueError(f"{stable_id}: manifest field {field} must be a safe relative path")

    root = root.resolve()
    candidate = (root / Path(*PurePosixPath(normalized).parts)).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        raise ValueError(f"{stable_id}: manifest field {field} escapes the asset root") from None
    if not candidate.is_file():
        raise FileNotFoundError(
            f"{stable_id}: manifest field {field} is missing: {candidate}; "
            "ensure the complete DexBench package is materialized"
        )
    return candidate


def _manifest_records(path: str | Path) -> tuple[Path, dict[str, Any]]:
    raw_path = Path(path).expanduser()
    if raw_path.is_symlink():
        raise ValueError(f"DexBench manifest must not be a symlink: {raw_path}")
    manifest_path = raw_path.resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"DexBench manifest is missing: {manifest_path}")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"DexBench manifest is not valid JSON: {manifest_path}") from exc
    if not isinstance(payload, dict) or payload.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"DexBench manifest has an unsupported schema: {manifest_path}")
    return manifest_path, cast(dict[str, Any], payload)


def _record_id(record: object, kind: str) -> str:
    if not isinstance(record, dict):
        raise ValueError(f"DexBench manifest {kind} records must be mappings")
    value = record.get("id")
    if not isinstance(value, str) or not value:
        raise ValueError(f"DexBench manifest {kind} records require a non-empty string id")
    return value


def _validate_sources(
    root: Path,
    record: dict[str, Any],
    *,
    stable_id: str,
    verify_hashes: bool,
) -> None:
    sources = record.get("sources")
    if not isinstance(sources, dict) or not sources:
        raise ValueError(f"{stable_id}: sources must contain path-to-SHA-256 records")
    for relative, expected_hash in sources.items():
        candidate = _manifest_relative(
            root, relative, stable_id=stable_id, field=f"sources.{relative}"
        )
        if not isinstance(expected_hash, str) or len(expected_hash) != 64:
            raise ValueError(f"{stable_id}: source hash for {relative} is not SHA-256")
        try:
            int(expected_hash, 16)
        except ValueError:
            raise ValueError(f"{stable_id}: source hash for {relative} is not SHA-256") from None
        if verify_hashes and _sha256(candidate) != expected_hash.lower():
            raise ValueError(f"{stable_id}: SHA-256 mismatch for {relative}")


def _validate_input_hash(record: dict[str, Any], *, stable_id: str) -> None:
    value = record.get("input_sha256")
    if value is None:
        return
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{stable_id}: input_sha256 is not SHA-256")
    try:
        int(value, 16)
    except ValueError:
        raise ValueError(f"{stable_id}: input_sha256 is not SHA-256") from None
    sources = record.get("sources")
    if not isinstance(sources, dict):
        raise ValueError(f"{stable_id}: sources must be a mapping")
    expected = hashlib.sha256(
        "".join(str(item) for _, item in sorted(sources.items())).encode("ascii")
    ).hexdigest()
    if value.lower() != expected:
        raise ValueError(f"{stable_id}: input_sha256 does not match sources")


def _finite_vector(
    value: object, *, shape: tuple[int, ...], stable_id: str, field: str
) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"{stable_id}: {field} must be finite numeric values") from None
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{stable_id}: {field} must be finite numeric values")
    return array


def _validate_trajectory(path: Path, *, stable_id: str) -> tuple[np.ndarray, np.ndarray]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError
        start = _finite_vector(
            payload.get("start_pose"), shape=(7,), stable_id=stable_id, field="start_pose"
        )
        try:
            goals = np.asarray(payload.get("goals"), dtype=np.float64)
        except (TypeError, ValueError):
            raise ValueError(f"{stable_id}: goals must be finite numeric values") from None
        if goals.ndim != 2 or goals.shape[0] == 0 or goals.shape[1] != 7:
            raise ValueError(f"{stable_id}: trajectory must contain at least one 7D goal")
        if not np.isfinite(goals).all():
            raise ValueError(f"{stable_id}: goals must be finite numeric values")
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith(f"{stable_id}:"):
            raise
        raise ValueError(f"{stable_id}: trajectory is malformed: {path}") from exc
    return start, goals


def validate_manifest(path: str | Path, *, verify_hashes: bool = True) -> None:
    """Fail closed on the six-category, twelve-object, twenty-four-task contract."""
    manifest_path, payload = _manifest_records(path)
    root = manifest_path.parent
    objects = payload.get("objects")
    tasks = payload.get("tasks")
    if not isinstance(objects, list) or not isinstance(tasks, list):
        raise ValueError("DexBench manifest objects/tasks must be lists")

    object_ids = [_record_id(record, "object") for record in objects]
    task_ids = [_record_id(record, "task") for record in tasks]
    expected_objects, expected_tasks = _stable_ids()
    categories = {value.split("/", 1)[0] for value in object_ids}
    if (len(categories), len(object_ids), len(task_ids)) != DEXTOOLBENCH_COUNTS:
        raise ValueError(
            "DexBench manifest must contain exactly 6 categories, 12 objects, and 24 tasks; "
            f"got {len(categories)}/{len(object_ids)}/{len(task_ids)}"
        )
    if len(set(object_ids)) != len(object_ids) or set(object_ids) != expected_objects:
        raise ValueError("DexBench manifest has missing or duplicate object IDs")
    if len(set(task_ids)) != len(task_ids) or set(task_ids) != expected_tasks:
        raise ValueError("DexBench manifest has missing or duplicate task IDs")

    top_materializer = payload.get("materializer_version")
    if top_materializer is not None and (
        not isinstance(top_materializer, str) or not top_materializer
    ):
        raise ValueError("DexBench manifest materializer_version must be a string")

    for record, stable_id in zip(objects, object_ids):
        assert isinstance(record, dict)
        parts = stable_id.split("/")
        if (
            record.get("category", parts[0]) != parts[0]
            or record.get("object", parts[1]) != parts[1]
        ):
            raise ValueError(f"{stable_id}: object metadata does not match stable id")
        materializer = record.get("materializer_version")
        if materializer is not None and (
            not isinstance(materializer, str)
            or not materializer
            or materializer != top_materializer
        ):
            raise ValueError(f"{stable_id}: materializer_version does not match manifest")
        _validate_sources(root, record, stable_id=stable_id, verify_hashes=verify_hashes)
        _validate_input_hash(record, stable_id=stable_id)
        for field in ("visual_urdf", "decomposed_urdf", "visual_mesh"):
            if not record.get(field):
                raise ValueError(f"{stable_id}: manifest field {field} is required")
            _manifest_relative(root, record[field], stable_id=stable_id, field=field)

        scale = _finite_vector(
            record.get("object_scale"), shape=(3,), stable_id=stable_id, field="object_scale"
        )
        if not isinstance(record.get("object_scale"), list) or np.any(scale <= 0.0):
            raise ValueError(f"{stable_id}: object_scale must be a finite positive 3-vector")
        mass = record.get("mass")
        if not isinstance(mass, (int, float, str)):
            raise ValueError(f"{stable_id}: mass must be a finite positive number")
        try:
            mass_value = float(mass)
        except (TypeError, ValueError):
            raise ValueError(f"{stable_id}: mass must be a finite positive number") from None
        if not math.isfinite(mass_value) or mass_value <= 0.0:
            raise ValueError(f"{stable_id}: mass must be a finite positive number")
        _finite_vector(record.get("com"), shape=(3,), stable_id=stable_id, field="com")
        inertia = _finite_vector(
            record.get("full_inertia"), shape=(6,), stable_id=stable_id, field="full_inertia"
        )
        matrix = np.asarray(
            (
                (inertia[0], inertia[3], inertia[4]),
                (inertia[3], inertia[1], inertia[5]),
                (inertia[4], inertia[5], inertia[2]),
            ),
            dtype=np.float64,
        )
        if np.any(inertia[:3] <= 0.0) or np.any(np.linalg.eigvalsh(matrix) <= 0.0):
            raise ValueError(f"{stable_id}: full_inertia must be positive definite")
        collision_meshes = record.get("collision_meshes")
        if not isinstance(collision_meshes, list) or not collision_meshes:
            raise ValueError(f"{stable_id}: collision_meshes must be a non-empty list")
        for index, value in enumerate(collision_meshes):
            _manifest_relative(root, value, stable_id=stable_id, field=f"collision_meshes[{index}]")

    for record, stable_id in zip(tasks, task_ids):
        assert isinstance(record, dict)
        parts = stable_id.split("/")
        if (
            record.get("category", parts[0]) != parts[0]
            or record.get("object", parts[1]) != parts[1]
            or record.get("task", parts[2]) != parts[2]
        ):
            raise ValueError(f"{stable_id}: task metadata does not match stable id")
        _validate_sources(root, record, stable_id=stable_id, verify_hashes=verify_hashes)
        _validate_input_hash(record, stable_id=stable_id)
        for field in ("table_urdf", "trajectory"):
            if not record.get(field):
                raise ValueError(f"{stable_id}: manifest field {field} is required")
            _manifest_relative(root, record[field], stable_id=stable_id, field=field)
        if record.get("materialized_mjcf"):
            _manifest_relative(
                root, record["materialized_mjcf"], stable_id=stable_id, field="materialized_mjcf"
            )

        materializer = record.get("materializer_version")
        if materializer is not None:
            if (
                not isinstance(materializer, str)
                or not materializer
                or materializer != top_materializer
            ):
                raise ValueError(f"{stable_id}: materializer_version does not match manifest")
        elif top_materializer is not None:
            raise ValueError(f"{stable_id}: materializer_version is missing")

        trajectory_path = _manifest_relative(
            root, record["trajectory"], stable_id=stable_id, field="trajectory"
        )
        _validate_trajectory(trajectory_path, stable_id=stable_id)


def resolve_dexbench_task(
    source_root: str | Path,
    category: str,
    object_name: str,
    task_name: str,
) -> DexBenchTaskAssets:
    """Resolve one task exclusively through a validated manifest."""
    candidate = Path(source_root).expanduser()
    manifest = candidate if candidate.is_file() else candidate / "manifest.json"
    manifest_path, payload = _manifest_records(manifest)
    validate_manifest(manifest_path)
    stable_id = f"{category}/{object_name}/{task_name}"
    object_id = f"{category}/{object_name}"
    objects = cast(list[dict[str, Any]], payload["objects"])
    tasks = cast(list[dict[str, Any]], payload["tasks"])
    object_record = next((record for record in objects if record.get("id") == object_id), None)
    task_record = next((record for record in tasks if record.get("id") == stable_id), None)
    if object_record is None or task_record is None:
        raise ValueError(f"DexBench manifest has no task {stable_id}")
    root = manifest_path.parent
    return DexBenchTaskAssets(
        source_root=root,
        category=category,
        object_name=object_name,
        task_name=task_name,
        object_urdf=_manifest_relative(
            root, object_record["visual_urdf"], stable_id=stable_id, field="visual_urdf"
        ),
        decomposed_urdf=_manifest_relative(
            root, object_record["decomposed_urdf"], stable_id=stable_id, field="decomposed_urdf"
        ),
        table_urdf=_manifest_relative(
            root, task_record["table_urdf"], stable_id=stable_id, field="table_urdf"
        ),
        trajectory=_manifest_relative(
            root, task_record["trajectory"], stable_id=stable_id, field="trajectory"
        ),
        object_scale=cast(
            tuple[float, float, float],
            tuple(float(value) for value in object_record["object_scale"]),
        ),
        mass=float(object_record["mass"]),
        com=cast(
            tuple[float, float, float],
            tuple(float(value) for value in object_record["com"]),
        ),
        full_inertia=cast(
            tuple[float, float, float, float, float, float],
            tuple(float(value) for value in object_record["full_inertia"]),
        ),
        stable_id=stable_id,
        manifest_path=manifest_path,
        materialized_mjcf=(
            _manifest_relative(
                root,
                task_record["materialized_mjcf"],
                stable_id=stable_id,
                field="materialized_mjcf",
            )
            if task_record.get("materialized_mjcf")
            else None
        ),
        input_sha256=(
            str(task_record["input_sha256"]) if task_record.get("input_sha256") else None
        ),
    )


def build_dexbench_evaluation_model_pool(
    task: DexBenchTaskAssets,
    *,
    num_envs: int = 1,
    temp_root: str | Path | None = None,
):
    """Build a one-model Manager-Based pool for one materialized DexBench task.

    The selected materialized MJCF is the sole model source.  A temporary
    ownership directory is retained by ``MaterializedToolScenes`` so the
    regular SimToolReal environment can release it through its normal
    ``close`` path; no XML or mesh is parsed here.
    """
    from tempfile import TemporaryDirectory

    from .tool_assets import MaterializedToolScenes
    from .tool_catalog import ToolSpec
    from .variants import MaterializedSimToolRealModelPool, build_simtoolreal_init_plan

    if task.materialized_mjcf is None:
        raise ValueError(f"{task.stable_id}: materialized_mjcf is required for evaluation")
    scene_file = task.materialized_mjcf.resolve()
    if not scene_file.is_file():
        raise FileNotFoundError(f"{task.stable_id}: materialized scene is missing: {scene_file}")
    if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs <= 0:
        raise ValueError(f"num_envs must be a positive integer, got {num_envs!r}")
    metadata = np.asarray(
        (*task.object_scale, task.mass, *task.com, *task.full_inertia), dtype=float
    )
    if (
        not np.isfinite(metadata).all()
        or task.mass <= 0.0
        or np.any(np.asarray(task.object_scale) <= 0.0)
    ):
        raise ValueError(f"{task.stable_id}: evaluation metadata is not finite and positive")

    cleanup = TemporaryDirectory(
        prefix="simtoolreal_dexbench_",
        dir=str(temp_root) if temp_root is not None else None,
    )
    scenes = MaterializedToolScenes((str(scene_file),), cleanup)
    spec = ToolSpec(
        type="dexbench",
        topology="external",
        authored_shape="mesh",
        # The selected MJCF is already materialized; this placeholder shape is
        # never compiled by ``materialize_tool_scenes``.
        collision_shape="box",
        handle_size=(0.0, 0.0, 0.0),
        head_size=(0.0, 0.0, 0.0),
        head_pos=(0.0, 0.0, 0.0),
        mass=task.mass,
        com=task.com,
        diaginertia=task.full_inertia[:3],
        object_scale=task.object_scale,
    )
    try:
        plan = build_simtoolreal_init_plan(
            scenes.model_files,
            model_assignments=np.zeros(num_envs, dtype=np.int32),
            num_envs=num_envs,
        )
    except Exception:
        cleanup.cleanup()
        raise
    return MaterializedSimToolRealModelPool(tool_specs=(spec,), scenes=scenes, plan=plan)


def make_dexbench_manager_based_env(
    cfg: Any,
    task: DexBenchTaskAssets,
    trajectory: DexBenchTrajectory,
    *,
    num_envs: int = 1,
    temp_root: str | Path | None = None,
):
    """Construct the current Manager-Based owner for one DexBench task.

    Trajectory conversion and the fixed-start override happen once here on the
    evaluation cold path.  The regular SimToolReal factory and manager terms
    remain responsible for lifecycle, actions, observations, rewards, and DR.
    """
    import json
    from dataclasses import replace

    from unilab.base.entity import EntityCfg

    from .variants import make_simtoolreal_manager_based_env

    pool = build_dexbench_evaluation_model_pool(task, num_envs=num_envs, temp_root=temp_root)
    try:
        if task.materialized_mjcf is None:
            raise ValueError(f"{task.stable_id}: materialized_mjcf is required for evaluation")
        trajectory_file = Path(pool.scenes.cleanup.name) / "trajectory.json"
        trajectory_file.write_text(
            json.dumps(
                {
                    "pos": trajectory.goal_pos[None, :, :].tolist(),
                    "quat_wxyz": trajectory.goal_quat_wxyz[None, :, :].tolist(),
                }
            ),
            encoding="utf-8",
        )
        if cfg.scene is None:
            raise ValueError("DexBench evaluation requires a configured SceneCfg")
        entities = {
            name: value if isinstance(value, EntityCfg) else EntityCfg(**value)
            for name, value in cfg.scene.entities.items()
        }
        goals = int(trajectory.goal_pos.shape[0])
        if goals <= 0:
            raise ValueError("DexBench evaluation trajectory must contain at least one goal")

        robot_action = cfg.actions.get("robot")
        if robot_action is None:
            raise ValueError("DexBench evaluation requires the SimToolReal 'robot' action term")
        wrench = robot_action.wrench
        if wrench is not None:
            wrench = replace(
                wrench,
                enabled=False,
                force_scale=0.0,
                torque_scale=0.0,
                force_prob_range=(0.0001, 0.0001),
                torque_prob_range=(0.0001, 0.0001),
            )
        actions = dict(cfg.actions)
        actions["robot"] = replace(robot_action, use_action_delay=False, wrench=wrench)

        policy_group = cfg.observations.get(cfg.policy_observation_group)
        if policy_group is None:
            raise ValueError(
                "DexBench evaluation requires the configured SimToolReal policy observation group"
            )
        policy_anchor = policy_group.terms.get("joint_pos")
        if policy_anchor is None:
            raise ValueError(
                "DexBench evaluation requires the SimToolReal policy 'joint_pos' anchor term"
            )
        policy_params = dict(policy_anchor.params)
        policy_params.update(
            use_obs_delay=False,
            use_object_state_delay_noise=False,
            object_state_xyz_noise_std=0.0,
            object_state_rotation_noise_degrees=0.0,
            joint_velocity_obs_noise_std=0.0,
        )
        policy_terms = dict(policy_group.terms)
        policy_terms["joint_pos"] = replace(policy_anchor, params=policy_params)
        observations = dict(cfg.observations)
        observations[cfg.policy_observation_group] = replace(
            policy_group,
            terms=policy_terms,
            enable_corruption=False,
        )

        lifecycle = cfg.terminations.get("lifecycle")
        max_success = cfg.terminations.get("max_success")
        if lifecycle is None or max_success is None:
            raise ValueError(
                "DexBench evaluation requires SimToolReal lifecycle and max_success terms"
            )
        lifecycle_params = dict(lifecycle.params)
        lifecycle_params.update(eval_success_tolerance=0.01, success_steps=1)
        max_success_params = dict(max_success.params)
        max_success_params["max_successes"] = goals
        terminations = dict(cfg.terminations)
        terminations["lifecycle"] = replace(lifecycle, params=lifecycle_params)
        terminations["max_success"] = replace(max_success, params=max_success_params)

        owner_cfg = replace(
            cfg,
            scene=replace(
                cfg.scene,
                model_file=str(task.materialized_mjcf.resolve()),
                default_keyframe_name="dexbench_start",
                entities=entities,
            ),
            reset=replace(
                cfg.reset,
                fixed_start_pose=trajectory.start_pose_wxyz,
                fixed_trajectory_file=str(trajectory_file),
                fixed_trajectory_count=1,
                start_arm_higher=True,
                reset_position_noise_x=0.0,
                reset_position_noise_y=0.0,
                reset_position_noise_z=0.0,
                reset_dof_pos_random_interval_arm=0.0,
                reset_dof_pos_random_interval_fingers=0.0,
                reset_dof_vel_random_interval=0.0,
            ),
            domain_randomization=replace(
                cfg.domain_randomization,
                object_scale_noise_multiplier_range=(1.0, 1.0),
            ),
            actions=actions,
            observations=observations,
            terminations=terminations,
        )
        return make_simtoolreal_manager_based_env(
            owner_cfg, model_pool=pool, num_envs=num_envs, backend_type="mujoco"
        )
    except Exception:
        pool.scenes.cleanup.cleanup()
        raise


def load_dexbench_trajectory(
    task: DexBenchTaskAssets, *, z_offset: float = 0.03
) -> DexBenchTrajectory:
    """Read validated ``xyzw`` trajectory poses and return ``wxyz`` quaternions."""
    start, goals = _validate_trajectory(task.trajectory, stable_id=task.stable_id)
    if not math.isfinite(float(z_offset)):
        raise ValueError("DexBench trajectory z_offset must be finite")
    start = start.copy()
    start[2] += float(z_offset)
    start_wxyz = cast(
        tuple[float, float, float, float, float, float, float],
        tuple(float(value) for value in (*start[:3], start[6], *start[3:6])),
    )
    return DexBenchTrajectory(
        start_pose_wxyz=start_wxyz,
        goal_pos=goals[:, :3].copy(),
        goal_quat_wxyz=goals[:, [6, 3, 4, 5]].copy(),
    )


__all__ = [
    "DEXTOOLBENCH_COUNTS",
    "DEXTOOLBENCH_DATA_STRUCTURE",
    "DEXTOOLBENCH_OBJECT_SCALES",
    "MANIFEST_SCHEMA",
    "MATERIALIZER_VERSION",
    "DexBenchTaskAssets",
    "DexBenchTrajectory",
    "build_dexbench_evaluation_model_pool",
    "load_dexbench_trajectory",
    "make_dexbench_manager_based_env",
    "resolve_dexbench_task",
    "validate_manifest",
]
