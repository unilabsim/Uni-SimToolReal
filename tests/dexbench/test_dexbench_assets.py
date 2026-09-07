"""Long-lived contract tests for the manifest-only DexBench asset package."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import tomllib

from simtoolreal_rl_unilab.tasks.simtoolreal.dexbench_assets import (
    DEXTOOLBENCH_DATA_STRUCTURE,
    MANIFEST_SCHEMA,
    DexBenchTaskAssets,
    load_dexbench_trajectory,
    resolve_dexbench_task,
    validate_manifest,
)


def _write(root: Path, relative: str, content: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _digest(root: Path, relative: str) -> str:
    return hashlib.sha256((root / relative).read_bytes()).hexdigest()


@pytest.fixture()
def manifest_tree(tmp_path: Path) -> Path:
    """Build a tiny complete 6/12/24 package without real DexBench assets."""
    objects: list[dict[str, object]] = []
    tasks: list[dict[str, object]] = []
    for category, category_objects in DEXTOOLBENCH_DATA_STRUCTURE.items():
        for object_name, task_names in category_objects.items():
            prefix = f"objects/{category}/{object_name}"
            files = {
                "visual_urdf": f"{prefix}/{object_name}.urdf",
                "decomposed_urdf": f"{prefix}/{object_name}_decomposed.urdf",
                "visual_mesh": f"{prefix}/{object_name}.obj",
                "collision_mesh": f"{prefix}/collision.obj",
            }
            for relative in files.values():
                _write(tmp_path, relative, relative)
            source_paths = {key: value for key, value in files.items() if key != "collision_mesh"}
            source_paths["collision_mesh"] = files["collision_mesh"]
            objects.append(
                {
                    "id": f"{category}/{object_name}",
                    "visual_urdf": files["visual_urdf"],
                    "decomposed_urdf": files["decomposed_urdf"],
                    "visual_mesh": files["visual_mesh"],
                    "collision_meshes": [files["collision_mesh"]],
                    "object_scale": [1.0, 2.0, 3.0],
                    "mass": 1.0,
                    "com": [0.0, 0.0, 0.0],
                    "full_inertia": [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                    "sources": {path: _digest(tmp_path, path) for path in source_paths.values()},
                }
            )
            for task_name in task_names:
                table = f"tasks/{category}/{object_name}/{task_name}.urdf"
                trajectory = f"tasks/{category}/{object_name}/{task_name}.json"
                _write(tmp_path, table, table)
                _write(
                    tmp_path,
                    trajectory,
                    json.dumps(
                        {
                            "start_pose": [0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 1.0],
                            "goals": [[0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0]],
                        }
                    ),
                )
                tasks.append(
                    {
                        "id": f"{category}/{object_name}/{task_name}",
                        "table_urdf": table,
                        "trajectory": trajectory,
                        "sources": {
                            table: _digest(tmp_path, table),
                            trajectory: _digest(tmp_path, trajectory),
                        },
                    }
                )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"schema": MANIFEST_SCHEMA, "objects": objects, "tasks": tasks}),
        encoding="utf-8",
    )
    return manifest


def _payload(manifest: Path) -> dict[str, object]:
    return json.loads(manifest.read_text(encoding="utf-8"))


def _save(manifest: Path, payload: dict[str, object]) -> None:
    manifest.write_text(json.dumps(payload), encoding="utf-8")


def test_valid_manifest_resolves_immutable_task_and_trajectory(manifest_tree: Path) -> None:
    validate_manifest(manifest_tree)
    task = resolve_dexbench_task(manifest_tree.parent, "hammer", "claw_hammer", "swing_side")
    assert isinstance(task, DexBenchTaskAssets)
    assert task.stable_id == "hammer/claw_hammer/swing_side"
    assert task.object_urdf.is_absolute() and task.object_urdf.is_file()
    assert task.object_scale == (1.0, 2.0, 3.0)
    trajectory = load_dexbench_trajectory(task, z_offset=0.05)
    assert trajectory.start_pose_wxyz == (0.0, 0.0, 0.75, 1.0, 0.0, 0.0, 0.0)
    np.testing.assert_allclose(trajectory.goal_quat_wxyz, [[1.0, 0.0, 0.0, 0.0]])


def test_stable_catalog_has_six_categories_twelve_objects_and_twenty_four_tasks(
    manifest_tree: Path,
) -> None:
    payload = _payload(manifest_tree)
    assert len(payload["objects"]) == 12
    assert len(payload["tasks"]) == 24
    assert {record["id"].split("/")[0] for record in payload["objects"]} == set(
        DEXTOOLBENCH_DATA_STRUCTURE
    )


@pytest.mark.parametrize("field", ["objects", "tasks"])
def test_manifest_collections_must_be_lists(manifest_tree: Path, field: str) -> None:
    payload = _payload(manifest_tree)
    payload[field] = {}
    _save(manifest_tree, payload)
    with pytest.raises(ValueError, match="must be lists"):
        validate_manifest(manifest_tree)


def test_duplicate_or_missing_stable_id_fails(manifest_tree: Path) -> None:
    payload = _payload(manifest_tree)
    payload["objects"][0]["id"] = payload["objects"][1]["id"]
    _save(manifest_tree, payload)
    with pytest.raises(ValueError, match="IDs"):
        validate_manifest(manifest_tree)


def test_unsupported_schema_fails_closed(manifest_tree: Path) -> None:
    payload = _payload(manifest_tree)
    payload["schema"] = "future-schema"
    _save(manifest_tree, payload)
    with pytest.raises(ValueError, match="unsupported schema"):
        validate_manifest(manifest_tree)


def test_missing_resource_file_fails(manifest_tree: Path) -> None:
    payload = _payload(manifest_tree)
    missing = payload["objects"][0]["visual_urdf"]
    (manifest_tree.parent / missing).unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        validate_manifest(manifest_tree)


@pytest.mark.parametrize("value", ["../outside.urdf", "/tmp/outside.urdf", r"C:\\outside.urdf"])
def test_absolute_and_parent_paths_fail(manifest_tree: Path, value: str) -> None:
    payload = _payload(manifest_tree)
    payload["objects"][0]["visual_urdf"] = value
    _save(manifest_tree, payload)
    with pytest.raises(ValueError, match="safe relative path"):
        validate_manifest(manifest_tree)


def test_symlink_escape_fails(manifest_tree: Path, tmp_path: Path) -> None:
    outside = tmp_path.parent / "dexbench-outside.urdf"
    outside.write_text("outside", encoding="utf-8")
    escaped = manifest_tree.parent / "objects/hammer/claw_hammer/escaped.urdf"
    escaped.symlink_to(outside)
    payload = _payload(manifest_tree)
    payload["objects"][0]["visual_urdf"] = "objects/hammer/claw_hammer/escaped.urdf"
    payload["objects"][0]["sources"]["objects/hammer/claw_hammer/escaped.urdf"] = _digest(
        manifest_tree.parent, "objects/hammer/claw_hammer/escaped.urdf"
    )
    _save(manifest_tree, payload)
    with pytest.raises(ValueError, match="escapes the asset root"):
        validate_manifest(manifest_tree)


def test_sha256_mismatch_is_explicit(manifest_tree: Path) -> None:
    payload = _payload(manifest_tree)
    source = next(iter(payload["objects"][0]["sources"]))
    payload["objects"][0]["sources"][source] = "0" * 64
    _save(manifest_tree, payload)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_manifest(manifest_tree)


def test_empty_collision_meshes_fail(manifest_tree: Path) -> None:
    payload = _payload(manifest_tree)
    payload["objects"][0]["collision_meshes"] = []
    _save(manifest_tree, payload)
    with pytest.raises(ValueError, match="collision_meshes"):
        validate_manifest(manifest_tree)


def test_materializer_and_input_hash_fields_are_consistent_when_present(
    manifest_tree: Path,
) -> None:
    payload = _payload(manifest_tree)
    payload["materializer_version"] = "unilab_dextoolbench_mjcf_v1"
    for record in payload["tasks"]:
        record["materializer_version"] = payload["materializer_version"]
    payload["tasks"][0]["input_sha256"] = "0" * 64
    _save(manifest_tree, payload)
    with pytest.raises(ValueError, match="input_sha256"):
        validate_manifest(manifest_tree)


def test_malformed_trajectory_fails(manifest_tree: Path) -> None:
    payload = _payload(manifest_tree)
    record = payload["tasks"][0]
    trajectory = manifest_tree.parent / record["trajectory"]
    trajectory.write_text(json.dumps({"start_pose": [0.0], "goals": []}), encoding="utf-8")
    record["sources"][record["trajectory"]] = _digest(manifest_tree.parent, record["trajectory"])
    _save(manifest_tree, payload)
    with pytest.raises(ValueError, match="trajectory|start_pose"):
        validate_manifest(manifest_tree)


@pytest.mark.parametrize(
    ("field", "value"),
    [("object_scale", [1.0, float("nan"), 1.0]), ("mass", -1.0), ("full_inertia", [0.0] * 6)],
)
def test_invalid_object_metadata_fails(manifest_tree: Path, field: str, value: object) -> None:
    payload = _payload(manifest_tree)
    payload["objects"][0][field] = value
    _save(manifest_tree, payload)
    with pytest.raises(ValueError, match=field if field != "full_inertia" else "inertia"):
        validate_manifest(manifest_tree)


def test_runtime_dexbench_package_is_ignored_and_excluded_from_build() -> None:
    root = Path(__file__).parents[2]
    ignore_lines = {
        line.strip()
        for line in (root / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    build = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    source_exclude = build["tool"]["uv"]["build-backend"]["source-exclude"]

    assert "src/simtoolreal_rl_unilab/assets/dexbench/" in ignore_lines
    assert "/src/simtoolreal_rl_unilab/assets/dexbench" in source_exclude
