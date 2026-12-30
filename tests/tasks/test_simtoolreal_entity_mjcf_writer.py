"""Verify individual MJCF exports and the composed MJWarp home pose."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from simtoolreal_unilab.tasks.simtoolreal.config import (
    ARM_DEFAULT_JOINT_POS,
    ENTITY_ASSETS_MANIFEST_SCHEMA,
    JOINT_NAMES_CANONICAL,
    TOOL_POOL_TARGET_ENTITY,
)
from simtoolreal_unilab.tasks.simtoolreal.entity_mjcf_writer import (
    write_entity_set,
)
from simtoolreal_unilab.tasks.simtoolreal.tool_catalog import build_tool_catalog

NUM_PER_TYPE = 2


@pytest.fixture(scope="module")
def entity_set(tmp_path_factory):
    out = tmp_path_factory.mktemp("entity_set")
    manifest = write_entity_set(out, num_per_type=NUM_PER_TYPE)
    return out, manifest


def test_split_set_compiles_and_carries_home(entity_set):
    out, manifest = entity_set
    robot = mujoco.MjModel.from_xml_path(str(out / "robot.xml"))
    assert (robot.nq, robot.nv, robot.nu, robot.nmesh) == (29, 29, 29, 40)
    assert robot.nkey == 1
    expected_home = [ARM_DEFAULT_JOINT_POS[n] for n in JOINT_NAMES_CANONICAL[:7]] + [0.0] * 22
    np.testing.assert_allclose(robot.key_qpos[0], expected_home, atol=1e-15)
    np.testing.assert_allclose(robot.key_ctrl[0], expected_home, atol=1e-15)
    # Robot stands at the origin in the file; the scene declaration owns the
    # 0.8 m spawn offset (EntityInitialState).
    root = mujoco.mj_name2id(robot, mujoco.mjtObj.mjOBJ_BODY, "iiwa14_link_0")
    np.testing.assert_allclose(robot.body_pos[root], (0.0, 0.0, 0.0), atol=0)

    table = mujoco.MjModel.from_xml_path(str(out / "table.xml"))
    assert (table.nbody, table.ngeom) == (2, 1)
    gid = mujoco.mj_name2id(table, mujoco.mjtObj.mjOBJ_GEOM, "table_box")
    np.testing.assert_allclose(table.geom_size[gid], (0.2375, 0.2, 0.15), atol=1e-12)
    np.testing.assert_allclose(table.geom_friction[gid], (0.5, 0.005, 0.0001), atol=0)
    np.testing.assert_allclose(table.body_pos[1], (0.0, 0.0, 0.0), atol=0)

    floor = mujoco.MjModel.from_xml_path(str(out / "floor.xml"))
    assert (floor.nbody, floor.ngeom) == (2, 1)
    np.testing.assert_allclose(
        floor.geom_friction[mujoco.mj_name2id(floor, mujoco.mjtObj.mjOBJ_GEOM, "floor")],
        (1.0, 0.005, 0.0001),
        atol=0,
    )

    assert manifest["tool_count"] == 12 * NUM_PER_TYPE
    assert manifest["layout"] == "same_layout"
    assert manifest["schema"] == ENTITY_ASSETS_MANIFEST_SCHEMA
    assert set(manifest["entities"]) == {"robot", "table", "floor", "object"}
    assert manifest["entities"]["robot"]["default_keyframe_name"] == "home"
    assert manifest["entities"][TOOL_POOL_TARGET_ENTITY]["variant_binding"] == {
        "target_entity": TOOL_POOL_TARGET_ENTITY,
        "layout": "same_layout",
    }


def test_diagonalized_inertials_reconstruct_the_same_tensors(entity_set):
    """diaginertia+iquat spelling == the fullinertia tensor, per body.

    The entity robot carries the eigen-decomposed form; the physical tensor
    must match the raw writer output.
    """
    out, _ = entity_set
    from simtoolreal_unilab.tasks.simtoolreal.robot_mjcf_writer import build_robot_mjcf

    raw = mujoco.MjModel.from_xml_string(
        __import__("xml.etree.ElementTree", fromlist=["ET"]).tostring(
            build_robot_mjcf(), encoding="unicode"
        )
    )
    norm = mujoco.MjModel.from_xml_path(str(out / "robot.xml"))
    assert raw.nbody == norm.nbody

    def rotmat(q):
        w, x, y, z = q
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ]
        )

    for i in range(1, raw.nbody):
        name = mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_BODY, i)
        j = mujoco.mj_name2id(norm, mujoco.mjtObj.mjOBJ_BODY, name)
        assert j >= 0
        raw_tensor = (
            rotmat(raw.body_iquat[i]) @ np.diag(raw.body_inertia[i]) @ rotmat(raw.body_iquat[i]).T
        )
        norm_tensor = (
            rotmat(norm.body_iquat[j])
            @ np.diag(norm.body_inertia[j])
            @ rotmat(norm.body_iquat[j]).T
        )
        # Eigen-solver path difference (LAPACK eigh vs the compiler's
        # closed-form diagonalization): identical to ~1e-11 on 1e-2-scale
        # tensors, far below any physical significance.
        np.testing.assert_allclose(norm_tensor, raw_tensor, rtol=0, atol=1e-10, err_msg=name)
        assert norm.body_mass[j] == raw.body_mass[i]
        np.testing.assert_allclose(norm.body_ipos[j], raw.body_ipos[i], rtol=0, atol=0)


def test_headless_bform_has_no_goalviz_entity(entity_set):
    """GoalViz is intentionally absent from the physics scene."""
    _, manifest = entity_set
    assert "goalviz" not in manifest["entities"]
    assert not any("goalviz" in name for name in manifest["tool_files"])


def test_tools_compile_with_only_physical_parts(entity_set):
    out, manifest = entity_set
    layouts = set()
    for name in manifest["tool_files"]:
        model = mujoco.MjModel.from_xml_path(str(out / "tools" / name))
        layouts.add(
            (
                model.ngeom,
                tuple(
                    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)
                    for g in range(model.ngeom)
                ),
            )
        )
    assert len(layouts) == 2 and {count for count, _ in layouts} == {2, 4}


def test_tool_files_match_catalog_values(entity_set):
    """Every tool file compiles to its catalog spec's mass/inertia exactly.

    Catalog-order manifest pairing: ``manifest["tool_files"]`` shares the
    catalog order, and the writer transcribes ToolSpec mass/com/diaginertia
    verbatim (the same pure function the URDF line uses).
    """
    out, manifest = entity_set
    catalog = build_tool_catalog(num_per_type=NUM_PER_TYPE, seed=42, shuffle=True)
    assert len(manifest["tool_files"]) == len(catalog)
    for spec, name in zip(catalog, manifest["tool_files"], strict=True):
        model = mujoco.MjModel.from_xml_path(str(out / "tools" / name))
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object_root")
        assert model.body_mass[body] == spec.mass
        np.testing.assert_allclose(model.body_inertia[body], spec.diaginertia, rtol=0, atol=0)


def test_composed_scene_home_pose(training_catalog):
    """All topologies place the robot, free tool and moving table at home."""
    for topology in ("box_only", "box_box", "capsule_box"):
        record = next(t for t in training_catalog.tools if t["topology"] == topology)
        model = mujoco.MjModel.from_xml_path(str(training_catalog.root / record["model"]))
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        mujoco.mj_forward(model, data)
        assert model.nmocap == 1 and model.body("table").mocapid[0] == 0
        for body, expected in (
            ("iiwa14_link_0", (0, 0.8, 0)),
            ("object_root", (0, 0, 0.63)),
            ("table", (0, 0, 0.38)),
        ):
            np.testing.assert_allclose(data.xpos[model.body(body).id], expected, atol=1e-12)
