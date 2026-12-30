"""Portable asset catalog. Logical world indices never depend on the physical buckets."""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..assets import verify_assets, verify_dextoolbench_assets
from ..tasks.dextoolbench import catalog as dex
from ..tasks.simtoolreal.config import FINGERTIP_LINK_NAMES, JOINT_NAMES_CANONICAL
from ..tasks.simtoolreal.entity_mjcf_writer import (
    _build_floor_entity,
    _build_robot_entity,
    _build_table_entity,
)
from ..tasks.simtoolreal.robot_mjcf_writer import ROBOT_URDF
from ..tasks.simtoolreal.tool_catalog import build_tool_catalog
from ..tasks.simtoolreal.tool_mjcf_writer import tool_mjcf_text

TOPOLOGIES = {"box_box": 500, "capsule_box": 600, "box_only": 100}
ROBOT_ROOT = "iiwa14_link_0"
PALM = "iiwa14_link_7"
TIPS = FINGERTIP_LINK_NAMES
OBJECT = "object_root"
TABLE = "table"
TRACK = (PALM, *TIPS, OBJECT)
DT = 1 / 120


@dataclass(frozen=True)
class Bucket:
    name: str
    rows: np.ndarray
    sources: tuple[Path, ...]
    assignment: np.ndarray

    def plan(self):
        from unisim.dr.types import FixedVariantPlan, ModelSourceDescriptor

        return FixedVariantPlan(
            assignment=self.assignment,
            variants=tuple(ModelSourceDescriptor(str(p)) for p in self.sources),
        )


def partition(tools: list[dict], ids: np.ndarray, root: Path) -> list[Bucket]:
    if ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu":
        raise ValueError("Expected a nonempty vector of integer asset IDs")
    if ids.min() < 0 or ids.max() >= len(tools):
        raise ValueError("Asset ID outside the catalog")
    names = np.asarray([tool["topology"] for tool in tools])[ids]
    buckets = []
    for name in dict.fromkeys(tool["topology"] for tool in tools):
        rows = np.flatnonzero(names == name)
        if not len(rows):
            continue
        sources, inverse = np.unique(ids[rows], return_inverse=True)
        paths = tuple(root / tools[i]["model"] for i in sources)
        assignment = inverse.astype(np.int32)
        np.testing.assert_array_equal(sources[assignment], ids[rows])
        buckets.append(Bucket(name, rows, paths, assignment))
    np.testing.assert_array_equal(
        np.sort(np.concatenate([x.rows for x in buckets])), np.arange(len(ids))
    )
    return buckets


def _vec(node, field, default=None):
    return list(map(float, node.get(field, default).split()))


def _robot():
    """Build policy metadata in the same order as the articulation and controls."""
    robot = _build_robot_entity()
    robot.find("worldbody/body").set("pos", "0 0.8 0")
    robot.find("option").set("timestep", repr(DT))
    for mesh in robot.findall("asset/mesh"):
        rel = Path(mesh.get("file")).relative_to(ROBOT_URDF.parent)
        mesh.set("file", (Path("meshes") / rel).as_posix())
    key = robot.find("keyframe/key")
    key.set("qpos", key.get("qpos") + " 0 0 0.63 1 0 0 0")
    joints = tuple(node.get("name") for node in robot.findall("worldbody//joint"))
    if joints != JOINT_NAMES_CANONICAL:
        raise ValueError("Joint order does not match the policy")
    props = {}
    for name in joints:
        joint = robot.find(f"worldbody//joint[@name='{name}']")
        ctrl = robot.find(f"actuator/*[@joint='{name}']")
        props[name] = {
            "range": _vec(joint, "range"),
            "force": _vec(ctrl, "forcerange"),
            "kp": float(ctrl.get("kp")),
            "kd": float(ctrl.get("kv")),
            "armature": float(joint.get("armature", "0")),
            "actuator": ctrl.get("name"),
        }
    return robot, dict(joints=joints, properties=props, home=_vec(key, "ctrl"), tips=TIPS)


def _training_sources(root, robot):
    (root / "meshes").symlink_to(ROBOT_URDF.parent, target_is_directory=True)
    ET.ElementTree(robot).write(root / "robot.xml")
    table = _build_table_entity().find("worldbody/body")
    table.attrib.update(pos="0 0 0.38", mocap="true")
    floor = _build_floor_entity().find("worldbody/body")
    for i, spec in enumerate(build_tool_catalog()):
        name = f"train_{i:04d}"
        body = ET.fromstring(tool_mjcf_text(spec)).find("worldbody/body")
        body.set("pos", "0 0 0.63")
        tree = ET.Element("mujoco", model=name)
        ET.SubElement(tree, "include", file="robot.xml")
        ET.SubElement(tree, "worldbody").extend((table, floor, body))
        ET.ElementTree(tree).write(root / (name + ".xml"))
        parts = [
            dict(
                label=g.get("name").removeprefix("object_").removesuffix("_col"),
                kind=g.get("type"),
                pos=_vec(g, "pos", "0 0 0"),
                quat=_vec(g, "quat", "1 0 0 0"),
                size=_vec(g, "size"),
            )
            for g in body.findall("geom[@group='3']")
        ]
        yield dict(
            id=i,
            model=name + ".xml",
            topology=spec.topology,
            scale=spec.object_scale,
            mass=spec.mass,
            family=spec.type,
            com=spec.com,
            inertia=spec.inertia,
            parts=parts,
        )


def _evaluation_source(key):
    """Use the committed scene directly, including any fixed table props."""
    task = dex.find_task(*key.split("/"))
    obj = dex.ASSET_ROOT / "objects" / task.category / task.object_name / "object.xml"
    body = ET.parse(obj).find("worldbody/body")
    trajectory = dex.load_trajectory(task, z_offset=0)
    return dict(
        model=str(dex.scene_path(task)),
        topology="mesh",
        scale=task.object_scale,
        start=trajectory["start_pose_wxyz"],
        goals=trajectory["goals_wxyz"],
        mass=float(body.find("inertial").get("mass")),
        com=_vec(body.find("inertial"), "pos"),
        collisions=len(body.findall("geom[@group='3']")),
    )


class Catalog:
    """Own one verified catalog. The environment supplies a private temporary directory."""

    def __init__(self, root: Path, *, dex_task: str | None = None):
        self.root = root
        robot, self.robot = _robot()
        if dex_task:
            verify_dextoolbench_assets()
            self.tools = [_evaluation_source(dex_task)]
            return
        source = verify_assets()
        self.tools = list(_training_sources(root, robot))
        if Counter(t["topology"] for t in self.tools) != TOPOLOGIES:
            raise ValueError("Incomplete SimToolReal catalog")
        # The checkpoint identity is independent of the checkout and temporary paths.
        stamp = hashlib.sha256(json.dumps(source, sort_keys=True).encode())
        for p in sorted(root.glob("*.xml")):
            stamp.update(p.name.encode())
            stamp.update(p.read_bytes())
        stamp.update(json.dumps(self.tools, sort_keys=True).encode())
        self.fingerprint = stamp.hexdigest()

    def worlds(self, n: int) -> np.ndarray:
        if n <= 0:
            raise ValueError("num_envs must be positive")
        return np.arange(n, dtype=np.int64) % len(self.tools)
