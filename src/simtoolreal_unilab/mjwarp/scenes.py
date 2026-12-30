"""Training-only MJCF views. Keep every collision geometry and physical field."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np

from .catalog import Bucket, Catalog


def strip_visual(source: Path, target: Path):
    """Omit only explicitly massless render-only geoms in the audited schema."""
    doc = ET.parse(source)
    for body in doc.iter("body"):
        for geom in body.findall("geom"):
            if (geom.get("contype"), geom.get("conaffinity")) == ("0", "0"):
                if (geom.get("density"), geom.get("mass"), geom.get("group")) != ("0", None, "2"):
                    raise ValueError(f"Unexpected disabled geometry in {source}")
                body.remove(geom)
    used = {g.get("mesh") for g in doc.iter("geom")}
    for asset in doc.iter("asset"):
        for mesh in asset.findall("mesh"):
            if mesh.get("name") not in used:
                asset.remove(mesh)
    doc.write(target)


@contextmanager
def training_scenes(
    catalog: Catalog, buckets: list[Bucket], headless: bool
) -> Iterator[list[Bucket]]:
    if not headless:
        yield buckets
        return
    with TemporaryDirectory(prefix="simtoolreal-physics-") as tmp:
        base = Path(tmp)
        (base / "meshes").symlink_to(catalog.root / "meshes", target_is_directory=True)
        strip_visual(catalog.root / "robot.xml", base / "robot.xml")
        result = []
        for b in buckets:
            if b.name == "mesh":
                raise ValueError("Evaluation always uses the complete visual scene")
            for p in b.sources:
                strip_visual(p, base / p.name)
            result.append(replace(b, sources=tuple(base / p.name for p in b.sources)))
        yield result


def verify_collision_layout(original: Path, actual: mj.MjModel) -> np.ndarray:
    """Map compact contact IDs back to full MJCF IDs after an exact cold audit."""
    ref = mj.MjModel.from_xml_path(str(original))
    active = np.flatnonzero((ref.geom_contype != 0) | (ref.geom_conaffinity != 0))
    if len(active) != actual.ngeom or ref.npair or actual.npair:
        raise ValueError("Unexpected number of compiled collision shapes or explicit pairs")
    for field in (
        "body_mass",
        "body_inertia",
        "body_ipos",
        "body_iquat",
        "body_pos",
        "body_quat",
        "body_gravcomp",
        "body_invweight0",
        "dof_invweight0",
        "dof_armature",
        "dof_damping",
        "qpos0",
        "key_qpos",
        "jnt_range",
        "jnt_axis",
        "jnt_pos",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_forcerange",
        "actuator_ctrlrange",
        "exclude_signature",
    ):
        np.testing.assert_array_equal(getattr(actual, field), getattr(ref, field), err_msg=field)
    for field in (
        "geom_type",
        "geom_bodyid",
        "geom_contype",
        "geom_conaffinity",
        "geom_condim",
        "geom_size",
        "geom_pos",
        "geom_quat",
        "geom_friction",
        "geom_solref",
        "geom_solimp",
        "geom_adhesion",
        "geom_surfacevel",
        "geom_fluid",
        "geom_sameframe",
        "geom_priority",
        "geom_aabb",
        "geom_margin",
        "geom_gap",
        "geom_rbound",
    ):
        np.testing.assert_array_equal(
            getattr(actual, field), getattr(ref, field)[active], err_msg=field
        )
    checked = set()
    for j, old in enumerate(active.tolist()):
        if actual.geom(j).name != ref.geom(old).name:
            raise ValueError("Collision geometry identity changed")
        if actual.geom_type[j] != mj.mjtGeom.mjGEOM_MESH:
            continue
        a, b = int(actual.geom_dataid[j]), int(ref.geom_dataid[old])
        if (a, b) in checked:
            continue
        checked.add((a, b))
        if actual.mesh(a).name != ref.mesh(b).name:
            raise ValueError("Collision mesh identity changed")
        for attr in ("vert", "face"):

            def read(model, index):
                start = getattr(model, f"mesh_{attr}adr")[index]
                count = getattr(model, f"mesh_{attr}num")[index]
                return getattr(model, f"mesh_{attr}")[start : start + count]

            np.testing.assert_array_equal(read(actual, a), read(ref, b), err_msg=attr)
    return active.astype(np.int32)
