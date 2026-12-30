"""The logical world order and sparse layout of the SimToolReal tool pool."""

import hashlib
import json
from collections import Counter
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from simtoolreal_unilab.mjwarp.catalog import TOPOLOGIES, partition
from simtoolreal_unilab.mjwarp.physics import Capacity, verify_layout, verify_robot
from simtoolreal_unilab.mjwarp.scenes import training_scenes, verify_collision_layout
from simtoolreal_unilab.tasks.simtoolreal.env_cfg import SimToolRealEnvCfg


def test_full_catalog_has_verified_geometry_and_order(training_catalog):
    tools = training_catalog.tools
    assert Counter(t["topology"] for t in tools) == TOPOLOGIES
    # Identity covers ordered masses, inertias, offsets, scales and primitive geometry.
    values = json.dumps(tools, sort_keys=True, separators=(",", ":")).encode()
    assert (
        hashlib.sha256(values).hexdigest()
        == "d0974754076c9615dd47177a50a95c4f9159af5f1973c7559a13a8b4425dceb5"
    )
    assert tools[597]["topology"] == "box_box"


def test_logical_rows_are_independent_of_physical_groups(training_catalog):
    c = training_catalog
    ids = c.worlds(24576)
    np.testing.assert_array_equal(ids, np.arange(24576) % 1200)
    groups = partition(c.tools, ids, c.root)
    assert {g.name: len(g.rows) for g in groups} == {
        "capsule_box": 12295,
        "box_box": 10225,
        "box_only": 2056,
    }
    for group in groups:
        assert group.assignment.dtype == np.int32
        assert group.plan().assignment.shape == group.rows.shape
        sources = np.array([int(p.stem.split("_")[1]) for p in group.sources])
        np.testing.assert_array_equal(sources[group.assignment], ids[group.rows])
        if group.name == "box_box":
            assert ids[group.rows[1233]] == 597


def test_compacted_sources_have_identical_physics(training_catalog):
    c = training_catalog
    groups = partition(c.tools, c.worlds(1200), c.root)
    with training_scenes(c, groups, True) as compact:
        for group in compact:
            for p in (group.sources[0], group.sources[-1]):
                model = mujoco.MjModel.from_xml_path(str(p))
                verify_robot(model, c)
                verify_layout(model, [c.tools[row] for row in group.rows])
                verify_collision_layout(c.root / p.name, model)
                assert model.opt.ccd_iterations == 35
                assert model.ngeom == (37 if group.name == "box_only" else 38)
    assert not compact[0].sources[0].exists()


def test_fixed_training_profile_rejects_inconsistent_inputs():
    cfg = SimToolRealEnvCfg()
    assert cfg.environment(24576).capacity == Capacity(256, 768, 160, 12288, 48)
    for overrides in (
        {"tool_pool_enabled": False},
        {"tool_pool_seed": 123},
        {"mjwarp_epa_horizon": 24},
        {"mjwarp_overflow_check_interval": 0},
        {"mjwarp_nccdmax": 80},
        {"ctrl_dt": 1 / 30},
    ):
        with pytest.raises(ValueError):
            replace(cfg, **overrides).validate()


@pytest.mark.parametrize(
    "ids", [np.array([], dtype=int), np.array([-1]), np.array([1200]), np.array([1.0])]
)
def test_invalid_assignments_fail_before_native_allocation(training_catalog, ids):
    with pytest.raises(ValueError):
        partition(training_catalog.tools, ids, training_catalog.root)
