from pathlib import Path

import huggingface_hub

from simtoolreal_rl_unilab.tasks.simtoolreal import assets
from simtoolreal_rl_unilab.tasks.simtoolreal.assets import PACKAGE_ASSETS_ROOT
from simtoolreal_rl_unilab.tasks.simtoolreal.tool_catalog import build_tool_catalog


def test_packaged_scene_is_small_task_xml():
    scene = PACKAGE_ASSETS_ROOT / "kuka_sharpa" / "scene.xml"
    robot = PACKAGE_ASSETS_ROOT / "kuka_sharpa" / "kuka_sharpa.xml"
    assert scene.is_file() and robot.is_file()
    assert "<keyframe" in scene.read_text()
    assert "<keyframe" not in robot.read_text()


def test_default_catalog_has_twelve_distributions_and_mass():
    catalog = build_tool_catalog(types=("hammer", "eraser"), num_per_type=1, seed=42, shuffle=True)
    assert len(catalog) >= 2
    assert all(item.mass > 0 for item in catalog)


def test_asset_cache_uses_xdg_and_pinned_dataset_revision(tmp_path, monkeypatch):
    monkeypatch.delenv("SIMTOOLREAL_CACHE_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        marker = Path(kwargs["local_dir"]) / "robots/kuka_sharpa/meshes/.hf_complete_v1"
        marker.parent.mkdir(parents=True)
        marker.touch()

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)

    root = assets.ensure_training_assets()

    assert root == tmp_path / "xdg/simtoolreal/robots/kuka_sharpa"
    assert calls == [
        {
            "repo_id": "unilabsim/unilab-robots",
            "repo_type": "dataset",
            "revision": "89d1df833d9068c8d48a54cc29a2e2617e508f59",
            "local_dir": str(tmp_path / "xdg/simtoolreal"),
            "allow_patterns": [
                "robots/kuka_sharpa/meshes/**",
                "robots/kuka_sharpa/meshes/.hf_complete_v1",
                "robots/kuka_sharpa/LICENSE*",
                "robots/kuka_sharpa/SOURCE.md",
                "robots/kuka_sharpa/ASSET_PROVENANCE",
            ],
        }
    ]
    assert (root / "scene.xml").is_file()
    assert (root / "kuka_sharpa.xml").is_file()


def test_dexbench_cache_uses_explicit_root_and_pinned_subtree(tmp_path, monkeypatch):
    cache_root = tmp_path / "explicit"
    monkeypatch.setenv("SIMTOOLREAL_CACHE_DIR", str(cache_root))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "ignored"))
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        marker = Path(kwargs["local_dir"]) / "dexbench/.hf_complete_v1"
        marker.parent.mkdir(parents=True)
        marker.touch()

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)

    assert assets.ensure_dexbench_assets() == cache_root / "dexbench"
    assert calls == [
        {
            "repo_id": "unilabsim/unilab-robots",
            "repo_type": "dataset",
            "revision": "89d1df833d9068c8d48a54cc29a2e2617e508f59",
            "local_dir": str(cache_root),
            "allow_patterns": ["dexbench/**"],
        }
    ]
