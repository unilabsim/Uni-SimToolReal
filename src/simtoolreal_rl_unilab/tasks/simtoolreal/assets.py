"""Task-owned cold-path asset entry points for SimToolReal."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

PACKAGE_ASSETS_ROOT = Path(__file__).resolve().parents[2] / "assets"
_CACHE_ROOT = Path(
    os.environ.get("SIMTOOLREAL_CACHE_DIR", Path.home() / ".cache" / "simtoolreal")
).expanduser()

_TRAINING_ASSET_DIR = "robots/kuka_sharpa/meshes"
_TRAINING_ASSET_MARKER = ".hf_complete_v1"


def ensure_training_assets() -> Path:
    """Ensure the MuJoCo robot mesh bundle is materialized."""
    robot_root = _CACHE_ROOT / "robots" / "kuka_sharpa"
    destination = robot_root / "meshes"
    marker = destination / _TRAINING_ASSET_MARKER
    packaged_root = PACKAGE_ASSETS_ROOT / "kuka_sharpa"
    if marker.is_file():
        for name in ("scene.xml", "kuka_sharpa.xml"):
            target = robot_root / name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(packaged_root / name, target)
        return robot_root
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id="unilabsim/unilab-robots",
            repo_type="dataset",
            local_dir=str(_CACHE_ROOT),
            allow_patterns=["robots/kuka_sharpa/meshes/**", "robots/kuka_sharpa/.hf_complete_v1"],
        )
    except Exception as exc:  # pragma: no cover - depends on network/cache state
        raise FileNotFoundError(
            "SimToolReal Kuka assets are not cached; set SIMTOOLREAL_CACHE_DIR or allow "
            "HF download from unilabsim/unilab-robots"
        ) from exc
    if not marker.is_file():
        raise FileNotFoundError(f"asset download completed without marker: {marker}")
    for name in ("scene.xml", "kuka_sharpa.xml"):
        target = robot_root / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(packaged_root / name, target)
    return robot_root


def ensure_dexbench_assets() -> Path:
    """Ensure the complete manifest-only DexBench package is materialized."""
    destination = _CACHE_ROOT / "dexbench"
    marker = destination / ".hf_complete_v1"
    if marker.is_file():
        return destination
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id="unilabsim/simtoolreal-dexbench",
            repo_type="dataset",
            local_dir=str(destination),
        )
    except Exception as exc:  # pragma: no cover - depends on network/cache state
        raise FileNotFoundError("DexBench assets are not cached and could not be downloaded") from exc
    if not marker.is_file():
        raise FileNotFoundError(f"DexBench download completed without marker: {marker}")
    return destination


__all__ = ["PACKAGE_ASSETS_ROOT", "ensure_dexbench_assets", "ensure_training_assets"]
