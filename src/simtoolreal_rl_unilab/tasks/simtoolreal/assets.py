"""Task-owned cold-path asset entry points for SimToolReal."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

PACKAGE_ASSETS_ROOT = Path(__file__).resolve().parents[2] / "assets"

# Dataset revisions are recorded in the repository provenance document and must
# remain immutable so a warm cache is reproducible across machines.
_ASSET_DATASET_REPO = "unilabsim/unilab-robots"
_ASSET_DATASET_REVISION = "89d1df833d9068c8d48a54cc29a2e2617e508f59"

_TRAINING_ASSET_DIR = "robots/kuka_sharpa/meshes"
_TRAINING_ASSET_MARKER = ".hf_complete_v1"


def _cache_root() -> Path:
    configured = os.environ.get("SIMTOOLREAL_CACHE_DIR")
    if configured:
        return Path(configured).expanduser()
    xdg_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser()
    return xdg_root / "simtoolreal"


def ensure_training_assets() -> Path:
    """Ensure the MuJoCo robot mesh bundle is materialized."""
    cache_root = _cache_root()
    robot_root = cache_root / "robots" / "kuka_sharpa"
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
            repo_id=_ASSET_DATASET_REPO,
            repo_type="dataset",
            revision=_ASSET_DATASET_REVISION,
            local_dir=str(cache_root),
            allow_patterns=[
                "robots/kuka_sharpa/meshes/**",
                "robots/kuka_sharpa/meshes/.hf_complete_v1",
                "robots/kuka_sharpa/LICENSE*",
                "robots/kuka_sharpa/SOURCE.md",
                "robots/kuka_sharpa/ASSET_PROVENANCE",
            ],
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
    cache_root = _cache_root()
    destination = cache_root / "dexbench"
    marker = destination / ".hf_complete_v1"
    if marker.is_file():
        return destination
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=_ASSET_DATASET_REPO,
            repo_type="dataset",
            revision=_ASSET_DATASET_REVISION,
            local_dir=str(cache_root),
            allow_patterns=["dexbench/**"],
        )
    except Exception as exc:  # pragma: no cover - depends on network/cache state
        raise FileNotFoundError("DexBench assets are not cached and could not be downloaded") from exc
    if not marker.is_file():
        raise FileNotFoundError(f"DexBench download completed without marker: {marker}")
    return destination


__all__ = ["PACKAGE_ASSETS_ROOT", "ensure_dexbench_assets", "ensure_training_assets"]
