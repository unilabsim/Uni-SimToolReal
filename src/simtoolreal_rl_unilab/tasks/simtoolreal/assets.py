"""Task-owned cold-path asset entry points for SimToolReal."""

from __future__ import annotations

from pathlib import Path

from unilab.assets.hub import resolve_dexbench_asset_dir, resolve_robot_asset_dir

_TRAINING_ASSET_DIR = "robots/kuka_sharpa/meshes"
_TRAINING_ASSET_MARKER = ".hf_complete_v1"


def ensure_training_assets() -> Path:
    """Ensure the MuJoCo robot mesh bundle is materialized."""
    return resolve_robot_asset_dir(_TRAINING_ASSET_DIR, marker=_TRAINING_ASSET_MARKER)


def ensure_dexbench_assets() -> Path:
    """Ensure the complete manifest-only DexBench package is materialized."""
    return resolve_dexbench_asset_dir(marker=".hf_complete_v1")


__all__ = ["ensure_dexbench_assets", "ensure_training_assets"]
