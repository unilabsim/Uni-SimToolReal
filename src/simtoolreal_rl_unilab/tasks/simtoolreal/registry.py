"""Registry entry points for the MuJoCo SimToolReal manager task."""

from __future__ import annotations

from typing import Any

import unilab.base.registry as registry

from .assets import ensure_training_assets
from .config import SimToolRealManagerBasedEnvCfg
from .variants import (
    MaterializedSimToolRealModelPool,
    SimToolRealManagerBasedEnv,
    make_simtoolreal_manager_based_env,
    materialize_simtoolreal_model_pool,
)


def _make_pool_cleanup_idempotent(pool: MaterializedSimToolRealModelPool) -> None:
    """Guard cleanup against duplicate ownership across nested constructors."""
    try:
        cleanup = pool.scenes.cleanup
        original = cleanup.cleanup
    except AttributeError:
        return
    if getattr(cleanup, "_simtoolreal_cleanup_guarded", False):
        return
    called = False

    def cleanup_once() -> Any:
        nonlocal called
        if called:
            return None
        called = True
        return original()

    try:
        setattr(cleanup, "cleanup", cleanup_once)
        setattr(cleanup, "_simtoolreal_cleanup_guarded", True)
    except (AttributeError, TypeError):
        return


def make_registered_simtoolreal_env(
    cfg: SimToolRealManagerBasedEnvCfg,
    *,
    num_envs: int = 1,
    backend_type: str = "mujoco",
) -> SimToolRealManagerBasedEnv:
    """Materialize the model pool and construct the registered environment."""
    if not isinstance(cfg, SimToolRealManagerBasedEnvCfg):
        raise TypeError(
            "SimToolReal registry factory expected "
            f"SimToolRealManagerBasedEnvCfg, got {type(cfg).__name__}"
        )
    if backend_type != "mujoco":
        raise NotImplementedError("SimToolReal is registered only for MuJoCo")
    assert cfg.scene is not None
    # Resolve the robot bundle before generated tool scenes are compiled. This
    # is a task-owned cold-path prerequisite for fresh checkouts.
    robot_root = ensure_training_assets()
    # Point the scene at the cache copy whose meshdir is populated. This is a
    # cold-path update; no XML or metadata is touched after construction.
    cfg.scene.model_file = str(robot_root / "scene.xml")
    pool = materialize_simtoolreal_model_pool(
        cfg.scene.model_file,
        handle_head_types=tuple(cfg.model_pool_handle_head_types),
        num_assets_per_type=cfg.model_pool_num_assets_per_type,
        seed=cfg.model_pool_seed,
        shuffle=cfg.model_pool_shuffle,
        num_envs=num_envs,
        temp_root=cfg.model_pool_temp_root,
    )
    _make_pool_cleanup_idempotent(pool)
    try:
        return make_simtoolreal_manager_based_env(
            cfg, model_pool=pool, num_envs=num_envs, backend_type=backend_type
        )
    except Exception:
        pool.scenes.cleanup.cleanup()
        raise


registry.register_env_config("SimToolReal", SimToolRealManagerBasedEnvCfg)
registry.register_env("SimToolReal", make_registered_simtoolreal_env, sim_backend="mujoco")


__all__ = ["make_registered_simtoolreal_env", "SimToolRealManagerBasedEnvCfg"]
