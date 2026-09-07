from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import unilab.base.registry as registry

from simtoolreal_rl_unilab.tasks.simtoolreal.config import SimToolRealManagerBasedEnvCfg


def test_simtoolreal_registry_metadata_and_config() -> None:
    registry.ensure_registries()

    metadata = registry.list_registered_envs()["SimToolReal"]
    assert metadata["available_backends"] == ["mujoco"]
    cfg = registry.materialize_env_config("SimToolReal")
    assert isinstance(cfg, SimToolRealManagerBasedEnvCfg)
    assert cfg.model_pool_num_assets_per_type == 50


def test_registered_factory_materializes_pool_before_constructing_env(monkeypatch) -> None:
    registry.ensure_registries()
    import simtoolreal_rl_unilab.tasks.simtoolreal.registry as task_registry

    cfg = SimToolRealManagerBasedEnvCfg()
    calls: list[tuple[str, object]] = []
    pool = SimpleNamespace()

    monkeypatch.setattr(
        task_registry, "ensure_training_assets", lambda: calls.append(("assets", None)) or Path("/cache")
    )

    def materialize(model_file, **kwargs):
        calls.append(("materialize", (model_file, kwargs)))
        return pool

    def construct(received_cfg, *, model_pool, num_envs, backend_type):
        calls.append(("construct", (received_cfg, model_pool, num_envs, backend_type)))
        assert model_pool is pool
        return "env"

    monkeypatch.setattr(task_registry, "materialize_simtoolreal_model_pool", materialize)
    monkeypatch.setattr(task_registry, "make_simtoolreal_manager_based_env", construct)

    result = task_registry.make_registered_simtoolreal_env(cfg, num_envs=2)

    assert result == "env"
    assert [name for name, _ in calls] == ["assets", "materialize", "construct"]
    model_file, kwargs = calls[1][1]
    assert model_file == cfg.scene.model_file
    assert kwargs == {
        "handle_head_types": tuple(cfg.model_pool_handle_head_types),
        "num_assets_per_type": cfg.model_pool_num_assets_per_type,
        "seed": cfg.model_pool_seed,
        "shuffle": cfg.model_pool_shuffle,
        "num_envs": 2,
        "temp_root": cfg.model_pool_temp_root,
    }


def test_registered_factory_cleans_pool_once_on_constructor_error(monkeypatch) -> None:
    registry.ensure_registries()
    import simtoolreal_rl_unilab.tasks.simtoolreal.registry as task_registry

    cfg = SimToolRealManagerBasedEnvCfg()
    cleanup = SimpleNamespace(calls=0)
    cleanup.cleanup = lambda: setattr(cleanup, "calls", cleanup.calls + 1)
    pool = SimpleNamespace(scenes=SimpleNamespace(cleanup=cleanup))

    monkeypatch.setattr(task_registry, "ensure_training_assets", lambda: Path("/cache"))
    monkeypatch.setattr(task_registry, "materialize_simtoolreal_model_pool", lambda *a, **k: pool)
    monkeypatch.setattr(
        task_registry,
        "make_simtoolreal_manager_based_env",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("constructor failed")),
    )

    with pytest.raises(RuntimeError, match="constructor failed"):
        task_registry.make_registered_simtoolreal_env(cfg)
    assert cleanup.calls == 1
