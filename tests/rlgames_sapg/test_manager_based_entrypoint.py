"""Contract tests for the Manager-Based SimToolReal SAPG entrypoint."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
from hydra import compose, initialize_config_dir

ROOT_DIR = Path(__file__).resolve().parents[2]
CONF_DIR = ROOT_DIR / "src" / "simtoolreal_rl_unilab" / "conf"


def _compose_owner(*overrides: str):
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base="1.3"):
        return compose("rlgames_sapg/config", overrides=list(overrides))


def test_sapg_owner_uses_manager_based_action_and_observation_contract() -> None:
    cfg = _compose_owner()

    assert cfg.training.task_name == "SimToolReal"
    assert cfg.training.sim_backend == "mujoco"
    assert len(cfg.env.actions.robot.joint_names) == 29
    assert list(cfg.algo.obs_groups.actor) == ["obs"]
    assert list(cfg.algo.obs_groups.critic) == ["critic"]
    assert "action_space" not in cfg.env


def test_sapg_preflight_accepts_manager_based_owner() -> None:
    from simtoolreal_rl_unilab.integrations.rlgames_sapg.config import preflight_config

    preflight_config(_compose_owner())


def test_sapg_dependency_pin_matches_torch_28_compatible_runtime() -> None:
    from simtoolreal_rl_unilab.integrations.rlgames_sapg.dependency import (
        EXPECTED_SOURCE_COMMIT,
        EXPECTED_VERSION,
    )

    assert EXPECTED_SOURCE_COMMIT == "12c1d29c94055eab2a39d64b39304a51be4ef944"
    assert EXPECTED_VERSION == "1.6.1+simtoolreal.2a991753.compat3"


def test_sapg_entrypoint_imports_public_sim2sim_contract() -> None:
    import simtoolreal_rl_unilab.entrypoints.train_sapg as entrypoint

    assert entrypoint.resolve_sim2sim_config.__module__ == "unilab.utils.sim2sim"


def test_training_env_override_receives_configured_training_seed() -> None:
    from simtoolreal_rl_unilab.entrypoints.train_sapg import build_training_env_cfg_override

    cfg = _compose_owner("rl_games.params.seed=123")
    override = build_training_env_cfg_override(cfg, training_seed=123)

    assert override["seed"] == 123


def test_training_env_override_preserves_explicit_environment_seed() -> None:
    from simtoolreal_rl_unilab.entrypoints.train_sapg import build_training_env_cfg_override

    cfg = _compose_owner("rl_games.params.seed=123", "+env.seed=987")
    override = build_training_env_cfg_override(cfg, training_seed=123)

    assert override["seed"] == 987


def test_playback_with_injected_tracker_passes_seed_to_env_factory(tmp_path, monkeypatch) -> None:
    import simtoolreal_rl_unilab.entrypoints.train_sapg as entrypoint

    cfg = _compose_owner("rl_games.params.seed=123")
    cfg.training.log_root = str(tmp_path / "logs")
    task_root = tmp_path / "logs" / str(cfg.training.task_name)
    source_run = task_root / "run"
    source_run.mkdir(parents=True)
    checkpoint = source_run / "checkpoint.pth"
    checkpoint.touch()
    captured: dict[str, object] = {}

    class FakeEnv:
        def run_playback_mode(self, **kwargs):
            return "video.mp4"

        def close(self):
            pass

    class FakeTracker:
        log_dir = source_run

        def log_video(self, video):
            pass

        def update_summary(self, summary):
            pass

    monkeypatch.setattr(entrypoint, "preflight_config", lambda cfg: None)
    monkeypatch.setattr(entrypoint, "apply_configured_training_seed", lambda cfg: SimpleNamespace(effective_seed=123))
    monkeypatch.setattr(entrypoint, "validate_native_checkpoint", lambda path: None)
    monkeypatch.setattr(entrypoint, "resolve_sim2sim_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(entrypoint, "ensure_registries", lambda: None)
    monkeypatch.setattr(entrypoint, "log_playback_plan", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        entrypoint,
        "build_native_player_bridge",
        lambda **kwargs: SimpleNamespace(initialize=lambda *a, **k: None, step=lambda *a, **k: None),
    )

    def make_env(*, env_cfg_override, **kwargs):
        captured.update(env_cfg_override=env_cfg_override)
        return FakeEnv()

    result = entrypoint.run_playback(
        cfg,
        root_dir=tmp_path,
        source_checkpoint=checkpoint,
        source_run=source_run,
        tracker=FakeTracker(),
        env_factory=make_env,
        adapter_factory=lambda env, device: SimpleNamespace(),
        player_builder=lambda **kwargs: SimpleNamespace(
            initialize=lambda *a, **k: None, step=lambda *a, **k: None
        ),
        checkpoint_validator=lambda path: None,
        sim2sim_resolver=lambda *args, **kwargs: None,
        verify_dependency=False,
        ensure_registry=lambda: None,
    )

    assert result.source_run == source_run.resolve()
    assert captured["env_cfg_override"]["seed"] == 123


def test_sapg_adapter_accepts_manager_based_unbounded_action_space() -> None:
    from simtoolreal_rl_unilab.integrations.rlgames_sapg.env_adapter import RlGamesNpEnvAdapter

    env = SimpleNamespace(
        num_envs=2,
        action_space=gym.spaces.Box(low=-np.inf, high=np.inf, shape=(29,), dtype=np.float32),
    )

    adapter = RlGamesNpEnvAdapter(env, device="cpu")

    assert np.all(adapter.get_env_info()["action_space"].low == -1.0)
    assert np.all(adapter.get_env_info()["action_space"].high == 1.0)
