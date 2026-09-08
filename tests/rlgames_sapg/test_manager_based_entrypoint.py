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


def test_sapg_adapter_accepts_manager_based_unbounded_action_space() -> None:
    from simtoolreal_rl_unilab.integrations.rlgames_sapg.env_adapter import RlGamesNpEnvAdapter

    env = SimpleNamespace(
        num_envs=2,
        action_space=gym.spaces.Box(low=-np.inf, high=np.inf, shape=(29,), dtype=np.float32),
    )

    adapter = RlGamesNpEnvAdapter(env, device="cpu")

    assert np.all(adapter.get_env_info()["action_space"].low == -1.0)
    assert np.all(adapter.get_env_info()["action_space"].high == 1.0)
