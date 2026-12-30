"""Training entry point, single-backend preflight, and complete update persistence."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from simtoolreal_unilab.config import CONF_ROOT
from simtoolreal_unilab.rlgames_sapg import preflight_config, require_rlgames_sapg
from simtoolreal_unilab.rlgames_sapg.runtime import execute_native_train


def _cfg(*overrides):
    with initialize_config_dir(str(CONF_ROOT), version_base="1.3"):
        return compose("config", overrides=list(overrides))


def test_fixed_teacher_defaults():
    cfg = _cfg()
    preflight_config(cfg)
    assert cfg.algo.num_envs == 24576
    assert not cfg.rl_games.params.config.mixed_precision
    assert cfg.rl_games.params.config.save_frequency == 100
    assert cfg.env.mjwarp_epa_horizon == 48
    assert cfg.env.mjwarp_overflow_check_interval == 1
    assert cfg.algo.seed == cfg.rl_games.params.seed == 42
    assert _cfg("rl_games.params.seed=123").algo.seed == 123


@pytest.mark.parametrize(
    "override",
    [
        "training.sim_backend=mujoco",
        "rl_games.params.config.mixed_precision=true",
        "rl_games.params.config.mini_epochs=1",
        "rl_games.params.config.seq_length=8",
        "rl_games.params.config.expl_coef_block_size=2048",
        "rl_games.params.config.central_value_config.minibatch_size=49152",
        "rl_games.params.config.save_frequency=0",
        "algo.checkpoint_load_mode=invalid",
        "rl_games.params.config.value_bootstrap=false",
        "rl_games.params.config.multi_gpu=true",
        "rl_games.params.load_checkpoint=true",
        "rl_games.params.seed=-1",
    ],
)
def test_reject_invalid_settings_before_opening_gpu(override):
    with pytest.raises(ValueError):
        preflight_config(_cfg(override))


@pytest.mark.parametrize(
    ("checkpoint", "mode"), [(None, "resume"), (Path("x.pth"), "none"), (Path("x.pth"), "bad")]
)
def test_executor_rejects_checkpoint_mode_conflicts(checkpoint, mode, tmp_path):
    cfg = _cfg(f"algo.checkpoint_load_mode={mode}")
    with pytest.raises(ValueError, match="checkpoint"):
        execute_native_train(cfg, env=None, directory=tmp_path, checkpoint=checkpoint, tracker=None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA MJWarp")
def test_native_checkpoint_resume_and_weights_are_distinct(tmp_path):
    from simtoolreal_unilab.rlgames_sapg.checkpoint import validate_native_checkpoint
    from simtoolreal_unilab.rlgames_sapg.weights import read_local
    from simtoolreal_unilab.scripts.train_rlgames_sapg import _environment

    require_rlgames_sapg()
    settings = [
        "algo.num_envs=24",
        "rl_games.params.config.expl_coef_block_size=4",
        "rl_games.params.config.minibatch_size=96",
        "rl_games.params.config.central_value_config.minibatch_size=96",
    ]

    def train(name, mode, end, checkpoint=None):
        cfg = _cfg(
            *settings,
            f"algo.checkpoint_load_mode={mode}",
            f"rl_games.params.config.max_epochs={end}",
        )
        preflight_config(cfg)
        env = _environment(cfg, cfg.algo.num_envs)
        try:
            execute_native_train(
                cfg,
                env=env,
                directory=tmp_path / name,
                checkpoint=checkpoint,
                tracker=SimpleNamespace(run=None),
            )
        finally:
            env.close()
        path = tmp_path / name / "last/model.pth"
        assert validate_native_checkpoint(path).outer_rank_zero
        state = read_local(path)
        assert state["frame"] == end * 24 * 16 and state["epoch"] == end
        for key in ("actor_optimizer", "central_optimizer"):
            assert {int(v["step"]) for v in state[key]["state"].values()} == {end * 8}
        return path

    first = train("0_initial", "none", 2)
    resumed = train("0_resume", "resume", 3, first)
    assert read_local(resumed)["clock"]["frame"] == 48
    fresh = train("0_weights", "weights", 1, first)
    assert read_local(fresh)["clock"]["frame"] == 16
