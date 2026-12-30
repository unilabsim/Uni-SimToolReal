"""Train or play with the pinned native RL-Games SAPG runtime."""

from __future__ import annotations

import sys

# The vendored RL-Games tree is hash-pinned; never write bytecode caches into it.
sys.dont_write_bytecode = True

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from unilab.base import registry
from unilab.training.common import ensure_registries
from unilab.training.experiment import ExperimentTracker
from unilab.training.run import get_log_root, should_run_playback
from unilab.training.seed import apply_configured_training_seed

from simtoolreal_unilab.rlgames_sapg.checkpoint import (
    create_evaluation_run_dir,
    create_training_run_dir,
    resolve_native_checkpoint,
    resolve_training_checkpoint,
    validate_native_checkpoint,
)
from simtoolreal_unilab.rlgames_sapg.config import preflight_config
from simtoolreal_unilab.rlgames_sapg.dependency import require_rlgames_sapg
from simtoolreal_unilab.rlgames_sapg.env_adapter import RlGamesTorchEnvAdapter
from simtoolreal_unilab.rlgames_sapg.player import build_native_player_bridge
from simtoolreal_unilab.rlgames_sapg.runtime import execute_native_train


@dataclass(frozen=True)
class TrainingRun:
    run_dir: Path
    checkpoint: Path | None
    native_result: Any
    video: str | None = None


@dataclass(frozen=True)
class PlaybackRun:
    run_dir: Path
    source_run: Path
    checkpoint: Path
    video: str | None


def _propagate_env_seed(cfg: DictConfig, env_cfg_override: dict[str, Any]) -> None:
    """Seed the Manager-owned Torch RNG without overriding an explicit env.seed."""
    seed = OmegaConf.select(cfg, "algo.seed", default=None)
    if seed is not None:
        env_cfg_override.setdefault("seed", int(seed))


def _tracker(
    cfg: DictConfig,
    *,
    root_dir: str | Path,
    log_dir: Path,
    seed_info: Any,
    tracker_factory: Callable[..., Any],
) -> Any:
    return tracker_factory(
        root_dir=root_dir,
        log_dir=log_dir,
        algo_name="rlgames_sapg",
        task_name=str(cfg.training.task_name),
        sim_backend=str(cfg.training.sim_backend),
        training_cfg=cfg.training,
        full_cfg=cfg,
        device=str(cfg.training.device),
        seed_info=seed_info,
    )


def _cleanup_native_scratch(task_root: Path) -> None:
    batch_dir = task_root / "batches"
    if batch_dir.is_symlink():
        raise RuntimeError(f"native batch scratch path must not be a symlink: {batch_dir}")
    try:
        batch_dir.rmdir()
    except FileNotFoundError:
        return
    except OSError as exc:
        raise RuntimeError(f"native batch scratch directory must be empty: {batch_dir}") from exc


def _environment(cfg: DictConfig, num_envs: int):
    override = OmegaConf.to_container(cfg.env, resolve=True)
    _propagate_env_seed(cfg, override)
    return registry.make(
        str(cfg.training.task_name),
        sim_backend=str(cfg.training.sim_backend),
        env_cfg_override=override,
        num_envs=num_envs,
    )


def run_playback(
    cfg: DictConfig, *, root_dir=None, source_checkpoint=None, source_run=None
) -> PlaybackRun:
    """Restore the native player and render the complete scenes for the selected worlds."""
    from simtoolreal_unilab.mjwarp.playback import play

    root_dir = Path.cwd() if root_dir is None else Path(root_dir)
    ensure_registries()
    preflight_config(cfg)
    require_rlgames_sapg()
    task_root = get_log_root(root_dir, cfg) / str(cfg.training.task_name)
    if source_checkpoint is None:
        load_run, selected = str(cfg.algo.load_run), str(cfg.algo.checkpoint)
        supplied = Path(load_run)
        if supplied.is_file():
            supplied = supplied.resolve()
            if not supplied.is_relative_to(task_root.resolve()):
                raise ValueError("The checkpoint must be inside the selected training log root")
            relative = supplied.relative_to(task_root.resolve())
            load_run, selected = relative.parts[0], str(Path(*relative.parts[1:]))
        checkpoint, run = resolve_native_checkpoint(
            task_root, load_run=load_run, checkpoint=selected
        )
    else:
        checkpoint, run = resolve_native_checkpoint(
            task_root,
            load_run=Path(source_run).name,
            checkpoint=str(Path(source_checkpoint).relative_to(source_run)),
        )
    validate_native_checkpoint(checkpoint)
    directory = create_evaluation_run_dir(task_root, sim_backend=cfg.training.sim_backend)
    env = _environment(cfg, int(cfg.training.play_env_num))
    try:
        bridge = build_native_player_bridge(
            cfg,
            adapter=RlGamesTorchEnvAdapter(env, device=cfg.training.device),
            checkpoint=checkpoint,
            validate_checkpoint=False,
        )
        video = play(cfg.training, env.backend, bridge, directory)
    finally:
        env.close()
    return PlaybackRun(directory, run, checkpoint, video)


def run_training(cfg: DictConfig, *, root_dir=None) -> TrainingRun:
    root_dir = Path.cwd() if root_dir is None else Path(root_dir)
    preflight_config(cfg)
    require_rlgames_sapg()
    ensure_registries()
    if cfg.algo.num_envs < 1200:
        raise ValueError("Teacher training must cover all 1,200 tools")
    task_root = get_log_root(root_dir, cfg) / str(cfg.training.task_name)
    mode = str(cfg.algo.checkpoint_load_mode)
    source = resolve_training_checkpoint(
        task_root, mode=mode, load_run=cfg.algo.load_run, checkpoint=cfg.algo.checkpoint
    )
    if source is not None:
        validate_native_checkpoint(source)
    directory = create_training_run_dir(task_root, sim_backend=cfg.training.sim_backend)
    seed_info = apply_configured_training_seed(cfg)
    tracker = _tracker(
        cfg,
        root_dir=root_dir,
        log_dir=directory,
        seed_info=seed_info,
        tracker_factory=ExperimentTracker,
    )
    tracker.start()
    print(f"Training run {directory}", flush=True)
    try:
        env = _environment(cfg, int(cfg.algo.num_envs))
        try:
            result = execute_native_train(
                cfg, env=env, directory=directory, checkpoint=source, tracker=tracker
            )
        finally:
            env.close()
        checkpoint = directory / "last/model.pth"
        validate_native_checkpoint(checkpoint)
        tracker.update_summary(
            {
                "checkpoint": str(checkpoint),
                "checkpoint_load_mode": mode,
                "source_checkpoint": str(source) if source else None,
                "native_result": result,
            }
        )
    finally:
        _cleanup_native_scratch(task_root)
        tracker.finish()
    video = None
    if should_run_playback(
        play_only=False,
        no_play=cfg.training.no_play,
        play_render_mode=cfg.training.play_render_mode,
    ):
        video = run_playback(
            cfg, root_dir=root_dir, source_checkpoint=checkpoint, source_run=directory
        ).video
    return TrainingRun(directory, checkpoint, result, video)


@hydra.main(version_base="1.3", config_path="../conf/rlgames_sapg", config_name="config")
def main(cfg: DictConfig) -> None:
    if bool(cfg.training.play_only):
        run_playback(cfg)
    else:
        run_training(cfg)


if __name__ == "__main__":
    main()
