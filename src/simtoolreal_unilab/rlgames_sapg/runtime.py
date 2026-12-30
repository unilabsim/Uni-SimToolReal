"""One native SAPG update at a time, with validated update-boundary saves."""

from __future__ import annotations

import json
import time
from pathlib import Path

from omegaconf import OmegaConf

from .dependency import require_rlgames_sapg


def run_updates(runner, *, on_update=None):
    from .training_state import save

    settings = runner.params["config"]
    end, interval = settings["max_epochs"], settings["save_frequency"]
    if end <= runner.agent.epoch_num:
        raise ValueError("max_epochs must exceed the epoch in the selected checkpoint")
    last = runner.directory / "last/model.pth"
    path = runner.directory / "history.jsonl"
    meta = runner.metadata()
    with path.open("x", buffering=1) as stream:
        stream.write(json.dumps(meta, allow_nan=False) + "\n")
        print(json.dumps(meta, allow_nan=False), flush=True)
        while runner.agent.epoch_num < end:
            start = time.perf_counter()
            row = runner.step()
            epoch = row["epoch"]
            if epoch == 1 or epoch % interval == 0:
                row["epa_shapes"] = {g.bucket.name: g.epa_shapes for g in runner.env.groups}
            meter = runner.agent.game_rewards
            improved = reached = False
            if int(meter.current_size) > 0:
                reward = row["episode_reward"] = float(meter.get_mean()[0])
                improved = epoch >= settings["save_best_after"] and (
                    runner.best_reward is None or reward > runner.best_reward
                )
                if improved:
                    runner.best_reward = reward
                    reached = reward > settings["score_to_win"]
            row["elapsed_seconds"] = time.perf_counter() - start
            line = json.dumps(row, allow_nan=False)
            stream.write(line + "\n")
            if settings["print_stats"]:
                print(line, flush=True)
            if on_update:
                on_update(row)
            if improved:
                save(runner, runner.directory / "best/model.pth", policy_only=True)
            if epoch % interval == 0 or epoch == end or reached:
                save(runner, last)
                runner.agent.writer.flush()
                print(f"Saved epoch {epoch} to {last}", flush=True)
            if reached:
                break
    return row


def execute_native_train(cfg, *, env, directory: Path, checkpoint: Path | None, tracker):
    """Load the SHA-checked learner only after the dependency and config gates."""
    require_rlgames_sapg()
    from .runner import Runner
    from .training_state import restore
    from .weights import initialize

    mode = cfg.algo.checkpoint_load_mode
    params = OmegaConf.to_container(cfg.rl_games.params, resolve=True)
    if (mode == "none") != (checkpoint is None) or mode not in {"none", "resume", "weights"}:
        raise ValueError("Inconsistent checkpoint mode and path")
    with Runner(env.backend, directory, params) as runner:
        if mode == "resume":
            restore(runner, checkpoint)
        elif mode == "weights":
            initialize(runner, checkpoint)

        def report(row):
            if tracker.run is not None:
                tracker.run.log(row, step=int(row["frame"]))

        result = run_updates(runner, on_update=report)
    return result
