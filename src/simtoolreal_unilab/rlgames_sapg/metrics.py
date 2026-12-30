"""Vectorized TensorBoard statistics in logical environment and frame order."""

from __future__ import annotations

import numpy as np
import torch

from ..tasks.simtoolreal.task import REASON_NAMES, REWARD_NAMES
from .learner import HORIZON

REWARDS = (*REWARD_NAMES, "total_reward")
FINALS = (
    "successes",
    "all_goals_hit",
    "done_fall",
    "done_max_successes",
    "done_hand_far",
    "done_timeout",
    *(f"successes_per_block/block_{i}" for i in range(6)),
)


def base_metrics(r):
    return {
        "info/epochs": r["epoch"],
        "info/kl": r["kl"],
        "losses/a_loss": r["policy_loss"],
        "losses/c_loss": r["aux_loss"],
        "losses/bounds_loss": r["bounds_loss"],
        "losses/entropy": r["entropy"],
        "current_success_tolerance": r["tolerance"],
        "env/current_success_tolerance": r["tolerance"],
    }


def performance(frames, play, update, total, step):
    values = {
        "performance/step_inference_rl_update_fps": frames / total,
        "performance/step_inference_fps": frames / play,
        "performance/rl_update_time": update,
        "performance/step_inference_time": play,
    }
    values["performance/step_fps"] = frames / step
    values["performance/step_time"] = step
    return values


def block_metrics(previous):
    grouped = previous.astype(np.float32, copy=False).reshape(6, -1)
    leader = grouped[-1]
    middle = (len(leader) - 1) // 2
    return {
        "successes": leader.mean(),
        "successes_median": np.partition(leader, middle)[middle],
        "successes_max": leader.max(),
        **{f"successes_per_block/block_{i}": v.mean() for i, v in enumerate(grouped)},
    }


def meter_metrics(meters):
    data = {}
    for key, name in (
        ("game_rewards", "rewards"),
        ("game_shaped_rewards", "shaped_rewards"),
        ("game_lengths", "episode_lengths"),
    ):
        if int(meters[key]["current_size"]) > 0:
            for suffix in ("step", "iter", "time"):
                data[f"{name}/{suffix}"] = float(meters[key]["mean"].item())
    return data


class EpisodeStatistics:
    """Accumulate in control-frame and logical-row order, like the upstream deque."""

    def __init__(self, width, keep):
        self.keep = keep
        self.sums = np.zeros((width, len(REWARDS)), np.float32)
        self.cumulative = np.empty((0, len(REWARDS)), np.float32)
        self.final = np.empty((0, len(FINALS)), np.float32)

    def state_dict(self):
        return {
            key: torch.from_numpy(getattr(self, key)) for key in ("sums", "cumulative", "final")
        }

    def load_state_dict(self, state):
        for key, current in self.state_dict().items():
            saved = state[key]
            if (
                saved.ndim != 2
                or saved.shape[1] != current.shape[1]
                or saved.dtype != current.dtype
                or not torch.isfinite(saved).all()
                or (key == "sums" and saved.shape != current.shape)
                or (key != "sums" and len(saved) > self.keep)
            ):
                raise ValueError(f"Invalid episode statistics for {key}")
            setattr(self, key, saved.numpy().copy())

    def consume(self, batch):
        # [time, leader rows, reward terms (7), reason flags (4), terminal
        # successes (6)] captures terminals before the corresponding reset.
        final, cumulative = [], []
        for frame in batch:
            terms, flags, goals = frame[:, :7], frame[:, 7:11], frame[:, 11:17]
            self.sums[:, :7] += terms
            self.sums[:, 7] += terms.sum(axis=1)
            done = np.flatnonzero(flags.any(axis=1))
            if len(done):
                cumulative.append(self.sums[done])
                self.sums[done] = 0
                final.append(
                    np.column_stack((goals[done, -1], flags[done, 1], flags[done], goals[done]))
                )
        data = {}
        if final:
            self.final = np.concatenate([self.final, *final])[-self.keep :].copy()
            for key, x in zip(FINALS, self.final.T, strict=True):
                data[f"episode_final/{key}"] = x.mean(dtype=np.float64)
        if cumulative:
            self.cumulative = np.concatenate([self.cumulative, *cumulative])[-self.keep :].copy()
            for key, x in zip(REWARDS, self.cumulative.T, strict=True):
                data[f"episode_cumulative/{key}"] = x.mean(dtype=np.float64)
                data[f"episode_cumulative_min/{key}_min"] = x.min()
                data[f"episode_cumulative_max/{key}_max"] = x.max()
        return data


class RolloutMetrics:
    """Collect terminal values before resets, with a single transfer per rollout."""

    def __init__(self, env, actor):
        self.actor = actor
        self.batch = env.batch
        start = actor.ignore_env_boundary
        self.width = actor.num_actors - start
        if start != 5 * self.width or REASON_NAMES != (
            "fall",
            "max_successes",
            "hand_far",
            "timeout",
        ):
            raise ValueError("Unexpected leader block or termination order")
        self.stats = EpisodeStatistics(self.width, int(actor.games_to_track))
        self.data = torch.empty((HORIZON, self.width, 17), device=env.device)
        self.mapping = []
        for g in env.groups:
            take = (g.rows >= start).nonzero().flatten()
            self.mapping.append((g.task, take, g.rows[take] - start))
        self.entropy = []
        self.blocks = torch.arange(6, device=env.device)[:, None]

    @torch.no_grad()
    def record(self, index, batch):
        slot = self.data[index]
        for task, take, dst in self.mapping:
            slot[dst, :7] = task.reward_terms.index_select(0, take)
            slot[dst, 7:11] = task.reasons.index_select(0, take).float()
        goals = torch.where(batch.done, batch.previous, batch.successes)
        slot[:, 11:].copy_(goals.reshape(6, self.width).T)

    @torch.no_grad()
    def minibatch(self, which, entropy):
        matches = self.blocks == which.reshape(1, -1)
        sums = torch.where(matches, entropy.reshape(1, -1), 0.0).sum(1)
        self.entropy.append(sums / matches.sum(1).clamp_min(1))

    @torch.no_grad()
    def publish(self, row, timing):
        actor = self.actor
        step, play, update, total, last_lr, lr_mul = timing
        metrics = base_metrics(row)
        metrics.update(performance(actor.curr_frames, play, update, total, step))
        metrics["info/last_lr"] = last_lr * lr_mul
        metrics["info/lr_mul"] = lr_mul
        metrics["info/e_clip"] = actor.e_clip * lr_mul
        metrics.update(block_metrics(self.batch.previous.cpu().numpy()))
        metrics.update(self.stats.consume(self.data.cpu().numpy()))
        if len(self.entropy) != 8:
            raise RuntimeError("Expected eight SAPG minibatches per update")
        if int(actor.game_rewards.current_size):
            metrics.update(
                meter_metrics(
                    {
                        k: getattr(actor, k).state_dict()
                        for k in ("game_rewards", "game_shaped_rewards", "game_lengths")
                    }
                )
            )
            for i, v in enumerate(torch.stack(self.entropy).mean(0).tolist()):
                metrics[f"intr_rewards/entropy_block_{i}"] = v
        self.entropy.clear()
        # The fork logs central loss/LR itself at the end of the rollout.
        # All other tags use the actor's frame at the start of the rollout.
        for key, value in metrics.items():
            actor.writer.add_scalar(key, float(value), row["frame"] - actor.curr_frames)
        if row["epoch"] % 10 == 0:
            actor.writer.flush()
