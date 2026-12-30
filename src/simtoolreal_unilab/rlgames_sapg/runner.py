"""Run one or more complete SAPG updates with bounded, validated reporting."""

from __future__ import annotations

import hashlib
import json
import math
import time
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import torch

from ..mjwarp.environment import ToolEnvironment
from .learner import HORIZON, Adapter, SAPGConfig, build_agent, matmul_mode
from .metrics import RolloutMetrics

OPT_STEPS = 8
LOSSES = ("policy_loss", "aux_loss", "bounds_loss", "entropy", "kl")


def adam_steps(learner):
    steps = {int(s["step"]) for s in learner.optimizer.state.values()}
    if len(steps) > 1:
        raise RuntimeError(f"Inconsistent Adam step counters: {steps}")
    return next(iter(steps), 0)


@torch.no_grad()
def check_update(learner, old_steps, old_head):
    actual = adam_steps(learner) - old_steps
    if actual != OPT_STEPS:
        raise FloatingPointError(f"Expected {OPT_STEPS} Adam updates, got {actual}")
    params = list(learner.model.parameters())
    moments = [s[k] for s in learner.optimizer.state.values() for k in ("exp_avg", "exp_avg_sq")]
    statistics = [s for s in learner.model.buffers() if s.is_floating_point()]
    # Check FP32 and FP64 separately to keep the fast multi-tensor reduction.
    finite = torch.stack(torch._foreach_norm(params + moments)).isfinite().all()
    if statistics:
        finite &= torch.stack([x.norm() for x in statistics]).isfinite().all()
    delta = (head(learner) - old_head).abs().amax()
    if not (finite & (delta > 0)).item():
        raise FloatingPointError("Nonfinite model/optimizer state or no change to the output layer")
    return actual


def head(learner):
    return next(
        p.detach() for p in learner.model.parameters() if p.ndim == 2 and p.shape[0] in (1, 29)
    )


class Runner:
    def __init__(self, env: ToolEnvironment, directory: Path, params: dict):
        if env.cfg.dex_task:
            raise ValueError("DexToolBench is evaluation-only")
        self.config = SAPGConfig(env.num_envs, env.cfg.seed)
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self._stack = ExitStack()
        self.ready = False
        self.best_reward = None
        self.env = env
        self.params = params
        try:
            self._stack.enter_context(matmul_mode())
            self.adapter = Adapter(self.env)
            self.agent = build_agent(params, self.config, self.adapter, directory)
            self._stack.callback(self.agent.writer.close)
            self.observer = self.adapter.observer = RolloutMetrics(self.env, self.agent)
            self.ready = True
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def close(self):
        self.ready = False
        self._stack.close()

    def __exit__(self, *_):
        self.close()

    def metadata(self):
        # Output cadence, run directory and stopping criteria may change on resume.
        native = self.params["config"]
        excluded = {
            "max_epochs",
            "save_best_after",
            "save_frequency",
            "print_stats",
            "player",
            "score_to_win",
            "name",
            "full_experiment_name",
            "train_dir",
        }
        params = dict(self.params, config={k: v for k, v in native.items() if k not in excluded})
        return dict(
            params_sha256=hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest(),
            variant="E",
            backend="mjwarp",
            convex_ccd=32,
            learner=asdict(self.config),
            minibatches=list(self.config.minibatches),
            capacity=self.env.cfg.capacity.metadata(),
            assets=self.env.catalog.fingerprint,
            tool_count=int(len(set(self.env.ids.tolist()))),
            device=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            matmul_precision=torch.get_float32_matmul_precision(),
            cudnn_tf32=torch.backends.cudnn.allow_tf32,
        )

    def step(self):
        if not self.ready:
            raise RuntimeError("Updates must start at a validated boundary")
        self.ready = False
        start = time.perf_counter()
        agent = self.agent
        learners = (agent, agent.central_value_net)
        before = [(adam_steps(learner), head(learner).clone()) for learner in learners]
        epoch = agent.update_epoch()
        metrics = agent.train_epoch()
        if agent.curr_frames != self.config.num_envs * HORIZON or self.adapter.index:
            raise RuntimeError("Incomplete rollout")
        if len(agent.dataset) != 4 or len(agent.central_value_net.dataset) != 4:
            raise RuntimeError("Unexpected number of minibatches")
        agent.frame += agent.curr_frames
        losses = {
            k: torch.stack(items).detach().mean()
            for k, items in zip(LOSSES, metrics[4:9], strict=True)
        }
        agent.dataset.update_values_dict(None)
        agent.central_value_net.dataset.update_values_dict(None)
        # The reference fork returns large optional diagnostics. They have no
        # consumers after logging and must not be retained in the next epoch.
        timing = tuple(float(metrics[k]) for k in (0, 1, 2, 3, 9, 10))
        del metrics
        steps = [check_update(learner, *old) for learner, old in zip(learners, before, strict=True)]
        scaled = agent.scaler.get_scale()
        stats = self.adapter.stats.sum(0)
        flat = torch.stack([*losses.values(), *stats, self.env.clock.tolerance]).tolist()
        report = dict(zip(LOSSES, flat[:5], strict=True))
        if not all(map(math.isfinite, (*flat, agent.central_loss, agent.last_lr, scaled))):
            raise FloatingPointError("Nonfinite SAPG statistics")
        report.update(
            epoch=epoch,
            frame=agent.frame,
            central_loss=agent.central_loss,
            actor_steps=steps[0],
            central_steps=steps[1],
            actor_lr=agent.last_lr,
            central_lr=agent.central_value_net.lr,
            reward_mean=flat[5] / HORIZON,
            resets=int(flat[6]),
            terminated=int(flat[7]),
            truncated=int(flat[8]),
            completed_goals_at_reset=int(flat[9]),
            tolerance=flat[10],
            allocated=torch.cuda.memory_allocated(),
            reserved=torch.cuda.memory_reserved(),
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        )
        self.observer.publish(report, timing)
        report["wall_seconds"] = time.perf_counter() - start
        self.ready = True
        return report
