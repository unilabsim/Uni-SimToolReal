"""Bind the pinned, task-specific RL-Games SAPG learner to a UniLab logical batch."""

from __future__ import annotations

import copy
import os
import random
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from rl_games.algos_torch.a2c_continuous import A2CAgent
from rl_games.common.algo_observer import AlgoObserver
from rl_games.common.tr_helpers import DefaultRewardsShaper

from ..mjwarp.environment import ToolEnvironment

HORIZON = 16
BLOCKS = 6
IDS = (50, 40, 30, 20, 10, 0)
MODEL_SIZES = (7811468, 2037441)


@dataclass(frozen=True)
class SAPGConfig:
    num_envs: int
    seed: int = 42
    precision: str = "fp32"

    def __post_init__(self):
        if self.num_envs <= 0 or self.num_envs % 12:
            raise ValueError(
                "SAPG needs six blocks and four complete sequence minibatches. Use a positive multiple of 12."
            )
        if self.precision != "fp32":
            raise ValueError("E requires FP32 training")
        if not 0 <= self.seed < 2**32:
            raise ValueError("Invalid seed")

    @property
    def block(self):
        return self.num_envs // BLOCKS

    @property
    def minibatches(self):
        m = self.num_envs * HORIZON // 4
        return (m, m, m, m + self.block * HORIZON)


@contextmanager
def matmul_mode():
    """Preserve the validated FP32 matmul policy and the inherited cuDNN policy."""
    if any(os.getenv(k) for k in ("NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")):
        raise RuntimeError("Clear TF32 environment overrides before training")
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        if torch.get_float32_matmul_precision() != "highest":
            raise RuntimeError("Torch rejected the requested matrix multiplication precision")
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


class Adapter:
    """The learner stores raw actions and sends a clipped copy here.

    Rollout storage is owned by the learner. Its condition concatenation also
    takes a new copy of the current obs before the next borrowed batch arrives.
    """

    def __init__(self, env: ToolEnvironment):
        self.env = env
        self.observer = None
        self.stats = torch.zeros((HORIZON, 5), device=env.device)
        self.index = 0

    def get_env_info(self):
        return {
            name: gym.spaces.Box(-limit, limit, (width,), dtype=np.float32)
            for name, limit, width in (
                ("action_space", 1, 29),
                ("observation_space", 10, 140),
                ("state_space", 10, 162),
            )
        }

    def reset(self):
        self.index = 0
        return self.env.reset().observations()

    def set_train_info(self, frame, agent):
        if self.index or frame != agent.frame:
            raise RuntimeError("Cannot begin an update in the middle of a rollout")

    def step(self, actions):
        b = self.env.step(actions)
        if self.observer is not None:
            self.observer.record(self.index, b)
        self.stats[self.index].copy_(
            torch.stack(
                (
                    b.reward.mean(),
                    b.done.sum(),
                    b.terminated.sum(),
                    b.truncated.sum(),
                    (b.previous * b.done).sum(),
                )
            )
        )
        self.index = (self.index + 1) % HORIZON
        if not self.index:
            # Do not build GAE or optimize with invalid worlds.
            self.env.validate()
        return b.observations(), b.reward, b.done.byte(), {"time_outs": b.truncated}


class Agent(A2CAgent):
    """Capture the critic loss otherwise written only to TensorBoard."""

    def validate_rollout(self, batch, extras):
        tensors = [
            batch[k] for k in ("actions", "neglogpacs", "mus", "sigmas", "values", "returns")
        ]
        if (
            not torch.stack(torch._foreach_norm(tensors + list(self.rnn_states)))
            .isfinite()
            .all()
            .item()
        ):
            raise FloatingPointError("Invalid rollout or recurrent state before learning")
        return batch, extras

    def train_central_value(self):
        self.central_loss = super().train_central_value()
        return self.central_loss


def seed_everything(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)


def parameters(resolved: dict, cfg: SAPGConfig, env, directory: Path):
    params = copy.deepcopy(resolved)
    p = params["config"]
    if not (
        p["horizon_length"] == p["seq_length"] == HORIZON
        and p["mini_epochs"] == p["central_value_config"]["mini_epochs"] == 2
        and p["use_others_experience"] == "lf"
        and p["off_policy_ratio"] == 1.0
    ):
        raise ValueError("Expected the audited SimToolReal SAPG configuration")
    p.update(
        full_experiment_name=directory.name,
        train_dir=str(directory.parent),
        vec_env=env,
        features={"observer": AlgoObserver()},
        num_actors=cfg.num_envs,
        expl_coef_block_size=cfg.block,
        minibatch_size=cfg.minibatches[0],
        reward_shaper=DefaultRewardsShaper(**p["reward_shaper"]),
    )
    p["central_value_config"]["minibatch_size"] = cfg.minibatches[0]
    return params


def build_agent(resolved: dict, cfg: SAPGConfig, env, directory: Path):
    from .condition import ConditionalAgent

    if os.environ.get("LOG_OFF_POLICY_GRADS"):
        raise RuntimeError(
            "Disable the fork's extra diagnostic backward passes (LOG_OFF_POLICY_GRADS)"
        )
    seed_everything(cfg.seed)
    agent = ConditionalAgent("run", parameters(resolved, cfg, env, directory))
    try:
        shapes = tuple(
            sum(p.numel() for p in model.parameters())
            for model in (agent.model, agent.central_value_net)
        )
        ids = tuple(agent.intr_reward_coef_embd[:: cfg.block, 0].tolist())
        if (
            shapes != MODEL_SIZES
            or ids != IDS
            or agent.central_value_net.is_rnn
            or not agent.has_value_loss
            or not agent.is_rnn
            or not agent.value_bootstrap
            or not agent.zero_rnn_on_done
            or agent.scaler.is_enabled()
        ):
            raise RuntimeError("Wrong network, SAPG fork or precision configuration")
        agent.init_tensors()
        agent.obs = agent.env_reset()
        agent.set_eval()
        return agent
    except BaseException:
        agent.writer.close()
        raise
