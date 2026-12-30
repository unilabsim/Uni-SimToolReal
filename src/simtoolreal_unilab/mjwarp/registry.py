"""UniLab's public TorchEnv interface around the fixed-topology coordinator."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
from unilab.base.torch_env import TorchEnv, TorchEnvState

from .environment import ToolEnvironment


class LogicalEnv(TorchEnv):
    """Publish owned tensors for interactive and registry callers.

    Each physical group has its own ManagerBasedRlEnv. The SAPG learner
    consumes the coordinator's borrowed rollout buffers directly, while
    public callers can retain a transition across subsequent steps.
    """

    def __init__(self, cfg, num_envs):
        coordinator = ToolEnvironment(cfg.environment(num_envs))
        try:
            super().__init__(cfg, coordinator, num_envs, device=coordinator.device)
        except BaseException:
            coordinator.close()
            raise

    @property
    def obs_groups_spec(self):
        return {"obs": 140, "critic": 162}

    @property
    def action_space(self):
        return gym.spaces.Box(-1.0, 1.0, (29,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        if seed is not None or options:
            raise ValueError("Set the seed in the environment config before construction")
        state = self.init_state()
        return state.obs, state.info

    def init_state(self):
        self.backend.reset()
        self._state = self._publish(initial=True)
        return self._state

    def apply_action(self, actions, state):
        return actions.to(device=self.device, dtype=torch.float32)

    def update_state(self, state):
        self.backend.validate()
        return self._publish(initial=False)

    def step(self, actions):
        if self._state is None:
            raise RuntimeError("Call reset before stepping")
        self.backend.step(self.apply_action(actions, self._state))
        self.step_counter += 1
        self._state = self.update_state(self._state)
        return self._state

    def _publish(self, *, initial):
        b = self.backend.batch
        return TorchEnvState(
            obs={"obs": b.policy.clone(), "critic": b.critic.clone()},
            reward=b.reward.clone(),
            terminated=b.terminated.clone(),
            truncated=b.truncated.clone(),
            info={},
            final_observation=None
            if initial
            else {"obs": b.final_policy.clone(), "critic": b.final_critic.clone()},
        )

    def close(self):
        self.backend.close()
