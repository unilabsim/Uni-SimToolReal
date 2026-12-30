"""Single-GPU specializations for the pinned SimToolReal SAPG configuration.

Rollout and clipping order follow rl_games/common/a2c_common.py from the
SimToolReal fork (Copyright 2019 Denys88, see third_party/simtoolreal_rl_games/LICENSE).
"""

from __future__ import annotations

import time

import torch
from rl_games.algos_torch import torch_ext
from rl_games.common import common_losses
from rl_games.common.a2c_common import swap_and_flatten01
from rl_games.common.algo_observer import AlgoObserver

from .learner import HORIZON, Agent


class OptimizedAgent(Agent):
    """Keep the pinned learner math, elide unused reports and bound storage lifetimes."""

    _consuming = False
    _packed = None

    def trancate_gradients_and_step(self):  # Spelling in the fork.
        """Keep parameter gradients in place. The runner has no gradient logger."""
        if self.multi_gpu:
            raise RuntimeError("Direct gradient updates require a single device")
        if self.truncate_grads:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_norm)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        # The fork copies this and an equally large zero vector to CPU per batch.
        # Only the optional, disabled gradient-similarity reporter consumes them.
        return torch.empty(0, device="cpu")

    def play_steps(self):
        """Save h/c at the only sequence boundary. The central critic has no RNN."""
        if (
            self.horizon_length != HORIZON
            or self.seq_length != HORIZON
            or self.use_action_masks
            or self.intr_reward_model is not None
            or self.num_agents != 1
            or not self.has_central_value
            or self.central_value_net.is_rnn
        ):
            raise RuntimeError("Compact rollout requires the audited SAPG configuration")
        initial = [block[0] for block in self.mb_rnn_states]
        for start, state in zip(initial, self.rnn_states, strict=True):
            start.copy_(state)

        storage = self.experience_buffer
        step_time = 0.0
        for n in range(HORIZON):
            out = self.get_action_values(self.obs, self.rnn_states)
            self.rnn_states = out["rnn_states"]
            storage.update_data("obses", n, self.obs["obs"])
            storage.update_data("dones", n, self.dones.byte())
            for key in self.update_list:
                storage.update_data(key, n, out[key])
            storage.update_data("states", n, self.obs["states"])

            start = time.perf_counter()
            self.obs, rewards, intrinsic, self.dones, infos = self.env_step(out["actions"])
            step_time += time.perf_counter() - start
            shaped = self.rewards_shaper(rewards)
            timeout = self.cast_obs(infos["time_outs"]).unsqueeze(1).float()
            shaped += self.gamma * out["values"] * timeout
            storage.update_data("rewards", n, shaped)
            storage.update_data("intr_rewards", n, self.rewards_shaper(intrinsic))
            self.record_episodes(n, rewards, shaped, infos)

        end = self.get_values(self.obs, self.rnn_states)
        data = storage.tensor_dict
        last_done, dones = self.dones.float(), data["dones"].float()
        total = data["rewards"]
        if self.intr_reward_coef is not None:
            total = total + self.intr_reward_coef[None, :, None] * data["intr_rewards"]
        advantage = self.discount_values(last_done, end, dones, data["values"], total)
        batch = storage.get_transformed_list(swap_and_flatten01, self.tensor_list)
        batch.update(
            returns=swap_and_flatten01(advantage + data["values"]),
            played_frames=self.batch_size,
            rnn_states=initial,
            step_time=step_time,
        )
        extra = dict(
            rewards=data["rewards"],
            obs=data["obses"],
            last_obs=self.obs,
            states=data["states"],
            dones=dones,
            last_dones=last_done,
            rnn_states=None,
            last_rnn_states=self.rnn_states,
            mb_intr_rewards=None,
            mb_extr_rewards=data["rewards"],
        )
        return self.validate_rollout(batch, extra)

    def init_tensors(self):
        """Defer the leader's episode meters while clearing h/c and returns immediately."""
        super().init_tensors()
        if type(self.algo_observer) is not AlgoObserver:
            raise RuntimeError("A custom episode observer requires per-step callbacks")
        shape = (HORIZON, self.num_actors - self.ignore_env_boundary)
        self.finished = torch.empty(shape, device=self.ppo_device, dtype=torch.bool)
        self.totals = torch.empty((3, *shape), device=self.ppo_device)

    def record_episodes(self, n, rewards, shaped, infos):
        self.current_rewards += rewards
        self.current_shaped_rewards += shaped
        self.current_lengths += 1
        start = self.ignore_env_boundary
        self.finished[n].copy_(self.dones[start:])
        self.totals[0, n].copy_(self.current_rewards[start:, 0])
        self.totals[1, n].copy_(self.current_shaped_rewards[start:, 0])
        self.totals[2, n].copy_(self.current_lengths[start:])
        keep = 1.0 - self.dones.float()
        for state in self.rnn_states:
            state.mul_(keep[None, :, None])
        self.current_rewards.mul_(keep[:, None])
        self.current_shaped_rewards.mul_(keep[:, None])
        self.current_lengths.mul_(keep)
        if n + 1 == HORIZON:
            self.publish_episodes()

    def publish_episodes(self):
        counts = self.finished.sum(1).tolist()
        if not sum(counts):
            return
        # Preserve the fork's per-frame averaging and order even for saturated meters.
        rows = torch.nonzero_static(self.finished, size=sum(counts))[:, 1:2]
        meters = self.game_rewards, self.game_shaped_rewards, self.game_lengths
        for frame, indices in enumerate(rows.split(counts)):
            if len(indices):
                for meter, values in zip(meters, self.totals, strict=True):
                    meter.update(values[frame, indices])

    def calc_gradients(self, batch):
        """Omit unused gradient and entropy histograms from a2c_continuous.py."""
        if (
            self.bound_loss_type != "bound"
            or self.config["expl_reward_type"] != "entropy"
            or self.expl_type != "mixed_expl_learn_param"
            or batch["rnn_masks"] is not None
        ):
            raise RuntimeError("Unexpected SAPG actor objective or padded sequences")
        obs = self._preproc_obs(batch["obs"])
        inputs = dict(
            is_train=True,
            prev_actions=batch["actions"],
            obs=obs,
            rnn_states=batch["rnn_states"],
            seq_length=self.seq_length,
            dones=batch["dones"],
        )
        with torch.autocast("cuda", enabled=self.mixed_precision):
            out = self.model(inputs)
            neglogp, value, entropy = out["prev_neglogp"], out["values"], out["entropy"]
            mu, sigma = out["mus"], out["sigmas"]
            policy = self.actor_loss_func(
                batch["old_logp_actions"], neglogp, batch["advantages"], self.ppo, self.e_clip
            )
            aux = common_losses.critic_loss(
                self.model,
                batch["old_values"],
                value,
                self.e_clip,
                batch["returns"],
                self.clip_value,
            )
            bounds = self.bound_loss(mu)
            ids = self.intr_reward_coef_embd[:: self.intr_coef_block_size, 0].reshape(-1, 1)
            which = torch.argmax(
                (obs[:, -self.intr_reward_coef_embd.shape[1]] == ids).float(), dim=0
            )
            coefficient = self.intr_reward_coef[:: self.intr_coef_block_size][which]
            # The group index is already available from the entropy bonus.
            # Avoid a full histogram or an extra model forward for the writer.
            if self.vec_env.observer is not None:
                self.vec_env.observer.minibatch(which, entropy)
            losses, _ = torch_ext.apply_masks(
                [
                    policy.unsqueeze(1),
                    aux,
                    (coefficient * entropy).unsqueeze(1),
                    bounds.unsqueeze(1),
                ],
                None,
            )
            a, c, bonus, b = losses
            loss = a + 0.5 * c * self.critic_coef - bonus + b * self.bounds_loss_coef
            self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.trancate_gradients_and_step()
        with torch.no_grad():
            kl = torch_ext.policy_kl(mu.detach(), sigma.detach(), batch["mu"], batch["sigma"], True)
        self.diagnostics.mini_batch(
            self,
            dict(
                values=batch["old_values"],
                returns=batch["returns"],
                new_neglogp=neglogp,
                old_neglogp=batch["old_logp_actions"],
                masks=None,
            ),
            self.e_clip,
            0,
        )
        stats = dict(
            on_policy_contrib=None,
            off_policy_contrib=None,
            on_policy_grads=None,
            off_policy_grads=None,
        )
        self.train_result = (
            a,
            c,
            torch_ext.apply_masks([entropy.unsqueeze(1)], None)[0][0],
            kl,
            self.last_lr,
            1.0,
            mu.detach(),
            sigma.detach(),
            b,
            stats,
        )

    def train_epoch(self):
        """Only consume private batches created inside the original train_epoch."""
        self._consuming = True
        try:
            return super().train_epoch()
        finally:
            self._packed = None
            self._consuming = False

    def augment_batch_for_mixed_expl(self, batch_dict, extras, repeat_idxs=None):
        # All further consumers read independent shared data. The fork otherwise
        # holds the unshared rollout until both optimizations finish.
        augmented = super().augment_batch_for_mixed_expl(batch_dict, extras, repeat_idxs)
        if self._consuming:
            if augmented is batch_dict or not self.has_central_value:
                raise RuntimeError("Expected independent shared samples and a central critic")
            batch_dict.clear()
            self._packed = augmented
        return augmented

    def train_central_value(self):
        result = super().train_central_value()
        if self._packed is not None:
            self.central_value_net.dataset.update_values_dict(None)
            del self._packed["states"]
            self._packed = None
        return result
