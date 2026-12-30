"""Real fork, full network widths and recurrence, fixed frames with forced boundaries."""

import copy
from contextlib import contextmanager

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from rl_games.algos_torch.a2c_continuous import A2CAgent
from rl_games.common.custom_utils import shuffle_batch

from simtoolreal_unilab.config import CONF_ROOT
from simtoolreal_unilab.mjwarp.environment import Batch
from simtoolreal_unilab.rlgames_sapg import condition_cuda
from simtoolreal_unilab.rlgames_sapg.condition import ConditionalAgent
from simtoolreal_unilab.rlgames_sapg.efficient import OptimizedAgent
from simtoolreal_unilab.rlgames_sapg.learner import (
    IDS,
    Adapter,
    SAPGConfig,
    build_agent,
    matmul_mode,
    parameters,
    seed_everything,
)
from simtoolreal_unilab.rlgames_sapg.runner import adam_steps
from simtoolreal_unilab.rlgames_sapg.training_state import METERS, RUNNING

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA SAPG"),
]
N, T, K = 24, 16, 4
B = N * T


class Tape:
    device = "cuda:0"

    def __init__(self):
        gen = torch.Generator(self.device).manual_seed(819)

        def random(width):
            return torch.randn(T + 1, N, width, device=self.device, generator=gen) * 0.15

        self.actor = random(140)
        self.critic = random(162)
        self.rewards = random(1)[:-1, :, 0]
        self.end = torch.zeros((T, N), device=self.device, dtype=torch.bool)
        self.end[[0, 2, 4, 4, 8, 14, 15], [1, 3, 10, 22, 12, 0, 9]] = True
        # Include simultaneous and consecutive leader resets for the return meters.
        self.end[6:10, 20:23] = True
        self.timeout = torch.zeros_like(self.end)
        self.timeout[[2, 6, 11, 15], [3, 4, 1, 15]] = True
        self.done = self.end | self.timeout
        self.batch = Batch(N, self.device)
        self.validated = 0

    def validate(self):
        self.validated += 1

    def reset(self):
        self.i = 0
        self.seen = []
        self.batch.policy.copy_(self.actor[0])
        self.batch.critic.copy_(self.critic[0])
        return self.batch

    def step(self, actions):
        i = self.i % T
        self.i += 1
        self.seen.append(actions.clone())
        b = self.batch
        b.policy.copy_(self.actor[i + 1])
        b.critic.copy_(self.critic[i + 1])
        b.reward.copy_(self.rewards[i])
        b.terminated.copy_(self.end[i])
        b.truncated.copy_(self.timeout[i])
        b.done.copy_(self.done[i])
        return b


class Direct:
    """Stock vec_env interface without borrowed buffers or the training adapter."""

    def __init__(self, tape):
        self.env = tape

    def get_env_info(self):
        return Adapter(self.env).get_env_info()

    def set_train_info(self, *_):
        pass

    def reset(self):
        self.env.i = 0
        return {"obs": self.env.actor[0], "states": self.env.critic[0]}

    def step(self, actions):
        e = self.env
        i = e.i % T
        e.i += 1
        return (
            {"obs": e.actor[i + 1], "states": e.critic[i + 1]},
            e.rewards[i],
            e.done[i].byte(),
            {"time_outs": e.timeout[i]},
        )


@contextmanager
def learner(path, cls=ConditionalAgent):
    tape = Tape()
    adapter = Direct(tape) if cls is A2CAgent else Adapter(tape)
    with initialize_config_dir(str(CONF_ROOT), version_base="1.3"):
        owner = compose("config")
    params = OmegaConf.to_container(owner.rl_games.params, resolve=True)
    cfg = SAPGConfig(N)
    if cls is A2CAgent:
        seed_everything(cfg.seed)
        agent = A2CAgent("run", parameters(params, cfg, adapter, path / "0_reference"))
        agent.init_tensors()
        agent.obs = agent.env_reset()
        agent.set_eval()
    else:
        agent = build_agent(params, cfg, adapter, path / "0_candidate")
    try:
        yield agent, tape
    finally:
        agent.writer.close()


def flat(x):
    return x.transpose(0, 1).flatten(0, 1)


def close(x, y, tol=1e-5):
    torch.testing.assert_close(x, y, atol=tol, rtol=tol)


@torch.no_grad()
def test_rollout_gae_and_all_follower_offsets(tmp_path):
    with learner(tmp_path) as (a, e):
        raw, extra = a.play_steps()
        assert e.validated == 1
        torch.testing.assert_close(raw["obses"][:, :-1], flat(e.actor[:-1]), atol=0, rtol=0)
        torch.testing.assert_close(raw["states"][:, :-1], flat(e.critic[:-1]), atol=0, rtol=0)
        assert torch.equal(raw["dones"].reshape(N, T)[:, 1:].T.bool(), e.done[:-1])
        assert raw["dones"].reshape(N, T)[:, 0].all()
        assert torch.any(raw["actions"].abs() > 1)
        close(raw["actions"].clamp(-1, 1), flat(torch.stack(e.seen)))
        normal = torch.distributions.Normal(raw["mus"], raw["sigmas"])
        close(-normal.log_prob(raw["actions"]).sum(-1), raw["neglogpacs"], 2e-5)
        pred = a.model(
            dict(
                obs=raw["obses"],
                is_train=True,
                prev_actions=raw["actions"],
                seq_length=T,
                rnn_states=raw["rnn_states"],
                dones=raw["dones"],
            )
        )
        for key in ("mus", "sigmas"):
            close(pred[key], raw[key], 1e-4)
        for tail, sequence in zip(extra["last_rnn_states"], pred["rnn_states"], strict=True):
            close(tail, sequence * (~e.done[-1])[None, :, None], 1e-4)
        assert extra["rnn_states"] is None

        values = a.get_values({"states": raw["states"]}, None)
        close(values, raw["values"])
        v = raw["values"].view(N, T, 1).transpose(0, 1)
        final = a.get_values(a.obs, None)
        reward = e.rewards[..., None] * 0.01 + 0.99 * e.timeout[..., None] * v
        close(reward, extra["rewards"])
        keep = (~e.done)[..., None]
        td0 = reward + 0.99 * keep * torch.cat((v[1:], final[None]))
        gae = torch.empty_like(v)
        carry = 0.0
        for t in reversed(range(T)):
            carry = td0[t] - v[t] + 0.99 * 0.95 * keep[t] * carry
            gae[t] = carry
        close(raw["returns"], flat(gae + v))
        expected_ids = torch.tensor(IDS, device=e.device).repeat_interleave(K)
        for shift in range(1, 6):
            mix = a.augment_batch_for_mixed_expl(raw, extra, [0, shift])
            start = (shift - 1) * K
            src = slice(start * T, (start + K) * T)
            assert mix["off_policy_mask"].sum() == K * T and mix["off_policy_mask"][B:].all()
            for key in ("actions", "neglogpacs", "mus", "sigmas", "dones"):
                assert torch.equal(mix[key][:B], raw[key])
                assert torch.equal(mix[key][B:], raw[key][src])
            for key in ("obses", "states"):
                assert torch.equal(mix[key][B:, :-1], raw[key][src, :-1])
                assert torch.all(mix[key][B:, -1] == 0)
                assert torch.equal(raw[key][:, -1], expected_ids.repeat_interleave(T))
            for new, old in zip(mix["rnn_states"], raw["rnn_states"], strict=True):
                assert torch.equal(new[:, N:], old[:, start : start + K])
            close(mix["values"][B:], flat(v)[src])
            close(mix["returns"][B:], flat(td0)[src])
            assert torch.equal(a.obs["obs"][:, -1], expected_ids)
            assert torch.equal(a.obs["states"][:, -1], expected_ids)
            leader = a.get_values({"states": mix["states"][B:]}, None)
            assert (leader - mix["values"][B:]).abs().max() > 1e-5


def test_three_consecutive_epochs_against_unmodified_agent(tmp_path, monkeypatch):
    from collections import Counter

    vjps = Counter()
    cuda_vjp = condition_cuda.backward

    def counted(ids, dy):
        vjps[tuple(dy.shape)] += 1
        return cuda_vjp(ids, dy)

    monkeypatch.setattr(condition_cuda, "backward", counted)
    with (
        matmul_mode(),
        learner(tmp_path, A2CAgent) as (oracle, _),
        learner(tmp_path) as (impl, tape),
    ):
        original_central = oracle.train_central_value
        logged = []

        def record_critic_loss():
            value = original_central()
            logged.append(value)
            return value

        monkeypatch.setattr(oracle, "train_central_value", record_critic_loss)
        for epoch in range(3):
            reports = []
            for a in (oracle, impl):
                seed_everything(123 + epoch)
                a.update_epoch()
                result = a.train_epoch()
                a.frame += a.curr_frames
                assert len(a.dataset) == len(a.central_value_net.dataset) == 4
                assert [len(a.dataset[j]["returns"]) for j in range(4)] == [96, 96, 96, 160]
                reports.append([torch.stack(x).detach() for x in result[4:9]])
                del result
            assert vjps == Counter({(96, 32): 12, (160, 32): 4, (96, 29): 6, (160, 29): 2})
            vjps.clear()
            assert tape.validated == epoch + 1
            assert impl.central_loss == logged[-1]
            if isinstance(impl, OptimizedAgent):
                assert impl._packed is None
                assert impl.central_value_net.dataset.values_dict is None
            close(reports[0], reports[1], 0)
            for ref, actual in ((oracle, impl), (oracle.central_value_net, impl.central_value_net)):
                assert list(dict(ref.model.named_parameters())) == list(
                    dict(actual.model.named_parameters())
                )
                assert all(type(p) is torch.nn.Parameter for p in actual.model.parameters())
                close(ref.model.state_dict(), actual.model.state_dict(), 0)
                close(ref.optimizer.state_dict(), actual.optimizer.state_dict(), 0)
                assert adam_steps(actual) == adam_steps(ref)
                assert adam_steps(actual) == 8 * (epoch + 1)
                for p, q in zip(ref.model.parameters(), actual.model.parameters(), strict=True):
                    close(p.grad, q.grad, 0)
            assert oracle.last_lr == impl.last_lr
            assert oracle.scaler.state_dict() == impl.scaler.state_dict()
            for key in RUNNING:
                close(getattr(oracle, key), getattr(impl, key), 0)
            for key in METERS:
                a, b = getattr(oracle, key), getattr(impl, key)
                close(a.state_dict(), b.state_dict(), 0)
                assert a.current_size == b.current_size
            close(oracle.obs, impl.obs, 0)
            close(oracle.rnn_states, impl.rnn_states, 0)


def clipped_v(pred, batch, radius):
    old, target = batch["old_values"], batch["returns"]
    clipped = old + (pred - old).clamp(-radius, radius)
    return torch.maximum((pred - target).square(), (clipped - target).square()).mean()


def compare_first_step(actual, reference, loss):
    loss.backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
    assert adam_steps(actual) == 1
    for current, initial in zip(actual.model.parameters(), reference.parameters(), strict=True):
        grad = initial.grad
        close(current.grad, grad, 2e-6)
        moment = actual.optimizer.state[current]
        close(moment["exp_avg"], grad * 0.1, 2e-7)
        close(moment["exp_avg_sq"], grad.square() * 0.001, 1e-9)
        # Closed form for the first bias-corrected Adam update, zero decay.
        close(current.detach(), initial.detach() - 1e-4 * grad / (grad.abs() + 1e-8), 2e-6)


def test_independent_losses_gradients_and_first_adam_step(tmp_path):
    with learner(tmp_path) as (a, _):
        with torch.no_grad():
            a.model.a2c_network.mu.bias[0] = 1.35
            raw, extra = a.play_steps()
            combined = a.augment_batch_for_mixed_expl(raw, extra, [0, 4])
            batch = shuffle_batch(combined, T)
            advantage = (batch["returns"] - batch["values"]).squeeze(1)
            a.set_train()
            a.prepare_dataset(batch)
            close(
                a.dataset.values_dict["advantages"],
                (advantage - advantage.mean()) / (advantage.std() + 1e-8),
            )
        cv = a.central_value_net
        central_data = cv.dataset[3]
        critic = copy.deepcopy(cv.model)
        critic.train()
        value = critic(
            dict(
                obs=central_data["obs"],
                seq_length=T,
                dones=central_data["dones"],
                actions=central_data["actions"],
            )
        )["values"]
        critic_loss = clipped_v(value, central_data, 0.2)
        assert cv.train_critic(central_data) == pytest.approx(critic_loss.detach().item(), abs=1e-6)
        compare_first_step(cv, critic, critic_loss)
        data = a.dataset[3]
        assert data["off_policy_mask"].any()
        actor = copy.deepcopy(a.model)
        pred = actor(
            dict(
                obs=data["obs"],
                is_train=True,
                prev_actions=data["actions"],
                seq_length=T,
                rnn_states=data["rnn_states"],
                dones=data["dones"],
            )
        )
        mean, std = pred["mus"], pred["sigmas"]
        normal = torch.distributions.Normal(mean, std)
        ratio = torch.exp(data["old_logp_actions"] - pred["prev_neglogp"])
        independent = torch.exp(data["old_logp_actions"] + normal.log_prob(data["actions"]).sum(-1))
        close(ratio, independent, 3e-5)
        assert (ratio[data["off_policy_mask"]] - 1).abs().max() > 1e-4
        adv = data["advantages"]
        policy = -torch.minimum(ratio * adv, ratio.clamp(0.9, 1.1) * adv).mean()
        aux = clipped_v(pred["values"], data, 0.1)
        entropy = normal.entropy().sum(-1)
        coefficient = data["obs"][:, -1] * 0.001 / 50
        bounds = (mean.abs() - 1.1).clamp_min(0).square().sum(-1).mean()
        assert bounds > 0 and (ratio - 1).abs().max() > 0.1
        loss = policy + 2 * aux - (entropy * coefficient).mean() + 1e-4 * bounds
        kl = (
            (
                (data["sigma"] / std + 1e-5).log()
                + (std.square() + (data["mu"] - mean).square())
                / (2 * (data["sigma"].square() + 1e-5))
                - 0.5
            )
            .sum(-1)
            .mean()
        )
        result = a.train_actor_critic(data)
        for index, expected in ((0, policy), (1, aux), (2, entropy.mean()), (3, kl), (8, bounds)):
            close(result[index], expected)
        compare_first_step(a, actor, loss)
