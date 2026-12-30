"""Validated, atomic update-boundary checkpoints for a single CUDA device.

UniLab's training state contains its counter only. Keep the MJWarp integration
state, manager outputs, task histories and the complete learner side separately.
"""

from __future__ import annotations

import math
import os
import random
import tempfile
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
import warp as wp

from ..mjwarp.catalog import TABLE
from ..mjwarp.physics import epa_workspace
from .learner import HORIZON, IDS
from .weights import CENTRAL, FORMAT, read_local

INTEGRATION = (
    "time",
    "qpos",
    "qvel",
    "act",
    "history",
    "plastic",
    "qacc_warmstart",
    "ctrl",
    "qfrc_applied",
    "xfrc_applied",
    "eq_active",
    "mocap_pos",
    "mocap_quat",
    "qacc",
    "act_dot",
    "userdata",
    "tree_asleep",
)
METERS = ("game_rewards", "game_shaped_rewards", "game_lengths")
RUNNING = ("dones", "current_rewards", "current_shaped_rewards", "current_lengths")
CLOCK = ("frame", "tolerance", "last")


def _views(group):
    data = group.env.backend.mjwarp_native_handles().device_data
    return {
        name: wp.to_torch(getattr(data, name)) for name in INTEGRATION if getattr(data, name).size
    }


def _buffers(group):
    return {
        f.name: getattr(group.buf, f.name)
        for f in fields(group.buf)
        if isinstance(getattr(group.buf, f.name), torch.Tensor)
    }


def _copy(dst, src):
    if dst.keys() != src.keys():
        raise ValueError(f"State fields changed: {dst.keys() ^ src.keys()}")
    for key, d in dst.items():
        s = src[key]
        if d.shape != s.shape or d.dtype != s.dtype:
            raise ValueError(f"Invalid checkpoint shape or dtype: {key}")
        d.copy_(s)


def _group_state(g):
    return dict(
        rows=g.rows,
        task=g.task.state_dict(),
        physics=_views(g),
        outputs=_buffers(g),
        manager=g.env.export_training_state(),
        lengths=g.env.episode_length_buf,
        forces=g.forces,
    )


def _restore_group(g, data):
    if not torch.equal(data["rows"], g.rows.cpu()):
        raise ValueError("Physical row identity changed")
    state = data["physics"]
    sim = g.env.backend
    # Use a reset transaction to restore the table's host cache as well as the
    # device pose. The transaction refreshes derived state but clears warmstart.
    tx = sim.bind_packed_reset()
    device = g.rows.device
    rows = g.task.rows
    pose = torch.cat((state["mocap_pos"][:, 0], state["mocap_quat"][:, 0]), 1)
    tx.write_mocap_pose(TABLE, rows, pose.to(device))
    with epa_workspace(g.model, g.width, required=False):
        tx.commit_state(rows, state["qpos"].to(device), state["qvel"].to(device))
    sim.flush_tensor_validation()
    _copy(_views(g), state)
    _copy(_buffers(g), data["outputs"])
    g.task.load_state_dict(data["task"])
    g.forces.copy_(data["forces"])
    g.env.import_training_state(data["manager"])
    g.env.set_episode_length_buf(data["lengths"].to(device))
    _copy(g.env.get_observations(), {"obs": g.buf.obs_actor, "critic": g.buf.obs_critic})
    g.env.reward_buf.copy_(g.buf.reward)


def _rng():
    alg, keys, pos, cached, value = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(alg, torch.from_numpy(keys.astype(np.int64)), pos, cached, value),
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(),
    )


def _set_rng(rng):
    alg, keys, pos, cached, value = rng["numpy"]
    np.random.set_state((alg, keys.numpy().astype(np.uint32), pos, cached, value))
    random.setstate(rng["python"])
    torch.set_rng_state(rng["cpu"])
    torch.cuda.set_rng_state(rng["cuda"])


def capture(runner):
    a = runner.agent
    c = a.central_value_net
    env = runner.env
    if (
        not runner.ready
        or runner.adapter.index
        or a.frame != a.epoch_num * a.batch_size
        or int(env.clock.frame) != a.epoch_num * HORIZON
    ):
        raise RuntimeError("Only completed, validated update boundaries can be saved")
    env.validate()
    return dict(
        format=FORMAT,
        meta=runner.metadata(),
        ids=torch.as_tensor(env.ids),
        best_reward=runner.best_reward,
        statistics=runner.observer.stats.state_dict(),
        actor_optimizer=a.optimizer.state_dict(),
        central_optimizer=c.optimizer.state_dict(),
        scaler=a.scaler.state_dict(),
        actor_lr=float(a.last_lr),
        central_lr=float(c.lr),
        entropy=float(a.entropy_coef),
        epoch=int(a.epoch_num),
        frame=int(a.frame),
        central_epoch=int(c.epoch_num),
        central_frame=int(c.frame),
        running={k: getattr(a, k) for k in RUNNING},
        meters={k: getattr(a, k).state_dict() for k in METERS},
        h_c=list(a.rnn_states),
        obs=a.obs,
        clock={k: getattr(env.clock, k) for k in CLOCK},
        groups={g.bucket.name: _group_state(g) for g in env.groups},
        rng=_rng(),
    )


def save(runner, path: Path, *, policy_only=False):
    """Keep the vendor player ABI at rank zero and the simulation state separately."""
    if not runner.ready or runner.adapter.index:
        raise RuntimeError("Cannot save a partial update")
    agent = runner.agent
    data = {
        0: {
            "model": agent.model.state_dict(),
            CENTRAL: agent.central_value_net.state_dict(),
            "epoch": int(agent.epoch_num),
            "frame": int(agent.frame),
            "env_state": None,
        }
    }
    if not policy_only:
        data["training_state"] = capture(runner)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".saving-", delete=False)
    try:
        with tmp:
            torch.save(data, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _audit_adam(saved, optimizer, epoch, lr):
    """Validate counters and moments on the CPU before load_state_dict can cast them."""
    groups = saved["param_groups"]
    if len(groups) != 1 or not math.isfinite(lr) or lr <= 0 or groups[0]["lr"] != lr:
        raise ValueError("Inconsistent optimizer learning rate")
    ids = groups[0]["params"]
    params = optimizer.param_groups[0]["params"]
    states = saved["state"]
    if ids != list(range(len(params))) or set(states) != (set(ids) if epoch else set()):
        raise ValueError("Missing or misordered Adam state")
    if epoch == 0:
        return
    steps = {float(s["step"]) for s in states.values()}
    if len(steps) != 1:
        raise ValueError("Inconsistent Adam step counts")
    step = steps.pop()
    if step != epoch * 8:
        raise ValueError("Adam step outside the completed update range")
    for key, p in zip(ids, params, strict=True):
        for name in ("exp_avg", "exp_avg_sq"):
            moment = states[key][name]
            if (
                moment.shape != p.shape
                or moment.dtype != p.dtype
                or not torch.isfinite(moment).all()
            ):
                raise ValueError(f"Invalid Adam {name} for parameter {key}")


def _audit_boundary(data):
    """Validate the clocks, exploration identities and recurrent resets of a saved update."""
    config = data["meta"]["learner"]
    n = config["num_envs"]
    epoch = data["epoch"]
    if (
        type(epoch) is not int
        or epoch < 0
        or data["central_epoch"] != epoch
        or data["frame"] != epoch * n * HORIZON
        or data["central_frame"] != data["frame"]
        or data["clock"]["frame"].item() != epoch * HORIZON
    ):
        raise ValueError("Inconsistent checkpoint clocks")
    expected = torch.tensor(IDS).repeat_interleave(n // len(IDS))
    for obs in data["obs"].values():
        if not torch.equal(obs[:, -1], expected):
            raise ValueError("Incorrect SAPG exploration group in saved observations")
    done = data["running"]["dones"]
    if done.shape != (n,) or not ((done == 0) | (done == 1)).all():
        raise ValueError("Invalid saved episode boundary mask")
    for state in data["h_c"]:
        if not torch.isfinite(state).all() or state[:, done.bool()].count_nonzero():
            raise ValueError("Invalid recurrent state at an episode boundary")
    if data["scaler"] or config["precision"] != "fp32":
        raise ValueError("Expected an FP32 checkpoint")
    if (data["weights"]["epoch"], data["weights"]["frame"]) != (epoch, data["frame"]):
        raise ValueError("Rank-zero policy and training state clocks disagree")


@torch.no_grad()
def restore(runner, path: Path):
    data = read_local(path)
    env = runner.env
    if not runner.ready or runner.adapter.index:
        raise RuntimeError("A valid initialized runner is required for restore")
    if runner.metadata() != data["meta"] or not torch.equal(torch.as_tensor(env.ids), data["ids"]):
        raise ValueError(
            "Restore requires the same learner, runtime, asset set and logical world assignment"
        )
    a = runner.agent
    c = a.central_value_net
    _audit_boundary(data)
    _audit_adam(
        data["actor_optimizer"],
        a.optimizer,
        data["epoch"],
        data["actor_lr"],
    )
    _audit_adam(data["central_optimizer"], c.optimizer, data["epoch"], data["central_lr"])
    runner.ready = False
    runner.best_reward = data["best_reward"]
    runner.observer.stats.load_state_dict(data["statistics"])
    a.model.load_state_dict(data["weights"]["model"], strict=True)
    c.load_state_dict(data["weights"][CENTRAL], strict=True)
    a.optimizer.load_state_dict(data["actor_optimizer"])
    c.optimizer.load_state_dict(data["central_optimizer"])
    a.scaler.load_state_dict(data["scaler"])
    a.epoch_num, a.frame = data["epoch"], data["frame"]
    c.epoch_num, c.frame = data["central_epoch"], data["central_frame"]
    a.last_lr, c.lr = data["actor_lr"], data["central_lr"]
    a.entropy_coef = data["entropy"]
    _copy({k: getattr(a, k) for k in RUNNING}, data["running"])
    for k in METERS:
        getattr(a, k).load_state_dict(data["meters"][k])
    _copy(dict(enumerate(a.rnn_states)), dict(enumerate(data["h_c"])))
    _copy(a.obs, data["obs"])
    _copy({k: getattr(env.clock, k) for k in CLOCK}, data["clock"])
    for g in env.groups:
        _restore_group(g, data["groups"][g.bucket.name])
        env.batch.gather(g)
    if (
        a.frame != a.epoch_num * a.batch_size
        or c.epoch_num != a.epoch_num
        or int(env.clock.frame) != a.epoch_num * HORIZON
        or any(not torch.equal(a.obs[k][:, :-1], v) for k, v in env.batch.observations().items())
    ):
        raise ValueError("Checkpoint observation or update counters are inconsistent")
    a.set_eval()
    env.validate()
    _set_rng(data["rng"])
    runner.ready = True
