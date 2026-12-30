"""Load native rank-zero weights and the complete, validated update snapshot."""

from __future__ import annotations

from pathlib import Path

import torch

FORMAT = "simtoolreal-mjwarp-e-1"
CENTRAL = "assymetric_vf_nets"  # spelling in the vendored learner


def read_local(path: Path):
    payload = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    data = payload.get("training_state") if isinstance(payload, dict) else None
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError("Resume requires a complete MJWarp update. Use weights mode for a policy.")
    data["weights"] = payload[0]
    return data


def initialize(runner, path: Path):
    """Weights and normalizers only. Start with fresh Adam, environment and RNN state."""
    if runner.agent.epoch_num or not runner.ready:
        raise RuntimeError("Weight initialization requires a fresh runner")
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)[0]
    runner.ready = False
    runner.agent.model.load_state_dict(state["model"], strict=True)
    runner.agent.central_value_net.load_state_dict(state[CENTRAL], strict=True)
    runner.ready = True
