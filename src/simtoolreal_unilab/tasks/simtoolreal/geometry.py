"""Batched rotations. All internal poses use (x,y,z,w,x,y,z)."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn.functional import normalize


def rotate(q: Tensor, v: Tensor) -> Tensor:
    xyz, vec = torch.broadcast_tensors(q[..., 1:], v)
    t = 2.0 * torch.linalg.cross(xyz, vec)
    return vec + q[..., :1] * t + torch.linalg.cross(xyz, t)


def multiply(a: Tensor, b: Tensor) -> Tensor:
    u, v = a[..., 1:], b[..., 1:]
    real = a[..., :1] * b[..., :1] - (u * v).sum(-1, keepdim=True)
    return torch.cat((real, a[..., :1] * v + b[..., :1] * u + torch.linalg.cross(u, v)), dim=-1)


def perturb(q: Tensor, axis: Tensor, angle: Tensor) -> Tensor:
    half = angle.unsqueeze(-1) * 0.5
    delta = torch.cat((half.cos(), normalize(axis, dim=-1) * half.sin()), dim=-1)
    return multiply(delta, q)


def points(pose: Tensor, offsets: Tensor) -> Tensor:
    return pose[:, None, :3] + rotate(pose[:, None, 3:7], offsets)


def xyzw(q: Tensor) -> Tensor:
    return torch.cat((q[..., 1:], q[..., :1]), dim=-1)


def body_state(pos: Tensor, quat: Tensor, linear: Tensor, angular: Tensor, ipos: Tensor) -> Tensor:
    """The policy's body_state_w pairs the link pose with the COM velocity."""
    com_vel = linear + torch.linalg.cross(angular, rotate(quat, ipos))
    return torch.cat((pos, quat, com_vel, angular), dim=-1)


class Frame(NamedTuple):
    q: Tensor  # [N,29] canonical joint positions
    v: Tensor  # [N,29] canonical joint velocities
    palm: Tensor  # [N,13] wrist link, before applying the observation offset
    fingers: Tensor  # [N,5,7] distal phalanges, not the observation pad points
    obj: Tensor  # [N,13] link pose, COM velocity, angular velocity
