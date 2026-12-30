"""Explicit draw buffers and single-write delay histories for control-rate randomization."""

from __future__ import annotations

import torch
from torch import Tensor


class Draws:
    """Refresh exactly once per control frame, even if the manager queries observations twice.

    Separate GPU generator from the policy sampler. The fixed-width layout keeps one
    row's reset from consuming a different number of random values for another row.
    """

    def __init__(self, n: int, device: torch.device, seed: int):
        self.generator = torch.Generator(device).manual_seed(seed)
        self.uniform = torch.zeros((n, 7), device=device)
        self.normal = torch.zeros((n, 45), device=device)
        self.delay = torch.zeros((n, 2), dtype=torch.long, device=device)
        self.object_delay = torch.zeros(n, dtype=torch.long, device=device)
        self.reset_uniform = torch.zeros((n, 67), device=device)
        self.reset_normal = torch.zeros((n, 8), device=device)
        # Named views of immutable input during the frame.
        self.fire, self.goal_xyz, self.goal_angle, self.noise_angle = self.uniform.split(
            (2, 3, 1, 1), 1
        )
        self.wrench, self.goal_quat, self.noise_xyz, self.noise_axis, self.speed = (
            self.normal.split((6, 4, 3, 3, 29), 1)
        )
        (
            self.position,
            self.velocity,
            self.table,
            self.object_xyz,
            self.first_goal,
            self.probability,
        ) = self.reset_uniform.split((29, 29, 1, 3, 3, 2), 1)
        self.object_quat, self.first_quat = self.reset_normal.chunk(2, 1)

    def sample(self):
        for x in (self.uniform, self.reset_uniform):
            x.uniform_(generator=self.generator)
        for x in (self.normal, self.reset_normal):
            x.normal_(generator=self.generator)
        self.delay.random_(0, 3, generator=self.generator)
        self.object_delay.random_(0, 10, generator=self.generator)


class History:
    """A delay of zero is the current sample. Reset rows are filled from that same sample."""

    def __init__(self, rows: Tensor, length: int, width: int):
        self.rows = rows
        self.queue = torch.zeros((len(rows), length, width), device=rows.device)
        self.pending = torch.zeros((len(rows), width), device=rows.device)

    def preview(self, sample: Tensor, delay: Tensor, first: Tensor) -> Tensor:
        self.pending.copy_(sample)
        previous = self.queue[self.rows, delay - 1]
        return torch.where((first | (delay == 0))[:, None], sample, previous)

    def commit(self, first: Tensor):
        history = torch.roll(self.queue, 1, dims=1)
        history[:, 0].copy_(self.pending)
        self.queue.copy_(torch.where(first[:, None, None], self.pending[:, None, :], history))

    def clear(self, mask: Tensor):
        self.queue.masked_fill_(mask[:, None, None], 0.0)
