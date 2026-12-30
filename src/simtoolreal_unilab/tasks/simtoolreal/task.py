"""Control-step semantics of the SimToolReal SAPG entry point.

No scene or learner imports. Injectable GPU draws and frame tensors make each
transition independently replayable. All mutation occurs at named step boundaries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn.functional import normalize

from .config import FINGERTIP_OFFSET, KEYPOINT_CORNERS, PALM_CENTER_OFFSET
from .geometry import Frame, perturb, points, rotate, xyzw
from .randomization import Draws, History

# The teacher uses the rounded reference timestep for target increments and
# its 601-control timeout. Physics itself uses exactly two 1/120 s substeps.
CONTROL_INTERVAL = 0.00833333333 * 2
TRAIN_TIMEOUT = math.ceil(10.0 / CONTROL_INTERVAL)
EVAL_TIMEOUT = 600
CORNERS = KEYPOINT_CORNERS
REWARD_NAMES = (
    "lifting_rew",
    "lift_bonus_rew",
    "fingertip_delta_rew",
    "keypoint_rew",
    "kuka_actions_penalty",
    "hand_actions_penalty",
    "bonus_rew",
)
REASON_NAMES = ("fall", "max_successes", "hand_far", "timeout")


@dataclass(frozen=True)
class TaskSpec:
    evaluation: bool = False
    start: tuple[float, ...] | None = None
    goals: tuple[tuple[float, ...], ...] = ()
    fixed_goal: tuple[float, ...] | None = None
    goal_sampling: str = "delta"
    consecutive: bool = False

    def __post_init__(self):
        if self.goal_sampling not in {"absolute", "delta"}:
            raise ValueError("Unknown goal sampling mode")
        if self.evaluation and (self.start is None or not self.goals):
            raise ValueError("Evaluation requires a fixed start pose and trajectory")
        for pose in (self.start, self.fixed_goal, *self.goals):
            if pose is not None and (
                len(pose) != 7
                or not all(map(math.isfinite, pose))
                or abs(math.hypot(*pose[3:]) - 1) > 1e-4
            ):
                raise ValueError("Expected finite XYZ + unit quaternion wxyz")

    @classmethod
    def dex(cls, entry: dict, z_offset: float = 0.03, downsample: int = 1):
        if downsample <= 0:
            raise ValueError("downsample must be positive")
        start = list(entry["start"])
        start[2] += z_offset
        return cls(True, tuple(start), tuple(map(tuple, entry["goals"][::downsample])))

    @property
    def timeout(self):
        return EVAL_TIMEOUT if self.evaluation else TRAIN_TIMEOUT


class Curriculum:
    """A single decision based on *all* logical environments, before any bucket advances."""

    def __init__(self, device, evaluation=False):
        self.evaluation = evaluation
        self.frame = torch.zeros((), dtype=torch.long, device=device)
        self.last = torch.zeros_like(self.frame)
        self.tolerance = torch.tensor(
            0.01 if evaluation else 0.075, device=device, dtype=torch.float64
        )

    def advance(self, previous: Tensor):
        self.frame.add_(1)
        if not self.evaluation:
            eligible = (self.frame - self.last >= 3000) & (previous.sum() >= 3 * previous.numel())
            self.tolerance.copy_(
                torch.where(eligible, (self.tolerance * 0.9).clamp(0.01, 0.075), self.tolerance)
            )
            self.last.copy_(torch.where(eligible, self.frame, self.last))


class ResetValues(NamedTuple):
    joint_pos: Tensor
    joint_vel: Tensor
    object_state: Tensor
    table_pose: Tensor


class ToolTask:
    """State of a batch in a single physical layout. All joints are in policy order."""

    def __init__(
        self, robot: dict, tools: list[dict], spec: TaskSpec, device: str | torch.device, seed: int
    ):
        self.spec = spec
        self.device = torch.device(device)
        self.n = n = len(tools)

        def constant(x):
            return torch.as_tensor(x, device=self.device, dtype=torch.float32)

        self.lower, self.upper = constant(
            [robot["properties"][name]["range"] for name in robot["joints"]]
        ).unbind(1)
        self.home = constant(robot["home"]).clone()
        if spec.evaluation:
            self.home[1] -= math.radians(10)
            self.home[3] += math.radians(10)
        self.scale = constant([s["scale"] for s in tools])
        self.mass = constant([s["mass"] for s in tools])
        self.com = constant([s["com"] for s in tools])
        self.wrist_com = constant([0, 0, 0])
        self.palm_offset = constant(PALM_CENTER_OFFSET)
        self.finger_offset = constant(FINGERTIP_OFFSET)
        corners = constant(CORNERS)[None]
        self.fixed_offsets = corners * (0.75 * constant([0.141, 0.03025, 0.0271]))
        self.offsets = corners * (self.scale * 0.04 * 1.5 * 0.5)[:, None]
        self.goal_min = constant([-0.35, -0.2, 0.6])
        self.goal_max = constant([0.35, 0.2, 0.95])
        self.object_noise = constant([0.1, 0.1, 0.02])
        self.start = constant(spec.start).expand(n, -1) if spec.start else None
        self.goals = constant(spec.goals) if spec.goals else None
        self.fixed = constant(spec.fixed_goal).expand(n, -1) if spec.fixed_goal else None
        self.max_successes = len(spec.goals) if spec.evaluation else 50
        self.required = 1 if spec.evaluation else 10
        self.rows = torch.arange(n, device=device)
        self.draw = Draws(n, self.device, seed)
        self.action_history = History(self.rows, 3, 29)
        self.object_history = History(self.rows, 10, 13)
        self.policy_history = History(self.rows, 3, 140)
        self._state = {}

        def storage(name, *shape, dtype=torch.float32):
            result = torch.zeros((n, *shape), dtype=dtype, device=device)
            self._state[name] = result
            return result

        self.targets = storage("targets", 29)
        self.goal = storage("goal", 7)
        self.initial_z = storage("initial_z")
        self.table_z = storage("table_z")
        self.prob = storage("probability", 2)
        self.lifted = storage("lifted", dtype=torch.bool)
        self.progress = storage("progress", dtype=torch.long)
        self.near_steps = storage("near_steps", dtype=torch.long)
        self.successes = storage("successes", dtype=torch.long)
        self.previous = storage("previous", dtype=torch.long)
        self.best_key = storage("best_key").fill_(-1)
        self.best_fingers = storage("best_fingers", 5).fill_(-1)
        self.reward = storage("reward")
        self.wrench = storage("wrench", 6)
        self.reward_terms = storage("reward_terms", 7)
        self.reasons = storage("reasons", 4, dtype=torch.bool)
        self.hit = storage("hit", dtype=torch.bool)
        self.distance = storage("distance")
        self.terminated = storage("terminated", dtype=torch.bool)
        self.truncated = storage("truncated", dtype=torch.bool)
        for k in ("action", "object", "policy"):
            self._state[k + "_history"] = getattr(self, k + "_history").queue

    @property
    def first(self):
        return (self.progress == 0) & (self.successes == 0)

    def sample(self):
        if not self.spec.evaluation:
            self.draw.sample()

    def _goal(self, absolute: bool):
        if self.fixed is not None:
            return self.fixed
        if self.goals is not None:
            if absolute:
                return self.goals[0].expand(self.n, -1)
            return self.goals[self.successes.clamp(max=len(self.goals) - 1)]
        r = self.draw
        if absolute or self.spec.goal_sampling == "absolute":
            u, quat = (r.first_goal, r.first_quat) if absolute else (r.goal_xyz, r.goal_quat)
            pos = self.goal_min + (self.goal_max - self.goal_min) * u
            return torch.cat((pos, normalize(quat, dim=-1)), -1)
        pos = (self.goal[:, :3] + (r.goal_xyz * 2.0 - 1.0) * 0.1).clamp(
            self.goal_min, self.goal_max
        )
        rot = perturb(
            self.goal[:, 3:], r.goal_quat[:, :3], (r.goal_angle[:, 0] * 2.0 - 1.0) * math.pi / 2
        )
        return torch.cat((pos, rot), -1)

    def reset(self, mask: Tensor) -> ResetValues:
        """Only selected logical rows change. The previous reward survives into the critic."""
        r = self.draw
        if self.spec.evaluation:
            joint = self.home.expand(self.n, -1)
            speed = torch.zeros_like(joint)
            z = torch.full_like(self.table_z, 0.38)
            probability = torch.full_like(self.prob, 1e-4)
        else:
            target = self.lower + (self.upper - self.lower) * r.position
            joint = torch.lerp(self.home, target, 0.1).clamp(self.lower, self.upper)
            speed = r.velocity - 0.5
            z = 0.38 + (r.table[:, 0] * 2.0 - 1.0) * 0.01
            probability = torch.exp(math.log(0.001) + math.log(100.0) * r.probability)
        self.table_z.copy_(torch.where(mask, z, self.table_z))
        table = joint.new_zeros((self.n, 7))
        table[:, 2] = z
        table[:, 3] = 1
        obj = joint.new_zeros((self.n, 13))
        if self.start is None:
            obj[:, :3] = (r.object_xyz * 2.0 - 1.0) * self.object_noise
            obj[:, 2] = z + 0.25 + obj[:, 2]
            obj[:, 3:7] = normalize(r.object_quat, dim=-1)
        else:
            obj[:, :7] = self.start
        self.targets.copy_(torch.where(mask[:, None], joint, self.targets))
        self.goal.copy_(torch.where(mask[:, None], self._goal(True), self.goal))
        self.prob.copy_(torch.where(mask[:, None], probability, self.prob))
        self.initial_z.copy_(torch.where(mask, obj[:, 2], self.initial_z))
        self.previous.copy_(torch.where(mask, self.successes, self.previous))
        self.successes.masked_fill_(mask, 0)
        self.progress.masked_fill_(mask, 0)
        self.near_steps.masked_fill_(mask, 0)
        self.lifted.masked_fill_(mask, False)
        self.best_key.masked_fill_(mask, -1)
        self.best_fingers.masked_fill_(mask[:, None], -1)
        self.wrench.masked_fill_(mask[:, None], 0.0)
        for history in (self.action_history, self.object_history, self.policy_history):
            history.clear(mask)
        return ResetValues(joint, speed, obj, table)

    def control(self, actions: Tensor):
        a = actions.clamp(-1.0, 1.0)
        if not self.spec.evaluation:
            first = self.first
            a = self.action_history.preview(a, self.draw.delay[:, 0], first)
            self.action_history.commit(first)
        old = self.targets
        lo, hi = self.lower, self.upper
        arm = (old[:, :7] + 1.5 * CONTROL_INTERVAL * a[:, :7]).clamp(lo[:7], hi[:7])
        hand = lo[7:] + 0.5 * (a[:, 7:] + 1.0) * (hi[7:] - lo[7:])
        old.copy_((0.1 * torch.cat((arm, hand), dim=1) + 0.9 * old).clamp(lo, hi))
        if not self.spec.evaluation:
            # Independent force and torque fires, both gated by the previous lifted state.
            fired = (self.draw.fire < self.prob) & self.lifted[:, None]
            scaled = self.draw.wrench * self.mass[:, None]
            self.wrench[:, :3].copy_(scaled[:, :3] * 20.0 * fired[:, :1])
            self.wrench[:, 3:].copy_(scaled[:, 3:] * 2.0 * fired[:, 1:])
        return self.targets, self.wrench

    def transition(self, f: Frame, tolerance: Tensor):
        """Advance exactly once after both physics substeps, before any autoreset."""
        self.progress.add_(1)
        hand = torch.linalg.vector_norm(f.fingers[:, :, :3] - f.obj[:, None, :3], dim=-1)
        difference = points(f.obj, self.fixed_offsets) - points(self.goal, self.fixed_offsets)
        distance = torch.linalg.vector_norm(difference, dim=-1).amax(-1)
        self.distance.copy_(distance)
        self.best_key.copy_(torch.where(self.best_key < 0, distance, self.best_key))
        self.best_fingers.copy_(torch.where(self.best_fingers < 0, hand, self.best_fingers))
        near = distance <= tolerance * 1.5
        self.near_steps.add_(near.long())
        if self.spec.consecutive:
            self.near_steps.mul_(near.long())
        hit = self.hit
        hit.copy_(self.near_steps >= self.required)
        self.successes.add_(hit.long())
        # Original hook order: clear distance trackers and change the command now.
        # This step's reward still uses the geometry just computed for the old goal.
        self.best_key.masked_fill_(hit, -1.0)
        self.best_fingers.masked_fill_(hit[:, None], -1.0)
        self.near_steps.masked_fill_(hit, 0)
        self.progress.masked_fill_(hit, 0)
        self.goal.copy_(torch.where(hit[:, None], self._goal(False), self.goal))
        fall = f.obj[:, 2] < 0.1
        complete = self.successes >= self.max_successes
        far = hand.amax(-1) > 1.5
        self.terminated.copy_(fall | complete | far)
        self.truncated.copy_(self.progress >= self.spec.timeout)
        self.reasons.copy_(torch.stack((fall, complete, far, self.truncated), -1))
        z = 0.05 + f.obj[:, 2] - self.initial_z
        crossed = (z > 0.15) & ~self.lifted
        self.lifted.logical_or_(crossed)
        lifting = z.clamp(0, 0.5) * (~self.lifted).float() * 20.0
        bonus = crossed.float() * 300.0
        approach = (self.best_fingers - hand).clamp(0, 10).sum(-1) * (~self.lifted).float() * 50.0
        progress = (self.best_key - distance).clamp(0, 100) * self.lifted.float() * 200.0
        self.best_key.copy_(torch.minimum(self.best_key, distance))
        self.best_fingers.copy_(torch.minimum(self.best_fingers, hand))
        arm = -0.03 * f.v[:, :7].abs().sum(-1)
        fingers = -0.003 * f.v[:, 7:].abs().sum(-1)
        reach = (
            1000.0 * hit.float()
            if self.spec.consecutive
            else near.float() * (1000.0 / self.required)
        )
        self.reward_terms.copy_(
            torch.stack((lifting, bonus, approach, progress, arm, fingers, reach), 1)
        )
        self.reward.copy_(lifting + bonus + approach + progress + arm + fingers + reach)
        return self.terminated, self.truncated

    def observe(self, f: Frame) -> tuple[Tensor, Tensor]:
        """Preview observations. May be called before and after reset using the same draw."""
        first = self.first
        q = 2.0 * (f.q - self.lower) / (self.upper - self.lower) - 1.0
        wrist = f.palm[:, 3:7]
        palm = f.palm[:, :3] + rotate(wrist, self.palm_offset)
        tips = f.fingers[:, :, :3] + rotate(f.fingers[:, :, 3:7], self.finger_offset)
        rel = (tips - palm[:, None]).flatten(1)
        corners = points(f.obj, self.offsets)
        desired = points(self.goal, self.offsets)
        palm_quat = xyzw(wrist)
        object_quat = xyzw(f.obj[:, 3:7])
        critic = torch.cat(
            (
                q,
                f.v,
                self.targets,
                palm,
                palm_quat,
                f.palm[:, 7:13],
                object_quat,
                f.obj[:, 7:13],
                rel,
                (corners - palm[:, None]).flatten(1),
                (corners - desired).flatten(1),
                self.scale,
                self.best_key[:, None],
                self.best_fingers,
                self.lifted[:, None].float(),
                torch.log(self.progress.float() / 10.0 + 1.0)[:, None],
                torch.log(self.successes.float() + 1.0)[:, None],
                0.01 * self.reward[:, None],
            ),
            1,
        )
        if self.spec.evaluation:
            sensed, velocity = corners, f.v
        else:
            d = self.draw
            delayed = self.object_history.preview(f.obj, d.object_delay, first)
            pos = delayed[:, :3] + 0.01 * d.noise_xyz
            angle = (d.noise_angle[:, 0] * 10.0 - 5.0) * (math.pi / 180.0)
            rot = perturb(delayed[:, 3:7], d.noise_axis, angle)
            sensed = points(torch.cat((pos, rot), -1), self.offsets)
            object_quat = xyzw(rot)
            velocity = f.v + 0.1 * d.speed
        actor = torch.cat(
            (
                q,
                velocity,
                self.targets,
                palm,
                palm_quat,
                object_quat,
                rel,
                (sensed - palm[:, None]).flatten(1),
                (sensed - desired).flatten(1),
                self.scale,
            ),
            1,
        )
        if not self.spec.evaluation:
            actor = self.policy_history.preview(actor, self.draw.delay[:, 1], first)
        return actor.clamp(-10.0, 10.0), critic.clamp(-10.0, 10.0)

    def commit_observation(self):
        if not self.spec.evaluation:
            first = self.first
            self.object_history.commit(first)
            self.policy_history.commit(first)

    def state_dict(self):
        return {**self._state, "generator": self.draw.generator.get_state()}

    def load_state_dict(self, state: dict):
        if set(state) != set(self._state) | {"generator"}:
            raise ValueError("Task checkpoint schema mismatch")
        for name, dst in self._state.items():
            src = state[name]
            if src.shape != dst.shape or src.dtype != dst.dtype:
                raise ValueError(f"Task checkpoint shape/dtype mismatch: {name}")
            dst.copy_(src)
        self.draw.generator.set_state(state["generator"].cpu())
