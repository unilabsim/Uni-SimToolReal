"""UniLab manager integration and a single logical batch over fixed physical layouts."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import Tensor
from unilab.envs.manager_based_rl_env import (
    ManagerBasedRlEnvCfg,
    make_manager_based_rl_env,
)
from unilab.envs.mdp.actions.actions import JointPositionActionCfg
from unilab.managers import (
    EventTermCfg,
    ManagerTermBase,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)

from ..tasks.simtoolreal.geometry import Frame, body_state
from ..tasks.simtoolreal.observations import verify_observations
from ..tasks.simtoolreal.task import Curriculum, TaskSpec, ToolTask
from .catalog import DT, OBJECT, PALM, TABLE, TRACK, Bucket, Catalog, partition
from .manager import BucketStreams, ControlGraph, GraphManager
from .physics import (
    Capacity,
    bind_table_height,
    epa_workspace,
    model_options,
    scene,
    set_convex_block,
    verify_worlds,
)
from .scenes import training_scenes, verify_collision_layout


@dataclass(frozen=True)
class EnvironmentConfig:
    num_envs: int = 24576
    seed: int = 42
    capacity: Capacity = Capacity()
    dex_task: str | None = None

    def __post_init__(self):
        if self.num_envs <= 0 or not 0 <= self.seed < 2**32:
            raise ValueError("Expected a positive batch size and a valid seed")
        if self.dex_task and self.num_envs != 1:
            raise ValueError("DexToolBench requires exactly one world")


def read_frame(env, task: ToolTask) -> Frame:
    """Open a new read phase outside the manager, including after graph replay."""
    env.scene.read_plan.refresh()
    return _phase_frame(env, task)


def _phase_frame(env, task: ToolTask) -> Frame:
    """Manager terms share the current phase packet. Do not keep it across a step."""
    plan = env.scene.read_plan
    j = plan.joint_tensor_view("robot")
    hand = plan.body_tensor_view("robot", TRACK[:-1])
    obj = plan.body_tensor_view("object", (OBJECT,))
    palm = body_state(
        hand.pos_w[:, 0],
        hand.quat_w[:, 0],
        hand.lin_vel_w[:, 0],
        hand.ang_vel_w[:, 0],
        task.wrist_com,
    )
    fingers = torch.cat((hand.pos_w[:, 1:], hand.quat_w[:, 1:]), -1)
    tool = body_state(
        obj.pos_w[:, 0], obj.quat_w[:, 0], obj.lin_vel_w[:, 0], obj.ang_vel_w[:, 0], task.com
    )
    return Frame(j.joint_pos, j.joint_vel, palm, fingers, tool)


def manager_config(
    catalog: Catalog, bucket: Bucket, task: ToolTask, clock: Curriculum, cfg: EnvironmentConfig
):
    # Keep runtime tensors out of dataclass deepcopy and configuration serialization.
    training = not task.spec.evaluation

    class Reset(ManagerTermBase):
        supports_reset_selection = True

        def __init__(self, cfg, env):
            super().__init__(env)
            if training:
                self.z = bind_table_height(env.backend)

        def __call__(self, env, env_ids):
            mask = env.event_term_mask_buffer.scatter(env_ids)
            p = task.reset(mask)
            env.scene["robot"].write_joint_state_to_sim_mask(p.joint_pos, p.joint_vel, mask)
            env.scene["object"].write_root_state_tensor_to_sim(p.object_state, mask)
            if training:
                env.record_finite_validation(task.table_z)
                self.z.copy_(task.table_z)

    def transition(env):
        task.transition(_phase_frame(env, task), clock.tolerance)
        return task.terminated

    def time_out(env):
        return task.truncated

    def reward(env):
        return task.reward

    # Both observation groups consume the same physical frame and noise. The
    # actor term precedes the critic in the ordered groups of the pinned manager.
    clean = torch.zeros(task.n, 162, device=task.device)

    def actor(env, entity_name, tensor_body_names):
        plan = env.scene.read_plan
        if plan is None or not plan.ready:
            return torch.zeros((task.n, 140), device=task.device)
        obs, privileged = task.observe(_phase_frame(env, task))
        clean.copy_(privileged)
        return obs

    def critic(env, entity_name, tensor_body_names):
        return clean

    def group(func, entity, bodies):
        term = ObservationTermCfg(
            func=func, params=dict(entity_name=entity, tensor_body_names=bodies)
        )
        return ObservationGroupCfg(terms={"state": term})

    return ManagerBasedRlEnvCfg(
        scene=scene(catalog, bucket),
        sim_dt=DT,
        ctrl_dt=2 * DT,
        max_episode_seconds=task.spec.timeout * 2 * DT,
        collector_tensor_device="cuda",
        seed=cfg.seed,
        auto_reset=True,
        autoreset_cuda_graph=training,
        is_finite_horizon=False,
        scale_rewards_by_dt=False,
        finite_validation_mode="deferred",
        finite_validation_interval=16 if training else 1,
        **cfg.capacity.kwargs(),
        actions={
            "joint": JointPositionActionCfg(
                entity_name="robot", actuator_names=(".*",), use_default_offset=False
            )
        },
        observations={
            "policy": group(actor, "robot", TRACK[:-1]),
            "critic": group(critic, "object", (OBJECT,)),
        },
        critic_observation_group="critic",
        terminations={
            "transition": TerminationTermCfg(func=transition),
            "timeout": TerminationTermCfg(func=time_out, time_out=True),
        },
        rewards={"task": RewardTermCfg(func=reward, weight=1.0)},
        events={"reset_task": EventTermCfg(func=Reset, mode="reset")},
    )


class PhysicalGroup:
    def __init__(self, catalog, bucket, tools, spec, clock, cfg, seed):
        self.bucket = bucket
        self.rows = torch.tensor(bucket.rows, device="cuda", dtype=torch.long)
        self.task = ToolTask(catalog.robot, tools, spec, self.rows.device, seed)
        config = manager_config(catalog, bucket, self.task, clock, cfg)
        with model_options(), cfg.capacity.bind():
            self.env = make_manager_based_rl_env(
                config,
                num_envs=len(self.rows),
                backend_type="mjwarp",
                env_cls=GraphManager if not spec.evaluation else None,
            )
        try:
            self.buf = self.env.rollout_buffers
            self.graph = None
            self.width = cfg.capacity.epa_horizon
            self.epa_shapes = ()
            h = self.env.backend.mjwarp_native_handles()
            self.model = h.device_model
            verify_worlds(h, tools, catalog)
            m = h.cpu_model
            if not spec.evaluation:
                set_convex_block(self.env.backend)
                self.env.logical_clock = clock.frame
                self.graph = ControlGraph(self.env)
                verify_collision_layout(catalog.root / bucket.sources[0].name, m)
            self.object_id = m.body(OBJECT).id
            self.forces = torch.zeros((len(tools), m.nbody, 6), device=self.rows.device)
            self.task.wrist_com.copy_(torch.as_tensor(m.body(PALM).ipos))
            verify_observations(self.buf.obs_actor, self.buf.obs_critic)
            joint_ids = self.env.action_manager.get_term("joint").target_ids
            if not isinstance(joint_ids, tuple) or joint_ids != tuple(range(29)):
                raise RuntimeError("Joint targets must be the canonical 29-element tuple")
        except BaseException:
            self.env.close()
            raise

    def reset(self):
        self.task.sample()
        self.forces.zero_()
        self.env.backend.set_generalized_force_tensor(body_f=self.forces)
        with epa_workspace(self.model, self.width, required=False):
            self.env.reset_in_place()
        self.task.commit_observation()

    def advance(self, actions):
        # Randomize outside capture. All draw buffers have fixed storage.
        self.task.sample()
        if self.graph is not None:
            self.graph.run(self._control_step, actions)
        else:
            self._control_step(actions)

    def _control_step(self, actions):
        t = self.task
        targets, wrench = t.control(actions)
        self.buf.action.copy_(targets)
        self.forces[:, self.object_id].copy_(wrench)
        self.env.backend.set_generalized_force_tensor(body_f=self.forces)
        # Only runs during warmup, capture and uncaptured interactive steps.
        # Replays retain the allocations made at capture time.
        with epa_workspace(self.model, self.width) as shapes:
            self.env.step_in_place()
        self.epa_shapes = tuple(shapes)
        t.commit_observation()

    def validate(self):
        if not self.env.poll_finite_validation(force=True):
            raise FloatingPointError(f"Nonfinite manager values in {self.bucket.name}")
        self.env.backend.flush_tensor_validation()

    def close(self):
        self.env.close()


class Batch:
    """Borrowed tensors in logical order. A caller retaining history must copy it."""

    def __init__(self, n, device):
        self.policy = torch.zeros((n, 140), device=device)
        self.critic = torch.zeros((n, 162), device=device)
        self.final_policy = torch.zeros_like(self.policy)
        self.final_critic = torch.zeros_like(self.critic)
        self.reward = torch.zeros(n, device=device)
        self.terminated = torch.zeros(n, dtype=torch.bool, device=device)
        self.truncated = torch.zeros_like(self.terminated)
        self.done = torch.zeros_like(self.terminated)
        self.previous = torch.zeros(n, device=device, dtype=torch.long)
        self.successes = torch.zeros_like(self.previous)

    def gather(self, g):
        b = g.buf
        for dst, src in (
            (self.policy, b.obs_actor),
            (self.critic, b.obs_critic),
            (self.final_policy, b.next_obs_actor),
            (self.final_critic, b.next_obs_critic),
            (self.reward, b.reward),
            (self.terminated, b.terminated),
            (self.truncated, b.truncated),
            (self.done, b.done),
            (self.previous, g.task.previous),
            (self.successes, g.task.successes),
        ):
            dst.index_copy_(0, g.rows, src)

    def observations(self):
        return {"obs": self.policy, "states": self.critic}


class ToolEnvironment:
    """One synchronous clock and curriculum, independent of dispatch order."""

    def __init__(self, cfg: EnvironmentConfig, catalog: Catalog | None = None):
        if not torch.cuda.is_available():
            raise RuntimeError("SimToolReal requires CUDA MJWarp. No host fallback is allowed.")
        self.cfg = cfg
        self.device = torch.device("cuda:0")
        self.num_envs = n = cfg.num_envs
        self._resources = ExitStack()
        if catalog is None:
            try:
                root = Path(
                    self._resources.enter_context(TemporaryDirectory(prefix="simtoolreal-"))
                )
                catalog = Catalog(root, dex_task=cfg.dex_task)
            except BaseException:
                self._resources.close()
                raise
        self.catalog = catalog
        bank = catalog.tools
        self.ids = self.catalog.worlds(n)
        self.spec = TaskSpec.dex(bank[0]) if cfg.dex_task else TaskSpec()
        self.clock = Curriculum(self.device, self.spec.evaluation)
        self.batch = Batch(n, self.device)
        self.started = False
        self.groups = []
        try:
            buckets = partition(bank, self.ids, self.catalog.root)
            physical = self._resources.enter_context(
                training_scenes(self.catalog, buckets, not self.spec.evaluation)
            )
            for bucket in physical:
                items = [bank[i] for i in self.ids[bucket.rows]]
                offset = {"capsule_box": 11, "box_box": 23, "box_only": 37, "mesh": 41}[bucket.name]
                group = PhysicalGroup(
                    self.catalog, bucket, items, self.spec, self.clock, cfg, cfg.seed + offset
                )
                self._resources.callback(group.close)
                self.groups.append(group)
            self.streams = BucketStreams(self.groups) if not self.spec.evaluation else None
        except BaseException:
            self.close()
            raise

    def reset(self) -> Batch:
        for group in self.groups:
            group.reset()
            self.batch.gather(group)
        self.started = True
        self.validate()
        return self.batch

    def step(self, actions: Tensor) -> Batch:
        if not self.started:
            raise RuntimeError("Call reset before stepping")
        if (
            actions.shape != (self.num_envs, 29)
            or actions.device != self.device
            or actions.dtype != torch.float32
        ):
            raise ValueError("Expected float32 CUDA actions in [num_envs,29] logical order")
        self.clock.advance(self.batch.previous)
        advanced = self.streams is not None and self.streams.advance(actions)
        for group in self.groups:
            if not advanced:
                group.advance(actions.index_select(0, group.rows))
            self.batch.gather(group)
        return self.batch

    def validate(self):
        for group in self.groups:
            group.validate()

    def close(self):
        self.started = False
        self._resources.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
