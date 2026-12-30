"""Task-owned UniLab managers for deferred publication and whole-step capture."""

from __future__ import annotations

import gc
from dataclasses import replace

import torch
from unilab.envs.manager_based_rl_env import ManagerBasedRlEnv


class DeferredManager(ManagerBasedRlEnv):
    """Accumulate every capacity/finite verdict until the next rollout barrier.

    UniLab 1.8.1 uses one setting for two purposes. The factory has already
    constructed UniSim's device monitor with interval=1. Give only TorchEnv a
    separate config to skip the per-step *download*. UniSim ORs overflow into
    separate storage before autoreset and PhysicalGroup.validate publishes it.
    """

    def __init__(self, cfg, backend, num_envs):
        monitor = getattr(backend, "_solver_capacity", None)
        if (
            cfg.mjwarp_overflow_check_interval != 1
            or getattr(monitor, "interval", None) != 1
            or not backend.get_tensor_runtime_diagnostics()["solver_overflow_check"].enabled
        ):
            raise RuntimeError("A capacity check is required for every physics call")
        manager_only = replace(cfg, mjwarp_overflow_check_interval=0)
        super().__init__(manager_only, backend, num_envs)


class GraphManager(DeferredManager):
    """Fixed task with an always-present terminal packet and no recorder.

    The stock step_in_place has a host done branch. Use the manager's persistent
    step, sensor packet, reset and validation logic under its capture protocol.
    The outer graph owns reset too, so never launch a nested autoreset graph.
    """

    _step_in_place_graph_capture = True

    def _initial_episode_steps(self):
        return torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)

    def _run_masked_autoreset(self):
        # TorchEnv fills the scalar from a Python counter. During capture that
        # becomes a constant. Use the live shared device clock before events.
        self.step_counter_tensor.copy_(self.logical_clock)
        self._masked_autoreset_body()

    def poll_finite_validation(self, *, force=False):
        if self._active_graph_capture is not None and not force:
            return True  # PhysicalGroup.validate is the mandatory rollout barrier.
        return super().poll_finite_validation(force=force)

    def step_in_place(self):
        buf = self.rollout_buffers
        state = self.step(buf.action)
        if state.final_observation is None:
            raise RuntimeError("Whole-step capture requires fixed-shape autoreset")
        buf.next_obs_actor.copy_(state.final_observation["obs"])
        buf.next_obs_critic.copy_(state.final_observation["critic"])
        buf.obs_actor.copy_(state.obs["obs"])
        buf.obs_critic.copy_(state.obs["critic"])
        buf.reward.copy_(state.reward)
        buf.terminated.copy_(state.terminated)
        buf.truncated.copy_(state.truncated)
        torch.logical_or(buf.terminated, buf.truncated, out=buf.done)
        buf.finite_ok[0] = self._finite_verdict


class ControlGraph:
    """Capture one physical bucket. Warmups are real controls, never extra steps."""

    def __init__(self, env):
        if not (env.supports_device_graph_capture and env.masked_autoreset):
            raise RuntimeError("Whole-step capture requires the UniLab device graph protocol")
        self.env = env
        self.action = torch.empty_like(env.rollout_buffers.action)
        self.graph = None
        self.warmup = 2
        self.replays = 0

    def run(self, advance, actions):
        self.action.copy_(actions)
        if self.warmup:
            self.warmup -= 1
            advance(self.action)
            return
        if self.graph is None:
            self.capture(advance)
            first = True
        else:
            first = False
        self.env._external_rollout_capture.check_replay_guards()
        self.graph.replay()
        # The initial capture already applied host callbacks and counters.
        if not first:
            self.env.on_graph_replay()
        self.replays += 1

    def capture(self, advance):
        self.env._prepare_autoreset_capture()
        gc.collect()
        current = torch.cuda.current_stream(self.action.device)
        stream = torch.cuda.Stream(device=self.action.device)
        stream.wait_stream(current)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
            with self.env.bind_step_capture(stream):
                advance(self.action)
        current.wait_stream(stream)
        self.graph = graph


class BucketStreams:
    """Fork only fully captured buckets. Join before collecting the logical batch.

    Each group owns its random generator, graph, workspaces and output tensors.
    The only shared inputs are the read-only clock and action batch. Reuse a
    pair of CUDA events per worker. No host wait or escaping side-stream view.
    """

    def __init__(self, groups):
        self.workers = [
            (g, torch.cuda.Stream(device=g.rows.device), torch.cuda.Event()) for g in groups
        ]
        self.start = torch.cuda.Event()
        self.steps = 0

    def advance(self, actions):
        if any(g.graph.graph is None for g, _, _ in self.workers):
            return False
        parent = torch.cuda.current_stream(actions.device)
        self.start.record(parent)
        launched = 0
        try:
            for g, stream, finish in self.workers:
                stream.wait_event(self.start)
                launched += 1
                with torch.cuda.stream(stream):
                    try:
                        g.advance(actions.index_select(0, g.rows))
                    finally:
                        finish.record(stream)
        finally:
            # Join even on an exception. All preallocated tensors outlive the
            # events. Actions cannot be reused on the parent before the join.
            for _, _, finish in self.workers[:launched]:
                parent.wait_event(finish)
        self.steps += 1
        return True
