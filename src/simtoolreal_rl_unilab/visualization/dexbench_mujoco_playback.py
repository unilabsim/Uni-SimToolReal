"""Spawn-isolated playback for a Manager-Based DexBench MuJoCo scene."""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, cast

import numpy as np


@dataclass(frozen=True)
class DexBenchState:
    joint_pos: tuple[float, ...]
    tool_pose_wxyz: tuple[float, ...]
    goal_pose_wxyz: tuple[float, ...]
    goal_index: int
    goal_count: int
    step: int
    episode_result: str | None = None
    physics_state: tuple[float, ...] = ()

    def as_message(self) -> dict[str, object]:
        return {
            "type": "state",
            "joint_pos": list(self.joint_pos),
            "tool_pose_wxyz": list(self.tool_pose_wxyz),
            "goal_pose_wxyz": list(self.goal_pose_wxyz),
            "goal_index": int(self.goal_index),
            "goal_count": int(self.goal_count),
            "step": int(self.step),
            "episode_result": self.episode_result,
            "physics_state": list(self.physics_state),
        }


def _poll_worker_command(conn: Any) -> object | None:
    return conn.recv() if conn.poll() else None


def _state_from_env(env: Any, *, episode_result: str | None = None) -> DexBenchState:
    """Adapt only public Manager-Based scene/runtime and physics contracts."""
    robot = np.asarray(env.scene["robot"].data.joint_pos[0], dtype=np.float64)
    obj = env.scene["object"].data
    tool_pos = np.asarray(obj.root_link_pos_w[0], dtype=np.float64)
    tool_quat = np.asarray(obj.root_link_quat_w[0], dtype=np.float64)
    runtime = env.simtoolreal_runtime
    goal_pos = np.asarray(runtime.goal_pos[0], dtype=np.float64)
    goal_quat = np.asarray(runtime.goal_quat_wxyz[0], dtype=np.float64)
    physics = np.asarray(env.get_physics_state_snapshot(), dtype=np.float64)
    if physics.ndim == 2:
        physics = physics[0]
    arrays = (robot, tool_pos, tool_quat, goal_pos, goal_quat, physics)
    if (
        robot.shape != (29,)
        or tool_pos.shape != (3,)
        or tool_quat.shape != (4,)
        or goal_pos.shape != (3,)
        or goal_quat.shape != (4,)
        or physics.ndim != 1
        or physics.size == 0
        or any(not np.isfinite(value).all() for value in arrays)
    ):
        raise RuntimeError("Manager-Based worker produced a malformed or non-finite state")
    trajectory = runtime.fixed_trajectory_pos
    return DexBenchState(
        joint_pos=tuple(float(value) for value in robot),
        tool_pose_wxyz=tuple(float(value) for value in (*tool_pos, *tool_quat)),
        goal_pose_wxyz=tuple(float(value) for value in (*goal_pos, *goal_quat)),
        goal_index=int(runtime.goal_index[0]),
        goal_count=0 if trajectory is None else int(trajectory.shape[1]),
        # This is the Manager-Based lifecycle counter, deliberately distinct
        # from legacy private bookkeeping.
        step=int(env.episode_length_buf[0]),
        episode_result=episode_result,
        physics_state=tuple(float(value) for value in physics),
    )


def _initialize_policy_episode(bridge: Any, adapter: Any, *, reset_player: bool) -> Any:
    """Reset native player state and perform the evaluator's initial zero tick."""
    import torch

    if reset_player:
        bridge.player.reset()
    obs = bridge.initialize()
    zero = torch.zeros((1, 29), dtype=torch.float32, device=adapter.device)
    obs, _reward, _done, _info = bridge.player.env_step(adapter, zero)
    return obs


def _worker_env(spec: dict[str, object]):
    """Resolve assets and construct the task-owned Manager-Based env in child."""
    from collections.abc import Mapping

    from omegaconf import OmegaConf
    from unilab.base import registry
    from unilab.base.config_adapter import BackendAdapter
    from unilab.base.config_materialization import apply_cfg_overrides
    from unilab.base.scene import SceneCfg

    from simtoolreal_rl_unilab.tasks.simtoolreal import (
        ensure_dexbench_assets,
        ensure_training_assets,
        load_dexbench_trajectory,
        make_dexbench_manager_based_env,
        resolve_dexbench_task,
    )

    registry.ensure_registries()
    ensure_training_assets()
    cfg_root = OmegaConf.create(spec.get("cfg") or {})
    cfg = registry.materialize_env_config("SimToolReal")
    root = Path(str(spec.get("root_dir") or Path.cwd())).expanduser().resolve()
    overrides = BackendAdapter(cfg_root, root_dir=root).build_task_env_cfg_override()
    scene = overrides.get("scene")
    if isinstance(scene, Mapping):
        overrides = dict(overrides)
        overrides["scene"] = SceneCfg(**dict(scene))
    apply_cfg_overrides(cfg, overrides)
    manifest = str(spec.get("manifest") or "")
    manifest = manifest or str(ensure_dexbench_assets() / "manifest.json")
    task = resolve_dexbench_task(
        manifest, str(spec["category"]), str(spec["object_name"]), str(spec["task_name"])
    )
    z_offset = cast(float | int | str, spec.get("z_offset", 0.03))
    temp_root = cast(str | Path | None, spec.get("temp_root"))
    trajectory = load_dexbench_trajectory(task, z_offset=float(z_offset))
    env = make_dexbench_manager_based_env(cfg, task, trajectory, num_envs=1, temp_root=temp_root)
    try:
        env.set_autoreset(False)
        from simtoolreal_rl_unilab.integrations.rlgames_sapg.env_adapter import RlGamesNpEnvAdapter

        adapter = RlGamesNpEnvAdapter(
            env, device=str(OmegaConf.select(cfg_root, "training.device") or "cpu")
        )
        checkpoint = spec.get("checkpoint")
        if not checkpoint:
            raise ValueError("checkpoint is required for a MuJoCo playback worker")
        from simtoolreal_rl_unilab.integrations.rlgames_sapg.player import (
            build_native_player_bridge,
        )

        bridge = build_native_player_bridge(
            cfg_root,
            adapter=adapter,
            checkpoint=Path(str(checkpoint)).expanduser().resolve(),
            verify_dependency=True,
            validate_checkpoint=True,
        )
        bridge.player.is_deterministic = bool(spec.get("deterministic", True))
        obs = _initialize_policy_episode(bridge, adapter, reset_player=False)
        return env, adapter, bridge, obs
    except BaseException:
        env.close()
        raise


def _playback_worker(conn: Any, spec: dict[str, object]) -> None:
    env = adapter = bridge = obs = None
    running = episode_done = False
    try:
        env, adapter, bridge, obs = _worker_env(spec)
        ctrl_dt = float(env.cfg.ctrl_dt)
        state = _state_from_env(env)
        conn.send({**state.as_message(), "type": "ready", "task_id": spec.get("task_id")})
        while True:
            message = _poll_worker_command(conn)
            if message is not None:
                command = (
                    str(message.get("command", message))
                    if isinstance(message, dict)
                    else str(message)
                )
                if command in {"stop", "quit"}:
                    conn.send({"type": "stopped", "reason": command})
                    break
                if command == "pause":
                    running = False
                    conn.send({**state.as_message(), "type": "state", "status": "paused"})
                elif command in {"run", "resume"}:
                    running = not episode_done
                    conn.send(
                        {
                            **state.as_message(),
                            "type": "state",
                            "status": "running" if running else "ready",
                        }
                    )
                elif command == "reset":
                    obs = _initialize_policy_episode(bridge, adapter, reset_player=True)
                    state, running, episode_done = _state_from_env(env), False, False
                    conn.send({**state.as_message(), "type": "state", "status": "ready"})
                elif command == "load":
                    conn.send({**state.as_message(), "type": "state", "status": "ready"})
                else:
                    conn.send(
                        {
                            "type": "error",
                            "error": f"unknown worker command: {command}",
                            "recoverable": True,
                        }
                    )
            if not running:
                time.sleep(0.005)
                continue
            import torch

            with torch.inference_mode():
                obs = bridge.step(obs)
            terminated = bool(env.state is not None and env.state.terminated[0])
            truncated = bool(env.state is not None and env.state.truncated[0])
            done = terminated or truncated
            state = _state_from_env(
                env,
                episode_result="terminated" if terminated else "truncated" if truncated else None,
            )
            conn.send({**state.as_message(), "type": "done" if done else "state"})
            if done:
                running = False
                episode_done = True
            time.sleep(min(ctrl_dt, 0.1))
    except BaseException as exc:
        try:
            conn.send(
                {
                    "type": "error",
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "recoverable": False,
                }
            )
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass


@dataclass
class DexBenchPlaybackController:
    """Parent-side lifecycle controller; the parent never owns the env."""

    worker_target: Callable[[Any, dict[str, object]], None] = _playback_worker
    join_timeout: float = 3.0
    status: str = "empty"
    _process: Any | None = field(init=False, default=None, repr=False)
    _conn: Any | None = field(init=False, default=None, repr=False)
    _last_state: dict[str, object] | None = field(init=False, default=None, repr=False)
    last_error: str | None = field(init=False, default=None)

    @property
    def process(self) -> Any | None:
        return self._process

    @property
    def last_state(self) -> dict[str, object] | None:
        return self._last_state

    def load(
        self,
        category: str,
        object_name: str,
        task_name: str,
        trajectory_file: str | Path | None = None,
    ) -> None:
        del category, object_name, task_name, trajectory_file
        self.status, self.last_error = "ready", None

    def start(
        self,
        *,
        manifest: str | Path | None = None,
        category: str,
        object_name: str,
        task_name: str,
        trajectory_file: str | Path | None = None,
        cfg: object | None = None,
        checkpoint: str | Path | None = None,
        z_offset: float = 0.03,
        temp_root: str | Path | None = None,
        deterministic: bool = True,
        root_dir: str | Path | None = None,
    ) -> None:
        self.stop()
        if checkpoint is None and self.worker_target is _playback_worker:
            raise ValueError("checkpoint is required for a MuJoCo playback worker")
        from omegaconf import OmegaConf

        payload = (
            OmegaConf.to_container(cfg, resolve=False)
            if cfg is not None and OmegaConf.is_config(cfg)
            else (cfg or {})
        )
        self.load(category, object_name, task_name, trajectory_file)
        context = mp.get_context("spawn")
        parent, child = context.Pipe(duplex=True)
        spec: dict[str, object] = {
            "task_id": f"{category}/{object_name}/{task_name}",
            "manifest": "" if manifest is None else str(Path(manifest).expanduser().resolve()),
            "category": category,
            "object_name": object_name,
            "task_name": task_name,
            "cfg": payload,
            "checkpoint": None
            if checkpoint is None
            else str(Path(checkpoint).expanduser().resolve()),
            "z_offset": float(z_offset),
            "temp_root": None if temp_root is None else str(Path(temp_root).expanduser().resolve()),
            "deterministic": bool(deterministic),
            "root_dir": None if root_dir is None else str(Path(root_dir).expanduser().resolve()),
        }
        process = context.Process(target=self.worker_target, args=(child, spec), daemon=True)
        process.start()
        child.close()
        self._conn, self._process, self.status = parent, process, "loading"

    def handle(self, command: str) -> None:
        if command not in {"load", "run", "pause", "resume", "reset", "stop", "quit"}:
            raise ValueError(f"unknown playback command: {command}")
        if self._conn is not None and self._process is not None and self._process.is_alive():
            try:
                self._conn.send({"command": command})
            except (BrokenPipeError, EOFError, OSError):
                self.status = "error"

    def poll(self) -> list[dict[str, object]]:
        messages: list[dict[str, object]] = []
        if self._conn is not None:
            while True:
                try:
                    if not self._conn.poll():
                        break
                    message = self._conn.recv()
                except (EOFError, OSError):
                    self.status, self.last_error = (
                        "error",
                        self.last_error or "playback worker connection closed",
                    )
                    break
                if not isinstance(message, dict):
                    continue
                messages.append(message)
                kind = str(message.get("type", ""))
                if kind in {"ready", "state", "done"}:
                    self._last_state = message
                    self.status = str(
                        message.get("status", "ready" if kind == "ready" else self.status)
                    )
                    if kind == "done":
                        self.status = "ready"
                elif kind == "error":
                    self.last_error, self.status = (
                        str(message.get("error", "worker error")),
                        "error",
                    )
                elif kind == "stopped":
                    self.status = "ready"
        if self._process is not None and not self._process.is_alive():
            try:
                self._process.join(timeout=0)
            except (OSError, ValueError):
                pass
            if self.status not in {"ready", "error"}:
                self.status, self.last_error = (
                    "error",
                    self.last_error or "worker exited unexpectedly",
                )
            self._close_handles()
        return messages

    def _close_handles(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except (OSError, AttributeError):
                pass
        self._conn = self._process = None

    def request_run(self) -> bool:
        if self.status not in {"ready", "paused"}:
            return False
        self.handle("run")
        self.status = "running"
        return True

    def toggle_pause(self) -> None:
        if self.status == "running":
            self.handle("pause")
            self.status = "paused"
        elif self.status == "paused":
            self.handle("resume")
            self.status = "running"

    def reset(self) -> None:
        self.handle("reset")

    def _shutdown(self, command: str) -> None:
        process, conn = self._process, self._conn
        if process is None:
            if self.status in {"loading", "running", "paused"}:
                self.status = "ready"
            return
        try:
            if process.is_alive() and conn is not None:
                try:
                    conn.send({"command": command})
                except (BrokenPipeError, EOFError, OSError):
                    pass
                process.join(timeout=self.join_timeout)
            if process.is_alive():
                process.terminate()
                process.join(timeout=self.join_timeout)
            if process.is_alive():
                process.kill()
                process.join(timeout=self.join_timeout)
            if not process.is_alive():
                process.join(timeout=0)
        finally:
            self._close_handles()
            self.status = "ready"

    def stop(self) -> None:
        self._shutdown("stop")

    def quit(self) -> None:
        self._shutdown("quit")

    def close(self) -> None:
        self.stop()


__all__ = ["DexBenchPlaybackController", "DexBenchState", "_poll_worker_command"]
