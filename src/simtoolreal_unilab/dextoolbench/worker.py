"""MJWarp child worker for the DexToolBench interactive Viser demo."""

from __future__ import annotations

import time
import traceback
from multiprocessing.connection import Connection
from typing import Any

import numpy as np
import torch

CONTROL_DT = 1.0 / 60.0


def _state(env: Any) -> dict[str, np.ndarray]:
    from ..mjwarp.environment import read_frame

    (group,) = env.backend.groups
    frame = read_frame(group.env, group.task)
    return {
        "joint_pos": frame.q[0].detach().cpu().numpy().copy(),
        "object_pose_wxyz": frame.obj[0, :7].detach().cpu().numpy().copy(),
        "goal_pose_wxyz": group.task.goal[0].detach().cpu().numpy().copy(),
    }


def _episode(
    conn: Connection,
    env: Any,
    policy: Any | None,
) -> None:
    if policy is not None:
        policy.reset()
    obs, _info = env.reset()
    state = env.step(torch.zeros((1, 29), dtype=torch.float32, device=env.device))
    obs = state.obs["obs"]
    task = env.backend.groups[0].task
    max_goals = len(task.spec.goals)

    step = 0
    done = False
    paused = False
    successes = 0
    while not done:
        while conn.poll(0):
            command = conn.recv()
            if command == "pause":
                paused = True
            elif command == "resume":
                paused = False
            elif command == "stop":
                conn.send(("stopped",))
                return

        if paused:
            time.sleep(0.05)
            continue

        started = time.perf_counter()
        current_state = _state(env)
        if policy is None:
            action = torch.zeros((1, 29), dtype=torch.float32, device=env.device)
        else:
            numpy_action = policy.get_action(obs[0].detach().cpu().numpy().astype(np.float32))
            action = torch.from_numpy(numpy_action[None]).to(device=env.device, dtype=torch.float32)
        state = env.step(action)
        obs = state.obs["obs"]
        done = bool(state.terminated[0] or state.truncated[0])
        counts = task.previous if done else task.successes
        successes = max(successes, int(counts[0]))
        step += 1
        conn.send(("state", current_state, successes, max_goals, step))
        remaining = CONTROL_DT - (time.perf_counter() - started)
        if remaining > 0.0:
            time.sleep(remaining)

    goal_pct = 100.0 * successes / max_goals
    conn.send(("done", goal_pct, step))


def sim_worker(
    conn: Connection,
    category: str,
    object_name: str,
    task_name: str,
    config_path: str | None,
    checkpoint_path: str | None,
) -> None:
    env = None
    try:
        from unilab.base import registry

        import simtoolreal_unilab.tasks  # noqa: F401  (registry registration)
        from simtoolreal_unilab.tasks.dextoolbench.env_cfg import (
            build_dextoolbench_env_cfg_override,
        )

        env_cfg_override = build_dextoolbench_env_cfg_override(category, object_name, task_name)
        env = registry.make(
            "DexToolBench",
            sim_backend="mjwarp",
            env_cfg_override=env_cfg_override,
            num_envs=1,
        )

        policy = None
        if config_path and checkpoint_path:
            from .policy import SapgPlayer

            policy = SapgPlayer(
                config_path=config_path,
                checkpoint_path=checkpoint_path,
                device="cpu",
            )

        obs, _info = env.reset()
        state = env.step(torch.zeros((1, 29), dtype=torch.float32, device=env.device))
        del obs, state
        conn.send(("ready", _state(env)))

        while True:
            command = conn.recv()
            if command == "run":
                _episode(conn, env, policy)
            elif command == "quit":
                break
    except Exception as exc:  # noqa: BLE001 - the launcher displays the traceback
        try:
            conn.send(("error", f"{exc}\n{traceback.format_exc()}"))
        except (BrokenPipeError, OSError):
            pass
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            conn.close()


__all__ = ["sim_worker"]
