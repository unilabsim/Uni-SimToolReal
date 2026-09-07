from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from simtoolreal_rl_unilab.visualization.dexbench_mujoco_playback import (
    DexBenchPlaybackController,
    _initialize_policy_episode,
    _state_from_env,
)


def _fake_worker(conn, spec):
    del spec
    conn.send({"type": "ready", "status": "ready"})
    while True:
        if conn.poll(0.2):
            command = conn.recv().get("command")
            if command in {"stop", "quit"}:
                conn.send({"type": "stopped"})
                break
            conn.send({"type": "state", "status": "running" if command == "run" else "paused"})
    conn.close()


def _crash_worker(conn, spec):
    del conn, spec
    raise RuntimeError("expected worker failure")


def test_state_adapter_uses_manager_contract_without_legacy_getters() -> None:
    data = SimpleNamespace(
        root_link_pos_w=np.asarray([[1.0, 2.0, 3.0]]),
        root_link_quat_w=np.asarray([[1.0, 0.0, 0.0, 0.0]]),
    )
    env = SimpleNamespace(
        scene={
            "robot": SimpleNamespace(data=SimpleNamespace(joint_pos=np.zeros((1, 29)))),
            "object": SimpleNamespace(data=data),
        },
        simtoolreal_runtime=SimpleNamespace(
            goal_pos=np.asarray([[0.1, 0.2, 0.3]]),
            goal_quat_wxyz=np.asarray([[1.0, 0.0, 0.0, 0.0]]),
            fixed_trajectory_pos=np.zeros((1, 2, 3)),
            goal_index=np.asarray([1]),
        ),
        episode_length_buf=np.asarray([4]),
        get_physics_state_snapshot=lambda: np.zeros((1, 8), dtype=np.float32),
    )
    state = _state_from_env(env)
    assert state.joint_pos == (0.0,) * 29
    assert state.tool_pose_wxyz == (1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0)
    assert (state.goal_count, state.goal_index, state.step) == (2, 1, 4)
    assert state.as_message()["physics_state"] == [0.0] * 8


def _wait_status(controller: DexBenchPlaybackController, status: str) -> None:
    for _ in range(30):
        controller.poll()
        if controller.status == status:
            return
        time.sleep(0.03)
    raise AssertionError(f"controller status is {controller.status!r}, expected {status!r}")


def test_controller_lifecycle_and_worker_exception_are_reaped() -> None:
    controller = DexBenchPlaybackController(worker_target=_fake_worker, join_timeout=2.0)
    controller.start(
        manifest="/tmp/manifest.json",
        category="hammer",
        object_name="claw_hammer",
        task_name="swing_side",
        cfg={},
    )
    _wait_status(controller, "ready")
    assert controller.request_run()
    controller.toggle_pause()
    controller.toggle_pause()
    controller.reset()
    controller.stop()
    assert controller.process is None and controller.status == "ready"

    crashed = DexBenchPlaybackController(worker_target=_crash_worker, join_timeout=2.0)
    crashed.start(
        manifest="/tmp/manifest.json",
        category="hammer",
        object_name="claw_hammer",
        task_name="swing_side",
        cfg={},
    )
    _wait_status(crashed, "error")
    crashed.stop()
    assert crashed.process is None


def test_default_worker_requires_checkpoint_before_spawn() -> None:
    controller = DexBenchPlaybackController()
    with pytest.raises(ValueError, match="checkpoint is required"):
        controller.start(
            manifest="/tmp/manifest.json",
            category="hammer",
            object_name="claw_hammer",
            task_name="swing_side",
            cfg={},
        )
    assert controller.process is None


@pytest.mark.parametrize("reset_player", [False, True])
def test_policy_episode_initialization_performs_zero_action_tick(reset_player: bool) -> None:
    calls: list[object] = []

    class Player:
        def reset(self):
            calls.append("reset")

        def env_step(self, adapter, action):
            calls.append((adapter, action.clone()))
            return "post-zero-observation", None, None, None

    bridge = SimpleNamespace(
        player=Player(),
        initialize=lambda: calls.append("initialize") or "reset-observation",
    )
    adapter = SimpleNamespace(device=torch.device("cpu"))
    obs = _initialize_policy_episode(bridge, adapter, reset_player=reset_player)

    assert obs == "post-zero-observation"
    assert calls[0 : int(reset_player)] == (["reset"] if reset_player else [])
    assert "initialize" in calls
    called_adapter, action = calls[-1]
    assert called_adapter is adapter
    assert action.shape == (1, 29)
    assert action.dtype == torch.float32
    assert torch.count_nonzero(action).item() == 0
