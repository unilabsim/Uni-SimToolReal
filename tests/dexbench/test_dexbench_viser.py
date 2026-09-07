from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf
from simtoolreal_rl_unilab.entrypoints.dexbench import (
    DexBenchInteractiveDemo,
    _initial_visual_poses,
    _prepare_render_model,
    _render_data,
    _resolve_playback_checkpoint,
)

from simtoolreal_rl_unilab.tasks.simtoolreal import DexBenchTrajectory
from simtoolreal_rl_unilab.visualization.dexbench_mujoco_playback import DexBenchPlaybackController


def test_viser_run_rejects_non_positive_render_hz(monkeypatch) -> None:
    demo = DexBenchInteractiveDemo(
        OmegaConf.create({"dexbench": {"render_hz": 0}}), server=object()
    )
    monkeypatch.setattr(demo, "build_gui", lambda: None)
    with pytest.raises(ValueError, match="render_hz must be positive"):
        demo.run()


def test_viser_polls_and_renders_only_latest_state(monkeypatch) -> None:
    demo = DexBenchInteractiveDemo(OmegaConf.create({}), server=object())
    queued = [
        {"type": "state", "step": 1},
        {"type": "state", "step": 2},
    ]
    demo.controller = SimpleNamespace(status="running", poll=lambda: queued)
    rendered = []
    monkeypatch.setattr(demo, "_render_state", rendered.append)
    demo._poll_worker()
    assert [message["step"] for message in rendered] == [2]


def test_viser_poll_keeps_worker_error_detail() -> None:
    demo = DexBenchInteractiveDemo(OmegaConf.create({}), server=object())
    demo.controller = SimpleNamespace(
        status="error", last_error="checkpoint dimensions do not match", poll=lambda: []
    )
    demo._status = SimpleNamespace(content="")
    demo._poll_worker()
    assert demo._status.content == "**Status:** error: checkpoint dimensions do not match"


def test_viser_poll_surfaces_real_controller_worker_error() -> None:
    class Connection:
        messages = [{"type": "error", "error": "worker restore failed"}]

        def poll(self):
            return bool(self.messages)

        def recv(self):
            return self.messages.pop(0)

    controller = DexBenchPlaybackController()
    controller._conn = Connection()
    controller._process = SimpleNamespace(is_alive=lambda: True)
    demo = DexBenchInteractiveDemo(OmegaConf.create({}), server=object())
    demo.controller = controller
    demo._status = SimpleNamespace(content="")
    demo._poll_worker()
    assert controller.status == "error"
    assert controller.last_error == "worker restore failed"
    assert demo._status.content == "**Status:** error: worker restore failed"


def test_viser_cascade_follows_stable_catalog() -> None:
    demo = DexBenchInteractiveDemo(OmegaConf.create({}), server=object())
    demo._category = SimpleNamespace(value="Hammer")
    demo._object = SimpleNamespace(value="", options=[])
    demo._task_select = SimpleNamespace(value="", options=[])
    demo._on_category_change()
    assert demo._object.options == ["Claw Hammer", "Mallet Hammer"]
    demo._object.value = "Claw Hammer"
    demo._on_object_change()
    assert demo._task_select.options == ["Swing Down", "Swing Side"]


def test_viser_missing_optional_dependency_has_actionable_error(monkeypatch) -> None:
    demo = DexBenchInteractiveDemo(OmegaConf.create({}))
    monkeypatch.setitem(sys.modules, "viser", None)
    with pytest.raises(RuntimeError, match="uv sync --extra viser"):
        _ = demo.server


@pytest.mark.parametrize("absolute", [False, True])
def test_explicit_checkpoint_resolves_without_double_join(tmp_path, absolute: bool) -> None:
    checkpoint = (
        tmp_path / "logs/rlgames_sapg/SimToolReal/0_2026-08-22_11-50-43_mujoco/nn/model.pth"
    )
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    cfg = OmegaConf.create(
        {
            "training": {"task_name": "SimToolReal", "log_root": "logs/rlgames_sapg"},
            "algo": {
                "algo_log_name": "rlgames_sapg",
                "load_run": "-1",
                "checkpoint": str(checkpoint if absolute else checkpoint.relative_to(tmp_path)),
            },
        }
    )
    assert _resolve_playback_checkpoint(cfg, tmp_path) == checkpoint


def test_explicit_checkpoint_rejects_outside_task_root_and_symlink(tmp_path) -> None:
    task_root = tmp_path / "logs/rlgames_sapg/SimToolReal"
    task_root.mkdir(parents=True)
    outside = tmp_path / "outside.pth"
    outside.write_bytes(b"checkpoint")
    link = task_root / "linked.pth"
    link.symlink_to(outside)

    def cfg(checkpoint):
        return OmegaConf.create(
            {
                "training": {"task_name": "SimToolReal", "log_root": "logs/rlgames_sapg"},
                "algo": {
                    "algo_log_name": "rlgames_sapg",
                    "load_run": "-1",
                    "checkpoint": str(checkpoint),
                },
            }
        )

    with pytest.raises(ValueError, match="must stay under"):
        _resolve_playback_checkpoint(cfg(outside), tmp_path)
    with pytest.raises(ValueError, match="symlinks are not trusted"):
        _resolve_playback_checkpoint(cfg(link), tmp_path)


def test_native_run_relative_and_latest_checkpoint_selectors_still_work(tmp_path) -> None:
    task_root = tmp_path / "logs/rlgames_sapg/SimToolReal"
    older = task_root / "0_2026-08-22_11-50-43_mujoco/nn/selected.pth"
    latest_1 = task_root / "0_2026-08-31_18-46-55_mujoco/nn/last_policy_ep_1_rew_1.pth"
    latest_3 = task_root / "0_2026-08-31_18-46-55_mujoco/nn/last_policy_ep_3_rew_3.pth"
    for checkpoint in (older, latest_1, latest_3):
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(b"checkpoint")

    base = {
        "training": {"task_name": "SimToolReal", "log_root": "logs/rlgames_sapg"},
        "algo": {"algo_log_name": "rlgames_sapg"},
    }
    selected_cfg = OmegaConf.create(base)
    selected_cfg.algo.load_run = "0_2026-08-22_11-50-43_mujoco"
    selected_cfg.algo.checkpoint = "nn/selected.pth"
    assert _resolve_playback_checkpoint(selected_cfg, tmp_path) == older

    latest_cfg = OmegaConf.create(base)
    latest_cfg.algo.load_run = "-1"
    latest_cfg.algo.checkpoint = "-1"
    assert _resolve_playback_checkpoint(latest_cfg, tmp_path) == latest_3


def test_render_data_uses_task_keyframe_and_eval_arm_pose() -> None:
    import mujoco

    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <worldbody>
            <body>
              <joint name="iiwa14_joint_2"/>
              <joint name="iiwa14_joint_4"/>
              <geom type="box" size="0.1 0.1 0.1"/>
            </body>
          </worldbody>
          <keyframe><key name="home" qpos="1.57 1.37"/></keyframe>
        </mujoco>
        """
    )
    data = _render_data(model, start_arm_higher=True)
    np.testing.assert_allclose(data.qpos, [1.57 - np.deg2rad(10.0), 1.37 + np.deg2rad(10.0)])


def test_initial_visual_poses_keep_goal_orientation() -> None:
    trajectory = DexBenchTrajectory(
        start_pose_wxyz=(0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0),
        goal_pos=np.asarray([[0.4, 0.5, 0.6]], dtype=np.float32),
        goal_quat_wxyz=np.asarray([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
    )
    start, goal = _initial_visual_poses(trajectory)
    assert start == trajectory.start_pose_wxyz
    assert goal == pytest.approx((0.4, 0.5, 0.6, 0.0, 1.0, 0.0, 0.0))


def test_render_model_hides_collision_and_duplicate_overlay_geoms() -> None:
    import mujoco

    xml = """
    <mujoco><worldbody><body>
      <geom name="normal" type="box" size="0.1 0.1 0.1" group="0"/>
      <geom name="dex_object_visual_0" type="box" size="0.1 0.1 0.1" group="2"/>
      <geom name="dex_goal_visual_0" type="box" size="0.1 0.1 0.1" group="2"/>
      <geom name="collision" type="box" size="0.1 0.1 0.1" group="3"/>
    </body></worldbody></mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    _prepare_render_model(model, use_urdf_overlays=True)
    ids = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        for name in ("normal", "dex_object_visual_0", "dex_goal_visual_0", "collision")
    }
    assert model.geom_rgba[ids["normal"], 3] == 1.0
    assert model.geom_rgba[ids["dex_object_visual_0"], 3] == 0.0
    assert model.geom_rgba[ids["dex_goal_visual_0"], 3] == 0.0
    assert model.geom_rgba[ids["collision"], 3] == 0.0


def test_urdf_overlay_uses_source_tool_and_green_goal(monkeypatch, tmp_path) -> None:
    import simtoolreal_rl_unilab.entrypoints.dexbench as viewer

    calls: list[tuple[object, object, dict[str, object]]] = []

    def fake_urdf(server, path, **kwargs):
        calls.append((server, path, kwargs))
        return SimpleNamespace(remove=lambda: None)

    frames = []

    def add_frame(name, **kwargs):
        frame = SimpleNamespace(name=name, **kwargs, remove=lambda: None)
        frames.append(frame)
        return frame

    monkeypatch.setattr(viewer, "ViserUrdf", fake_urdf)
    server = SimpleNamespace(scene=SimpleNamespace(add_frame=add_frame))
    object_path = tmp_path / "tool.urdf"
    start = (0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0)
    goal = (0.4, 0.5, 0.6, 0.0, 1.0, 0.0, 0.0)
    overlays = viewer._add_urdf_tool_overlays(server, object_path, start, goal)

    assert all(value is not None for value in overlays)
    assert [call[1] for call in calls] == [object_path, object_path]
    assert calls[0][2]["root_node_name"] == "/dexbench/object"
    assert calls[1][2] == {
        "root_node_name": "/dexbench/goal",
        "mesh_color_override": (0, 255, 0, 0.5),
    }
    assert frames[0].position == start[:3] and frames[0].wxyz == start[3:]
    assert frames[1].position == goal[:3] and frames[1].wxyz == goal[3:]


def test_render_state_updates_object_and_goal_positions_and_orientations() -> None:
    import mujoco

    demo = DexBenchInteractiveDemo(OmegaConf.create({}), server=object())
    demo._model = mujoco.MjModel.from_xml_string(
        """
        <mujoco><worldbody>
          <body name="object"><freejoint/><geom type="sphere" size="0.1"/></body>
          <body name="goal_object"><geom type="sphere" size="0.1"/></body>
        </worldbody></mujoco>
        """
    )
    demo._data = mujoco.MjData(demo._model)
    demo._goal_body_id = mujoco.mj_name2id(demo._model, mujoco.mjtObj.mjOBJ_BODY, "goal_object")
    demo._scene = SimpleNamespace(update=lambda _data: None)
    demo._goal_marker = SimpleNamespace(position=None)
    demo._object_visual_frame = SimpleNamespace(position=None, wxyz=None)
    demo._goal_visual_frame = SimpleNamespace(position=None, wxyz=None)
    tool = [0.1, 0.2, 0.3, 0.0, 1.0, 0.0, 0.0]
    goal = [0.4, 0.5, 0.6, 0.0, 0.0, 1.0, 0.0]
    demo._render_state({"tool_pose_wxyz": tool, "goal_pose_wxyz": goal})

    assert demo._object_visual_frame.position == tuple(tool[:3])
    assert demo._object_visual_frame.wxyz == tuple(tool[3:])
    assert demo._goal_visual_frame.position == tuple(goal[:3])
    assert demo._goal_visual_frame.wxyz == tuple(goal[3:])
    assert demo._goal_marker.position == tuple(goal[:3])
    goal_id = mujoco.mj_name2id(demo._model, mujoco.mjtObj.mjOBJ_BODY, "goal_object")
    np.testing.assert_allclose(demo._model.body_pos[goal_id], goal[:3])
    np.testing.assert_allclose(demo._model.body_quat[goal_id], goal[3:])
