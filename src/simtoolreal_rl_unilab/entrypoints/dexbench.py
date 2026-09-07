"""Optional Viser entrypoint for live Manager-Based DexBench MuJoCo playback."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from unilab.visualization.viser_scene import MujocoViserScene

from simtoolreal_rl_unilab.tasks.simtoolreal import (
    DEXTOOLBENCH_DATA_STRUCTURE,
    DexBenchTaskAssets,
    DexBenchTrajectory,
    ensure_dexbench_assets,
    ensure_training_assets,
    load_dexbench_trajectory,
    resolve_dexbench_task,
)
from simtoolreal_rl_unilab.visualization.dexbench_mujoco_playback import DexBenchPlaybackController

try:
    from viser.extras import ViserUrdf
except ImportError:  # pragma: no cover - optional dependency
    ViserUrdf = None  # type: ignore[assignment,misc]


def _title(value: str) -> str:
    return value.replace("_", " ").title()


def _snake(value: str) -> str:
    return value.lower().replace(" ", "_")


def _render_data(model: Any, *, start_arm_higher: bool = False) -> Any:
    import mujoco

    data = mujoco.MjData(model)
    if int(model.nkey):
        mujoco.mj_resetDataKeyframe(model, data, 0)
    if start_arm_higher:
        for joint_name, delta in (
            ("iiwa14_joint_2", -np.deg2rad(10.0)),
            ("iiwa14_joint_4", np.deg2rad(10.0)),
        ):
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            if joint_id < 0:
                raise ValueError(f"DexBench render model is missing joint {joint_name!r}")
            data.qpos[int(model.jnt_qposadr[joint_id])] += delta
    mujoco.mj_forward(model, data)
    return data


def _initial_visual_poses(
    trajectory: DexBenchTrajectory,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the authored object start and first goal poses in ``wxyz`` order."""
    start = tuple(float(value) for value in trajectory.start_pose_wxyz)
    goal_pos = np.asarray(trajectory.goal_pos[0], dtype=np.float64).reshape(3)
    goal_quat = np.asarray(trajectory.goal_quat_wxyz[0], dtype=np.float64).reshape(4)
    goal = tuple(float(value) for value in (*goal_pos, *goal_quat))
    return start, goal


def _prepare_render_model(model: Any, *, use_urdf_overlays: bool) -> None:
    """Hide physics-only and duplicate tool geoms on the render-model copy."""
    import mujoco

    for geom_id in range(int(model.ngeom)):
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if int(model.geom_group[geom_id]) == 3:
            model.geom_rgba[geom_id, 3] = 0.0
        if use_urdf_overlays and geom_name.startswith(("dex_object_visual_", "dex_goal_visual_")):
            model.geom_rgba[geom_id, 3] = 0.0
        elif not use_urdf_overlays and geom_name.startswith("dex_goal_visual_"):
            model.geom_rgba[geom_id] = (0.16, 0.86, 0.31, 0.5)


def _add_urdf_tool_overlays(
    server: Any,
    object_urdf: str | Path,
    start_pose: tuple[float, ...],
    goal_pose: tuple[float, ...],
) -> tuple[Any | None, Any | None, Any | None, Any | None]:
    """Overlay the authored tool mesh and its translucent green target."""
    if ViserUrdf is None:
        return None, None, None, None
    object_frame = server.scene.add_frame(
        "/dexbench/object",
        position=start_pose[:3],
        wxyz=start_pose[3:],
        show_axes=False,
    )
    object_visual = ViserUrdf(
        server,
        object_urdf,
        root_node_name="/dexbench/object",
    )
    goal_frame = server.scene.add_frame(
        "/dexbench/goal",
        position=goal_pose[:3],
        wxyz=goal_pose[3:],
        show_axes=False,
    )
    goal_visual = ViserUrdf(
        server,
        object_urdf,
        root_node_name="/dexbench/goal",
        mesh_color_override=(0, 255, 0, 0.5),
    )
    return object_visual, goal_visual, object_frame, goal_frame


def _resolve_playback_checkpoint(cfg: DictConfig, root_dir: str | Path) -> Path:
    """Resolve either an explicit task-root path or native run/checkpoint selectors."""
    from unilab.training import get_log_root

    from simtoolreal_rl_unilab.integrations.rlgames_sapg.checkpoint import resolve_native_checkpoint

    root = Path(root_dir).resolve()
    task_root = (get_log_root(root, cfg) / str(cfg.training.task_name)).resolve()
    selected = OmegaConf.select(cfg, "algo.checkpoint", default="-1")
    if selected not in (None, "", "-1", -1):
        candidate = Path(str(selected)).expanduser()
        candidate = candidate if candidate.is_absolute() else root / candidate
        if candidate.is_file():
            if candidate.is_symlink():
                raise ValueError("checkpoint symlinks are not trusted")
            resolved = candidate.resolve()
            if resolved.suffix != ".pth":
                raise ValueError("native checkpoint must use the .pth suffix")
            if not resolved.is_relative_to(task_root):
                raise ValueError(
                    f"explicit checkpoint must stay under the SAPG task log root: {task_root}"
                )
            return resolved
    checkpoint, _source_run = resolve_native_checkpoint(
        task_root,
        load_run=str(cfg.algo.load_run),
        checkpoint=str(selected),
    )
    return checkpoint


class DexBenchInteractiveDemo:
    def __init__(
        self, cfg: DictConfig, *, root_dir: str | Path = ROOT_DIR, server: Any = None
    ) -> None:
        self.cfg, self.root_dir, self._server = cfg, Path(root_dir).resolve(), server
        self.controller = DexBenchPlaybackController()
        self._task: DexBenchTaskAssets | None = None
        self._trajectory: DexBenchTrajectory | None = None
        self._scene = self._model = self._data = self._goal_marker = None
        self._goal_body_id: int | None = None
        self._object_visual = self._goal_visual = None
        self._object_visual_frame = self._goal_visual_frame = None
        self._category = self._object = self._task_select = None
        self._status = self._progress = self._task_markdown = None

    @property
    def server(self) -> Any:
        if self._server is None:
            try:
                import viser
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError("DexBench Viser requires: uv sync --extra viser") from exc
            port = int(OmegaConf.select(self.cfg, "dexbench.port", default=8083))
            self._server = viser.ViserServer(host="0.0.0.0", port=port)
        return self._server

    def build_gui(self) -> None:
        gui = self.server.gui
        gui.add_markdown("# DexBench MuJoCo\n### Manager-Based SimToolReal")
        placeholder = "-- Select --"
        self._category = gui.add_dropdown(
            "Category", options=[placeholder, *map(_title, DEXTOOLBENCH_DATA_STRUCTURE)]
        )
        self._object = gui.add_dropdown("Object", options=[placeholder])
        self._task_select = gui.add_dropdown("Task", options=[placeholder])
        self._status = gui.add_markdown("**Status:** empty")
        self._task_markdown = gui.add_markdown("**Task:** --")
        self._progress = gui.add_markdown("**Goal progress:** --")
        self._category.on_update(lambda _: self._on_category_change())
        self._object.on_update(lambda _: self._on_object_change())
        gui.add_button("Load").on_click(lambda _: self.load_selected_task())
        gui.add_button("Run").on_click(lambda _: self.controller.request_run())
        gui.add_button("Pause/Resume").on_click(lambda _: self.controller.toggle_pause())
        gui.add_button("Stop").on_click(lambda _: self.controller.stop())
        gui.add_button("Reset").on_click(lambda _: self.controller.reset())
        category = str(OmegaConf.select(self.cfg, "dexbench.category", default=""))
        if category in DEXTOOLBENCH_DATA_STRUCTURE:
            self._category.value = _title(category)
            self._on_category_change()
            object_name = _title(
                str(OmegaConf.select(self.cfg, "dexbench.object_name", default=""))
            )
            if object_name in self._object.options:
                self._object.value = object_name
                self._on_object_change()
            task_name = _title(str(OmegaConf.select(self.cfg, "dexbench.task_name", default="")))
            if task_name in self._task_select.options:
                self._task_select.value = task_name

    def _on_category_change(self) -> None:
        category = _snake(str(self._category.value)) if self._category is not None else ""
        if category not in DEXTOOLBENCH_DATA_STRUCTURE:
            return
        values = list(DEXTOOLBENCH_DATA_STRUCTURE[category])
        self._object.options = [_title(value) for value in values]
        self._object.value = _title(values[0])
        self._on_object_change()

    def _on_object_change(self) -> None:
        category = _snake(str(self._category.value)) if self._category is not None else ""
        name = _snake(str(self._object.value)) if self._object is not None else ""
        tasks = DEXTOOLBENCH_DATA_STRUCTURE.get(category, {}).get(name, ())
        if tasks:
            self._task_select.options = [_title(value) for value in tasks]
            self._task_select.value = _title(tasks[0])

    def _manifest_path(self) -> Path:
        configured = OmegaConf.select(self.cfg, "dexbench.manifest")
        if configured:
            path = Path(str(configured)).expanduser()
            return (self.root_dir / path).resolve() if not path.is_absolute() else path.resolve()
        return ensure_dexbench_assets() / "manifest.json"

    def load_selected_task(self) -> None:
        if any(value is None for value in (self._category, self._object, self._task_select)):
            return
        category, object_name, task_name = (
            _snake(str(self._category.value)),
            _snake(str(self._object.value)),
            _snake(str(self._task_select.value)),
        )
        try:
            source = self._manifest_path()
            ensure_training_assets()
            task = resolve_dexbench_task(source, category, object_name, task_name)
            trajectory = load_dexbench_trajectory(
                task, z_offset=float(OmegaConf.select(self.cfg, "dexbench.z_offset", default=0.03))
            )
            if task.materialized_mjcf is None:
                raise ValueError(f"{task.stable_id}: manifest has no materialized_mjcf")
            import mujoco

            self._close_scene()
            self._task, self._trajectory = task, trajectory
            self._model = mujoco.MjModel.from_xml_path(str(task.materialized_mjcf))
            self._goal_body_id = mujoco.mj_name2id(
                self._model, mujoco.mjtObj.mjOBJ_BODY, "goal_object"
            )
            _prepare_render_model(self._model, use_urdf_overlays=ViserUrdf is not None)
            self._data = _render_data(self._model, start_arm_higher=True)
            self._scene = MujocoViserScene(self.server, self._model, name_prefix="/dexbench")
            self._scene.update(self._data)
            start_pose, goal_pose = _initial_visual_poses(trajectory)
            (
                self._object_visual,
                self._goal_visual,
                self._object_visual_frame,
                self._goal_visual_frame,
            ) = _add_urdf_tool_overlays(self.server, task.object_urdf, start_pose, goal_pose)
            self._goal_marker = self.server.scene.add_icosphere(
                "/dexbench/goal_marker", radius=0.025, color=(40, 220, 80), opacity=0.65
            )
            self._goal_marker.position = goal_pose[:3]
            checkpoint = _resolve_playback_checkpoint(self.cfg, self.root_dir)
            self.controller.start(
                manifest=source,
                category=category,
                object_name=object_name,
                task_name=task_name,
                cfg=self.cfg,
                checkpoint=checkpoint,
                z_offset=float(OmegaConf.select(self.cfg, "dexbench.z_offset", default=0.03)),
                temp_root=OmegaConf.select(self.cfg, "dexbench.temp_root"),
                deterministic=bool(
                    OmegaConf.select(self.cfg, "dexbench.deterministic", default=True)
                ),
                root_dir=self.root_dir,
            )
            if self._status is not None:
                self._status.content = "**Status:** loading"
            if self._task_markdown is not None:
                self._task_markdown.content = f"**Task:** {task.stable_id}"
        except Exception as exc:
            self._close_scene()
            self.controller.last_error, self.controller.status = str(exc), "error"
            if self._status is not None:
                self._status.content = f"**Status:** error: {exc}"

    def _close_scene(self) -> None:
        self.controller.stop()
        for visual, frame in (
            (self._object_visual, self._object_visual_frame),
            (self._goal_visual, self._goal_visual_frame),
        ):
            if visual is not None:
                try:
                    visual.remove()
                except Exception:
                    pass
            if frame is not None:
                try:
                    frame.remove()
                except Exception:
                    pass
        if self._scene is not None:
            self._scene.close()
        if self._goal_marker is not None:
            self._goal_marker.remove()
        self._task = self._trajectory = None
        self._scene = self._model = self._data = self._goal_marker = None
        self._goal_body_id = None
        self._object_visual = self._goal_visual = None
        self._object_visual_frame = self._goal_visual_frame = None

    def _render_state(self, message: dict[str, object]) -> None:
        if self._scene is None or self._model is None or self._data is None:
            return
        import mujoco

        goal = np.asarray(message.get("goal_pose_wxyz", []), dtype=np.float64)
        if (
            self._goal_body_id is not None
            and self._goal_body_id >= 0
            and goal.shape == (7,)
            and np.isfinite(goal).all()
        ):
            self._model.body_pos[self._goal_body_id] = goal[:3]
            self._model.body_quat[self._goal_body_id] = goal[3:]
        snapshot = np.asarray(message.get("physics_state", []), dtype=np.float64)
        if snapshot.ndim == 1 and snapshot.size:
            try:
                mujoco.mj_setState(
                    self._model, self._data, snapshot, mujoco.mjtState.mjSTATE_FULLPHYSICS
                )
                mujoco.mj_forward(self._model, self._data)
            except (ValueError, RuntimeError):
                return
        self._scene.update(self._data)
        if self._goal_marker is not None and goal.shape == (7,) and np.isfinite(goal).all():
            self._goal_marker.position = tuple(float(value) for value in goal[:3])
        tool = np.asarray(message.get("tool_pose_wxyz", []), dtype=np.float64)
        if tool.shape == (7,) and np.isfinite(tool).all():
            if self._object_visual_frame is not None:
                self._object_visual_frame.position = tuple(float(value) for value in tool[:3])
                self._object_visual_frame.wxyz = tuple(float(value) for value in tool[3:])
        if self._goal_visual_frame is not None and goal.shape == (7,) and np.isfinite(goal).all():
            self._goal_visual_frame.position = tuple(float(value) for value in goal[:3])
            self._goal_visual_frame.wxyz = tuple(float(value) for value in goal[3:])
        if self._progress is not None:
            self._progress.content = f"**Goal progress:** {int(message.get('goal_index', 0))}/{int(message.get('goal_count', 0))}"

    def _poll_worker(self) -> None:
        latest = [m for m in self.controller.poll() if m.get("type") in {"ready", "state", "done"}]
        if latest:
            self._render_state(latest[-1])
        if self._status is not None:
            detail = getattr(self.controller, "last_error", None)
            suffix = f": {detail}" if self.controller.status == "error" and detail else ""
            self._status.content = f"**Status:** {self.controller.status}{suffix}"

    def run(self) -> None:
        hz = float(OmegaConf.select(self.cfg, "dexbench.render_hz", default=60.0))
        if not np.isfinite(hz) or hz <= 0.0:
            raise ValueError("render_hz must be positive")
        self.build_gui()
        try:
            while True:
                self._poll_worker()
                time.sleep(1.0 / hz)
        except KeyboardInterrupt:
            pass
        finally:
            self.close()

    def close(self) -> None:
        self._close_scene()


@hydra.main(
    version_base="1.3",
    config_path="../conf",
    config_name="rlgames_sapg/dexbench_mujoco_viser",
)
def main(cfg: DictConfig) -> None:
    DexBenchInteractiveDemo(cfg).run()


if __name__ == "__main__":
    main()
