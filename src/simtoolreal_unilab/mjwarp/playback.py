"""Render the visual MJCF for each logical world from its live MJWarp state."""

from __future__ import annotations

import math
import os
import time
from contextlib import ExitStack

import mujoco as mj
import numpy as np
import torch
import warp as wp
from unisim.backend.base import normalize_play_render_mode


class _World:
    def __init__(self, env, index, cfg):
        source = env.catalog.root / env.catalog.tools[env.ids[index]]["model"]
        self.model = mj.MjModel.from_xml_path(str(source))
        # The training MJCF has no scene lights. Illuminate the renderer's
        # private model so the tool stays visible against the tabletop.
        self.model.vis.headlight.ambient[:] = 0.48
        self.model.vis.headlight.diffuse[:] = 0.80
        self.data = mj.MjData(self.model)
        self.options = mj.MjvOption()
        self.options.geomgroup[3] = 0
        self.camera = mj.MjvCamera()
        self.camera.distance = cfg.cam_distance
        self.camera.elevation = cfg.cam_elevation
        self.camera.azimuth = cfg.cam_azimuth
        self.camera.lookat[:] = cfg.cam_lookat or (0, 0.25, 0.65)
        group = next(g for g in env.groups if index in g.bucket.rows)
        local = int(np.searchsorted(group.bucket.rows, index))
        device = group.env.backend.mjwarp_native_handles().device_data
        self.qpos = wp.to_torch(device.qpos)[local]
        self.table = wp.to_torch(device.mocap_pos)[local]

    def refresh(self):
        self.data.qpos[:] = self.qpos.cpu().numpy()
        self.data.mocap_pos[:] = self.table.cpu().numpy()
        mj.mj_forward(self.model, self.data)


def play(cfg, env, bridge, directory):
    """Playback uses the native policy and the same logical step as training."""
    mode = normalize_play_render_mode(cfg.play_render_mode)
    if mode == "auto":
        mode = "interactive" if os.getenv("DISPLAY") else "record"
    if cfg.play_steps <= 0:
        raise ValueError("play_steps must be positive")
    obs = bridge.initialize()
    video = None
    with ExitStack() as stack:
        if mode == "interactive":
            from mujoco import viewer

            index = int(cfg.cam_tracking_env_idx)
            if not 0 <= index < env.num_envs:
                raise ValueError("cam_tracking_env_idx is outside the playback batch")
            world = _World(env, index, cfg)
            world.refresh()
            handle = stack.enter_context(viewer.launch_passive(world.model, world.data))
            with handle.lock():
                handle.cam.lookat[:] = world.camera.lookat
                handle.cam.distance = world.camera.distance
                handle.cam.azimuth = world.camera.azimuth
                handle.cam.elevation = world.camera.elevation
                handle.opt.geomgroup[3] = 0
        elif mode == "record":
            import imageio.v2 as imageio

            video = str(directory / "play_video.mp4")
            writer = stack.enter_context(imageio.get_writer(video, fps=30, codec="libx264"))
            worlds = [_World(env, i, cfg) for i in range(env.num_envs)]
            renderers = [
                stack.enter_context(mj.Renderer(w.model, height=320, width=384)) for w in worlds
            ]
            cols = math.ceil(math.sqrt(env.num_envs))
            rows = math.ceil(env.num_envs / cols)
            grid = np.zeros((320 * rows, 384 * cols, 3), dtype=np.uint8)
        for tick in range(int(cfg.play_steps)):
            start = time.perf_counter()
            with torch.no_grad():
                obs = bridge.step(obs)
            if mode == "interactive":
                if not handle.is_running():
                    break
                with handle.lock():
                    world.refresh()
                handle.sync()
                time.sleep(max(0, 1 / 60 - (time.perf_counter() - start)))
            elif mode == "record" and tick % 2 == 0:
                for i, (w, renderer) in enumerate(zip(worlds, renderers, strict=True)):
                    w.refresh()
                    renderer.update_scene(w.data, camera=w.camera, scene_option=w.options)
                    r, c = divmod(i, cols)
                    grid[320 * r : 320 * (r + 1), 384 * c : 384 * (c + 1)] = renderer.render()
                writer.append_data(grid)
    return video
