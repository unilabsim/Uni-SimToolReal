"""Direct DexToolBench loading, deterministic resets and fixed-goal playback."""

import mujoco
import numpy as np
import pytest
import torch

from simtoolreal_unilab.dextoolbench.worker import _state
from simtoolreal_unilab.mjwarp.catalog import Catalog
from simtoolreal_unilab.mjwarp.physics import verify_robot
from simtoolreal_unilab.tasks.dextoolbench.catalog import (
    all_tasks,
    find_task,
    load_trajectory,
    scene_path,
)
from simtoolreal_unilab.tasks.dextoolbench.env_cfg import (
    DexToolBenchEnvCfg,
    build_dextoolbench_env_cfg_override,
)

TASK = ("hammer", "claw_hammer", "swing_down")


def test_direct_evaluation_has_no_generated_pool(tmp_path):
    count = 0
    for task in all_tasks():
        key = "/".join((task.category, task.object_name, task.task_name))
        catalog = Catalog(tmp_path, dex_task=key)
        (entry,) = catalog.tools
        assert entry["model"] == str(scene_path(task)) and entry["topology"] == "mesh"
        count += len(entry["goals"])
        model = mujoco.MjModel.from_xml_path(entry["model"])
        verify_robot(model, catalog, evaluation=True)
    assert count == 954 and not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="exactly one"):
        DexToolBenchEnvCfg().environment(2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA MJWarp")
def test_registry_builds_single_env_and_keeps_obs_action_contract():
    from unilab.base import registry

    env = registry.make(
        "DexToolBench",
        sim_backend="mjwarp",
        env_cfg_override=build_dextoolbench_env_cfg_override(*TASK),
        num_envs=1,
    )
    try:
        obs, _ = env.reset()
        assert obs["obs"].shape == (1, 140) and obs["critic"].shape == (1, 162)
        old = obs["obs"].clone()
        state = env.step(torch.zeros((1, 29), device=env.device))
        torch.testing.assert_close(obs["obs"], old)
        assert torch.isfinite(state.obs["obs"]).all() and torch.isfinite(state.reward).all()
        worker_state = _state(env)
        assert worker_state["joint_pos"].shape == (29,)
        assert (
            worker_state["object_pose_wxyz"].shape == worker_state["goal_pose_wxyz"].shape == (7,)
        )
        task = env.backend.groups[0].task
        assert task.spec.evaluation and task.wrench.count_nonzero() == 0
        np.testing.assert_allclose(task.scale[0].cpu(), (2.5, 0.5625, 0.375))
        expected_arm = [-1.571, 1.396467074, 0, 1.5505329252, 0, 1.485, 1.308]
        np.testing.assert_allclose(task.home[:7].cpu(), expected_arm, atol=1e-5)
        tr = load_trajectory(find_task(*TASK))
        np.testing.assert_allclose(worker_state["goal_pose_wxyz"], tr["goals_wxyz"][0], atol=1e-6)
        xyz = worker_state["object_pose_wxyz"][:3]
        np.testing.assert_allclose(xyz[:2], tr["start_pose_wxyz"][:2], atol=1e-5)
        assert tr["start_pose_wxyz"][2] - 0.03 < xyz[2] < tr["start_pose_wxyz"][2]
        task.goal[0].copy_(torch.as_tensor(worker_state["object_pose_wxyz"], device=env.device))
        env.step(torch.zeros((1, 29), device=env.device))
        assert int(task.successes[0]) == 1
        np.testing.assert_allclose(task.goal[0].cpu(), tr["goals_wxyz"][1], atol=1e-6)
    finally:
        env.close()
