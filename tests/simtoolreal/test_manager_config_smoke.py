"""Hydra/registry construction smoke for the SimToolReal MuJoCo owner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig
from unilab.base import registry
from unilab.base.config_adapter import BackendAdapter

from simtoolreal_rl_unilab.tasks.simtoolreal import (
    SIMTOOLREAL_ACTUATOR_NAMES,
    SIMTOOLREAL_CANONICAL_JOINT_NAMES,
    simtoolreal_observation,
)

ROOT_DIR = Path(__file__).parents[2]
CONF_DIR = ROOT_DIR / "src" / "simtoolreal_rl_unilab" / "conf" / "ppo"


def _compose_owner() -> DictConfig:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base="1.3"):
        return compose("config", overrides=["task=simtoolreal/mujoco"])


def test_simtoolreal_mujoco_owner_composes_with_explicit_manager_contract() -> None:
    cfg = _compose_owner()

    assert cfg.training.task_name == "SimToolReal"
    assert cfg.training.sim_backend == "mujoco"
    assert cfg.env.scene.model_file == "src/simtoolreal_rl_unilab/assets/kuka_sharpa/scene.xml"
    assert cfg.env.scene.default_keyframe_name == "home"
    assert tuple(cfg.env.scene.entities) == ("robot", "object", "table", "palm", "fingertips")
    assert cfg.env.sim_dt == pytest.approx(1.0 / 120.0)
    assert cfg.env.ctrl_dt == pytest.approx(1.0 / 60.0)
    assert cfg.env.max_episode_seconds == pytest.approx(10.0)
    assert cfg.env.terminations.time_out.params.max_episode_steps == 600
    lifecycle_params = cfg.env.terminations.lifecycle.params
    assert lifecycle_params.goal_sampling_type == "delta"
    assert lifecycle_params.delta_goal_distance == pytest.approx(0.1)
    assert lifecycle_params.tolerance_curriculum_interval == 3000
    assert cfg.env.model_pool_handle_head_types == [
        "hammer",
        "screwdriver",
        "marker",
        "spatula",
        "eraser",
        "brush",
    ]
    assert cfg.env.model_pool_num_assets_per_type == 50
    assert cfg.env.model_pool_seed == 42
    assert cfg.env.model_pool_shuffle is True
    assert cfg.env.model_pool_temp_root is None
    assert cfg.env.reset.object_pose_mode == "source_random"
    assert cfg.env.reset.fixed_trajectory_file == ""
    assert cfg.env.reset.fixed_trajectory_count == 0
    assert tuple(cfg.env.domain_randomization.object_scale_noise_multiplier_range) == (1.0, 1.0)

    actions = cfg.env.actions.robot
    assert actions.entity_name == "robot"
    assert tuple(actions.joint_names) == SIMTOOLREAL_CANONICAL_JOINT_NAMES
    assert tuple(actions.actuator_names) == SIMTOOLREAL_ACTUATOR_NAMES
    assert actions.wrench.enabled is True
    assert actions.wrench.force_scale == pytest.approx(20.0)
    assert actions.wrench.torque_scale == pytest.approx(2.0)

    assert list(cfg.env.observations.policy.terms) == [
        "joint_pos",
        "joint_vel",
        "prev_action_targets",
        "palm_pos",
        "palm_rot",
        "object_rot",
        "fingertip_pos_rel_palm",
        "keypoints_rel_palm",
        "keypoints_rel_goal",
        "object_scales",
    ]
    assert list(cfg.reward) == [
        "lifting_rew",
        "lift_bonus_rew",
        "fingertip_delta_rew",
        "keypoint_rew",
        "kuka_actions_penalty",
        "hand_actions_penalty",
        "bonus_rew",
    ]
    assert cfg.env.observations.policy.terms.joint_pos.params.mode == "actor"
    assert cfg.env.observations.critic.terms.joint_pos.params.mode == "critic"


def test_simtoolreal_mujoco_owner_resets_and_steps_through_registry() -> None:
    cfg = _compose_owner()
    registry.ensure_registries()

    env_override = BackendAdapter(
        cfg, root_dir=ROOT_DIR, algo_name="ppo"
    ).build_task_env_cfg_override()
    # Keep this test a minimum construction smoke while retaining the owner's
    # production pool defaults in the composition assertion above.
    env_override["model_pool_handle_head_types"] = ["eraser"]
    env_override["model_pool_num_assets_per_type"] = 1
    env = registry.make(
        "SimToolReal",
        sim_backend="mujoco",
        num_envs=1,
        env_cfg_override=env_override,
    )
    try:
        obs, info = env.reset()
        assert isinstance(obs, dict)
        assert isinstance(info, dict)
        assert isinstance(obs["obs"], np.ndarray)
        assert obs["obs"].shape == (1, 140)
        assert np.isfinite(obs["obs"]).all()
        assert env.action_space.shape == (29,)

        reset_joint_pos = env.scene["robot"].data.joint_pos.copy()
        state = env.step(np.ones((1, env.action_space.shape[0]), dtype=np.float32))
        assert not np.array_equal(env.scene["robot"].data.joint_pos, reset_joint_pos)
        assert isinstance(state.obs, dict)
        assert state.obs["obs"].shape == obs["obs"].shape
        assert np.isfinite(state.obs["obs"]).all()
        assert np.isfinite(state.reward).all()

        cached = simtoolreal_observation(env, "palm_pos", mode="clean").copy()
        env._invalidate_simtoolreal_observation_cache()
        env.simtoolreal_runtime.palm_pos[:, 0] += 0.05
        env.simtoolreal_runtime.sensor_state_step = env.step_counter
        refreshed = simtoolreal_observation(env, "palm_pos", mode="clean")
        assert not np.array_equal(refreshed, cached)
    finally:
        env.close()


def test_simtoolreal_registry_rejects_unsupported_backend() -> None:
    registry.ensure_registries()
    with pytest.raises(ValueError, match="does not support simulation backend 'motrix'"):
        registry.make(
            "SimToolReal",
            sim_backend="motrix",
            env_cfg_override={"max_episode_seconds": 10.0},
        )


@pytest.mark.parametrize("enabled", [False, True])
def test_start_arm_higher_real_mujoco_partial_reset(enabled: bool) -> None:
    cfg = _compose_owner()
    cfg.env.reset.start_arm_higher = enabled
    cfg.env.reset.reset_dof_pos_random_interval_arm = 0.0
    cfg.env.reset.reset_dof_pos_random_interval_fingers = 0.0
    cfg.env.reset.reset_dof_vel_random_interval = 0.0
    registry.ensure_registries()
    override = BackendAdapter(cfg, root_dir=ROOT_DIR, algo_name="ppo").build_task_env_cfg_override()
    override["model_pool_handle_head_types"] = ["eraser"]
    override["model_pool_num_assets_per_type"] = 1
    env = registry.make("SimToolReal", sim_backend="mujoco", num_envs=2, env_cfg_override=override)
    try:
        env.reset(seed=13)
        defaults = env.scene["robot"].data.default_joint_pos.copy()
        expected = defaults.copy()
        if enabled:
            expected[:, 1] -= np.deg2rad(10.0)
            expected[:, 3] += np.deg2rad(10.0)
        np.testing.assert_allclose(env.scene["robot"].data.joint_pos, expected, atol=1e-6)
        env.step(np.zeros((2, 29), dtype=np.float32))
        unselected = env.scene["robot"].data.joint_pos[0].copy()
        obs, info = env.reset(env_ids=np.asarray([1], dtype=np.int32))
        assert isinstance(obs, dict) and isinstance(info, dict)
        np.testing.assert_allclose(env.scene["robot"].data.joint_pos[1], expected[1], atol=1e-6)
        np.testing.assert_array_equal(env.scene["robot"].data.joint_pos[0], unselected)
        np.testing.assert_array_equal(env.scene["robot"].data.default_joint_pos, defaults)
    finally:
        env.close()


@pytest.mark.slow
def test_representative_handle_head_pool_compiles_and_steps_in_real_mujoco() -> None:
    """Compile one generated pair for every default handle-head family."""
    cfg = _compose_owner()
    cfg.env.model_pool_num_assets_per_type = 1
    registry.ensure_registries()
    override = BackendAdapter(cfg, root_dir=ROOT_DIR, algo_name="ppo").build_task_env_cfg_override()
    env = registry.make(
        "SimToolReal",
        sim_backend="mujoco",
        num_envs=6,
        env_cfg_override=override,
    )
    try:
        obs, info = env.reset(seed=19)
        assert isinstance(obs, dict) and isinstance(info, dict)
        assert env.simtoolreal_model_pool.plan.model_variants
        assert len(env.simtoolreal_model_pool.plan.model_variants) == 12
        assert env.simtoolreal_model_pool.plan.model_assignments.shape == (6,)
        state = env.step(np.zeros((6, 29), dtype=np.float32))
        assert np.isfinite(state.reward).all()
        assert np.isfinite(state.obs["obs"]).all()
    finally:
        env.close()


@pytest.mark.slow
def test_real_mujoco_autoreset_preserves_dict_final_observation_contract() -> None:
    cfg = _compose_owner()
    cfg.env.max_episode_seconds = cfg.env.sim_dt
    cfg.env.terminations.time_out.params.max_episode_steps = 1
    cfg.env.model_pool_num_assets_per_type = 1
    registry.ensure_registries()
    override = BackendAdapter(cfg, root_dir=ROOT_DIR, algo_name="ppo").build_task_env_cfg_override()
    env = registry.make("SimToolReal", sim_backend="mujoco", num_envs=2, env_cfg_override=override)
    try:
        obs, info = env.reset(seed=23)
        state = env.step(np.zeros((2, 29), dtype=np.float32))
        assert isinstance(obs, dict) and isinstance(info, dict)
        np.testing.assert_array_equal(state.truncated, [True, True])
        assert isinstance(state.final_observation, dict)
        assert isinstance(state.info["final_observation"], dict)
        np.testing.assert_array_equal(state.info["_final_observation"], [True, True])
        assert state.final_observation["obs"].shape == obs["obs"].shape
        assert np.isfinite(state.final_observation["obs"]).all()
        assert state.obs["obs"].shape == obs["obs"].shape
        assert np.isfinite(state.reward).all()
    finally:
        env.close()


def test_real_mujoco_wrench_uses_assigned_tool_masses() -> None:
    cfg = _compose_owner()
    cfg.env.model_pool_handle_head_types = ["hammer", "eraser"]
    cfg.env.model_pool_num_assets_per_type = 1
    registry.ensure_registries()
    override = BackendAdapter(cfg, root_dir=ROOT_DIR, algo_name="ppo").build_task_env_cfg_override()
    env = registry.make("SimToolReal", sim_backend="mujoco", num_envs=2, env_cfg_override=override)
    try:
        env.reset(seed=31)
        action = env.action_manager.get_term("robot")
        expected = np.asarray(
            [
                env.simtoolreal_model_pool.tool_specs[i].mass
                for i in env.simtoolreal_model_pool.plan.model_assignments
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(action._wrench_mass, expected)
        assert np.unique(expected).size == 2
    finally:
        env.close()
