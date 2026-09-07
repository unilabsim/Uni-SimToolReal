from __future__ import annotations

from pathlib import Path

import numpy as np

from unilab.base.entity import EntityCfg
from unilab.base.scene import SceneCfg
from unilab.managers import ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg
from simtoolreal_rl_unilab.tasks.simtoolreal import (
    DexBenchTaskAssets,
    DexBenchTrajectory,
    SimToolRealActionCfg,
    SimToolRealManagerBasedEnvCfg,
    SimToolRealWrenchCfg,
    build_dexbench_evaluation_model_pool,
    make_dexbench_manager_based_env,
)


def _unused_term(*_args, **_kwargs):
    raise AssertionError("the fake factory must not execute manager terms")


def _task(tmp_path: Path) -> DexBenchTaskAssets:
    scene = tmp_path / "materialized.xml"
    scene.write_text(
        '<mujoco><keyframe><key name="dexbench_start"/></keyframe></mujoco>',
        encoding="utf-8",
    )
    return DexBenchTaskAssets(
        source_root=tmp_path,
        category="hammer",
        object_name="claw_hammer",
        task_name="swing_side",
        object_urdf=scene,
        decomposed_urdf=scene,
        table_urdf=scene,
        trajectory=scene,
        object_scale=(2.5, 0.5, 0.4),
        mass=1.25,
        com=(0.1, 0.2, 0.3),
        full_inertia=(1.0, 2.0, 3.0, 0.1, 0.2, 0.3),
        stable_id="hammer/claw_hammer/swing_side",
        manifest_path=tmp_path / "manifest.json",
        materialized_mjcf=scene,
    )


def test_dexbench_pool_is_one_model_and_manifest_metadata(tmp_path: Path) -> None:
    task = _task(tmp_path)
    import mujoco

    mujoco.MjModel.from_xml_path(str(task.materialized_mjcf))
    pool = build_dexbench_evaluation_model_pool(task, num_envs=3)
    try:
        assert pool.scenes.model_files == (str(task.materialized_mjcf.resolve()),)
        assert pool.plan.model_assignments.shape == (3,)
        assert pool.plan.model_assignments.tolist() == [0, 0, 0]
        spec = pool.tool_specs[0]
        assert spec.object_scale == task.object_scale
        assert spec.mass == task.mass
        assert spec.com == task.com
        assert spec.diaginertia == task.full_inertia[:3]
    finally:
        pool.scenes.cleanup.cleanup()


def test_dexbench_env_helper_replaces_scene_and_fixed_trajectory(
    tmp_path: Path, monkeypatch
) -> None:
    task = _task(tmp_path)
    trajectory = DexBenchTrajectory(
        start_pose_wxyz=(0.0, 0.0, 0.7, 1.0, 0.0, 0.0, 0.0),
        goal_pos=np.asarray([[0.1, 0.2, 0.3], [0.2, 0.3, 0.4]], dtype=np.float32),
        goal_quat_wxyz=np.asarray([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
    )
    cfg = SimToolRealManagerBasedEnvCfg(
        scene=SceneCfg(model_file="placeholder.xml", entities={}),
        actions={
            "robot": SimToolRealActionCfg(
                entity_name="robot",
                use_action_delay=True,
                wrench=SimToolRealWrenchCfg(
                    enabled=True,
                    force_scale=20.0,
                    torque_scale=2.0,
                    force_prob_range=(0.001, 0.1),
                    torque_prob_range=(0.001, 0.1),
                ),
            )
        },
        observations={
            "policy": ObservationGroupCfg(
                terms={
                    "joint_pos": ObservationTermCfg(
                        func=_unused_term,
                        params={
                            "use_obs_delay": True,
                            "use_object_state_delay_noise": True,
                            "object_state_xyz_noise_std": 0.01,
                            "object_state_rotation_noise_degrees": 5.0,
                            "joint_velocity_obs_noise_std": 0.1,
                        },
                    )
                },
                enable_corruption=True,
            )
        },
        terminations={
            "lifecycle": TerminationTermCfg(
                func=_unused_term,
                params={"eval_success_tolerance": None, "success_steps": 10},
            ),
            "max_success": TerminationTermCfg(func=_unused_term, params={"max_successes": 50}),
        },
    )
    # ``apply_cfg_overrides`` may leave a Hydra scene mapping unmaterialized;
    # the task-owned evaluation helper must restore the typed entity contract.
    cfg.scene.entities = {"robot": {"root_body_name": "robot"}}
    captured: dict[str, object] = {}

    def fake_factory(owner_cfg, *, model_pool, num_envs, backend_type):
        captured.update(cfg=owner_cfg, pool=model_pool, num_envs=num_envs, backend=backend_type)
        return object()

    monkeypatch.setattr(
        "simtoolreal_rl_unilab.tasks.simtoolreal.variants.make_simtoolreal_manager_based_env",
        fake_factory,
    )
    try:
        env = make_dexbench_manager_based_env(cfg, task, trajectory)
        assert env is not None
        owner_cfg = captured["cfg"]
        assert isinstance(owner_cfg.scene.entities["robot"], EntityCfg)
        assert owner_cfg.scene.model_file == str(task.materialized_mjcf.resolve())
        assert owner_cfg.scene.default_keyframe_name == "dexbench_start"
        assert owner_cfg.reset.fixed_start_pose == trajectory.start_pose_wxyz
        assert owner_cfg.reset.fixed_trajectory_count == 1
        assert owner_cfg.reset.start_arm_higher is True
        assert owner_cfg.reset.reset_position_noise_x == 0.0
        assert owner_cfg.reset.reset_position_noise_y == 0.0
        assert owner_cfg.reset.reset_position_noise_z == 0.0
        assert owner_cfg.reset.reset_dof_pos_random_interval_arm == 0.0
        assert owner_cfg.reset.reset_dof_pos_random_interval_fingers == 0.0
        assert owner_cfg.reset.reset_dof_vel_random_interval == 0.0
        assert owner_cfg.domain_randomization.object_scale_noise_multiplier_range == (1.0, 1.0)
        action = owner_cfg.actions["robot"]
        assert action.use_action_delay is False
        assert action.wrench.enabled is False
        assert action.wrench.force_scale == 0.0
        assert action.wrench.torque_scale == 0.0
        assert action.wrench.force_prob_range == (0.0001, 0.0001)
        assert action.wrench.torque_prob_range == (0.0001, 0.0001)
        policy = owner_cfg.observations["policy"]
        assert policy.enable_corruption is False
        params = policy.terms["joint_pos"].params
        assert params["use_obs_delay"] is False
        assert params["use_object_state_delay_noise"] is False
        assert params["object_state_xyz_noise_std"] == 0.0
        assert params["object_state_rotation_noise_degrees"] == 0.0
        assert params["joint_velocity_obs_noise_std"] == 0.0
        assert owner_cfg.terminations["lifecycle"].params["eval_success_tolerance"] == 0.01
        assert owner_cfg.terminations["lifecycle"].params["success_steps"] == 1
        assert owner_cfg.terminations["max_success"].params["max_successes"] == 2
        assert not {"assets", "goal", "termination"} & set(vars(owner_cfg))
        assert captured["pool"].plan.model_assignments.shape == (1,)

        # Evaluation materialization must not mutate the reusable training owner.
        assert cfg.reset.start_arm_higher is False
        assert cfg.actions["robot"].use_action_delay is True
        assert cfg.actions["robot"].wrench.enabled is True
        assert cfg.observations["policy"].enable_corruption is True
        assert cfg.observations["policy"].terms["joint_pos"].params["use_obs_delay"] is True
        assert cfg.terminations["lifecycle"].params["success_steps"] == 10
        assert cfg.terminations["max_success"].params["max_successes"] == 50
    finally:
        pool = captured.get("pool")
        if pool is not None:
            pool.scenes.cleanup.cleanup()


def test_normal_training_owner_keeps_six_type_fifty_pool_defaults() -> None:
    cfg = SimToolRealManagerBasedEnvCfg()
    assert tuple(cfg.model_pool_handle_head_types) == (
        "hammer",
        "screwdriver",
        "marker",
        "spatula",
        "eraser",
        "brush",
    )
    assert cfg.model_pool_num_assets_per_type == 50
