from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import simtoolreal_rl_unilab.tasks.simtoolreal.variants as variants_module
from simtoolreal_rl_unilab.tasks.simtoolreal.variants import (
    MaterializedSimToolRealModelPool,
    apply_simtoolreal_model_pool,
    build_simtoolreal_init_plan,
)


def _xml(tmp_path: Path, name: str) -> str:
    path = tmp_path / name
    path.write_text("<mujoco><worldbody/></mujoco>", encoding="utf-8")
    return str(path)


def test_variant_entity_contract_checks_declared_names_across_sources(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    from unilab.base.entity import EntityCfg

    first = tmp_path / "first.xml"
    second = tmp_path / "second.xml"
    first.write_text(
        "<mujoco><worldbody><body name='robot'/></worldbody></mujoco>", encoding="utf-8"
    )
    second.write_text(
        "<mujoco><worldbody><body name='robot'/></worldbody></mujoco>", encoding="utf-8"
    )
    pool = MaterializedSimToolRealModelPool(
        tool_specs=(),
        scenes=SimpleNamespace(model_files=(str(first), str(second)), cleanup=SimpleNamespace()),
        plan=SimpleNamespace(model_assignments=np.array([0], dtype=np.int32), model_variants=()),
    )

    variants_module.validate_simtoolreal_variant_entity_contract(
        pool,
        {"robot": EntityCfg(root_body_name="robot")},
    )

    second.write_text(
        "<mujoco><worldbody><body name='other'/></worldbody></mujoco>", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="variant 1.*robot"):
        variants_module.validate_simtoolreal_variant_entity_contract(
            pool,
            {"robot": EntityCfg(root_body_name="robot")},
        )


def test_model_pool_plan_keeps_explicit_assignments_and_cold_resolved_sources(tmp_path) -> None:
    sources = tuple(_xml(tmp_path, f"tool_{index}.xml") for index in range(600))
    assignments = np.arange(12, dtype=np.int32) % 600

    plan = build_simtoolreal_init_plan(
        sources,
        model_assignments=assignments,
        num_envs=12,
    )

    assert len(plan.model_variants) == 600
    np.testing.assert_array_equal(plan.model_assignments, assignments)
    assert all(
        variant.source_model_file == sources[index]
        for index, variant in enumerate(plan.model_variants)
    )
    assert not plan.model_assignments.flags.writeable


def test_model_pool_plan_defaults_to_stable_round_robin_assignment(tmp_path) -> None:
    sources = tuple(_xml(tmp_path, f"tool_{index}.xml") for index in range(3))

    plan = build_simtoolreal_init_plan(sources, model_assignments=None, num_envs=8)

    np.testing.assert_array_equal(plan.model_assignments, [0, 1, 2, 0, 1, 2, 0, 1])


@pytest.mark.parametrize(
    ("sources", "assignments", "num_envs", "error"),
    [
        ((), None, 1, "at least one model"),
        (("missing.xml",), None, 1, "does not exist"),
        (("model.xml",), [0, 1], 1, "shape"),
    ],
)
def test_model_pool_plan_rejects_invalid_cold_path_inputs(
    tmp_path: Path,
    sources: tuple[str, ...],
    assignments,
    num_envs: int,
    error: str,
) -> None:
    resolved_sources = tuple(
        _xml(tmp_path, value) if value == "model.xml" else value for value in sources
    )

    with pytest.raises((FileNotFoundError, ValueError), match=error):
        build_simtoolreal_init_plan(
            resolved_sources,
            model_assignments=assignments,
            num_envs=num_envs,
        )


def test_tool_scene_materializer_keeps_compiler_asset_directory(tmp_path: Path) -> None:
    scene = tmp_path / "scene.xml"
    scene.write_text(
        "<mujoco><compiler meshdir='assets'/><asset><mesh name='marker' file='marker.stl'/></asset>"
        "<worldbody><body name='base'/></worldbody></mujoco>",
        encoding="utf-8",
    )
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "marker.stl").write_text(
        "solid marker\nendsolid marker\n", encoding="utf-8"
    )

    from simtoolreal_rl_unilab.tasks.simtoolreal.tool_assets import materialize_tool_scenes
    from simtoolreal_rl_unilab.tasks.simtoolreal.tool_catalog import build_tool_catalog

    scenes = materialize_tool_scenes(
        str(scene),
        build_tool_catalog(("eraser",), num_per_type=1, seed=42, shuffle=False),
        temp_root=tmp_path,
    )
    try:
        generated = Path(scenes.model_files[0]).read_text(encoding="utf-8")
        assert (Path(scenes.model_files[0]).parent / "assets").is_dir()
        assert "file='marker.stl'" in generated
    finally:
        scenes.cleanup.cleanup()


def test_tool_scene_materializer_compiles_included_robot_with_downloaded_meshes(
    tmp_path: Path,
) -> None:
    """Included robot meshdirs remain valid after cold-path scene generation.

    MuJoCo resolves a relative ``meshdir`` from an included XML against the
    generated top-level file.  This fixture mirrors the downloaded Kuka/Sharpa
    layout (``robot.xml`` + ``meshes/<...>``) and ensures the generated scene
    compiles without source-tree aliases.
    """

    mujoco = pytest.importorskip("mujoco")
    source_mesh_dir = tmp_path / "meshes" / "robot_meshes"
    source_mesh_dir.mkdir(parents=True)
    (source_mesh_dir / "marker.obj").write_text(
        "v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nv 0 0 0.1\nf 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n",
        encoding="utf-8",
    )
    (tmp_path / "robot.xml").write_text(
        '<mujoco model="robot"><compiler angle="radian" meshdir="meshes"/>'
        '<asset><mesh name="marker" file="robot_meshes/marker.obj"/></asset>'
        '<worldbody><body name="robot"><geom type="mesh" mesh="marker"/>'
        "</body></worldbody></mujoco>",
        encoding="utf-8",
    )
    scene = tmp_path / "scene.xml"
    scene.write_text(
        '<mujoco model="scene"><include file="robot.xml"/><worldbody></worldbody></mujoco>',
        encoding="utf-8",
    )

    from simtoolreal_rl_unilab.tasks.simtoolreal.tool_assets import materialize_tool_scenes
    from simtoolreal_rl_unilab.tasks.simtoolreal.tool_catalog import build_tool_catalog

    scenes = materialize_tool_scenes(
        str(scene),
        build_tool_catalog(("eraser",), num_per_type=1, seed=42, shuffle=False),
        temp_root=tmp_path,
    )
    try:
        generated = Path(scenes.model_files[0])
        model = mujoco.MjModel.from_xml_path(str(generated))
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot") >= 0
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object") >= 0
        copied_robot = generated.parent / "robot.xml"
        assert copied_robot.is_file()
        assert str((tmp_path / "meshes").resolve()) in copied_robot.read_text(encoding="utf-8")
    finally:
        scenes.cleanup.cleanup()


def test_model_pool_is_applied_through_declared_backend_contract_before_materialize() -> None:
    class Backend:
        backend_type = "mujoco"

        def __init__(self) -> None:
            self.calls: list[str] = []

        def apply_init_randomization(self, plan) -> None:
            self.calls.append(f"init:{len(plan.model_variants)}")

        def materialize(self) -> None:
            self.calls.append("materialize")

    plan = SimpleNamespace(model_variants=(object(),))
    pool = MaterializedSimToolRealModelPool(tool_specs=(), scenes=None, plan=plan)
    backend = Backend()

    apply_simtoolreal_model_pool(pool, backend)
    backend.materialize()

    assert backend.calls == ["init:1", "materialize"]


def test_simtoolreal_startup_term_applies_pool_before_backend_materialize() -> None:
    class Backend:
        backend_type = "mujoco"

        def __init__(self) -> None:
            self.calls: list[str] = []

        def apply_init_randomization(self, plan) -> None:
            self.calls.append(f"init:{len(plan.model_variants)}")

        def materialize(self) -> None:
            self.calls.append("materialize")

    backend = Backend()
    pool = MaterializedSimToolRealModelPool(
        tool_specs=(),
        scenes=None,
        plan=SimpleNamespace(model_variants=(object(),)),
    )
    env = SimpleNamespace(
        simtoolreal_backend=backend,
        simtoolreal_model_pool=pool,
        simtoolreal_model_pool_applied=False,
    )

    variants_module.simtoolreal_model_pool_startup(env, None)
    backend.materialize()

    assert backend.calls == ["init:1", "materialize"]
    assert env.simtoolreal_model_pool_applied is True


def test_simtoolreal_env_injects_reserved_startup_event(monkeypatch, tmp_path: Path) -> None:
    from unilab.base.scene import SceneCfg
    from unilab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg

    captured: dict[str, object] = {}

    def fake_init(self, cfg, backend, num_envs) -> None:
        captured["cfg"] = cfg
        captured["backend"] = backend
        captured["num_envs"] = num_envs

    monkeypatch.setattr(ManagerBasedRlEnv, "__init__", fake_init)
    pool = MaterializedSimToolRealModelPool(
        tool_specs=(),
        scenes=SimpleNamespace(
            model_files=(_xml(tmp_path, "variant.xml"),), cleanup=SimpleNamespace()
        ),
        plan=SimpleNamespace(model_assignments=np.array([0], dtype=np.int32), model_variants=()),
    )
    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(model_file="common.xml", entities={"robot": {"root_body_name": "robot"}}),
        max_episode_seconds=1.0,
    )
    backend = SimpleNamespace(backend_type="mujoco")

    variants_module.SimToolRealManagerBasedEnv(cfg, backend, 1, pool)

    owner_cfg = captured["cfg"]
    startup_cfg = owner_cfg.events["simtoolreal_model_pool_startup"]
    assert startup_cfg.mode == "startup"
    assert startup_cfg.func is variants_module.simtoolreal_model_pool_startup
    reset_cfg = owner_cfg.events["simtoolreal_reset"]
    assert reset_cfg.mode == "reset"
    assert reset_cfg.func is variants_module.simtoolreal_reset_event
    pose_cfg = owner_cfg.events["simtoolreal_reset_pose"]
    assert pose_cfg.mode == "reset"
    assert pose_cfg.func is variants_module.simtoolreal_reset_pose_event


def test_simtoolreal_runtime_keeps_assigned_model_scales_across_partial_reset(monkeypatch) -> None:
    from unilab.base.scene import SceneCfg
    from unilab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg

    monkeypatch.setattr(ManagerBasedRlEnv, "__init__", lambda self, cfg, backend, num_envs: None)
    pool = MaterializedSimToolRealModelPool(
        tool_specs=(
            SimpleNamespace(object_scale=(2.0, 2.1, 2.2), mass=2.0),
            SimpleNamespace(object_scale=(3.0, 3.1, 3.2), mass=3.0),
        ),
        scenes=SimpleNamespace(model_files=("a.xml", "b.xml"), cleanup=SimpleNamespace()),
        plan=SimpleNamespace(
            model_assignments=np.asarray([1, 0], dtype=np.int32), model_variants=()
        ),
    )
    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(model_file="common.xml", entities={"robot": {"root_body_name": "robot"}}),
        max_episode_seconds=1.0,
    )
    env = variants_module.SimToolRealManagerBasedEnv(
        cfg, SimpleNamespace(backend_type="mujoco"), 2, pool
    )

    np.testing.assert_allclose(
        env.simtoolreal_runtime.object_scales, [[3.0, 3.1, 3.2], [2.0, 2.1, 2.2]]
    )
    env.simtoolreal_runtime.reset(np.asarray([0], dtype=np.int32))
    np.testing.assert_allclose(
        env.simtoolreal_runtime.object_scales, [[3.0, 3.1, 3.2], [2.0, 2.1, 2.2]]
    )


def test_simtoolreal_owner_promotes_engine_autoreset_to_termination(
    monkeypatch,
) -> None:
    runtime = variants_module.SimToolRealRuntime.create(2)
    runtime.reward_terms = {
        name: np.zeros(2, dtype=np.float32)
        for name in (
            "lifting_rew",
            "lift_bonus_rew",
            "fingertip_delta_rew",
            "keypoint_rew",
            "kuka_actions_penalty",
            "hand_actions_penalty",
            "bonus_rew",
            "total_reward",
        )
    }
    object_data = SimpleNamespace(
        root_link_pos_w=np.asarray([[0.0, 0.0, 0.5], [0.0, 0.0, 0.7]], dtype=np.float32),
        root_link_quat_w=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)).astype(np.float32),
        root_link_lin_vel_w=np.zeros((2, 3), dtype=np.float32),
        root_link_ang_vel_w=np.zeros((2, 3), dtype=np.float32),
    )
    env = variants_module.SimToolRealManagerBasedEnv.__new__(
        variants_module.SimToolRealManagerBasedEnv
    )
    env._num_envs = 2
    env.simtoolreal_runtime = runtime
    env.simtoolreal_backend = SimpleNamespace(
        get_step_autoreset_mask=lambda: np.asarray([False, True], dtype=np.bool_)
    )
    env.termination_manager = SimpleNamespace(
        get_term_cfg=lambda name: SimpleNamespace(
            func=SimpleNamespace(current_success_tolerance=0.075)
        )
    )
    env.scene = {"object": SimpleNamespace(data=object_data)}
    env.action_manager = SimpleNamespace(
        get_term=lambda name: SimpleNamespace(reset=lambda env_ids: None)
    )
    env.reset_terminated = np.zeros(2, dtype=np.bool_)
    env.reset_buf = np.zeros(2, dtype=np.bool_)
    state = SimpleNamespace(
        terminated=np.zeros(2, dtype=np.bool_),
        info={"log": {}, "steps": np.zeros(2, dtype=np.int64)},
    )
    monkeypatch.setattr(
        variants_module.ManagerBasedRlEnv,
        "_update_state_in_read_phase",
        lambda self, value: value,
    )

    result = env._update_state_in_read_phase(state)

    np.testing.assert_array_equal(result.terminated, [False, True])
    np.testing.assert_array_equal(env.reset_terminated, [False, True])
    np.testing.assert_array_equal(env.reset_buf, [False, True])


def test_simtoolreal_owner_publishes_task_owned_log_contract(monkeypatch) -> None:
    runtime = variants_module.SimToolRealRuntime.create(2)
    runtime.reward_terms = {
        name: np.asarray(values, dtype=np.float32)
        for name, values in {
            "lifting_rew": [1.0, 3.0],
            "lift_bonus_rew": [2.0, 4.0],
            "fingertip_delta_rew": [3.0, 5.0],
            "keypoint_rew": [4.0, 6.0],
            "kuka_actions_penalty": [-1.0, -3.0],
            "hand_actions_penalty": [-2.0, -4.0],
            "bonus_rew": [10.0, 14.0],
            "total_reward": [17.0, 25.0],
        }.items()
    }
    runtime.is_success[:] = [True, False]
    runtime.successes[:] = [4, 6]
    runtime.previous_episode_successes[:] = [2, 8]
    runtime.lifted[:] = [True, False]
    runtime.keypoints_max_dist[:] = [0.25, 0.5]
    env = variants_module.SimToolRealManagerBasedEnv.__new__(
        variants_module.SimToolRealManagerBasedEnv
    )
    env._num_envs = 2
    env.simtoolreal_runtime = runtime
    env.simtoolreal_backend = SimpleNamespace(
        get_step_autoreset_mask=lambda: np.zeros(2, dtype=bool)
    )
    env.reset_terminated = np.zeros(2, dtype=bool)
    env.reset_buf = np.zeros(2, dtype=bool)
    lifecycle = SimpleNamespace(current_success_tolerance=0.075)
    env.termination_manager = SimpleNamespace(
        get_term_cfg=lambda name: SimpleNamespace(func=lifecycle)
    )
    state = SimpleNamespace(
        terminated=np.zeros(2, dtype=bool),
        info={
            "log": {
                "generic": 1.0,
                "Episode_Reward/old": 2.0,
                "Episode_Termination/old": 3.0,
            },
            "steps": np.zeros(2, dtype=np.int64),
        },
    )

    def parent_update(self, value):
        runtime.reward_terms["lifting_rew"][:] = [5.0, 7.0]
        return value

    monkeypatch.setattr(
        variants_module.ManagerBasedRlEnv,
        "_update_state_in_read_phase",
        parent_update,
    )

    result = env._update_state_in_read_phase(state)
    log = result.info["log"]
    expected = {
        "reward/lifting_rew": 6.0,
        "reward/lift_bonus_rew": 3.0,
        "reward/fingertip_delta_rew": 4.0,
        "reward/keypoint_rew": 5.0,
        "reward/kuka_actions_penalty": -2.0,
        "reward/hand_actions_penalty": -3.0,
        "reward/bonus_rew": 12.0,
        "reward/total_reward": 21.0,
        "success/step_rate": 0.5,
        "success/episode_mean": 5.0,
        "success/prev_episode_mean": 5.0,
        "success/current_tolerance": 0.075,
        "object/lifted_rate": 0.5,
        "object/keypoints_max_dist": 0.375,
    }
    task_log = {
        key: value
        for key, value in log.items()
        if key.startswith(("reward/", "success/", "object/"))
    }
    assert set(task_log) == set(expected)
    for key, value in expected.items():
        assert log[key] == pytest.approx(value)
        assert isinstance(log[key], float)
        assert np.isfinite(log[key])
    assert log["generic"] == 1.0
    assert log["Episode_Reward/old"] == 2.0
    assert log["Episode_Termination/old"] == 3.0

    runtime.reset(np.asarray([0, 1], dtype=np.int32))
    assert result.info["log"]["reward/total_reward"] == pytest.approx(21.0)
    assert result.info["log"]["Episode_Reward/old"] == 2.0
    assert result.info["log"]["Episode_Termination/old"] == 3.0


def test_simtoolreal_owner_reanchors_action_targets_for_autoreset_rows(monkeypatch) -> None:
    runtime = variants_module.SimToolRealRuntime.create(2)
    runtime.reward_terms = {
        name: np.zeros(2, dtype=np.float32)
        for name in (
            "lifting_rew",
            "lift_bonus_rew",
            "fingertip_delta_rew",
            "keypoint_rew",
            "kuka_actions_penalty",
            "hand_actions_penalty",
            "bonus_rew",
            "total_reward",
        )
    }
    object_data = SimpleNamespace(
        root_link_pos_w=np.zeros((2, 3), dtype=np.float32),
        root_link_quat_w=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)).astype(np.float32),
        root_link_lin_vel_w=np.zeros((2, 3), dtype=np.float32),
        root_link_ang_vel_w=np.zeros((2, 3), dtype=np.float32),
    )
    robot_data = SimpleNamespace(
        joint_pos=np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    )
    calls: list[np.ndarray] = []
    action_term = SimpleNamespace(target=np.full((2, 2), 9.0, dtype=np.float32))

    def reset_action(env_ids):
        ids = np.asarray(env_ids)
        calls.append(ids)
        action_term.target[ids] = robot_data.joint_pos[ids]

    action_term.reset = reset_action
    env = variants_module.SimToolRealManagerBasedEnv.__new__(
        variants_module.SimToolRealManagerBasedEnv
    )
    env._num_envs = 2
    env.simtoolreal_runtime = runtime
    env.simtoolreal_backend = SimpleNamespace(
        get_step_autoreset_mask=lambda: np.asarray([False, True], dtype=np.bool_)
    )
    env.scene = {
        "object": SimpleNamespace(data=object_data),
        "robot": SimpleNamespace(data=robot_data),
    }
    env.action_manager = SimpleNamespace(
        get_term=lambda name: action_term
    )
    env.reset_terminated = np.zeros(2, dtype=np.bool_)
    env.reset_buf = np.zeros(2, dtype=np.bool_)
    env.termination_manager = SimpleNamespace(
        get_term_cfg=lambda name: SimpleNamespace(
            func=SimpleNamespace(current_success_tolerance=0.075)
        )
    )
    state = SimpleNamespace(
        terminated=np.zeros(2, dtype=np.bool_),
        info={"log": {}, "steps": np.zeros(2, dtype=np.int64)},
    )
    monkeypatch.setattr(
        variants_module.ManagerBasedRlEnv,
        "_update_state_in_read_phase",
        lambda self, value: value,
    )

    env._update_state_in_read_phase(state)

    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], [1])
    np.testing.assert_array_equal(action_term.target, [[9.0, 9.0], [3.0, 4.0]])


def test_simtoolreal_env_close_releases_generated_models(monkeypatch) -> None:
    from unilab.envs import ManagerBasedRlEnv

    calls: list[str] = []
    monkeypatch.setattr(ManagerBasedRlEnv, "close", lambda self: calls.append("backend"))
    env = variants_module.SimToolRealManagerBasedEnv.__new__(
        variants_module.SimToolRealManagerBasedEnv
    )
    env.simtoolreal_model_pool = SimpleNamespace(
        scenes=SimpleNamespace(cleanup=SimpleNamespace(cleanup=lambda: calls.append("models")))
    )

    env.close()

    assert calls == ["backend", "models"]


def test_simtoolreal_factory_uses_first_pool_source_for_entity_scene(
    monkeypatch, tmp_path: Path
) -> None:
    from dataclasses import dataclass

    from unilab.base.scene import SceneCfg
    from unilab.envs import ManagerBasedRlEnvCfg

    first = _xml(tmp_path, "first.xml")
    second = _xml(tmp_path, "second.xml")
    pool = MaterializedSimToolRealModelPool(
        tool_specs=(),
        scenes=SimpleNamespace(model_files=(first, second), cleanup=SimpleNamespace()),
        plan=SimpleNamespace(model_assignments=np.array([0], dtype=np.int32), model_variants=()),
    )
    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(model_file="common.xml", entities={"robot": {"root_body_name": "robot"}}),
        max_episode_seconds=1.0,
    )

    captured: dict[str, object] = {}

    class Backend:
        backend_type = "mujoco"

    def fake_create_backend(*args, **kwargs):
        captured["scene"] = args[1]
        captured["kwargs"] = kwargs
        return Backend()

    @dataclass
    class FakeEnv:
        cfg: object
        backend: object
        num_envs: int
        model_pool: object

    monkeypatch.setattr(
        "simtoolreal_rl_unilab.tasks.simtoolreal.variants.create_backend",
        fake_create_backend,
        raising=False,
    )
    monkeypatch.setattr(
        "simtoolreal_rl_unilab.tasks.simtoolreal.variants.SimToolRealManagerBasedEnv",
        FakeEnv,
        raising=False,
    )
    monkeypatch.setattr(
        "simtoolreal_rl_unilab.tasks.simtoolreal.variants.validate_simtoolreal_variant_entity_contract",
        lambda pool, entities: None,
    )

    env = variants_module.make_simtoolreal_manager_based_env(cfg, num_envs=1, model_pool=pool)

    assert isinstance(env, FakeEnv)
    assert captured["scene"].model_file == first


def test_simtoolreal_factory_releases_pool_when_cold_validation_fails(
    monkeypatch, tmp_path: Path
) -> None:
    from unilab.base.scene import SceneCfg
    from unilab.envs import ManagerBasedRlEnvCfg

    class Cleanup:
        calls = 0

        def cleanup(self) -> None:
            self.calls += 1

    cleanup = Cleanup()
    pool = MaterializedSimToolRealModelPool(
        tool_specs=(),
        scenes=SimpleNamespace(model_files=(_xml(tmp_path, "variant.xml"),), cleanup=cleanup),
        plan=SimpleNamespace(model_assignments=np.array([0], dtype=np.int32), model_variants=()),
    )
    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(model_file="common.xml", entities={"robot": {"root_body_name": "robot"}}),
        max_episode_seconds=1.0,
    )
    monkeypatch.setattr(
        variants_module,
        "validate_simtoolreal_variant_entity_contract",
        lambda pool, entities: (_ for _ in ()).throw(ValueError("inconsistent variants")),
    )

    with pytest.raises(ValueError, match="inconsistent variants"):
        variants_module.make_simtoolreal_manager_based_env(cfg, num_envs=1, model_pool=pool)

    assert cleanup.calls == 1
