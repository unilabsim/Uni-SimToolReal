from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from simtoolreal_rl_unilab.tasks.simtoolreal import SimToolRealRuntime
from simtoolreal_rl_unilab.tasks.simtoolreal.action import (
    SimToolRealActionCfg,
    SimToolRealWrenchCfg,
)
from simtoolreal_rl_unilab.tasks.simtoolreal.entities import SIMTOOLREAL_CANONICAL_JOINT_NAMES

N = 3
D = len(SIMTOOLREAL_CANONICAL_JOINT_NAMES)


class _DelayQueue:
    def __init__(self, value: np.ndarray) -> None:
        self.value = np.asarray(value, dtype=np.float32)
        self.calls: list[np.ndarray] = []

    def reset(self, *, batch_ids: np.ndarray) -> None:
        self.calls.append(np.array(batch_ids, copy=True))

    def push_and_sample(self, new: np.ndarray, *, flush: np.ndarray) -> np.ndarray:
        self.calls.append(np.asarray(flush, dtype=np.bool_).copy())
        return np.broadcast_to(self.value, new.shape).copy()


class _DeterministicRng:
    def random(self, size):
        return np.zeros(size, dtype=np.float32)

    def uniform(self, low, high, size):
        return np.full(size, (float(low) + float(high)) / 2.0, dtype=np.float32)

    def standard_normal(self, size):
        return np.ones(size, dtype=np.float32)


class _Robot:
    def __init__(self) -> None:
        self.joint_names = tuple(SIMTOOLREAL_CANONICAL_JOINT_NAMES)
        self.actuator_names = tuple(f"{name}_ctrl" for name in self.joint_names)
        self.num_joints = D
        self.data = SimpleNamespace(
            actuator_ctrl_range=np.concatenate(
                [
                    np.tile(np.asarray([[-1.0, 1.0]], dtype=np.float32), (7, 1)),
                    np.tile(np.asarray([[-0.5, 0.5]], dtype=np.float32), (D - 7, 1)),
                ]
            ),
            default_joint_pos=np.zeros((N, D), dtype=np.float32),
            joint_pos=np.zeros((N, D), dtype=np.float32),
        )
        self.calls: list[tuple[np.ndarray, np.ndarray]] = []

    def find_joints(self, keys, preserve_order: bool = False):
        del preserve_order
        names = tuple(keys)
        return [self.joint_names.index(name) for name in names], list(names)

    def find_actuators(self, keys, preserve_order: bool = False):
        del preserve_order
        names = tuple(keys)
        return [self.actuator_names.index(name) for name in names], list(names)

    def set_joint_position_target(self, target: np.ndarray, *, joint_ids: np.ndarray) -> None:
        self.calls.append((target.copy(), np.asarray(joint_ids, dtype=np.intp).copy()))


class _Object:
    def __init__(self) -> None:
        self.bind_calls: list[tuple[np.ndarray, bool, str]] = []
        self.wrench_calls: list[tuple[np.ndarray, np.ndarray | None, np.ndarray, str]] = []

    def bind_body_wrench(self, body_ids, *, torque: bool, term_name: str):
        self.bind_calls.append((np.asarray(body_ids, dtype=np.intp), torque, term_name))
        local = np.asarray([0], dtype=np.intp)
        backend = np.asarray([11], dtype=np.int32)
        return local, backend

    def find_bodies(self, keys, preserve_order: bool = False):
        del preserve_order
        return [0 for _ in keys], list(keys)

    def apply_body_wrench_to_sim(
        self, forces, torques, body_ids, *, term_name: str, env_ids=None
    ) -> None:
        del env_ids
        self.wrench_calls.append(
            (forces.copy(), None if torques is None else torques.copy(), body_ids.copy(), term_name)
        )


def _env(*, wrench: SimToolRealWrenchCfg | None = None, delay: _DelayQueue | None = None):
    robot = _Robot()
    runtime = SimToolRealRuntime.create(N, dtype=np.float32)
    if delay is not None:
        runtime.delay_queues["action"] = delay
    return SimpleNamespace(
        num_envs=N,
        step_dt=1.0 / 60.0,
        episode_length_buf=np.zeros(N, dtype=np.int64),
        rng=np.random.default_rng(5),
        scene={"robot": robot, "object": _Object()},
        simtoolreal_runtime=runtime,
        robot=robot,
        wrench=wrench,
    )


def _cfg(**kwargs) -> SimToolRealActionCfg:
    return SimToolRealActionCfg(entity_name="robot", **kwargs)


def test_action_term_maps_arm_delta_and_hand_absolute_with_ema_and_clip() -> None:
    env = _env()
    action = _cfg().build(env)

    values = np.full((N, D), 3.0, dtype=np.float32)
    action.process_actions(values)

    expected_arm = 0.1 * (1.5 / 60.0)
    expected_hand = 0.1 * 0.5
    np.testing.assert_array_equal(action.raw_action, values)
    np.testing.assert_allclose(action.target[:, :7], expected_arm)
    np.testing.assert_allclose(action.target[:, 7:], expected_hand)
    action.apply_actions()
    np.testing.assert_array_equal(env.robot.calls[-1][1], np.arange(D))


def test_action_term_uses_ordered_entity_mapping_for_reversed_backend_slots() -> None:
    env = _env()
    env.robot.find_joints = lambda keys, preserve_order=False: (
        [D - 1 - env.robot.joint_names.index(tuple(keys)[0])],
        list(keys),
    )
    env.robot.find_actuators = lambda keys, preserve_order=False: (
        [D - 1 - env.robot.actuator_names.index(tuple(keys)[0])],
        list(keys),
    )
    action = _cfg().build(env)
    values = np.tile(np.arange(D, dtype=np.float32), (N, 1)) / 100.0
    action.process_actions(values)
    action.apply_actions()

    # Policy values stay in canonical order; the entity receives the explicit
    # local joint mapping, which is where backend permutation is materialized.
    np.testing.assert_array_equal(env.robot.calls[-1][1], np.arange(D - 1, -1, -1))
    np.testing.assert_allclose(env.robot.calls[-1][0][:, 0], 0.0)


def test_arm_accumulator_clamps_before_and_after_ema() -> None:
    env = _env()
    action = _cfg(use_action_delay=False).build(env)
    action.target[:] = 0.99
    action.process_actions(np.ones((N, D), dtype=np.float32))
    np.testing.assert_allclose(action.target[:, :7], 0.991)

    action.target[:, :7] = 2.0
    action.process_actions(np.zeros((N, D), dtype=np.float32))
    np.testing.assert_allclose(action.target[:, :7], 1.0)


def test_hand_mapping_clamps_after_ema_when_clip_allows_out_of_range_input() -> None:
    env = _env()
    action = _cfg(use_action_delay=False, clip_actions=3.0).build(env)
    action.target[:, 7:] = 0.45
    values = np.zeros((N, D), dtype=np.float32)
    values[:, 7:] = 3.0
    action.process_actions(values)
    np.testing.assert_allclose(action.target[:, 7:], 0.5)


def test_action_term_delay_is_before_control_law_and_fresh_episode_flushes() -> None:
    delayed = np.full((N, D), 0.4, dtype=np.float32)
    queue = _DelayQueue(delayed)
    env = _env(delay=queue)
    action = _cfg(use_action_delay=True, action_delay_max=3).build(env)
    action.process_actions(np.ones((N, D), dtype=np.float32))

    np.testing.assert_allclose(action.target[:, :7], 0.1 * 1.5 / 60.0 * 0.4)
    assert queue.calls[0].tolist() == [True, True, True]

    env.episode_length_buf[:] = 0
    env.simtoolreal_runtime.successes[:] = 1
    action.process_actions(np.ones((N, D), dtype=np.float32))
    assert queue.calls[1].tolist() == [False, False, False]


def test_action_term_partial_reset_clears_only_selected_rows() -> None:
    queue = _DelayQueue(np.zeros((N, D), dtype=np.float32))
    env = _env(delay=queue)
    action = _cfg(use_action_delay=True, action_delay_max=3).build(env)
    action.process_actions(np.ones((N, D), dtype=np.float32))
    before = action.target.copy()
    action.reset(np.asarray([1], dtype=np.int32))

    np.testing.assert_array_equal(action.target[[0, 2]], before[[0, 2]])
    np.testing.assert_array_equal(action.target[1], 0.0)
    np.testing.assert_array_equal(queue.calls[-1], [1])


def test_action_term_rejects_nonfinite_actions() -> None:
    action = _cfg().build(_env())
    with pytest.raises(ValueError, match="NaN or Inf"):
        action.process_actions(np.full((N, D), np.nan, dtype=np.float32))


def test_wrench_is_staged_prephysics_and_gated_by_previous_lifted_latch() -> None:
    wrench = SimToolRealWrenchCfg(
        enabled=True,
        force_prob_range=(1.0, 1.0),
        torque_prob_range=(1.0, 1.0),
        object_mass=2.0,
    )
    env = _env(wrench=wrench)
    action = _cfg(wrench=wrench).build(env)

    # The first call sees the previous-step latch (false), so both channels are zero.
    action.apply_actions()
    obj = env.scene["object"]
    assert len(obj.wrench_calls) == 1
    np.testing.assert_array_equal(obj.wrench_calls[-1][0], 0.0)
    np.testing.assert_array_equal(obj.wrench_calls[-1][1], 0.0)

    env.simtoolreal_runtime.lifted[:] = True
    action.apply_actions()
    forces, torques, body_ids, _ = obj.wrench_calls[-1]
    assert np.any(forces != 0.0)
    assert np.any(torques != 0.0)
    np.testing.assert_array_equal(body_ids, [11])


def test_wrench_term_is_substep_invariant() -> None:
    wrench = SimToolRealWrenchCfg(enabled=True)
    action = _cfg(wrench=wrench).build(_env())
    assert action.requires_substep_state_feedback is False


def test_wrench_scales_force_and_torque_by_per_env_mass() -> None:
    wrench = SimToolRealWrenchCfg(
        enabled=True,
        object_mass=(1.0, 2.0, 3.0),
        force_scale=20.0,
        torque_scale=2.0,
        force_prob_range=(1.0, 1.0),
        torque_prob_range=(1.0, 1.0),
    )
    env = _env(wrench=wrench)
    env.rng = _DeterministicRng()
    env.simtoolreal_runtime.lifted[:] = True
    action = _cfg(wrench=wrench).build(env)
    action.apply_actions()
    forces, torques, _, _ = env.scene["object"].wrench_calls[-1]
    np.testing.assert_allclose(forces[:, 0, :], [[20.0] * 3, [40.0] * 3, [60.0] * 3])
    np.testing.assert_allclose(torques[:, 0, :], [[2.0] * 3, [4.0] * 3, [6.0] * 3])


def test_wrench_probabilities_are_resampled_for_partial_reset_rows() -> None:
    wrench = SimToolRealWrenchCfg(
        enabled=True,
        force_prob_range=(1.0, 1.0),
        torque_prob_range=(1.0, 1.0),
        object_mass=1.0,
    )
    env = _env(wrench=wrench)
    action = _cfg(wrench=wrench).build(env)
    action._force_probability[:] = 0.5
    action._torque_probability[:] = 0.25

    action.reset(np.asarray([1], dtype=np.int32))

    np.testing.assert_array_equal(action._force_probability, [0.5, 1.0, 0.5])
    np.testing.assert_array_equal(action._torque_probability, [0.25, 1.0, 0.25])
