from __future__ import annotations

import numpy as np

from simtoolreal_rl_unilab.tasks.simtoolreal.runtime import SimToolRealRuntime


class _ResetSpy:
    def __init__(self) -> None:
        self.calls: list[np.ndarray] = []

    def reset(self, *, batch_ids: np.ndarray) -> None:
        self.calls.append(np.array(batch_ids, dtype=np.int32, copy=True))


def test_runtime_create_has_finite_episode_state_and_expected_defaults() -> None:
    runtime = SimToolRealRuntime.create(3, dtype=np.float32)

    assert runtime.goal_pos.shape == (3, 3)
    assert runtime.goal_quat_wxyz.shape == (3, 4)
    np.testing.assert_array_equal(runtime.goal_quat_wxyz, np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)))
    np.testing.assert_array_equal(runtime.dstar, [-1.0, -1.0, -1.0])
    assert runtime.near_goal_steps.dtype == np.int64
    assert runtime.successes.dtype == np.int64
    assert runtime.near_goal.dtype == np.bool_
    assert runtime.is_success.dtype == np.bool_
    assert runtime.lifted.dtype == np.bool_
    assert np.isfinite(runtime.goal_pos).all()


def test_runtime_partial_reset_only_clears_selected_rows_and_queues() -> None:
    queue = _ResetSpy()
    runtime = SimToolRealRuntime.create(3, delay_queues={"action": queue})
    runtime.goal_pos[:] = 4.0
    runtime.goal_index[:] = 7
    runtime.dstar[:] = 2.0
    runtime.near_goal_steps[:] = 4
    runtime.near_goal[:] = True
    runtime.is_success[:] = True
    runtime.successes[:] = 3
    runtime.lifted[:] = True
    runtime.autoreset[:] = True
    runtime.wrench_force[:] = 1.0
    runtime.wrench_torque[:] = 2.0

    reset_ids = runtime.reset(np.array([1], dtype=np.int32))

    np.testing.assert_array_equal(reset_ids, [1])
    np.testing.assert_array_equal(runtime.goal_pos[:, 0], [4.0, 0.0, 4.0])
    np.testing.assert_array_equal(runtime.goal_index, [7, 0, 7])
    np.testing.assert_array_equal(runtime.dstar, [2.0, -1.0, 2.0])
    np.testing.assert_array_equal(runtime.near_goal_steps, [4, 0, 4])
    np.testing.assert_array_equal(runtime.near_goal, [True, False, True])
    np.testing.assert_array_equal(runtime.is_success, [True, False, True])
    np.testing.assert_array_equal(runtime.successes, [3, 0, 3])
    np.testing.assert_array_equal(runtime.lifted, [True, False, True])
    np.testing.assert_array_equal(runtime.autoreset, [True, False, True])
    np.testing.assert_array_equal(runtime.wrench_force[:, 0], [1.0, 0.0, 1.0])
    np.testing.assert_array_equal(runtime.wrench_torque[:, 0], [2.0, 0.0, 2.0])
    assert len(queue.calls) == 1
    np.testing.assert_array_equal(queue.calls[0], [1])


def test_runtime_full_reset_targets_all_rows_and_returns_concrete_ids() -> None:
    queue = _ResetSpy()
    runtime = SimToolRealRuntime.create(2, delay_queues={"observation": queue})
    runtime.goal_index[:] = 5
    reset_ids = runtime.reset()

    np.testing.assert_array_equal(reset_ids, [0, 1])
    np.testing.assert_array_equal(runtime.goal_index, [0, 0])
    np.testing.assert_array_equal(queue.calls[0], [0, 1])


def test_entity_declaration_keeps_canonical_order_and_explicit_names() -> None:
    from simtoolreal_rl_unilab.tasks.simtoolreal import SIMTOOLREAL_ENTITY_CONFIGS

    robot = SIMTOOLREAL_ENTITY_CONFIGS["robot"]
    assert robot.root_body_name == "iiwa14_link_0"
    assert robot.joint_names == (
        "iiwa14_joint_1",
        "iiwa14_joint_2",
        "iiwa14_joint_3",
        "iiwa14_joint_4",
        "iiwa14_joint_5",
        "iiwa14_joint_6",
        "iiwa14_joint_7",
        "left_1_thumb_CMC_FE",
        "left_thumb_CMC_AA",
        "left_thumb_MCP_FE",
        "left_thumb_MCP_AA",
        "left_thumb_IP",
        "left_2_index_MCP_FE",
        "left_index_MCP_AA",
        "left_index_PIP",
        "left_index_DIP",
        "left_3_middle_MCP_FE",
        "left_middle_MCP_AA",
        "left_middle_PIP",
        "left_middle_DIP",
        "left_4_ring_MCP_FE",
        "left_ring_MCP_AA",
        "left_ring_PIP",
        "left_ring_DIP",
        "left_5_pinky_CMC",
        "left_pinky_MCP_FE",
        "left_pinky_MCP_AA",
        "left_pinky_PIP",
        "left_pinky_DIP",
    )
    assert robot.actuator_names == tuple(f"{name}_ctrl" for name in robot.joint_names)
    assert SIMTOOLREAL_ENTITY_CONFIGS["palm"].root_body_name == "iiwa14_link_7"
    assert SIMTOOLREAL_ENTITY_CONFIGS["fingertips"].body_names == (
        "left_index_DP",
        "left_middle_DP",
        "left_ring_DP",
        "left_thumb_DP",
        "left_pinky_DP",
    )
    assert SIMTOOLREAL_ENTITY_CONFIGS["object"].root_body_name == "object"
    assert SIMTOOLREAL_ENTITY_CONFIGS["table"].root_body_name == "table"
