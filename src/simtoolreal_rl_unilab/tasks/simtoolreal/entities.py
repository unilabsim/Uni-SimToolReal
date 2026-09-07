"""Cold-path entity declarations for the MuJoCo SimToolReal scene."""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

from unilab.base.entity import EntityCfg

SIMTOOLREAL_CANONICAL_JOINT_NAMES: tuple[str, ...] = (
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

SIMTOOLREAL_ACTUATOR_NAMES: tuple[str, ...] = tuple(
    f"{name}_ctrl" for name in SIMTOOLREAL_CANONICAL_JOINT_NAMES
)

SIMTOOLREAL_FINGERTIP_BODY_NAMES: tuple[str, ...] = (
    "left_index_DP",
    "left_middle_DP",
    "left_ring_DP",
    "left_thumb_DP",
    "left_pinky_DP",
)

SIMTOOLREAL_ENTITY_CONFIGS: Mapping[str, EntityCfg] = MappingProxyType(
    {
        "robot": EntityCfg(
            root_body_name="iiwa14_link_0",
            joint_names=SIMTOOLREAL_CANONICAL_JOINT_NAMES,
            actuator_names=SIMTOOLREAL_ACTUATOR_NAMES,
        ),
        # ``body_names`` exposes the same object body to the public wrench
        # binding surface; ``root_body_name`` remains the reset/pose anchor.
        "object": EntityCfg(root_body_name="object", body_names=("object",)),
        "table": EntityCfg(root_body_name="table"),
        "palm": EntityCfg(root_body_name="iiwa14_link_7"),
        "fingertips": EntityCfg(body_names=SIMTOOLREAL_FINGERTIP_BODY_NAMES),
    }
)


__all__ = [
    "SIMTOOLREAL_ACTUATOR_NAMES",
    "SIMTOOLREAL_CANONICAL_JOINT_NAMES",
    "SIMTOOLREAL_ENTITY_CONFIGS",
    "SIMTOOLREAL_FINGERTIP_BODY_NAMES",
]
