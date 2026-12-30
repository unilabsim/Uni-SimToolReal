"""Canonical KUKA/SHARPA joint layout, gains and public observation fields."""

from __future__ import annotations

from dataclasses import dataclass

ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"iiwa14_joint_{index}" for index in range(1, 8))

HAND_JOINT_NAMES: tuple[str, ...] = (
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

JOINT_NAMES_CANONICAL: tuple[str, ...] = ARM_JOINT_NAMES + HAND_JOINT_NAMES

NUM_JOINTS: int = 29
NUM_ARM_JOINTS: int = 7
NUM_FINGERTIPS: int = 5
NUM_KEYPOINTS: int = 4

TOOL_POOL_TARGET_ENTITY = "object"
"""Physical scene entity that consumes the tool-only fixed-variant catalog."""

ENTITY_ASSETS_MANIFEST_SCHEMA = "simtoolreal_unilab.entity_assets.v2"
"""Manifest schema for the four exported physical entities."""

# Observation geometry constants (obs_utils.py:22-33).
PALM_CENTER_OFFSET: tuple[float, float, float] = (-0.0, -0.02, 0.16)
"""Policy was trained against the palm center, not the raw wrist body."""

FINGERTIP_OFFSET: tuple[float, float, float] = (0.02, 0.002, 0.0)
"""Shift fingertip body origins to the approximate pad centers."""

KEYPOINT_CORNERS: tuple[tuple[int, int, int], ...] = (
    (1, 1, 1),
    (1, 1, -1),
    (-1, -1, 1),
    (-1, -1, -1),
)
"""Object-frame keypoint corners before scaling."""

ROOT_BODY_NAME = "iiwa14_link_0"
"""Fixed-base articulation root link (scene_utils.py:1721-1725, fix_base=True)."""

PALM_BODY_NAME = "iiwa14_link_7"
"""scene_utils.py:49."""

FINGERTIP_LINK_NAMES: tuple[str, ...] = (
    "left_index_DP",
    "left_middle_DP",
    "left_ring_DP",
    "left_thumb_DP",
    "left_pinky_DP",
)
"""scene_utils.py:52-56; merged fingertip bodies land on the DP links."""

# Per-joint PD gains and dynamics (scene_utils.py:59-101; verified upstream
# against the pretrained checkpoint).  Consumed by the owner actuator config
# in step 1; the converter itself imports zero-gain drives.
ARM_JOINT_STIFFNESS: dict[str, float] = {
    "iiwa14_joint_1": 600.0,
    "iiwa14_joint_2": 600.0,
    "iiwa14_joint_3": 500.0,
    "iiwa14_joint_4": 400.0,
    "iiwa14_joint_5": 200.0,
    "iiwa14_joint_6": 200.0,
    "iiwa14_joint_7": 200.0,
}
ARM_JOINT_DAMPING: dict[str, float] = {
    "iiwa14_joint_1": 27.027026473513512,
    "iiwa14_joint_2": 27.027026473513512,
    "iiwa14_joint_3": 24.672186769721083,
    "iiwa14_joint_4": 22.067474708266914,
    "iiwa14_joint_5": 9.752538131173853,
    "iiwa14_joint_6": 9.147747263670984,
    "iiwa14_joint_7": 9.147747263670984,
}
HAND_JOINT_STIFFNESS: dict[str, float] = {
    "left_1_thumb_CMC_FE": 6.95,
    "left_thumb_CMC_AA": 13.2,
    "left_thumb_MCP_FE": 4.76,
    "left_thumb_MCP_AA": 6.62,
    "left_thumb_IP": 0.9,
    "left_2_index_MCP_FE": 4.76,
    "left_index_MCP_AA": 6.62,
    "left_index_PIP": 0.9,
    "left_index_DIP": 0.9,
    "left_3_middle_MCP_FE": 4.76,
    "left_middle_MCP_AA": 6.62,
    "left_middle_PIP": 0.9,
    "left_middle_DIP": 0.9,
    "left_4_ring_MCP_FE": 4.76,
    "left_ring_MCP_AA": 6.62,
    "left_ring_PIP": 0.9,
    "left_ring_DIP": 0.9,
    "left_5_pinky_CMC": 1.38,
    "left_pinky_MCP_FE": 4.76,
    "left_pinky_MCP_AA": 6.62,
    "left_pinky_PIP": 0.9,
    "left_pinky_DIP": 0.9,
}
HAND_JOINT_DAMPING: dict[str, float] = {
    "left_1_thumb_CMC_FE": 0.28676845,
    "left_thumb_CMC_AA": 0.40845109,
    "left_thumb_MCP_FE": 0.20394083,
    "left_thumb_MCP_AA": 0.24044435,
    "left_thumb_IP": 0.04190723,
    "left_2_index_MCP_FE": 0.20859232,
    "left_index_MCP_AA": 0.24595532,
    "left_index_PIP": 0.04243185,
    "left_index_DIP": 0.03504461,
    "left_3_middle_MCP_FE": 0.2085923,
    "left_middle_MCP_AA": 0.24595532,
    "left_middle_PIP": 0.04243185,
    "left_middle_DIP": 0.03504461,
    "left_4_ring_MCP_FE": 0.20859226,
    "left_ring_MCP_AA": 0.24595528,
    "left_ring_PIP": 0.04243183,
    "left_ring_DIP": 0.0350446,
    "left_5_pinky_CMC": 0.02782345,
    "left_pinky_MCP_FE": 0.20859229,
    "left_pinky_MCP_AA": 0.24595528,
    "left_pinky_PIP": 0.04243183,
    "left_pinky_DIP": 0.0350446,
}
HAND_JOINT_ARMATURE: dict[str, float] = {
    "left_1_thumb_CMC_FE": 0.0032,
    "left_thumb_CMC_AA": 0.0032,
    "left_thumb_MCP_FE": 0.00265,
    "left_thumb_MCP_AA": 0.00265,
    "left_thumb_IP": 0.0006,
    "left_2_index_MCP_FE": 0.00265,
    "left_index_MCP_AA": 0.00265,
    "left_index_PIP": 0.0006,
    "left_index_DIP": 0.00042,
    "left_3_middle_MCP_FE": 0.00265,
    "left_middle_MCP_AA": 0.00265,
    "left_middle_PIP": 0.0006,
    "left_middle_DIP": 0.00042,
    "left_4_ring_MCP_FE": 0.00265,
    "left_ring_MCP_AA": 0.00265,
    "left_ring_PIP": 0.0006,
    "left_ring_DIP": 0.00042,
    "left_5_pinky_CMC": 0.00012,
    "left_pinky_MCP_FE": 0.00265,
    "left_pinky_MCP_AA": 0.00265,
    "left_pinky_PIP": 0.0006,
    "left_pinky_DIP": 0.00042,
}

# Proven-working default arm pose (scene_utils.py:123-128).
ARM_DEFAULT_JOINT_POS: dict[str, float] = {
    "iiwa14_joint_1": -1.571,
    "iiwa14_joint_2": 1.571,
    "iiwa14_joint_3": 0.0,
    "iiwa14_joint_4": 1.376,
    "iiwa14_joint_5": 0.0,
    "iiwa14_joint_6": 1.485,
    "iiwa14_joint_7": 1.308,
}


#


@dataclass(frozen=True)
class ObsCfg:
    """Asymmetric actor-critic obs layout + clamping (simtoolreal_env_cfg.py:108-145).

    Critic sees the full ``state_list``; actor sees the ``obs_list`` subset.
    Field widths are pinned by ``OBS_FIELD_SIZES`` in observations.py
    (obs_utils.py:35-54) and code-asserted at assembly time.
    """

    state_list: tuple[str, ...] = (
        "joint_pos",
        "joint_vel",
        "prev_action_targets",
        "palm_pos",
        "palm_rot",
        "palm_vel",
        "object_rot",
        "object_vel",
        "fingertip_pos_rel_palm",
        "keypoints_rel_palm",
        "keypoints_rel_goal",
        "object_scales",
        "closest_keypoint_max_dist",
        "closest_fingertip_dist",
        "lifted_object",
        "progress",
        "successes",
        "reward",
    )
    obs_list: tuple[str, ...] = (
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
    )
    clamp_abs_observations: float = 10.0
