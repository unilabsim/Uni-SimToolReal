"""Widths of fields concatenated in ToolTask.observe, in policy order."""

from .config import NUM_FINGERTIPS, NUM_JOINTS, NUM_KEYPOINTS, ObsCfg

POLICY_OBS_DIM = 140
CRITIC_OBS_DIM = 162
OBS_FIELD_SIZES: dict[str, int] = {
    "joint_pos": NUM_JOINTS,
    "joint_vel": NUM_JOINTS,
    "prev_action_targets": NUM_JOINTS,
    "palm_pos": 3,
    "palm_rot": 4,
    "palm_vel": 6,
    "object_rot": 4,
    "object_vel": 6,
    "fingertip_pos_rel_palm": 3 * NUM_FINGERTIPS,
    "keypoints_rel_palm": 3 * NUM_KEYPOINTS,
    "keypoints_rel_goal": 3 * NUM_KEYPOINTS,
    "object_scales": 3,
    "closest_keypoint_max_dist": 1,
    "closest_fingertip_dist": NUM_FINGERTIPS,
    "lifted_object": 1,
    "progress": 1,
    "successes": 1,
    "reward": 1,
}


def verify_observations(actor, critic):
    layout = ObsCfg()
    for frame, names, width in (
        (actor, layout.obs_list, POLICY_OBS_DIM),
        (critic, layout.state_list, CRITIC_OBS_DIM),
    ):
        if frame.shape[-1] != width or sum(OBS_FIELD_SIZES[key] for key in names) != width:
            raise ValueError("SimToolReal policy observation layout changed")
