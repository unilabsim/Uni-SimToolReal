"""Task-owned Manager-Based configuration for SimToolReal."""

from __future__ import annotations

from dataclasses import dataclass, field

from unilab.assets import ASSETS_ROOT_PATH
from unilab.base.scene import SceneCfg
from unilab.envs.manager_based_rl_env import ManagerBasedRlEnvCfg

from .entities import SIMTOOLREAL_ENTITY_CONFIGS


@dataclass
class SimToolRealResetCfg:
    """Reset-state distribution owned by the SimToolReal reset events."""

    object_pose_mode: str = "source_random"
    horizontal_near_table_z: float = 0.575
    reset_position_noise_x: float = 0.1
    reset_position_noise_y: float = 0.1
    reset_position_noise_z: float = 0.02
    fixed_start_pose: tuple[float, ...] | None = None
    reset_dof_pos_random_interval_arm: float = 0.1
    reset_dof_pos_random_interval_fingers: float = 0.1
    reset_dof_vel_random_interval: float = 0.5
    start_arm_higher: bool = False
    table_reset_z: float = 0.38
    object_spawn_z_reference_range: float = 0.0
    table_object_z_offset: float = 0.25
    table_reset_xy_range_m: tuple[float, float] = (0.0, 0.0)
    table_reset_yaw_range_deg: float = 0.0
    fixed_goal_pose: tuple[float, ...] | None = None
    fixed_trajectory_file: str = ""
    fixed_trajectory_count: int = 0


@dataclass
class SimToolRealDomainRandomizationCfg:
    """Reset-time DR not already owned by an action/observation term."""

    object_scale_noise_multiplier_range: tuple[float, float] = (1.0, 1.0)


@dataclass
class SimToolRealManagerBasedEnvCfg(ManagerBasedRlEnvCfg):
    """Configuration for the MuJoCo-only SimToolReal manager environment."""

    # Keep the base contract's nullable annotation: ManagerBasedRlEnvCfg
    # validates that a concrete SceneCfg is present before construction.
    scene: SceneCfg | None = field(
        default_factory=lambda: SceneCfg(
            model_file=str(ASSETS_ROOT_PATH / "robots" / "kuka_sharpa" / "scene.xml"),
            entities=dict(SIMTOOLREAL_ENTITY_CONFIGS),
        )
    )
    model_pool_handle_head_types: list[str] = field(
        default_factory=lambda: [
            "hammer",
            "screwdriver",
            "marker",
            "spatula",
            "eraser",
            "brush",
        ]
    )
    model_pool_num_assets_per_type: int = 50
    model_pool_seed: int = 42
    model_pool_shuffle: bool = True
    model_pool_temp_root: str | None = None
    reset: SimToolRealResetCfg = field(default_factory=SimToolRealResetCfg)
    domain_randomization: SimToolRealDomainRandomizationCfg = field(
        default_factory=SimToolRealDomainRandomizationCfg
    )

    def validate(self) -> None:
        types = self.model_pool_handle_head_types
        if not isinstance(types, list):
            raise TypeError("model_pool_handle_head_types must be a list of strings")
        if any(not isinstance(value, str) or not value for value in types):
            raise ValueError("model_pool_handle_head_types must contain non-empty strings")
        count = self.model_pool_num_assets_per_type
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError("model_pool_num_assets_per_type must be a positive integer")
        seed = self.model_pool_seed
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("model_pool_seed must be a non-negative integer")
        if not isinstance(self.model_pool_shuffle, bool):
            raise TypeError("model_pool_shuffle must be a bool")
        if self.model_pool_temp_root is not None and not isinstance(self.model_pool_temp_root, str):
            raise TypeError("model_pool_temp_root must be a string or None")
        if self.reset.object_pose_mode not in {"source_random", "horizontal_near_table"}:
            raise ValueError(
                f"unsupported SimToolReal reset object_pose_mode: {self.reset.object_pose_mode}"
            )
        if self.reset.fixed_trajectory_count < 0:
            raise ValueError("reset.fixed_trajectory_count must be non-negative")
        lo, hi = self.domain_randomization.object_scale_noise_multiplier_range
        if lo <= 0.0 or lo > hi:
            raise ValueError(
                "domain_randomization.object_scale_noise_multiplier_range must be positive and ordered"
            )
        super().validate()


__all__ = [
    "SimToolRealDomainRandomizationCfg",
    "SimToolRealManagerBasedEnvCfg",
    "SimToolRealResetCfg",
]
