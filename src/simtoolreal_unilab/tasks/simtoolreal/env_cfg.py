"""Validated inputs for the full, logically ordered SimToolReal training batch."""

from __future__ import annotations

from dataclasses import dataclass

from unilab.base.base import EnvCfg


@dataclass
class SimToolRealEnvCfg(EnvCfg):
    seed: int = 42
    sim_dt: float = 1 / 120
    ctrl_dt: float = 1 / 60
    tool_pool_enabled: bool = True
    tool_pool_num_per_type: int = 100
    tool_pool_seed: int = 42
    mjwarp_nconmax: int = 256
    mjwarp_nccdmax: int = 160
    mjwarp_njmax: int = 768
    mjwarp_njmax_nnz: int = 12288
    mjwarp_epa_horizon: int = 48
    mjwarp_overflow_check_interval: int = 1

    def validate(self):
        super().validate()
        if (self.sim_dt, self.ctrl_dt) != (1 / 120, 1 / 60):
            raise ValueError("The teacher requires two 120 Hz substeps per 60 Hz action")
        if not self.tool_pool_enabled or (self.tool_pool_seed, self.tool_pool_num_per_type) != (
            42,
            100,
        ):
            raise ValueError(
                "The production tool pool uses seed 42 and 100 samples per distribution"
            )
        if self.scene is not None or self.fixed_model_variants is not None:
            raise ValueError("The tool catalog owns the scene and fixed variant plans")
        if self.mjwarp_overflow_check_interval != 1 or self.mjwarp_epa_horizon != 48:
            raise ValueError("Every physics call requires overflow checks and a 48-edge EPA table")
        if (self.mjwarp_nconmax, self.mjwarp_nccdmax, self.mjwarp_njmax, self.mjwarp_njmax_nnz) != (
            256,
            160,
            768,
            12288,
        ):
            raise ValueError("Expected the E profile's wide MJWarp solver capacities")

    def environment(self, num_envs):
        from ...mjwarp.environment import EnvironmentConfig
        from ...mjwarp.physics import Capacity

        self.validate()
        return EnvironmentConfig(
            num_envs=num_envs,
            seed=self.seed,
            capacity=Capacity(
                contacts=self.mjwarp_nconmax,
                ccd=self.mjwarp_nccdmax,
                constraints=self.mjwarp_njmax,
                sparse=self.mjwarp_njmax_nnz,
                epa_horizon=self.mjwarp_epa_horizon,
            ),
        )
