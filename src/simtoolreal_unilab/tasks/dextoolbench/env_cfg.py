"""A single fixed DexToolBench scene with its committed goal sequence."""

from dataclasses import dataclass

from unilab.base.base import EnvCfg

from .catalog import find_task, scene_path


@dataclass
class DexToolBenchEnvCfg(EnvCfg):
    sim_dt: float = 1 / 120
    ctrl_dt: float = 1 / 60
    category: str = "hammer"
    object_name: str = "claw_hammer"
    task_name: str = "swing_down"
    mjwarp_overflow_check_interval: int = 1

    def validate(self):
        super().validate()
        if self.scene is not None or self.fixed_model_variants is not None:
            raise ValueError("DexToolBench uses only its committed scenes")
        if (self.sim_dt, self.ctrl_dt, self.mjwarp_overflow_check_interval) != (1 / 120, 1 / 60, 1):
            raise ValueError("Invalid DexToolBench clock or overflow interval")
        scene_path(find_task(self.category, self.object_name, self.task_name))

    def environment(self, num_envs):
        from ...mjwarp.environment import EnvironmentConfig
        from ...mjwarp.physics import Capacity

        self.validate()
        return EnvironmentConfig(
            num_envs=num_envs,
            dex_task="/".join((self.category, self.object_name, self.task_name)),
            capacity=Capacity(contacts=512, constraints=512, ccd=None, sparse=None),
        )


def build_dextoolbench_env_cfg_override(category: str, object_name: str, task_name: str) -> dict:
    scene_path(find_task(category, object_name, task_name))
    return dict(category=category, object_name=object_name, task_name=task_name)
