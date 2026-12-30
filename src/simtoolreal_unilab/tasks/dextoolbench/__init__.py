"""UniLab registration for DexToolBench on MJWarp."""

from unilab.base import registry

from .env_cfg import DexToolBenchEnvCfg


def _make_env(cfg, num_envs, backend_type):
    from ...mjwarp.registry import LogicalEnv

    if backend_type != "mjwarp":
        raise ValueError("DexToolBench requires MJWarp")
    return LogicalEnv(cfg, num_envs)


registry.register_env_config("DexToolBench", DexToolBenchEnvCfg)
registry.register_env("DexToolBench", _make_env, sim_backend="mjwarp")
