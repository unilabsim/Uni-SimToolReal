"""UniLab registration for SimToolReal on MJWarp."""

from unilab.base import registry

from .env_cfg import SimToolRealEnvCfg


def _make_env(cfg, num_envs, backend_type):
    from ...mjwarp.registry import LogicalEnv

    if backend_type != "mjwarp":
        raise ValueError("SimToolReal requires MJWarp")
    return LogicalEnv(cfg, num_envs)


registry.register_env_config("SimToolReal", SimToolRealEnvCfg)
registry.register_env("SimToolReal", _make_env, sim_backend="mjwarp")
