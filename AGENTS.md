# SimToolReal UniLab Agent Principles

- Contract first; fix behavior at its owner layer.
- Keep task semantics, configuration, assets and adapters in this repository; do not copy
  dependency fork implementations or monkey-patch installed packages.
- Keep backend-specific behavior behind the declared UniSim/MuJoCo contracts.
- Resolve XML, asset metadata and model variants only during initialization/materialization
  or cache operations; hot paths must use frozen numeric state.
- Use Hydra configuration and registries as the source of task ownership.
- All Python commands use `uv run` (never invoke `python` directly).
- Downloads and generated assets use XDG/SIMTOOLREAL_CACHE_DIR and must not pollute git.
- Evidence claims require a test, configuration, or recorded benchmark in this repository.

## Executable route map

This file documents the route; it is not itself a runtime router. The executable routes
are owned by package metadata, Hydra configuration, and the UniLab registry:

| Entry | Route | Owner boundary |
| --- | --- | --- |
| `unilab.tasks` entry point `simtoolreal` | `simtoolreal_rl_unilab.tasks` → `__unilab_registry_modules__` → `tasks.simtoolreal.registry` → `register_env_config`/`register_env` → `SimToolReal`/`mujoco` | UniLab discovers; this package registers the external task |
| `simtoolreal-train` | `entrypoints.train_sapg:main` → Hydra `rlgames_sapg/config` → `ensure_registries()` → injected `EnvProtocol` → native RL-Games SAPG | This package owns the thin SAPG assembly; RL-Games owns the algorithm |
| `simtoolreal-eval` | same entry point with `training.play_only=true` → checkpoint/player route | This package owns evaluation/playback assembly |
| `simtoolreal-dexbench` | `entrypoints.dexbench:main` → DexBench resolver → Manager-Based MuJoCo playback/Viser | This package owns evaluation assets and visualization |

Do not add `rlgames_sapg` handling to UniLab's global CLI, copy SAPG into `unilab_rl`,
or use `UNILAB_EXTRA_REGISTRY_PACKAGES` as a production route. A route change means a
change to package entry points, registry discovery, Hydra search paths, or the external
CLI contract and requires tests plus maintainer review.
