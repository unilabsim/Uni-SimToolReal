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
