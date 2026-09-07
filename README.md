# SimToolReal RL UniLab

Manager-Based SimToolReal for MuJoCo and RL-Games SAPG. This repository owns the
SimToolReal task semantics, model pool, asset/cache resolvers, SAPG ABI adapter and
DexBench/Viser entry points. It consumes released UniLab/UniLab-RL contracts and pinned
forks; it does not vendor their source.

## Install

```bash
uv sync --extra mujoco --extra viser --extra rlgames-sapg
```

Only MuJoCo is supported in this slice. IsaacGym/IsaacSim, 1200-tool assets and 4096x6
capacity claims are outside the current support boundary.

## Commands

```bash
uv run simtoolreal-train --help
uv run simtoolreal-eval --help
uv run simtoolreal-dexbench --help
```

Runtime assets and generated scenes are kept under the user cache, not in `src/`.
