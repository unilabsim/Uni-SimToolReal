# Uni-SimToolReal

[中文](README_zh.md)

| <img src="docs/demos/demo-1.gif" alt="SimToolReal demonstration" width="360"> | <img src="docs/demos/demo-2.gif" alt="SimToolReal demonstration" width="360"> |
| --- | --- |
| <img src="docs/demos/demo-3.gif" alt="SimToolReal demonstration" width="360"> | <img src="docs/demos/demo-4.gif" alt="SimToolReal demonstration" width="360"> |

Uni-SimToolReal trains a KUKA iiwa14 arm and SHARPA hand with RL-Games SAPG. The teacher uses UniLab TorchEnv and UniSim MJWarp. DexToolBench evaluates the resulting policies on 24 committed MuJoCo scenes.

## Training configuration

The fixed `simtoolreal/mjwarp` task runs the E configuration in FP32. It maps 24,576 logical environments to 1,200 tools, groups them by collision geometry and preserves the original order for the six SAPG exploration blocks. The solver uses a 48-edge EPA workspace and checks for overflow on every physics call. See [Architecture](docs/architecture.md) for the solver budgets and the update sequence.

## Requirements

- Linux x86_64, [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU with a CUDA 13.0-capable driver
- Sufficient VRAM for the entire batch on one GPU. Training used about 30 GiB of process memory on a 48 GiB GPU. A 24 GiB GPU cannot fit this configuration.
- About 20 GB of free disk space for dependencies and working files, plus space for checkpoints and logs

## Quick start

```bash
uv sync --locked
uv run simtoolreal-train
```

The first launch compiles GPU kernels. Each run builds the tool scenes in a temporary directory. The console prints the run directory under `logs/rlgames_sapg/SimToolReal/`. It contains `run_config.json`, per-update measurements in `history.jsonl` and TensorBoard events in `summaries/`.

```bash
uv run tensorboard --logdir logs/rlgames_sapg/SimToolReal --host 127.0.0.1
```

## Checkpoints and playback

Training writes `last/model.pth` every 100 updates and on normal completion. It also writes `best/model.pth` when mean episode reward improves from update 100 onward. Only `last` includes the optimizer, simulation, recurrent and random states needed to resume. Use trusted local checkpoints.

Set `RUN` to the directory name printed during training. Run either command independently to resume training in a new directory or record a policy video in an `eval_*` directory.

```bash
RUN='replace-with-run-name'
uv run simtoolreal-train algo.load_run="$RUN" algo.checkpoint_load_mode=resume
uv run simtoolreal-play --checkpoint-file "logs/rlgames_sapg/SimToolReal/$RUN/last/model.pth" training.play_render_mode=record
```

For a fresh training run initialized from model weights and normalization statistics, use `algo.checkpoint_load_mode=weights`. Select the best weights with `algo.checkpoint=best/model.pth`.

## DexToolBench

Open the Viser controls with zero actions, or pass a run directory and `last` or `best` for deterministic policy evaluation. Both workflows use the GPU simulator and load the selected static scene directly.

```bash
uv run simtoolreal-dextoolbench-interactive
uv run simtoolreal-dextoolbench-interactive --run "logs/rlgames_sapg/SimToolReal/$RUN" --checkpoint last
```

See [DexToolBench MuJoCo evaluation](docs/dextoolbench-mujoco.md) for the task catalog and policy controls.

## Verification

```bash
make check
make test
uv run simtoolreal-assets
```

[Verification](docs/verification.md) covers GPU tests, checkpoint acceptance and measurement of training throughput.
