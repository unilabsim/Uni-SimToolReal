# Verification

## Repository checks

```bash
uv sync --locked
make check
make test
uv run simtoolreal-assets
```

The checks cover formatting, repository boundaries, the vendored RL-Games files, both asset manifests, MJCF, task semantics, logging, checkpoints and DexToolBench. Use a CUDA 13.0-capable NVIDIA host for the GPU tests. Review skips with `uv run pytest -rs`. The GPU tests exercise group ordering, masked resets, overflow retention, EPA allocation, FP32 learner equivalence and checkpoint restoration.

## Training and checkpoint acceptance

1. Run `uv run simtoolreal-train` with the defaults. Check the first line of `history.jsonl` for variant E, the 1,200 tools, 24,576 environments, capacity settings and the FP32 matmul policy.
2. Confirm that the first update reports EPA width 48 for both substeps of each topology group. Each update advances the frame count by 393,216 and includes eight actor and eight central value optimizer steps.
3. Wait for the first `Saved epoch 100` message. Check that the run has `run_config.json`, TensorBoard events in `summaries/` and a readable `last/model.pth` at 39,321,600 environment steps.
4. Use the run directory in the [DexToolBench launcher](dextoolbench-mujoco.md). Select a task and verify that the policy produces finite 29-dimensional actions and the scene advances.

Only a complete `last/model.pth` can restore the simulation, task history, optimizer, RNG and learner state. The run metadata and world mapping must match. Training resumes in a new directory. A policy-only checkpoint is suitable for playback or weights initialization.

## Training throughput

Use the same device, software versions, world count and measurement interval when comparing runs. Record GPU model, total VRAM, seed and other GPU workloads. For a fixed window, let the first ten updates warm up, then use updates 11 through 60. Set `RUN` to the training directory name.

```bash
uv run python - "logs/rlgames_sapg/SimToolReal/$RUN/history.jsonl" <<'PY'
import json
import sys
from pathlib import Path

meta, *updates = map(json.loads, Path(sys.argv[1]).read_text().splitlines())
window = [r for r in updates if 11 <= r["epoch"] <= 60]
assert [r["epoch"] for r in window] == list(range(11, 61))
seconds = sum(r["wall_seconds"] for r in window)
steps = len(window) * meta["learner"]["num_envs"] * 16
print(f"{seconds / len(window):.3f} s/update, {steps / seconds:,.0f} environment steps/s")
PY
```

The timer covers rollout, learning, validation and scalar reporting. It excludes startup, kernel compilation, checkpoint writes and the JSON log write. For peak process VRAM, sample the training process with NVML throughout the run. PyTorch allocator statistics alone omit native GPU allocations. This window measures early throughput. Late contact loads and long-run stability require separate testing.
