# Migration status

The external package is organized as a vertical MuJoCo Manager-Based slice. The staged
history is:

1. `b824be5` — bootstrap and pinned dependency closure;
2. `db18815` — Manager-Based task semantics;
3. `c2838b6` — model pool, package assets and cache resolver;
4. `911fed3` — MuJoCo registry/config owner;
5. `5d508e1` — RL-Games SAPG adapter and external training entrypoint;
6. `c16e219` — DexBench/Viser evaluation and playback.

The final documentation/acceptance commit records the local evidence. Runtime assets are
cold-path only and are resolved under the user cache. No Isaac backend or 4096x6 capacity
claim is made.

## Local validation

On the final local head:

```text
uv lock --check                         # passed
uv run pytest -q                        # 116 passed, 2 deselected
uv run ruff check src tests             # passed
uv run simtoolreal-train --help        # passed
uv run simtoolreal-dexbench --help     # passed
```

A real MuJoCo/SAPG six-environment Hammer/Eraser smoke completed one native epoch with a
one-step timeout, finite displayed reward `0.9441407`, 29-D action, 140-D actor
observation, 162-D critic observation, and produced/restored a checkpoint under
`/tmp/simtoolreal-unilab-final`. This is a vertical-slice smoke only.

Additional final-head evidence:

- `uv run simtoolreal-train algo.num_envs=6144 ... max_epochs=2 ...` (the complete
  default 600-tool pool, CPU, horizon 2, two-step timeout) completed 2 native epochs,
  12,288 frames, finite displayed rewards `2.293432` and `2.330576`, and checkpoint
  restore under `/tmp/simtoolreal-unilab-1024x6`.
- A deterministic real environment check used the genuine lifecycle term with fixed
  start/goal pose, `success_steps=1`, and `max_successes=1`; calling the Manager-Based
  termination phase produced `successes=[1, ...]`, `goal_index=[1, ...]`, and a finite
  reward/terminated transition. This proves the success/goal-advance path, not a learned
  natural success rate.
- A public backend `set_state` check injected huge and NaN velocities into two real
  MuJoCo rows. The native pool emitted instability diagnostics, `get_step_autoreset_mask()`
  returned `[True, True]`, `simtoolreal_autoreset_count` increased by two, termination
  remained finite, and the task completed the reset path. This is direct engine
  autoreset evidence; it does not claim a throughput benchmark.

The real MuJoCo tests use the cached Kuka bundle when available and keep generated tool
scenes in temporary directories. The repository does not claim the required 1024×6
two-epoch, 4096×6 capacity, natural success, or forced engine-autoreset gates until they
are rerun and recorded on the target repository's final head and suitable hardware.
