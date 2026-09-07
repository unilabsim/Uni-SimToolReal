# Migration status

The external package is organized as a vertical MuJoCo Manager-Based slice. The staged
history is:

1. `b824be5` — bootstrap and pinned dependency closure;
2. `db18815` — Manager-Based task semantics;
3. `c2838b6` — model pool, package assets and cache resolver;
4. `911fed3` — MuJoCo registry/config owner;
5. `5d508e1` — RL-Games SAPG adapter and external training entrypoint;
6. `c16e219` — DexBench/Viser evaluation and playback.

Runtime assets are cold-path only and are resolved under the user cache. The validation
run below was executed before commit `62ddd06c539448e88a57befc8509491b8ebdb903`, so its
`run_config.json` records parent `e78e0af3503febedb6573af7d5153df8f5a7d301` with
`dirty=true`; that commit contains exactly the validated source changes. No Isaac backend
or 4096x6 capacity claim is made.

## Local validation

On the final local head:

```text
uv lock --check                         # passed
uv run pytest -q                        # 119 passed, 2 deselected
uv run ruff check src tests             # passed
uv run simtoolreal-train --help        # passed
uv run simtoolreal-eval --help         # passed
uv run simtoolreal-dexbench --help     # passed
uv build --wheel --out-dir /tmp/simtoolreal-review-dist-final  # passed
```

A real MuJoCo/SAPG six-environment Hammer/Eraser smoke completed one native epoch with a
one-step timeout, finite displayed reward, 29-D action, 140-D actor observation, 162-D
critic observation, and produced/restored a checkpoint.

Additional final-head evidence:

- The command below used the complete default 600-tool pool and completed
  2 native epochs (12,288 frames) with finite displayed rewards `2.4493518` and
  `2.5905395`. Its `run_config.json` records parent commit
  `e78e0af3503febedb6573af7d5153df8f5a7d301`, branch
  `feat/simtoolreal-manager-based-mujoco`, and `dirty=true`; the validated changes were
  then committed as `62ddd06c539448e88a57befc8509491b8ebdb903`.

  ```text
  uv run simtoolreal-train algo.num_envs=6144 training.device=cpu training.no_play=true training.log_root=/tmp/simtoolreal-unilab-final-workingtree-20260907 env.terminations.time_out.params.max_episode_steps=2 rl_games.params.config.expl_coef_block_size=1024 rl_games.params.config.horizon_length=2 rl_games.params.config.seq_length=1 rl_games.params.config.minibatch_size=6144 rl_games.params.config.central_value_config.minibatch_size=6144 rl_games.params.config.max_epochs=2 rl_games.params.config.save_frequency=1
  ```
- The resulting checkpoint was restored by
  `uv run simtoolreal-eval training.device=cpu
  training.log_root=/tmp/simtoolreal-unilab-final-workingtree-20260907
  algo.load_run=0_2026-09-07_17-15-11_mujoco algo.checkpoint=-1
  training.play_env_num=6 training.play_steps=2`; the evaluation summary records the
  source run/checkpoint and a rendered two-step playback video.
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

The real MuJoCo tests use the pinned cached Kuka bundle and keep generated tool scenes in
temporary directories. The deterministic fixed start/goal check proves the genuine
success/goal-advance lifecycle path (`successes=[1]`, `goal_index=[1]`, `dstar=[-1]`),
which is not a learned natural-success benchmark. A public MuJoCo `set_state` check with
huge per-row velocities produced instability diagnostics, `terminated=[True, True]`, and
an engine autoreset mask `[True, True]`; the task autoreset counter increased by two.
With Hammer/Eraser assignments and wrench probabilities forced to one for this diagnostic,
the real action term staged finite non-zero force/torque for both heterogeneous masses.
