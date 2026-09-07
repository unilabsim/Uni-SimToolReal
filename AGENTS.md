# SimToolReal UniLab Agent Principles

**Always use `uv run`, never invoke Python directly.**

This repository is the external, contract-driven SimToolReal package for UniLab. It owns
the Manager-Based task semantics, Hydra configuration, model and asset materialization,
SAPG assembly, and DexBench evaluation for the supported MuJoCo slice.

## Core principles

1. **Contract first:** do not bypass an environment, backend, registry, runner, or package
   contract to make a test pass.
2. **Fix at the owner layer:** keep task behavior here; fix generic UniLab, UniLab-RL,
   UniSim, MuJoCoUni, or RL-Games behavior in the repository that owns it.
3. **Config and registry first:** Hydra owner configuration and the `unilab.tasks` entry
   point are the sources of task identity and executable discovery.
4. **Backend isolation:** task code may use declared public UniSim/MuJoCo contracts. It
   must not call backend-private methods or probe backend capabilities with
   `getattr`/`hasattr` in a hot path.
5. **Evidence only:** support, scale, performance, success, and compatibility claims must
   point to a test, configuration, or recorded benchmark from the corresponding source
   revision.
6. **Validate near risk:** add checks at the boundary that can fail, then run the project
   gate; top-level command success alone is insufficient evidence.
7. **Cold-path assets only:** XML, model files, asset manifests, hashes, and variant
   metadata are read during initialization, materialization, or cache operations. Step,
   reset, reward, termination, and domain-randomization hot paths use frozen numeric state.

## Owner and dependency boundaries

- Manager-Based framework, managers, `EntityScene`, registry, and config adaptation come
  from `unilab`.
- The SAPG adapter implements `uni_rl.env_contract.EnvProtocol` and `EnvStateProtocol`.
  Do not use `unilab.base.np_env.NpEnv` or `NpEnvState` as the algorithm contract.
- Native SAPG remains owned by the pinned RL-Games distribution. Do not copy it into this
  package or `unilab-rl`.
- Do not vendor or monkey-patch UniSim, MuJoCoUni, RL-Games, UniLab, or UniLab-RL source.
- Root dependency requirements are direct and exact for the five core distributions.
  Development and CI use the full Git revisions recorded in `pyproject.toml`, `uv.lock`,
  and `docs/dependency-provenance.md`; do not introduce path, sibling, branch, or floating
  sources.
- A dependency update changes its declared version, full revision, lockfile, provenance,
  and relevant tests together. Never move a recorded tag or SHA.
- If a required fix adds or changes a public contract in another repository, stop the
  local workaround, document the contract proposal, and obtain maintainer review in the
  owner repository.

## High-risk invariants

| Area | Invariant |
| --- | --- |
| Action | Policy ABI is 29-D in canonical joint order. Canonical/backend permutation, clip/scale, arm/hand EMA, action delay, and pre-physics wrench staging remain explicit. |
| Observation | Actor observation is 140-D and critic observation is 162-D. Field order, dtype, delay/noise ownership, and final-observation dict semantics are stable. |
| Lifecycle | Reward reads the post-success/goal-advance state. Success counters, goal advance, `dstar` cleanup, fall, hand-far, timeout, terminated/truncated, partial reset, and final observation remain covered. |
| Autoreset | Consume the public engine autoreset mask, promote affected rows to termination, and reseed only their task runtime/reset caches. |
| Model pool | The default pool is six tool families with 50 distributions each. Per-env assignment, mass, scale, and heterogeneous wrench behavior remain aligned with generated variants. |
| Backend | `SimToolReal` registers only `mujoco`. Adding a backend requires its own owner config, registry metadata, tests, and maintainer review. |
| XML | Robot XML contains no `<keyframe>`; task scene XML owns the task start keyframe. Generated tool scenes stay outside the source tree. |
| Assets | Kuka and DexBench use the task-owned resolver and pinned dataset revision. Large meshes, downloaded tools, checkpoints, logs, videos, caches, and generated scenes never enter Git or package artifacts. |
| Cleanup | The task owner releases per-run materialized scenes exactly once; reusable asset caches persist outside the repository. |

## Asset and output policy

- Cache precedence is `SIMTOOLREAL_CACHE_DIR`, then `$XDG_CACHE_HOME/simtoolreal`, then
  `~/.cache/simtoolreal`.
- Downloads must use the repository/revision and restricted subtrees recorded by the
  resolver and provenance document. Preserve source, hash, and license notices.
- Training and evaluation output belongs under an explicit external `training.log_root`
  or an ignored log directory. Never write checkpoints, videos, or generated assets into
  tracked source paths.
- After commands that download, build, train, or render, run `git status --short` and
  confirm that only intentional source edits remain.
- Wheels and sdists may contain Python, YAML, XML, and notices. Inspect them to ensure they
  do not contain downloaded DexBench/Kuka meshes, caches, logs, or local absolute paths.

## Executable route map

This document describes the routes; it is not a runtime router. Package metadata, Hydra
configuration, and the UniLab registry own the executable routes:

| Entry | Route | Owner boundary |
| --- | --- | --- |
| `unilab.tasks` entry point `simtoolreal` | `simtoolreal_rl_unilab.tasks` → `__unilab_registry_modules__` → `tasks.simtoolreal.registry` → `register_env_config`/`register_env` → `SimToolReal`/`mujoco` | UniLab discovers; this package registers the external task |
| `simtoolreal-train` | `simtoolreal_rl_unilab.cli:train_main` → SAPG Hydra owner → `ensure_registries()` → injected `EnvProtocol` → native RL-Games SAPG | This package owns thin assembly; RL-Games owns the algorithm |
| `simtoolreal-eval` | `simtoolreal_rl_unilab.cli:eval_main` → `training.play_only=true` → checkpoint/player | This package owns evaluation and playback assembly |
| `simtoolreal-dexbench` | `entrypoints.dexbench:main` → DexBench resolver → Manager-Based MuJoCo → Viser/playback | This package owns evaluation assets and visualization |

Do not add SAPG discovery to UniLab's global CLI, disguise SAPG as PPO/APPO, or use
`UNILAB_EXTRA_REGISTRY_PACKAGES` as a production route. A route change includes package
entry points, registry discovery, Hydra search paths, and external CLI behavior; it needs
route tests and maintainer review.

## Development and validation

Install from the locked dependency closure:

```bash
uv sync --frozen --extra mujoco --extra viser --extra rlgames-sapg
```

Use the smallest check that exercises the changed boundary while iterating. Before every
PR creation or update, run the complete local gate on the final commit:

```bash
make test-all
uv run pytest -m slow -q
uv lock --check
uv run simtoolreal-train --help
uv run simtoolreal-eval --help
uv run simtoolreal-dexbench --help
uv build --wheel --out-dir /tmp/simtoolreal-dist
git status --short --branch
```

Do not rerun the expensive 6144-env acceptance run for routine documentation or isolated
unit changes. Changes to task numerics, lifecycle, model assignment, backend integration,
SAPG assembly, or dependency revisions require new appropriately scaled real evidence.
Record the command, all meaningful overrides, repository/dependency revisions, dirty
state, dimensions, frames/epochs, finite results, checkpoint/restore outcome, and artifact
location. A deterministic fixed start/goal success check proves lifecycle reachability;
it is not a learned-policy natural-success benchmark. Never extrapolate a 6144-env result
into an unrun 4096x6 capacity claim.

## Git and PR workflow

- Keep each commit reviewable and single-purpose. Do not mix dependency bumps, behavior
  changes, large formatting churn, and benchmark records without a clear dependency.
- `main` is the PR base for this migration. Do not merge, tag, release, or rewrite shared
  history unless the maintainer explicitly requests it.
- Before pushing, confirm the intended branch, final diff, commit list, and clean status.
- A PR to `main` must describe the concrete behavior, owner boundary, dependency
  provenance, validation, real-runtime evidence, and remaining support limits.
- After creating or updating a PR to `main`, follow all applicable CI checks for the PR's
  current head SHA until they pass. Pending jobs and results from an older SHA do not
  satisfy the gate. Inspect and fix failures unless the maintainer explicitly approves an
  override.

Useful commands:

```bash
git status --short --branch
git log --oneline main..HEAD
git diff --stat main...HEAD
gh pr create --base main --head feat/simtoolreal-manager-based-mujoco
gh pr view --web
gh run list
```

## Repository pointers

- Task registry: `src/simtoolreal_rl_unilab/tasks/simtoolreal/registry.py`
- Task owner/config: `src/simtoolreal_rl_unilab/tasks/simtoolreal/config.py` and
  `src/simtoolreal_rl_unilab/conf/ppo/task/simtoolreal/mujoco.yaml`
- Action and wrench: `src/simtoolreal_rl_unilab/tasks/simtoolreal/action.py`
- Lifecycle/reward/observation: `src/simtoolreal_rl_unilab/tasks/simtoolreal/terms.py`
- Model pool/materialization: `src/simtoolreal_rl_unilab/tasks/simtoolreal/variants.py`
- Assets and provenance: `src/simtoolreal_rl_unilab/tasks/simtoolreal/assets.py` and
  `docs/dependency-provenance.md`
- SAPG integration: `src/simtoolreal_rl_unilab/integrations/rlgames_sapg/`
- Train/eval entry: `src/simtoolreal_rl_unilab/entrypoints/train_sapg.py`
- DexBench entry: `src/simtoolreal_rl_unilab/entrypoints/dexbench.py`
- Migration status and evidence: `docs/migration-status.md`
