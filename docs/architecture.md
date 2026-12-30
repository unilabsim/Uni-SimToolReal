# Architecture

## One logical training batch

The CLI selects `simtoolreal/mjwarp`. The task owns the KUKA iiwa14 and SHARPA control targets, tool distribution, delayed and noisy observations, domain randomization, goals, reward and termination rules. The actor sees 140 values and outputs 29 actions in canonical joint order. The central critic sees 162 values.

During training the policy receives action and observation delays of 0–2 control steps, object-state delays of 0–9 steps, and noise on object pose and joint velocity. The critic uses the clean state. Disturbances apply only once an object has lifted. A goal counts after ten qualifying control steps, which may be nonconsecutive. A hit advances the goal and resets its timer. The teacher uses the rounded reference control interval to compute a 601-step timeout. Evaluation uses the fixed trajectory, one qualifying step per goal and a 600-step timeout.

The catalog materializes scenes from the committed robot and table sources and a deterministic set of 1,200 tools. Logical environment `i` always uses tool `i % 1200`. Each group has a UniSim fixed variant plan with one collision topology.

| Collision primitives | Tools | Environments |
| --- | ---: | ---: |
| Capsule and box | 600 | 12,295 |
| Two boxes | 500 | 10,225 |
| One box | 100 | 2,056 |

Training removes visual-only geometry after constructing the complete scene. Startup checks collision geometry, dynamics, actuator order and variant assignments. Playback renders the complete MJCF using the corresponding live world state.

## E configuration

1. The coordinator distributes actions in logical order to the three GPU groups. Each group runs on its own CUDA stream. A captured control step applies joint targets, advances two 120 Hz substeps, computes rewards and observations, and resets finished environments, including their table heights.
2. The coordinator gathers results in the original order. The six contiguous SAPG blocks of 4,096 environments use conditioning IDs `50, 40, 30, 20, 10, 0`. The groups share one curriculum clock.
3. Each update collects 16 control steps at 60 Hz, or 393,216 transitions. Device-side overflow and finite-state checks must pass before return estimation and optimization. An error remains visible across automatic resets.
4. The FP32 learner uses the vendored RL-Games networks, sequence sampling and objectives. It reuses the six conditioning rows and computes their gradients in a fixed reduction order. Experience sharing adds samples to the last actor minibatch. Two passes over four minibatches produce eight Adam steps each for the actor and the central value network.
5. The runner checks losses, parameters, optimizer moments and step counts. It records per-update metrics, writes TensorBoard scalars and saves checkpoints atomically at validated update boundaries.

## Reading TensorBoard

The actor logs at the start frame of each rollout. Central value loss and learning rate use its end frame. The `successes` series averages the last completed episode's goal count in the leader block. Each environment retains its last count until the next reset. The six `successes_per_block` series expose the individual blocks. Use `episode_final/successes` for the rolling mean over completed leader episodes and `episode_cumulative` for reward terms. These counts describe goals reached, not a percentage of successful grasps.

## Collision storage

Convex CCD uses 32 threads per block. Contact and CCD allocations are pooled within each group. Constraint rows and sparse entries are per world.

| MJWarp setting | Value | Scope |
| --- | ---: | --- |
| `nconmax` | 256 | Multiplied by group size |
| `nccdmax` | 160 | Multiplied by group size |
| `njmax` | 768 | Per world |
| `njmax_nnz` | 12,288 | Per world |
| EPA horizon | 48 edges | Per convex workspace row |

During penetration-depth estimation, EPA keeps the boundary edges of the faces it replaces. A single convex pair can exhaust this table even when contact storage is available. The allocation hook in `mjwarp/physics.py` checks the pinned MJWarp 4.2.0 contract, scopes the 48-edge allocation to the active model and thread, verifies the actual dimensions and restores the original functions on exit. CUDA graph replay uses the captured storage.

UniSim checks for overflow on each physics call. The training adapter reads the accumulated flags at the rollout boundary. A failure stops the update before optimization or saving. Inspect the error and the last valid checkpoint before restarting.

## DexToolBench

The DexToolBench catalog supplies one of 24 committed static scenes and its goal trajectory directly to the MJWarp worker. Each episode uses the fixed high-arm start pose and deterministic evaluation settings. Viser displays the robot, object and goal. The CPU policy player reads the run configuration and rank-zero weights, resets its recurrent state and uses the first SAPG conditioning block.
