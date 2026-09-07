# SimToolReal MuJoCo Manager-Based 审查整改清单

## 文档用途

本文档是对 `feat/simtoolreal-manager-based-mujoco` 的只读审查交接清单，供后续修复 session 逐项处理。本文档本身不改变任务语义，也不授权对公共 contract 做兼容性放宽。

审查基线：

- UniLab 分支：`feat/simtoolreal-manager-based-mujoco`
- 预期 HEAD：`9ab57708bf0a85c072dda9c48d80811dc0177582`
- cleanup 语义基准：`feat/simtoolreal-sapg-core-cleanup`
- Manager-Based/API 基准：`origin/dev/issue-1042-manager-based-api`
- 原始生命周期参考：`/home/user/ws/lemon/simtoolreal`
- 迁移规范：`docs/superpowers/specs/2026-09-03-simtoolreal-manager-based-migration-design.md`
- 本地 UniSim：`../unisim`
- 范围：仅 MuJoCo；IsaacSim 不在本清单范围内。

审查时工作树干净，没有修改、提交或 push 生产代码。相关测试为 94 passed；没有运行 `make test-all`。

## 使用规则与处理顺序

1. 本轮不把 C1（UniSim backend API 登陆正式后端仓库）列为 UniLab 整改项，也不在 UniLab 添加 fallback、`getattr`/`hasattr` 探测或修改通用 `SimBackend`/`NpEnv`/runner。
2. 后续 session 重点处理资产闭环、cleanup 语义、真实 MuJoCo 生命周期证据，以及显式开启 wrench 训练所需的 per-tool mass 闭环。
3. 每个修复 session 都要同时提交行为测试或真实 smoke 证据；“import/config compose/env reset 成功”不等于训练验收。
4. 任何新的公共 contract、通用生命周期修改或 runner 协议修改，都必须停止当前任务并单独报告影响范围，等待维护者确认。
5. 语义比较以 cleanup 分支为唯一训练标准；原始 SimToolReal 仅用于解释生命周期来源，不作为 UniLab 最终接口。

## 已确认不纳入本轮整改的外部 contract

维护者已说明 `get_step_autoreset_mask()` 等 backend 改动最终会进入正式后端仓库。因此本清单不再把 C1 作为 UniLab 的修复项或合并阻塞；仍需在后端仓库自身完成 API 评审、版本发布和 CI 覆盖。本任务 session 只验证 UniLab 对该 API 的调用行为，不在本仓库改公共接口或增加兼容 fallback。

## P1 / Important：需要修改或补充的实现和证据

### I1. 还原 `start_arm_higher` 初始姿态

**位置**：`src/unilab/tasks/manipulation/simtoolreal/config.py`、`src/unilab/conf/ppo/task/simtoolreal/mujoco.yaml`、`src/unilab/tasks/manipulation/simtoolreal/reset.py`。

**问题**：配置仍公开 `start_arm_higher`，但 reset 参数白名单和 reset term 没有使用它；当前只从 `robot.data.default_joint_pos` 采样。cleanup `env.py` 与原始 `scene_utils.py` 会对 `iiwa14_joint_2`、`iiwa14_joint_4` 应用 `-10°/+10°` 调整。

**处理要求**：

- 保留配置时，按 cleanup 的 canonical joint 名称和角度实现 reset-time 调整，且只作用于指定 env rows；
- 明确该调整与 position randomization、fixed start pose 的优先级；
- 增加 `start_arm_higher=false/true` 的 qpos 行为测试，并在真实 MuJoCo reset 中验证；
- 如果维护者决定删除或改变该字段，必须记录为显式任务语义变化，不得静默保留无效配置。

**阻塞合并：是（若本阶段要求 cleanup parity）。**

**2026-09-06 修复记录**：已确认问题存在并修复。reset pose term 现在将
`start_arm_higher=true` 应用于缓存的 canonical joint pose：
`iiwa14_joint_2 -= 10°`、`iiwa14_joint_4 += 10°`，先限位再执行位置随机化；
只写入当前 `env_ids`，不改变 `fixed_start_pose` 的物体姿态语义。新增了
true/false、不同随机化强度和真实 MuJoCo 局部 reset 测试；reset 热路径使用
任务声明的 canonical 索引，不查询 backend/entity metadata。
验证：12 个相关测试通过，`make check` 通过（pyright 仅有既有 Drake import
warning）。subagent 复核结果待记录。

### I2. 核对 wrench 配置映射（当前不是已确认的 cleanup 差异）

**位置**：`src/unilab/conf/ppo/task/simtoolreal/mujoco.yaml`、`src/unilab/tasks/manipulation/simtoolreal/action.py`、`src/unilab/tasks/manipulation/simtoolreal/tool_catalog.py`。

**重新核对后的结论**：

- cleanup 的训练 owner YAML 将 `domain_randomization.force_scale` 和 `torque_scale` 都设为 `0.0`（cleanup `src/unilab/conf/rlgames_sapg/task/simtoolreal/mujoco.yaml`），所以当前 MuJoCo owner 的 `wrench.enabled=false` 在物理施力结果上没有被确认的默认语义差异。cleanup 配置类的 20/2 是通用默认值，不能脱离 owner YAML 直接当成训练默认值。
- 当前 wrench term 的 staging 时机、previous-step lifted gate、decay/probability 和 Entity 公共调用面正确：`action.py`；单元测试已覆盖 pre-physics staging。
- `object_mass=1.0` 与 `ToolSpec.mass` 尚未贯通，只在用户显式开启 wrench、并使用异构工具时构成潜在差异；它不是当前默认 owner 路径已经证明的 cleanup mismatch。

**处理要求**：

- 保持当前默认关闭语义，除非维护者决定把 wrench DR 打开；不要仅凭 cleanup configclass 的通用默认值强行开启；
- 如果后续要支持开启 wrench，在 model-pool 冷路径 materialization 时生成每环境质量向量，并通过 task-owned runtime/config 传给 wrench term；
- 保证 reset、partial reset、autoreset 清零 wrench cache；
- 增加 default config、不同 `ToolSpec.mass`、lift gate、decay 和 physics-step 前 staging 的行为测试；
- 至少一个真实 MuJoCo 测试应证明 wrench 在 physics step 前生效，而不是只检查函数被调用。

**阻塞合并：否（默认 owner 路径）；开启 wrench 的扩展需要单独行为测试和语义确认。**

**2026-09-06 复核记录**：源码复核未发现当前默认 owner 的行为 bug。MuJoCo
YAML 明确 `wrench.enabled=false`；启用路径的 action term 在
`apply_actions()` 中 physics step 前 staging，并使用上一 step 的 `lifted`
latch，decay/probability 与选中行 reset 清零均已有行为测试。`object_mass` 是
task-owned 冷路径配置，当前默认关闭且未被证明与 cleanup 训练 owner 的零
force/torque scale 产生差异，因此本项不改代码。异构 `ToolSpec.mass` 的 per-env
贯通保留为未来显式开启 wrench 时的扩展。

### I2-W. 显式开启 wrench 训练时补齐 600-tool 的 per-env mass 闭环

**范围变化（2026-09-06）**：本次目标改为实际开启 wrench 进行训练，因此 I2 中原本
“未来扩展、非默认路径”的 `object_mass` 缺口现在是本目标的 P1 阻塞项。这里不是
要求修改 `SimBackend` 公共 contract；UniSim backend 的正式 wrench surface 仍按 C1
的外部发布节奏处理。需要修复的是 UniLab task-owned model-pool 到 action term 的
数据连接和训练证据。

**当前状态**：

- `ToolSpec.mass` 已由 `build_tool_catalog()` 生成，且 `tool_assets.py` 会把该值写入
  每个工具 XML 的 inertial；`MaterializedSimToolRealModelPool` 同时保留
  `tool_specs` 和固定的 `plan.model_assignments`。
- `SimToolRealWrenchCfg.object_mass` 已支持 scalar 或 `(num_envs,)` tuple，
  `SimToolRealAction._stage_wrench()` 也按 batch mass 计算 force/torque。
- 但 registry/variant owner 没有把
  `plan.model_assignments -> tool_specs[index].mass` 生成的 `(num_envs,)` 向量传给
  action term。没有显式覆盖时，所有环境都在 wrench 计算中使用 `1.0`；即使把
  `enabled` 改为 true，也不能宣称 600-tool wrench parity。

**必须由修复 session 完成**：

1. 在 model-pool materialization/startup 的冷路径生成并冻结 per-env mass vector，
   其来源必须与 cleanup 一致：
   `mass[e] = pool.tool_specs[pool.plan.model_assignments[e]].mass`。
   同时校验 shape `(num_envs,)`、有限性、正值，并确认 tool spec、生成 XML
   inertial 和实际 MuJoCo model 的 object mass 没有错位。
2. 通过 task-owned runtime/config/context 将该向量传给
   `SimToolRealAction` 的 wrench term；不得在 `apply_actions()`、`_stage_wrench()`、
   `step()` 或 domain-randomization 热路径解析 XML、读取 model metadata，
   也不得用 `getattr`/`hasattr` 探测 backend 私有能力。
3. 明确 assignment 生命周期：当前 assignment 是 startup 固定分配，reset/partial
   reset/autoreset 只清理对应环境的 wrench force/torque、probability 和 queue，
   不得发生 mass 行错配；若以后允许 reset 时换 variant，必须同步更新受影响行的
   mass vector 并增加行为测试。
4. 提供一个明确的 MuJoCo 训练配置来开启 wrench。若将当前 owner YAML 的
   `enabled` 从 false 改为 true，或把 force/torque scale 从 cleanup owner 的
   `0.0/0.0` 改成非零值，这是有意的任务配置语义变化，需在修复记录中写明；
   非零参数应与 cleanup/original 的 wrench law 对齐（默认配置类的
   `20.0/2.0`、log-uniform probability、decay interval 和 lifted gate），不能
   只打开开关而保留静默的零幅值。
5. 增加行为回归：至少两个质量不同的 tool/环境，固定随机数或可重复 seed，证明
   wrench force/torque 按各自 mass 缩放；覆盖 previous-step lifted gate、概率重采样、
   decay、partial reset/autoreset 清零和 physics-step 前 staging。测试必须验证
   公共 task/entity surface 的结果，不能只检查 fake backend 的调用次数。
6. 在真实 MuJoCo 上完成一次异构 mass wrench smoke：至少 materialize 两个质量
   不同的 variant，reset 后以非零 force/torque 运行若干 physics steps，再执行
   至少一个正常终止的 SAPG iteration；记录 action/observation/reward/
   terminated/truncated 有限、实际 wrench 生效和 checkpoint 产物。

**验收结论**：在上述 mass vector 贯通和真实 MuJoCo 证据完成前，结论只能是
“wrench term 具备执行框架，600-tool per-tool wrench 尚未可验收”；不能以
`enabled=true`、单元测试通过或 env reset 成功替代训练证据。

**阻塞合并：是（本次明确开启 wrench 训练的目标）。**

**2026-09-06 修复记录**：已确认 `ToolSpec.mass` 未进入 wrench action，修复为
model-pool 冷路径按 `plan.model_assignments` 生成并校验 per-env mass tuple，
再通过 task-owned action config 注入 `SimToolRealWrenchCfg.object_mass`；step、
reset 和 wrench staging 不读取 XML 或 backend metadata。MuJoCo owner 已明确开启
wrench，并显式设置 `force_scale=20.0`、`torque_scale=2.0`。新增真实 MuJoCo
异构 pool mass 映射测试及相关回归，22 项相关测试通过。仍需后续完成真实
非零 wrench 多步 SAPG checkpoint 证据，不能把本次 mass 映射测试等同于完整训练 gate。
随后补充确定性 action-level 回归，质量 `(1, 2, 3)` 直接产生按比例缩放的
force `(20, 40, 60)` 和 torque `(2, 4, 6)`；action、variant、config 相关测试
共 33 项通过。

### I3. 闭合 fresh-checkout 的 HF asset resolver 顺序

**位置**：`src/unilab/tasks/manipulation/simtoolreal/registry.py`、`src/unilab/tasks/manipulation/simtoolreal/tool_assets.py`、`src/unilab/tasks/manipulation/simtoolreal/variants.py`、`src/unilab/base/backend_factory.py`、`src/unilab/tasks/manipulation/simtoolreal/assets.py`。

**问题**：训练 registry 先生成 model pool，variant validation 随后用 `mujoco.MjModel.from_xml_path()` 编译每个 XML；`create_backend()` 到更晚才调用 `ensure_robot_assets_for_paths()`。本地 mesh 已存在时 smoke 不暴露问题，但 clean checkout 缺少 Kuka/Sharpa mesh 时可能在 HF resolver 运行前就因 mesh 缺失失败。`ensure_training_assets()` 目前只被 playback 使用。

**处理要求**：

- 在任务的 registry/materialization 冷路径先闭合 Kuka/Sharpa HF assets，再执行 XML validation/backend construction；
- 不把 resolver 调用放进 step/reset/domain-randomization 热路径，不在热路径解析 XML 或 model metadata；
- 保持 XML `meshdir`/include 路径可解析，robot XML 不放 `<keyframe>`，task scene 才放 keyframe；
- 增加无本地 mesh 的 clean-checkout 测试：验证 resolver marker、下载/缓存、materialize、variant compile 的顺序和失败诊断；
- 明确缺少真实 mesh 时报告为资产环境问题，不能声称真实环境 smoke 通过。

**阻塞合并：是。**

**2026-09-06 修复记录**：已确认问题存在并修复。注册 factory 现在在生成
variant XML、执行 MuJoCo validation 和 backend construction 之前调用
`ensure_training_assets()`，因此 fresh checkout 先闭合 Kuka/Sharpa HF mesh
bundle，再进入 model-pool materialization；resolver 仍只位于冷路径。新增
factory 调用顺序测试，相关 registry/variant 测试 19 项通过。subagent 复核结果
待记录。

### I4. 为默认 model pool 提供真实 MuJoCo 证据

**位置**：`src/unilab/tasks/manipulation/simtoolreal/tool_catalog.py`、`tests/envs/manipulation/simtoolreal/test_manager_variants.py`、owner YAML `mujoco.yaml`。

**问题**：生成器有 12 个 distributions；默认配置列出 6 个 handle-head type，而每个 type 对应两个 distribution，因此总池目标是 `12 × 50 = 600`，不是简单的 `6 × 50`。当前真实 smoke 只 materialize 1 个 `eraser` variant。现有测试主要验证 source/assignment plan，不能证明默认 600 pool 在真实 MuJoCo 上可编译、可分配、可运行或资源可接受。一次性 600-pool migration probe 已在 commit `785ffc45` 删除。

**处理要求**：

- 增加资源可控的长期回归：至少覆盖每种 handle-head type 的代表性 variant，或完整 600 pool（若性能阈值允许）；
- 使用真实 MuJoCo backend，记录 materialization/compile 时间、内存、失败 variant、每环境 assignment 和 EntityScene shape；
- 覆盖异构 model variant 的 per-env 隔离，不得用 fake backend 结果代替；
- 若完整池超出本地资源阈值，停止并报告容量/性能结论，不添加不可达 fallback。

**阻塞合并：是（若默认 600 pool 属于本阶段验收范围）。**

**2026-09-06 证据记录**：默认 600 pool 的完整容量/资源基准仍未声称完成。
已增加资源可控的长期 slow 回归，使用真实 MuJoCo 为默认六种
handle-head family 各生成 1 个配置（生成器得到 12 个 variant），检查真实
reset、step、assignment shape、finite observation/reward；命令为
`uv run --no-sync pytest -m slow tests/envs/manipulation/simtoolreal/test_manager_config_smoke.py::test_representative_handle_head_pool_compiles_and_steps_in_real_mujoco -q`，结果 1 passed。完整 600 pool 的容量结论仍需单独基准，不以该代表性测试替代。

### I5. 补真实 MuJoCo autoreset 端到端回归（证据缺口，不是已确认语义不对齐）

**位置**：`src/unilab/tasks/manipulation/simtoolreal/terms.py`、`src/unilab/tasks/manipulation/simtoolreal/variants.py`、`src/unilab/base/np_env.py`。

**已经对齐并有测试证据**：

- success 会推进 goal、清空 d*、将 episode length 归零；`test_success_does_not_trigger_timeout_on_same_manager_step` 已证明 success 当步不会触发 timeout（`tests/envs/manipulation/simtoolreal/test_manager_terms.py`）。
- fall/hand-far 与 success term 独立聚合，基础行为由 `test_failure_terms_are_independent_of_success_term` 覆盖（同文件 ``）。
- partial reset、action queue flush 和 autoreset 受影响行的 runtime cache 清理均有单测。

**仍缺的是端到端真实 MuJoCo 证据**，而不是已发现的 cleanup 语义缺失：

- backend 在 substep 中真实触发 divergence/autoreset 时的 OR latch、mask 读取后清零；
- 同一真实 step 的 autoreset、Manager termination、NpEnv final observation 和自动 reset 组合；
- autoreset 后 action/observation/object-state queue、target、goal、`dstar`、`lifted`、`object_init_z`、success counter 和 RNG/cache 的重新播种；
- 多环境中只重置指定 rows，其他 rows 的历史保持不变。

**处理要求**：

- 优先用真实 MuJoCo backend 锁定公共输出行为；
- 行为测试应检查 `NpEnvState.obs` 为 dict、reset/step 返回契约、terminated/truncated、final observation 和 queue 内容；
- 若测试暴露的是通用 Manager/NpEnv/SimBackend contract 问题，立即停止 SimToolReal session 并单独报告，不在任务代码内绕过。

**阻塞合并：作为本阶段真实 MuJoCo 验收证据是；作为当前代码语义 bug 不是。**

**2026-09-06 证据记录**：新增真实 MuJoCo slow 回归，将 timeout owner 参数设为
1 step，端到端检查 `NpEnvState.obs` dict、truncated、自动 reset、dict
`final_observation`、`_final_observation` mask、reset 后 observation shape 和
finite reward。命令为
`uv run --no-sync pytest -m slow tests/envs/manipulation/simtoolreal/test_manager_config_smoke.py::test_real_mujoco_autoreset_preserves_dict_final_observation_contract -q`，结果 1 passed。该测试覆盖正常 timeout autoreset；engine divergence latch 的专项证据仍取决于正式 backend API。

### I6. reward 在 success 边界的读取顺序（已对齐，无需修复）

**位置**：`src/unilab/tasks/manipulation/simtoolreal/terms.py`、`src/unilab/tasks/manipulation/simtoolreal/variants.py`。

**结论**：这里不是生命周期矛盾，也不是当前需要修改的语义差异。cleanup 和原始 SimToolReal 都是在 success 判定后推进 goal/reset d*，再计算 reward；当前 Manager-Based 也保持相同顺序。

- cleanup `env.py`：`_get_dones` 内 success/goal advance 先执行，随后 `_get_rewards`；cleanup `episode_lifecycle.py` 明确 success 时清零 d* 和 steps。
- 原始 DirectRLEnv `simtoolreal_env.py`：`_get_dones` 先于 `_get_rewards`；原始 `termination_utils.py` 在 termination 计算中推进 goal。
- 当前 Manager-Based `terms.py` 先推进 goal/清理 d*，`terms.py` 随后计算 reward；因此 success 当步 reward 看到的是新 goal 和 d* sentinel，这与 cleanup/original 一致。
- 当前 `test_success_does_not_trigger_timeout_on_same_manager_step` 也锁定了 success 后 steps rewind 的关键边界。

**处理要求**：

可选长期回归：增加一个强制 success 的最小测试，显式检查 bonus、lift bonus、keypoint/fingertip delta、d* sentinel 和下一步 goal；这用于防止将来改动破坏已对齐顺序，不构成当前修复项。

**2026-09-06 复核记录**：按 cleanup、原始实现和当前 `terms.py` 顺序重新核对，
未发现问题；本轮不改代码。

**阻塞合并：否。**

### I7. 用正常 episode 终止的真实 SAPG smoke 完成最终训练证据

当前已成功完成一次真实 MuJoCo SAPG vertical slice，但配置为极短 horizon，RL-Games 汇总 reward 为 `-inf`/`-1000000000` sentinel（env step reward 本身有限，且没有 env termination）。checkpoint 已生成，但这不是完整训练验收。

**处理要求**：

- 在修复后的最终 HEAD 上重新执行带 `--extra mujoco --extra rlgames-sapg` 的真实 MuJoCo SAPG；
- 选择能产生至少一个正常 episode termination 的最小配置，确认 actor/critic 维度、action 维度、reward/terminated/truncated 有限值；
- 证明 registry/Hydra、真实 backend、model pool、reset、至少一个 iteration、checkpoint 产物和退出清理全部成功；
- 将命令、依赖版本、pool 范围、输出路径和失败归属写入验证记录；
- 最终 HEAD 运行仓库要求的 `make test-all`，不能用 94 个相关测试替代项目 gate。

**阻塞合并：是。**

### I8. 对齐 DexBench evaluator 与可视化语义

**位置**：`src/unilab/tasks/manipulation/simtoolreal/dexbench_assets.py`、
`src/unilab/visualization/dexbench_mujoco_playback.py`、
`scripts/play_dexbench_mujoco_viser.py`。

**已确认问题**：Manager-Based DexBench helper 只替换了单工具 scene、固定物体
起点和轨迹，仍继承训练时的关节 reset 随机化、action/observation/object-state
delay、observation noise、非零 wrench、10-step success 和 50-success termination。
因此加载后的机器人姿态不是 cleanup/original evaluator 的确定性
`start_arm_higher` 姿态。Viser 入口只显示绿色球形 marker，没有加载源工具 URDF
作为半透明绿色目标，也没有同步目标 orientation；worker 在缺少 checkpoint 时会
静默执行零动作，且策略首动作前遗漏原 evaluator 的 zero-action physics tick。

**2026-09-07 修复记录**：DexBench 冷路径现在使用独立 dataclass replacement 覆盖
evaluation owner：关节/物体 reset noise 为零，`start_arm_higher=true`，关闭
action/observation/object-state delay、observation corruption/noise 和 wrench，设置
`eval_success_tolerance=0.01`、`success_steps=1`，并令 `max_successes` 等于轨迹目标数；
原训练 config 不被原地修改。playback 必须解析到有效 SAPG checkpoint，首次初始化
及每次 reset 后都通过 native player ABI 执行一次 29-D zero-action tick。Viser 使用
源 `object_urdf` 分别叠加实际工具和 `(0, 255, 0, 0.5)` 目标工具，同步两者的
position/wxyz；物理 collision 和重复 compiled tool geoms 只在 render-model 冷路径
隐藏，`goal_object` body id 也在加载时缓存，render 热路径不查询 model metadata。

验证：37 项 DexBench config/asset/evaluation/playback/Viser 回归通过；真实 MuJoCo
`hammer/claw_hammer/swing_side` reset（seed 42）中 29 个关节与无随机化的
`start_arm_higher` 期望完全一致（最大绝对误差 0），actor/critic 为 140/162-D 且
有限，40 个轨迹目标映射为 `max_successes=40`。subagent 复核还使用真实 checkpoint
完成 ready 后 3 次策略 step，输出有限；其最初发现的 render-loop body-name 查询已
移到冷路径并复核闭合。浏览器端纹理和透明效果仍建议由维护者做一次人工视觉 smoke。

**2026-09-07 Load 回归修复**：首次修复把此前入口接受的仓库相对 checkpoint
（`algo.checkpoint=logs/rlgames_sapg/...pth`）误交给 run-relative resolver，导致整段
路径再次拼到最新 run 后并在点击 Load 后异步进入 `status=error`。现在显式存在的
repo-relative/absolute `.pth` 会在确认它是非 symlink 且位于当前 SimToolReal task log
root 后直接使用；否则继续严格走 `load_run + run-relative checkpoint`，默认 `-1`
选择最新 run 的语义不变。viewer 也不再把 worker 的具体异常覆盖成单独的 `error`。
真实 Viser + spawn worker 使用原失败形式已从 `loading` 进入 `ready`，返回目标进度
`0/40`；22 项定向回归及 absolute/relative/越界/symlink/native selector 矩阵通过，
subagent 二次复核无 findings。

**阻塞合并：已修复；人工浏览器 smoke 不阻塞 contract 修复。**

### I9. 隔离 DexBench 运行时下载资产

**位置**：`.gitignore`、`pyproject.toml`、
`tests/tasks/manipulation/simtoolreal/test_dexbench_assets.py`。

**已确认问题**：`ensure_dexbench_assets()` 通过 HF resolver 固定把完整数据包下载到
`src/unilab/assets/dexbench/`，但该路径既不在 `.gitignore`，也不在 uv build 的
`source-exclude`。实际下载后工作树出现整个目录 `??`，且构建边界没有明确阻止
manifest、URDF、MJCF、mesh 和纹理进入 sdist/wheel。

**2026-09-07 修复记录**：下载目录现已作为整体加入 `.gitignore`，并以与既有
HF robot bundle 相同的路径格式加入 `tool.uv.build-backend.source-exclude`。任务的
稳定 catalog、resolver 和 manifest schema 代码仍在下载目录外正常跟踪；本地约
22 MB DexBench 数据未删除、未提交。新增长期回归同时锁定 Git ignore 与 build
exclude 两个边界。

验证：`git check-ignore` 命中实际 `manifest.json`，19 项 DexBench asset tests
通过；实际构建 `unilab-0.1.0.tar.gz` 和 `unilab-0.1.0-py3-none-any.whl` 后，两份归档
各 1454 个条目、DexBench 下载目录条目均为 0。subagent 只读复核无 Critical/
Important findings。

**阻塞合并：已修复。**

## P2 / Minor：建议补充或明确记录

### P2-A. `fixed_size_keypoint_reward` 的默认分支已对齐，非默认分支尚未暴露

**这不是当前默认训练的 bug。** 该配置控制的是 reward/success 使用的 keypoint 几何尺寸，而不是 reward 数值是否固定：

- 原始 SimToolReal `RewardCfg.fixed_size_keypoint_reward=True`（`simtoolreal_env_cfg.py`）。
- cleanup 的 `compute_intermediate_values` 在该值为 true 时使用 `fixed_size=[0.141, 0.03025, 0.0271] × keypoint_scale / 2` 构造四个虚拟 object-frame corners；为 false 时才使用每个工具实际尺寸（cleanup `obs_utils.py`、`reset_utils.py`）。
- cleanup owner YAML 也明确设为 true（`src/unilab/conf/rlgames_sapg/task/simtoolreal/mujoco.yaml`）。
- 当前 Manager-Based lifecycle term 固定使用相同的 `(0.141, 0.03025, 0.0271)` 和 `keypoint_scale=1.5`（`terms.py`、`terms.py`），所以当前默认 reward/success 几何与 cleanup/original 的默认分支一致。
- 当前 actor observation 的 keypoint 则仍按每环境实际 `object_scales × object_scale_multiplier` 生成（`terms.py`），这也是原始实现的分工：reward/success 可固定，observation 保留工具尺寸信息。

**剩余差异**：当前 Manager-Based config 没有暴露 `fixed_size_keypoint_reward=false` 的切换；如果产品只要求 cleanup 默认训练，这可接受；如果要求完整迁移所有原始配置能力，则应把该布尔值纳入 task-owned config，并增加 true/false 两条行为测试。不要因为“reward keypoint 是 fixed-size”而把它改成随 model pool 尺寸变化，那会破坏当前 cleanup 默认语义。

**阻塞合并：否（默认 true 分支已对齐）。**

### M1. Actor observation 的 group-level delay/noise 配置（默认路径不受影响）

**位置**：`src/unilab/tasks/manipulation/simtoolreal/terms.py`。

当前第一个 actor term（默认 `joint_pos`）建立整条 actor cache，后续字段复用同一 cache。这样做的实际含义是：delay/noise 是整组 actor vector 的一次变换，而不是每个字段各自变换。默认 YAML 把这些参数只写在首项，因此默认训练路径没有问题；但用户若只 override `palm_pos` 或其他后续 term 的 delay/noise，会发现 override 静默不生效。若调整 term 顺序，哪个 term 的参数成为整组参数也会随之变化。

处理二选一：

- 若产品需要字段级参数，则每个 term 独立应用其配置并增加组合测试；或
- 更简单地，在 schema/文档中明确 actor delay/noise 是 group-level 参数，提供唯一 owner 配置并拒绝/校验其他 term 的重复 override，避免静默忽略。

影响仅在非默认 Hydra override、term 重排或未来新增 actor field 时出现；不改变当前 140-D 默认 actor observation。不阻塞默认路径，但属于 config-first 组合语义风险。

### M2. 让 autoreset 计数进入标准可观测面

**位置**：`src/unilab/tasks/manipulation/simtoolreal/terms.py`、`src/unilab/tasks/manipulation/simtoolreal/variants.py`。

当前计数只保存在 `simtoolreal_autoreset_count` 属性，标准 `state.info`/extras/log 没有该字段。迁移规范第 7 节（约 ``）要求 engine autoreset 计数可观测，并在频繁触发时明确告警或失败。

处理要求：将其写入正式 info/extras/log，或由维护者确认 env 属性就是该任务的公共可观测面，并补一条 contract 测试。不得为了写日志修改通用 runner contract。

### M3. 记录 sibling UniSim 和 SAPG 依赖的发布边界

**位置**：`pyproject.toml`、`tests/base/test_backend_imports.py`。

明确本地 `../unisim`、`../../mujoco_uni` 和 git pin 的用途、版本和 CI/发布环境；测试不得把本地 checkout 强制化到让正式包不可验证。该项不再等待 C1；应在后端正式发布后更新 UniLab 的锁定版本和 CI 说明。

## 建议的修复 session 划分

| Session | 范围 | 依赖 | 主要输出 | 阻塞级别 |
|---|---|---|---|---|
| `simtoolreal-assets-cold-path` | HF resolver、XML include/meshdir、clean checkout | 可直接开始，不改公共 contract | 资产顺序修复、fresh-checkout 测试、失败归属 | P1 |
| `simtoolreal-start-pose-wrench` | `start_arm_higher`、显式开启 wrench、600-tool per-variant mass 闭环 | 可直接开始；不改公共 contract | 非零 wrench 配置、冷路径 mass vector、异构质量行为测试、真实 MuJoCo wrench/SAPG 证据 | P1 |
| `simtoolreal-lifecycle-autoreset` | success/timeout/fall/max-success/autoreset/partial reset 的真实 MuJoCo 组合证据 | 依赖正式 backend API 可用 | 真实 MuJoCo 组合回归、final observation/mask 证据 | P1 |
| `simtoolreal-model-pool-smoke` | 代表性/完整 pool 的真实 MuJoCo materialization 和资源记录 | 资产 session 完成 | pool feasibility/性能记录、长期 smoke | P1 |
| `simtoolreal-training-gate` | 正常终止的 SAPG smoke、checkpoint、最终测试 gate | 前述 P1 完成 | 最终命令与产物、`make test-all` 结果 | P1 |
| `simtoolreal-config-observability` | actor cache 配置语义、autoreset info/log、依赖文档 | 可并行 | schema/contract 测试和文档 | P2 |

## 不要误修的现状

- table pose 固定是 cleanup 已确认的 MuJoCo scene 语义，不应仅因没有随机化而修改。
- fixed-size keypoint reward 是 cleanup 和原始 SimToolReal 的默认设置；不要把固定 reward offsets 当成 model pool scale bug。它只固定 reward/success 使用的虚拟 keypoint 尺寸，actor observation 的 keypoint 仍使用每个工具的实际 scale。
- `LegacyFactoryAdapter` 在其他兼容任务中的存在不等于 SimToolReal 使用 legacy factory；本任务应保持不使用旧入口。
- Viser/playback、fake backend worker 和静态 assignment-plan 测试不能替代真实 MuJoCo 训练验收。
- 不应把 `getattr`/`hasattr` fallback 加入 backend 能力判断来掩盖缺少公共 API。
- XML、mesh、model metadata 仍只能在 init/materialization/cache 等冷路径读取。

## 最终合并前验收清单

- [ ] 外部 UniSim 按后端仓库自己的发布节奏提供 `get_step_autoreset_mask()`；此项不属于本清单的 UniLab 修复范围。
- [ ] `start_arm_higher` 已还原并有 true/false reset 回归，或语义变化已明确批准。
- [ ] wrench 训练配置已明确开启并记录相对 cleanup owner `0.0/0.0` 的有意配置语义变化；force/torque law、probability、decay 和 lifted gate 与 cleanup/original 对齐。
- [ ] 600-tool `plan.model_assignments -> ToolSpec.mass -> (num_envs,) wrench mass` 已在冷路径贯通；XML inertial、catalog mass、MuJoCo model mass 没有错位，step/reset 热路径不解析资产。
- [ ] 至少两个质量不同的真实 MuJoCo variants 已证明 per-env wrench 缩放、physics-step 前 staging、partial reset/autoreset 清零和 checkpoint/SAPG iteration；fake backend 测试不作为替代。
- [ ] fresh checkout 下 HF assets 在 XML validation/backend construction 前闭合；缺资产时诊断明确。
- [ ] 默认/代表性 model pool 已用真实 MuJoCo materialize/compile/assignment，并记录资源结果。
- [ ] autoreset、substep latch、final observation、partial reset、delay queue 和 RNG/cache 有真实 MuJoCo 长期回归；success + timeout 已有单测，其他同步组合应补充端到端证据。
- [ ] reward success 边界的 d*/lifted/goal 读取顺序继续保持 cleanup 规定的“success advance 在 reward 前”；可选增加防回归测试，不把它当作当前待修语义差异。
- [ ] 最终真实 MuJoCo SAPG 至少完成一个正常 termination 的 iteration，并生成 checkpoint；不再以 `-inf` sentinel 作为成功汇总。
- [ ] 相关测试、真实 smoke 和 `make test-all` 均在最终 HEAD 执行并记录。
- [ ] 无旧 SimToolReal factory/NpEnv getter、无迁移临时文件、无第三方算法源码/二进制资产误带入。
- [ ] 若后续发现新的公共 contract，已从本任务拆出并取得维护者确认；本任务没有自行实现公共 contract fallback。

在 I1、I2-W、I3、I4、I5、I7 等 P1 项未完成前，只能描述为“1 个 eraser variant 的真实 MuJoCo SAPG smoke 完成”；尤其在 I2-W 完成前，不能描述为“600-tool wrench 训练可用”，也不能描述为“cleanup 训练语义完整还原”或“SimToolReal MuJoCo 迁移通过”。

## 2026-09-06 最终只读审查记录

### 1. 总结结论

**有条件通过。** Manager-Based 结构、任务注册、冷路径资产闭环、代表性 MuJoCo
pool 和 per-env wrench mass 已有实现与测试证据，但默认 600-tool、非零 wrench 的
正常终止 SAPG 训练没有完成；本次真实 smoke 生成的是 `-inf` / `-1000000000`
checkpoint 汇总，不能称为迁移验收通过。

审查基线为当前 `HEAD b7b1a30f`；预期文档中的 `9ab57708` 已过时。工作树在审查
开始时干净，本次只更新本审查文档。当前 HEAD 是 1042 分支的后继（1042 是其祖先），
不是 cleanup 分支的祖先；`git merge-base --is-ancestor feat/simtoolreal-sapg-core-cleanup HEAD`
为 false，没有发现把 cleanup 分支整体 merge/rebase 进当前分支的证据。相对 cleanup
的历史差异很大，不能仅凭提交图替代逐项语义审查。

没有发现 SimToolReal 生产路径修改 `SimBackend`、`NpEnv`、`ManagerBasedRlEnv` 或
runner 公共 contract；没有发现旧 `unilab.envs.manipulation.simtoolreal` 入口或
SimToolReal 对 `LegacyFactoryAdapter` 的依赖。仓库中存在兼容任务使用的
`LegacyFactoryAdapter` 定义和测试，这是全局兼容层，不是本任务路径。

### 2. cleanup 完整训练语义还原结论

已有源码和测试证据的部分包括：Manager-Based action/observation/reward/termination
分组；29-D canonical action 和 Entity 映射；arm/hand clip、scale、EMA、delay；
success 后 goal advance 与 d* 清理；partial reset；dict observation/final
observation；HF asset 冷路径顺序；代表性 model pool；以及 `ToolSpec.mass` 到
wrench action 的 per-env 映射。

“部分还原或尚未证明”的部分包括：完整 600 pool 的资源/编译/assignment 结果；
MuJoCo engine divergence autoreset mask 的真实触发；非零 wrench 在真实物理中对
异构工具的实际作用；success、timeout、engine autoreset 同步发生时的组合；以及
正常终止的 SAPG iteration、有限 reward 汇总和 checkpoint 产物。

因此当前不能宣称“完整还原 cleanup 训练语义”，也不能宣称“SimToolReal MuJoCo
迁移通过”。

### 3. MuJoCo smoke training 验收

实际执行的命令为：

```text
uv run --extra mujoco --extra rlgames-sapg python -m unilab.scripts.train_rlgames_sapg algo.num_envs=6 training.device=cpu training.no_play=true training.log_root=/tmp/unilab-simtoolreal-final-review env.model_pool_handle_head_types=[eraser] env.model_pool_num_assets_per_type=1 rl_games.params.config.expl_coef_block_size=1 rl_games.params.config.horizon_length=2 rl_games.params.config.seq_length=1 rl_games.params.config.minibatch_size=6 rl_games.params.config.central_value_config.minibatch_size=6 rl_games.params.config.max_epochs=1 rl_games.params.config.save_frequency=1
```

配置由 `rlgames_sapg/config` 默认 compose `rlgames_sapg/task/simtoolreal/mujoco`；
为了满足 SAPG preflight 的六个 exploration block，smoke 将 block size 临时降为
1，使用 6 env、CPU、1 epoch、1 eraser tool family，并关闭 playback。Hydra compose、
真实 MuJoCo backend、model pool materialization、reset 和 native training epoch
均完成；日志显示 actor observation 140-D、critic observation 162-D，action 为
29-D。生成的产物是：

`/tmp/unilab-simtoolreal-final-review/SimToolReal/0_2026-09-06_12-23-09_mujoco/nn/last_0_simtoolreal_sapg_ep_1_rew_-inf.pth`

`run_summary.json` 记录 `native_epoch=1`，但 `native_frame=0`、
`native_result=[-1000000000, 1]`；RL-Games 同时报告在达到 max epochs 前没有任何
环境终止。reward 汇总为 `-inf` sentinel，不满足“正常 termination iteration”的
验收条件。临时 model scene 在 env close 后由 owner 清理；checkpoint 和日志按命令
保存在显式临时目录中。

责任归属是验收证据不足，不是本次命令失败或缺少资产：真实环境已构造并运行，但
smoke 配置太短且没有正常 episode termination。

**追加小 batch 验证（2026-09-06）**：随后使用两个不同工具 family、6 env、
`expl_coef_block_size=1`、one-step timeout 运行真实 MuJoCo SAPG：

```text
uv run --extra mujoco --extra rlgames-sapg python -m unilab.scripts.train_rlgames_sapg algo.num_envs=6 training.device=cpu training.no_play=true training.log_root=/tmp/unilab-simtoolreal-smallbatch env.model_pool_handle_head_types=[hammer,eraser] env.model_pool_num_assets_per_type=1 env.terminations.time_out.params.max_episode_steps=1 rl_games.params.config.expl_coef_block_size=1 rl_games.params.config.horizon_length=2 rl_games.params.config.seq_length=1 rl_games.params.config.minibatch_size=6 rl_games.params.config.central_value_config.minibatch_size=6 rl_games.params.config.max_epochs=1 rl_games.params.config.save_frequency=1
```

该命令完成真实 MuJoCo 构造、异构工具 materialization、reset、1 个 native epoch
和 timeout autoreset；控制台汇总 reward 为有限值 `0.9723605`，生成两个 checkpoint：
`/tmp/unilab-simtoolreal-smallbatch/SimToolReal/0_2026-09-06_12-28-52_mujoco/nn/last_0_simtoolreal_sapg_ep_1_rew__0.9723605_.pth`
及对应的非重命名版本。`run_summary.json` 的 `native_result` 仍为
`[-1000000000, 1]`，这是该 SAPG executor 的汇总字段，不能单独替代 episode
统计。该结果闭合了“最小真实 MuJoCo、非零 wrench、异构质量、正常 timeout、有限
reward、checkpoint”证据，但不替代默认 600-tool、自然 success/termination 和
多 iteration 训练 gate。

**1024×6 缩小规模验证（2026-09-06）**：由于机器无法承载规范的 4096×6，补充
6144 env（1024×6）的三组真实 MuJoCo 验证，均使用 CPU、`horizon_length=2`、
`max_epochs=2`、2 步 timeout。

1. 默认完整 pool（`model_pool_num_assets_per_type=50`，600 variants）完成 2 个
   native epoch、12288 frames，epoch reward 为 `2.483185`、`2.601552`，并生成
   `/tmp/unilab-simtoolreal-1024x6-production/SimToolReal/0_2026-09-06_12-42-38_mujoco/nn/last_0_simtoolreal_sapg_ep_2_rew__2.601552_.pth`。
   这证明 600-pool 在缩小 batch 上可以 materialize、构造并训练，不等价于
   4096×6 的容量/吞吐验收。
2. 异构 wrench（`handle_head_types=[hammer,eraser]`，每类 1 variant）完成 2 个
   native epoch、12288 frames，epoch reward 为 `2.461407`、`2.5746026`，并生成
   `/tmp/unilab-simtoolreal-1024x6-wrench/SimToolReal/0_2026-09-06_12-42-13_mujoco/nn/last_0_simtoolreal_sapg_ep_2_rew__2.5746026_.pth`。
   这为非零 wrench、异构质量、physics-step 前 staging 和 timeout reset 提供
   真实训练证据；仍不是自然 success 或 engine divergence autoreset 证据。
3. 先前完整 pool 的单 epoch、1-step 配置产生 `-inf` sentinel；本次 2-step/2-epoch
   配置得到有限 reward，说明该 sentinel 属于过短训练配置，不能据此判定迁移失败。

两次 2-epoch 的 `run_summary.json` 均记录 `native_frame=12288`、`native_epoch=2`
和 checkpoint；`native_result` 仍为 SAPG executor 汇总字段 `[-1000000000, 2]`，
不能替代 episode 级 terminated/truncated 统计。上述结果是缩小规模工程验证，不能
宣称默认 4096×6 训练验收或自然成功率已通过。

### 4. 生命周期调整表

| cleanup 原行为 | 当前 Manager-Based 行为 | 差异 | 分类 | 证据源码/行号 | 是否接受 |
|---|---|---|---|---|---|
| action/wrench 在 physics 前 staging | ActionManager 调用 action term，`apply_actions()` 先写 joint target 再 staging wrench | 调用由 manager 编排 | Manager-Based 框架适配 | `src/unilab/tasks/manipulation/simtoolreal/action.py` 约 313-356 | 接受 |
| canonical action 经 backend permutation | Entity 在 init 解析 joint/actuator，term 保存只读 IDs | metadata 解析从 step 移到 init | Manager-Based 框架适配 | `src/unilab/tasks/manipulation/simtoolreal/action.py` | 接受 |
| success 后推进 goal、清 d*、更新 counter | lifecycle term 在 reward manager 前执行相同更新 | success 使用 manager episode length，并清理 steps 边界 | Manager-Based 框架适配 | `src/unilab/tasks/manipulation/simtoolreal/terms.py` 约 358-399 | 有条件接受，需正常终止训练证据 |
| NpEnv 在 update 后递增 steps | Manager-Based 使用 `episode_length_buf`，外层仍更新 `state.info["steps"]` | 两个计数器的生命周期不同 | Manager-Based 框架适配 | `src/unilab/envs/manager_based_rl_env.py`、`src/unilab/base/np_env.py` | 接受，需组合回归 |
| timeout 与 task done 共同形成 done | timeout term 读取 manager episode length，NpEnv 仍有统一 reset/final observation | timeout owner 从 NpEnv 默认路径移到 task term | Manager-Based 框架适配 | `src/unilab/tasks/manipulation/simtoolreal/terms.py`、owner YAML | 接受 |
| engine autoreset 由 backend mask 报告并清缓存 | read phase 消费 `get_step_autoreset_mask()`，再由普通 done reset 完成新 episode | 外部 backend 能力依赖正式发布 | Manager-Based 框架适配 | `src/unilab/tasks/manipulation/simtoolreal/terms.py` 约 97-144；`src/unilab/tasks/manipulation/simtoolreal/variants.py` | 未证明 |
| wrench 质量来自工具模型 | 冷路径将 assignment 映射为 per-env mass，再注入 action config | 新增 task-owned mass 连接 | bug 修正 | `src/unilab/tasks/manipulation/simtoolreal/variants.py`、`action.py` | 接受，训练证据未完成 |
| 默认 smoke 不触发 episode termination | 当前短 SAPG smoke 仍没有正常终止 | checkpoint reward 为 sentinel | 未证明/实现错误 | `/tmp/unilab-simtoolreal-final-review/.../run_summary.json` | 不接受为最终验收 |

### 5. Contract 逐项审查

| Contract | 结论与证据 | 风险 | 是否需要修改 |
|---|---|---|---|
| action | 29-D canonical action、clip/scale、arm/hand EMA、Entity 映射和 reset queue 有测试 | 完整训练中未验证长期 target 稳定性 | 暂不改，补训练证据 |
| observation | policy 140-D、critic 162-D；group 配置和 dict output 有证据 | noise/delay 组合与真实长期运行仍缺覆盖 | 暂不改，补长期回归 |
| reward | lifecycle success 在 reward 前，d* 与 lifted 更新逻辑有单测 | SAPG 汇总仍为 `-inf`，无法证明正常 episode reward | 需要训练 gate |
| success/goal | goal advance、success counter、d* sentinel 有单测 | success 与 timeout 同步边界缺真实 smoke | 补组合回归 |
| termination/timeout | fall、hand-far、max-success、timeout term 已注册 | 正常终止 iteration 未完成 | 需要训练 gate |
| reset/partial reset | 指定 rows、goal、runtime、queue 清理有单测和真实 timeout final-observation smoke | engine autoreset 与 partial reset 同时发生未真实证明 | 补 backend smoke |
| domain randomization | reset pose、object scale multiplier、wrench probability/mass 在冷路径或 reset term 中表达 | 完整 600 pool 的 per-env 隔离未证明 | 补 pool 回归 |
| delay | action/object/observation delay 由 runtime queues 管理，partial reset 有测试 | 多种 delay 与 success/autoreset 组合缺长期测试 | 补长期回归 |
| autoreset | public mask 被消费，受影响 cache 重播种，NpEnv final observation 有 timeout 测试 | 未真实触发 engine divergence mask | 必须补真实 backend 证据 |
| model pool/assets | resolver 先于 materialization；代表性 12 variant 真实 MuJoCo 通过 | 完整 600 pool 的容量和资源结果未知 | 必须补容量 smoke |
| EntityScene | entity names、batch shape、root/body mapping 由 owner YAML 和 contract test 固定 | heterogenous variant 每环境真实隔离未完整证明 | 补真实 pool 回归 |
| registry/config | `SimToolReal` 只注册 MuJoCo，owner YAML 身份字段为 mujoco，wrench 已显式开启 | CLI smoke 只用了临时缩小 block/pool 参数 | 保持，记录训练条件 |
| training runner | native SAPG entrypoint、adapter、checkpoint 生成成功 | epoch 无 termination、reward sentinel；不能称训练通过 | 必须补正常终止 SAPG |

审查没有发现需要修改公共 contract 的问题，因此没有触发停止并报告公共 API
变更；`get_step_autoreset_mask()` 仍属于外部 UniSim 发布边界。

### 6. 测试清理审查

应长期保留：action contract、reset/partial reset、manager terms、runtime queue、
registry/config、asset include compile、Entity contract、代表性真实 MuJoCo pool、
真实 final-observation smoke、以及 per-env mass 缩放测试。

迁移临时测试：一次性迁移 probe、曾被删除的完整 pool migration probe、只为确认
某次分支迁移顺序的 mock constructor 测试。它们应保留审查记录，但在长期回归稳定后
评估删除。

可能冗余：多个只检查配置 compose 或 manager event 注入的测试与 registry/config
smoke 有重叠；删除前需保留至少一个 owner contract 和一个真实 env smoke。

当前缺失的长期回归：完整或分层 600 pool 容量基准；真实 engine divergence
autoreset；非零 wrench 在两个不同质量模型上的实际物理效果；success/timeout/
autoreset 同步边界；正常终止的 SAPG checkpoint；以及 cleanup 与 Manager-Based
reward/observation 的数值 differential probe。

### 7. 问题清单

> 历史记录：本节反映 2026-09-06 修复前的审查状态；最终状态见第 9 节。

**Critical**

- `src/unilab/scripts/train_rlgames_sapg.py` 的 4096×6 默认规模及自然
  success/termination 仍未完成；1024×6 已完成 2 个 timeout epoch 并得到有限 reward
  和 checkpoint，但 `native_result` 仍是 executor sentinel。迁移规范要求的默认训练
  验收仍未满足；建议继续运行自然 success/termination、多 iteration 的 SAPG，并检查
  episode 级 terminated/truncated。阻塞合并：是。

**Important**

- `src/unilab/tasks/manipulation/simtoolreal/variants.py` 的完整默认 pool
  （6 families × 50 distributions = 600 variants）已在 1024×6、2 epoch 真实 MuJoCo
  运行中 materialize/compile/assignment；尚未证明 4096×6 的容量/吞吐边界。建议保留
  分层容量回归和失败 variant 记录。阻塞合并：若默认规模属于本阶段目标，是。
- `src/unilab/tasks/manipulation/simtoolreal/terms.py` 的 engine autoreset 路径只由
  fake/unit mask 与普通 timeout final-observation 证据覆盖；没有真实 MuJoCo
  divergence 触发、substep latch、同步 done 的证据。建议使用正式 backend API
  增加真实回归。阻塞合并：作为 lifecycle 验收，是。
- `src/unilab/tasks/manipulation/simtoolreal/action.py` 的 wrench 已开启且 mass
  映射正确，但当前真实 SAPG 没有证明非零 wrench 在 physics step 前对两个异构模型
  实际生效。建议在正常终止训练前增加真实物理 smoke。阻塞合并：I2-W 目标下，是。

**Minor**

- `src/unilab/tasks/manipulation/simtoolreal/terms.py` 的 autoreset count 仍是任务
  属性，不在标准 info/log；这是文档中的 P2/M2 范围，本次按约定未处理。
- 现有 manager event/config mock 测试有一定重叠，迁移稳定后可合并或删减，但不应删掉
  唯一的真实 MuJoCo smoke。

### 8. 最终合并建议

当前不建议把本分支作为“迁移通过”合并到 1042。允许继续作为有条件审查结果进入
后续集成的前提是：完成正常终止的非零 wrench SAPG iteration、记录有限 reward 和
checkpoint；补齐真实 engine autoreset；并给出完整 600 pool 的资源/assignment
结论。上述工作均不要求新增公共 SimBackend/NpEnv/runner contract；若发现必须新增
公共 API，应停止本任务并单独取得维护者确认。

本次不建议删除已有测试；后续只清理明确的一次性 migration probe 和重复的 mock
覆盖，并保留长期 contract/regression 与真实 MuJoCo smoke。当前不能宣称真实
SimToolReal MuJoCo smoke training 已通过，只能宣称“真实 MuJoCo SAPG 完成一个无
正常 termination 的 epoch，并生成 sentinel checkpoint”。

### 9. 2026-09-07 最终 HEAD 修复后复核

本节 supersedes the earlier conditional-review status above。最终训练发生在提交前，
其 `run_config.json` 记录父提交 `e78e0af3503febedb6573af7d5153df8f5a7d301` 和
`dirty=true`；经过验证的修改随后提交为
`62ddd06c539448e88a57befc8509491b8ebdb903`。

- 资产 resolver 现在固定数据集 revision
  `89d1df833d9068c8d48a54cc29a2e2617e508f59`，遵循 `SIMTOOLREAL_CACHE_DIR`、
  `XDG_CACHE_HOME`、`~/.cache` 顺序，并把 Kuka/DexBench 下载限制在 task-owned
  子树；license、SOURCE 和 provenance notices 随 Kuka 资产一并保留。
- registry 已删除 runtime cleanup monkey patch。生成 scene 的释放责任由
  Manager-Based task owner 的显式一次性 close 状态承担，构造失败和 close 路径均有
  回归测试。
- `uv run simtoolreal-train` 的最终 6144-env 运行使用完整 600-tool pool、CPU、
  horizon 2、2 native epochs 和 12,288 frames，奖励有限并生成 checkpoint；
  `uv run simtoolreal-eval` 已从该 checkpoint 恢复并完成 6-env 两步 playback。
- 真实 MuJoCo fixed start/goal 验证记录 success/goal advance 和 `dstar` 清理；这
  证明 lifecycle 路径，不代表 learned policy 的自然成功率。真实 public `set_state`
  注入巨大速度触发 engine autoreset mask，并验证 task termination promotion；
  异构 Hammer/Eraser 质量下的真实 wrench staging 也产生了有限非零 force/torque。

因此本仓库当前没有未解决的 Critical 或 Important finding；仍不宣称
`4096×6` 容量或 learned natural-success benchmark。此前各节中的“当前不建议合并”
和“未完成”描述是修复前历史记录，不应作为最终状态引用。
