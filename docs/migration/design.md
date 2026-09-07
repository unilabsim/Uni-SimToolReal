# SimToolReal Manager-Based 迁移规范

## 1. 目标与边界

本规范约束 SimToolReal 从当前 `NpEnv` task 迁移到
`origin/dev/issue-1042-manager-based-api` 的实现工作。目标是：

- 只支持 MuJoCo；本阶段不接 IsaacSim。
- 使用 UniLab 原生 Manager-Based API：`ManagerBasedRlEnv`、manager term、
  `EntityScene` 和 Hydra owner YAML。
- 继续公开任务名 `SimToolReal`，不引入 `legacy` 命名，也不保留
  `LegacyFactoryAdapter` 或兼容性旁路。
- 保持当前 UniLab 的 action/observation/reward/reset/backend contract；原
  SimToolReal 仓库只作为生命周期和数值语义的参考来源。
- 保留 HF 冷路径资产解析、MuJoCo 工具模型池和 DexBench 资产加载能力。

本阶段不做：

- IsaacSim backend 适配；
- 修改通用 runner、异步 collector/learner 协议；
- 为了逐行复刻原仓库 `DirectRLEnv` 而修改通用 `NpEnv` 生命周期；
- 恢复 M0 或迁移过程中的临时算法、第三方源码和过剩测试。

### 名词说明

本文中的三个环境名不是同一个东西：

- **原仓库 `DirectRLEnv`**：特指 `/home/user/ws/lemon/simtoolreal` 中的
  `SimToolRealEnv(DirectRLEnv)`，也就是 simtoolreal 原仓库基于 Isaac Lab 的
  直接式 task 基类。本文把它作为生命周期参考实现，不把它作为 UniLab 的
  继承对象或运行时依赖。
- **UniLab `NpEnv`**：当前仓库的 NumPy 向量环境基类，位置为
  `src/unilab/base/np_env.py`。它统一负责 `NpEnvState`、backend step、
  `sim_substeps`、统一 autoreset、final observation 和默认 timeout；当前
  `SimToolRealEnv` 直接继承它。
- **1042 Manager-Based API**：`origin/dev/issue-1042-manager-based-api`
  中的 UniLab manager 架构，核心环境类是 `ManagerBasedRlEnv`，配置类是
  `ManagerBasedRlEnvCfg`，位置为 `src/unilab/envs/manager_based_rl_env.py`。
  它仍然运行在 NumPy/`NpEnv` contract 之上，但把 action、observation、
  reward、termination、event、DR 等行为拆成 manager terms，并由
  `EntityScene` 管理实体映射。

因此，本文出现“原始 DirectRLEnv”时，均指 simtoolreal 原仓库；出现
“当前 NpEnv”时，指 UniLab 当前实现；出现“Manager-Based”或
“`ManagerBasedRlEnv`”时，指 1042 分支的新 UniLab 架构。三者的关系是：

```text
simtoolreal 原仓库：SimToolRealEnv(DirectRLEnv)  ——生命周期参考
当前 UniLab：      SimToolRealEnv(NpEnv)         ——迁移前基线
目标 UniLab：      SimToolReal(ManagerBasedRlEnv) ——迁移目标
```

## 2. 设计优先级

发生冲突时按以下顺序决策：

1. UniLab Manager-Based API 和公共 contract；
2. 当前 UniLab SimToolReal 的已验证 action、observation、reward、asset 和
   backend 语义；
3. 原始 SimToolReal 仓库的生命周期和数值实现；
4. 迁移便利性或与原仓库的代码结构相似性。

原仓库的行为不是必须逐行执行的实现方案。只有当迁移需要改变当前任务语义
时，才必须先读取对应原始源码、写出差异说明，并补充行为测试后再修改。

## 3. 分支与基线

迁移分支必须从 1042 分支的最新远程提交创建，不从当前
`feat/simtoolreal-sapg-core-cleanup` rebase：

```bash
git fetch origin
git log -1 --oneline origin/dev/issue-1042-manager-based-api
git switch -c feat/simtoolreal-manager-based-mujoco \
  origin/dev/issue-1042-manager-based-api
```

然后将当前分支中已经验证且仍在范围内的内容选择性移植：

- SimToolReal MuJoCo XML、HF asset resolver 和资产 notices；
- DexBench MuJoCo 资产解析和验证入口；
- SAPG 的 `--extra` 依赖声明和最小运行接线。

不得整体合并当前分支历史，也不得把当前 `NpEnv` SimToolReal 实现作为
Manager-Based 的继承兼容层。迁移开始时记录：

- 1042 基线 SHA；
- 被移植 commit 和文件清单；
- `make test-all` 基线结果或明确记录无法运行的原因。

## 4. 证据来源与生命周期基线

### 4.1 当前 UniLab 实现

以下位置是当前行为的主要证据，迁移中涉及对应语义时必须先对照：

| 语义 | 当前源码位置 |
|---|---|
| NpEnv step、substeps、统一 steps 增量、timeout、autoreset reset | `src/unilab/base/np_env.py` |
| SimToolReal action 与 post-physics 顺序 | `src/unilab/tasks/manipulation/simtoolreal/action.py` |
| success、goal advance、d*、max-success termination | `src/unilab/tasks/manipulation/simtoolreal/terms.py` |
| action delay、arm/hand target、EMA | `src/unilab/tasks/manipulation/simtoolreal/action.py` |
| reset state、goal、队列、wrench、success transfer | `src/unilab/tasks/manipulation/simtoolreal/reset.py`、`src/unilab/tasks/manipulation/simtoolreal/runtime.py` |
| observation delay、critic fields、progress、reward feature | `src/unilab/tasks/manipulation/simtoolreal/terms.py` |
| per-step wrench DR | `src/unilab/tasks/manipulation/simtoolreal/action.py` |
| MuJoCo pool step、substep autoreset latch、pending wrench | `src/unilab/tasks/manipulation/simtoolreal/variants.py` |

### 4.2 原始 SimToolReal 实现

原始仓库根目录为 `/home/user/ws/lemon/simtoolreal`。行为参考文件为：

- `isaacsimenvs/tasks/simtoolreal/simtoolreal_env.py`；
- `isaacsimenvs/tasks/simtoolreal/utils/action_utils.py`；
- `isaacsimenvs/tasks/simtoolreal/utils/reset_utils.py`；
- `isaacsimenvs/tasks/simtoolreal/utils/obs_utils.py`；
- `isaacsimenvs/tasks/simtoolreal/utils/reward_utils.py`；
- `isaacsimenvs/tasks/simtoolreal/utils/termination_utils.py`。

原仓库 `SimToolRealEnv(DirectRLEnv)` 的关键顺序是：

```text
pre-physics action/wrench
→ physics decimation
→ episode_length_buf += 1
→ dones（含 success/goal advance）
→ reward
→ reset done envs
→ observations
```

### 4.3 1042 Manager-Based 实现

迁移必须以 1042 分支最新源码为准，主要证据为：

- `src/unilab/envs/manager_based_rl_env.py`：manager 构造、startup materialize、
  `episode_length_buf`、termination/reward/observation 顺序、reset 和 final
  observation；
- `src/unilab/managers/action_manager.py`：action term process/apply 和
  substep feedback capability；
- `src/unilab/managers/event_manager.py`：startup/reset/interval/step 的时机；
- `src/unilab/managers/termination_manager.py`、`reward_manager.py`、
  `observation_manager.py`：term 聚合和调用顺序；
- `src/unilab/base/entity.py`、`src/unilab/base/scene.py`：cold-path entity
  materialization 与公共状态读取；
- `src/unilab/dr/manager.py`：init/reset/interval DR 生命周期。

## 5. 已确认的生命周期差异

这些差异在迁移前必须作为行为基线记录，而不是未经验证直接改动：

1. 当前 UniLab `NpEnv` 在 `update_state()` 返回后才执行
   `state.info["steps"] += 1`，而原仓库 `DirectRLEnv` 在 dones 前递增
   `episode_length_buf`。因此当前普通 step 的 progress 观测可能滞后一帧。
2. 当前 success advance 将 `info["steps"]` 清零后仍会被 NpEnv 统一加 1；原任务
   将 `episode_length_buf` 清零后不会再次递增。因此当前 success 后的新目标
   可能少一个完整 policy step。
3. 当前 timeout 由 NpEnv 的统一 `_compute_truncated()` 在 task reward/obs 之后
   计算；Manager-Based 应由 `TerminationManager` 的 timeout term 读取
   `episode_length_buf`。
4. 当前 success advance 位于 reward 之前，这与原任务读取“已清空 d*、已增加
   successes”的行为一致，不得为了 manager 拆分而把它移动到 reward 之后。
5. 当前 engine autoreset 是 MuJoCo backend 的额外路径：pool 在 physics step
   内静默恢复发散 env，backend 通过 `get_step_autoreset_mask()` 报告；当前
   task 重新播种受影响 cache 并标记 terminated。它不是原 PhysX DirectRLEnv
   的普通 task reset。
6. 当前 wrench DR 在 physics step 前 staging，不能迁移为 physics step 后才
   生效的 `EventManager.step/interval` term，否则会引入一拍延迟。

迁移不是“把 `NpEnv` 代码机械改写成 `DirectRLEnv`”，而是“把当前
SimToolReal 的任务语义重新安放到 Manager-Based 生命周期中”。目标不是让旧
`NpEnv` 继续模拟原顺序，而是让 Manager-Based 的 `episode_length_buf`、manager
调用顺序和 task runtime 共同表达正确语义。

### 5.1 迁移完成后相对于当前 NpEnv 的偏移

迁移完成后，以下变化是预期的 Manager-Based 框架偏移，不应被误判为回归：

| 方面 | 当前 `SimToolRealEnv(NpEnv)` | 目标 `SimToolReal(ManagerBasedRlEnv)` | 处理原则 |
|---|---|---|---|
| 生命周期编排 | `SimToolRealEnv.update_state()` 手工编排 geometry、success、reward、obs、termination | `ManagerBasedRlEnv` 固定编排 managers，任务逻辑由 terms 提供 | 接受框架偏移，保持 manager 顺序 |
| episode length | 任务 progress 主要读取 `state.info["steps"]`，由 NpEnv 在 update 后递增 | 使用 `episode_length_buf`，在 termination 前递增 | 以 Manager-Based 计数为权威，修正 success/timeout 边界 |
| action | env 的 `apply_action()` 同时处理 action pipeline 和 wrench staging | `ActionManager` 路由 action term；必要的 pre-physics wrench 由 task-owned action path staging | 保持数值、EMA、delay、substep 语义，不保留旧入口 |
| observation | `build_observations(env, state)` 直接写 `NpEnvState.obs` | `ObservationManager` 聚合 policy/critic groups，再映射到 `NpEnvState.obs` | 保持字段、维度、顺序和噪声/延迟 contract |
| reward | 一个 task 函数汇总全部 reward，并更新部分缓存 | `RewardManager` 汇总多个 reward terms | 保持 reward 数值和 term 权重；共享 geometry 只计算一次 |
| termination | task 函数返回 task termination，timeout 由 NpEnv 补算 | `TerminationManager` 聚合 failure、max-success、timeout terms | timeout 改由 manager term 读取 `episode_length_buf` |
| reset/DR | `DomainRandomizationProvider` 生成 `ResetPlan`，NpEnv 统一调用 reset | `EventManager` 组织 startup/reset/interval event，统一 reset transaction | 保持 partial reset、HF cold path 和 backend contract |
| 跨步状态 | 多数 tracker 位于 `state.info`，另有 env 私有 cache | 由 SimToolReal task-owned runtime/cache 统一持有 | 改变存储位置，不改变可观察行为 |
| final observation | NpEnv 在 reset 前保存 terminal frame | Manager-Based 继续复用 UniLab final-observation contract | 保持 UniLab 行为，不追随 DirectRLEnv 的缺省实现 |
| engine autoreset | SimToolReal env 在 update_state 开头读取 MuJoCo mask | lifecycle/termination term 读取同一公共 backend mask | 保留 MuJoCo 适配，并纳入 manager reset 流程 |

以下内容原则上不应发生语义偏移：action/observation 维度和字段顺序、reward
数值与缩放、success 判定和 goal sampling、d* sentinel、delay/noise/EMA、
partial reset、HF 资产解析以及 MuJoCo backend 的 control contract。若这些字段
需要改变，必须按照第 8 节的语义变更流程单独确认。

## 6. 迁移阶段、测试与验收

### Phase 0：建立基线和迁移分支

**工作：**

- 从最新 1042 SHA 创建迁移分支；
- 记录现有 SimToolReal 的公开任务名、obs/action 维度、默认 config、资产
  resolver、DexBench 入口和 MuJoCo backend 能力；
- 运行当前分支保留的最小 SimToolReal、DexBench 和 Manager-Based contract
  测试，形成基线记录。

**测试：**

- 当前分支的 SimToolReal smoke；
- DexBench 定向测试；
- 1042 分支 manager core/lifecycle tests。

**验收：** 基线结果可复现，迁移分支没有引入当前任务代码。

**阶段清理：** 不删除任何稳定测试；只删除本阶段生成的日志、临时 diff 和
本地缓存文件。

### Phase 1：生命周期行为对照测试

**工作：** 在迁移分支新增临时 differential fixture，覆盖普通 step、success、
success+max-success、timeout、partial reset、engine autoreset 和
success/timeout 同步边界。测试只比较可观察 contract，不比较实现内部字段。

**测试重点：**

- `episode_length_buf` 和 progress 的首步/连续步值；
- success 后下一目标的长度从何处开始；
- timeout 是否标记 `time_out`，以及 final observation 是否保留 terminal frame；
- d*、near-goal、lifted、success counter 的清理范围；
- autoreset mask 是否最终进入正常 reset；
- action/observation/object delay queue 是否只在真正新 episode flush。

**验收：** 每个场景都有明确的状态转移断言；任何与当前实现不同的预期都
附带原始源码位置和理由。

**阶段清理：** 这些 differential fixture 在 Phase 6 被稳定 owner-contract
测试替代后删除；不保留源仓库导入、逐行 parity 或旧字段快照测试。

### Phase 2：建立 SimToolReal task runtime 和 EntityScene 映射

**工作：**

- 从 1042 的 `ManagerBasedRlEnvCfg`/`EntityScene` 声明 robot、object、table、
  fingertip/palm 等实体；
- 在 task-owned runtime 中集中保存 d*、near-goal、success、lifted、trajectory
  goal、delay queues、wrench state 和 autoreset latch；
- 所有 body/joint/actuator 名称解析只在 init/materialization 完成；step/reset
  热路径不解析 XML 或 asset metadata。

**测试：**

- Entity selector/name contract；
- canonical/backend joint permutation 和 actuator range；
- runtime partial reset 只清理指定 env；
- 缓存初始化和 reset 后 shape/dtype/finite contract。

**验收：** task terms 不再依赖 backend 私有字段；所有跨 term 状态只有一个
owner；`SimBackend` 未声明的能力不能被调用。

**阶段清理：** 删除只测试旧 `SimToolRealEnv` 私有属性布局的测试；保留行为级
runtime/cache contract 测试。

### Phase 3：Action Manager 迁移

**工作：** 实现 SimToolReal action term：canonical→backend permutation、action
clip、delay、arm velocity-delta、hand absolute mapping、双重 clamp 和 EMA。
目标 target 为 substep-invariant 时使用 1042 的 batched control；只有确实需要
每 physics substep state feedback 时才声明 capability。

Wrench staging 必须在 physics step 前完成。若 action term 承担 wrench staging，
需在 term 文档中明确这是 MuJoCo pending-force contract，不将其伪装成 post-step
event。

**测试：**

- action permutation/clip/clamp/EMA 数值测试；
- delay queue 首 episode、success 后和 partial reset 行为；
- `sim_substeps=2` 时两个 substep 的 control/wrench 输入；
- wrench lift gate、decay、probability 和 public backend call；
- NaN/Inf action rejection。

**验收：** 与当前已验证 action 数值一致；无一拍 wrench 延迟；不复制
`ActionManager` 的 raw action history；不调用 backend 私有方法。

**阶段清理：** 删除针对旧 `apply_action()` 入口、旧 env 私有 target buffer 命名
和重复 action history 的迁移测试；保留 action term contract 和 substep 测试。

### Phase 4：Observation、Reward、Termination 和 Lifecycle terms

**工作：** 按 Manager-Based 固定顺序组织 terms：

1. termination/lifecycle term 刷新共享 geometry、d*、near-goal、success 和
   goal advance；
2. failure/max-success/timeout terms 聚合 done；
3. reward terms 读取 runtime/cache 并更新 reward-side latch；
4. observation terms 在 reward 后读取当前 reward、success、lifted 和
   `episode_length_buf`。

success 不作为普通 terminated term；它只推进下一个 goal，除非达到
`max_consecutive_successes`。timeout 作为 `time_out=True` term。

**测试：**

- keypoint/d* sentinel 和 success_steps；
- consecutive/cumulative near-goal；
- success goal sampling（absolute/delta/fixed trajectory）；
- fall、hand_far、max-success、timeout 的独立和组合 mask；
- reward terms 读取更新后的 d*、lifted、success；
- actor/critic observation dim、字段顺序、delay/noise、progress 和 reward
  feature；
- terminal observation 与 reset observation 分离。

**验收：** 任务行为符合当前 UniLab 基线；计数使用
`ManagerBasedRlEnv.episode_length_buf`；不修改通用 NpEnv 以服务本任务；
reward/obs/termination 不重复计算同一几何状态。

**阶段清理：** 删除原始 `compute_rewards/compute_terminations/build_observations`
逐行复制的临时测试，以及只验证函数调用顺序而不验证公共输出的测试；保留
manager term 的行为和边界测试。

### Phase 5：Reset、DR、autoreset 和 600 模型池接入

**工作：**

- 将 reset randomization 拆成 1042 EventManager reset terms；
- 将 startup/model identity randomization 接入 `InitRandomizationPlan` 和
  backend materialize；
- 将 interval DR 与 step DR 按实际时机分开，wrench 保持 pre-physics owner；
- 将 MuJoCo `get_step_autoreset_mask()` 接入 lifecycle termination，并在 reset
  前清除所有被 teleport 破坏的 task cache；
- 验证 600 工具 variant 的一致 EntityScene 名称映射、env assignment、内存和
  初始化时间。

**测试：**

- startup/reset/interval 生命周期和 partial reset；
- model variant assignment 与实体映射；
- 600 池的最小代表性规模 probe，再执行完整池 smoke；
- real MuJoCo pool autoreset：发散 env 精确 mask、substep OR latch、下一步清零；
- autoreset 后 target、d*、object_init_z、lifted、delay/wrench cache 重播种；
- assets HF cold-path resolver、marker、materialize 和 XML mesh resolution。

**验收：** pool 只在 cold path materialize；step/reset 不解析 asset；autoreset
不会静默继续使用旧 episode cache；若完整 600 池的资源或性能不满足阈值，
必须停止并单独讨论新增 backend contract，不以临时 fallback 通过。

**阶段清理：** 删除一次性 pool feasibility 脚本、临时本地模型生成器和只针对
旧 DR provider 私有结构的测试；保留 variant assignment、asset resolver、
autoreset 和 manager event 的长期回归测试。

### Phase 6：注册、配置、训练与评估入口

**工作：**

- 将公开 `SimToolReal` 注册到 MuJoCo Manager-Based owner；
- 创建 task/backend owner YAML，明确 `training.sim_backend` 身份字段；
- 对接现有训练入口和 SAPG `--extra`，不把算法源码放进公共仓库；
- 保留 DexBench 独立验证入口，不把评估专用配置混入训练 task term。

**测试：**

- registry/config compose；
- action/obs/reward/termination manager routing；
- 最小 MuJoCo Manager-Based smoke training；
- DexBench 资产拉取和验证；
- checkpoint load、obs groups 和维度 guard。

**验收：** 干净环境可通过 HF 冷路径取得训练资产；`SimToolReal` 只走
Manager-Based factory；最小训练和 DexBench 验证均通过；没有 `legacy` 入口。

**阶段清理：** 删除迁移分支专用 launch wrapper、源仓库路径兼容测试、旧 task
factory 测试和重复的全链路长训练测试；保留与其他正常任务同规模的核心 smoke、
config、asset、manager term 和 backend contract 测试。

### Phase 7：最终审计与合并门槛

**工作：**

- 对比迁移分支相对 1042 基线的文件清单；
- 审计是否误带入 M0、第三方算法源码、迁移脚本、二进制资产或 legacy 名称；
- 运行完整相关测试和项目 gate；
- 检查文档、license、HF notices 和公开注册路径。

**验收：**

- 目标 task 在 MuJoCo Manager-Based 下可构造、reset、step、训练和评估；
- `NpEnvState.obs` 仍为 dict，reset/step 返回值符合 UniLab contract；
- action/obs/reward/termination/DR 的长期测试只覆盖公共行为；
- engine autoreset 计数可观测，频繁触发时训练明确失败或告警；
- 工作树干净，最终 commit 通过项目要求的测试 gate。

## 7. 迁移测试清理总则

迁移测试只在它们承担“发现差异”的阶段存在。最终仓库保留：

- Manager-Based task config/registry 测试；
- action term、observation term、reward term、termination term 的行为测试；
- reset/partial reset、delay buffer、DR 和 autoreset contract 测试；
- HF asset resolver、XML materialization、600 pool assignment 的最小长期测试；
- 一个最小 MuJoCo training smoke 和一个 DexBench validation smoke。

最终必须删除：

- 逐行复制原仓库函数的 parity 测试；
- 依赖旧 `SimToolRealEnv` 私有字段、旧 factory 或 `state.info` 全量布局的测试；
- 临时 differential fixture、一次性 pool probe、迁移脚本和源仓库绝对路径测试；
- 只验证 manager 内部调用次数/顺序、但不验证 UniLab 公共输出的测试；
- 迁移过程中的大规模组合矩阵和会锁死无关配置的长时间测试。

删除前必须确认对应公共行为已经被长期回归测试覆盖；不能为了减少测试数量而
删除 autoreset、timeout、partial reset、asset cold-path 或 action substep 等
高风险边界测试。

## 8. 语义变更控制

迁移过程中若需要改变当前实现的 action、observation、reward、termination、
reset、DR 或 backend 语义，执行以下固定流程：

1. 标出当前 UniLab 源码位置和现有测试证据；
2. 读取原始 SimToolReal 对应源码和配置，记录原始行为；
3. 判断变化是 UniLab contract 要求、Manager-Based 适配，还是任务语义变化；
4. 若是任务语义变化，先新增一个最小失败行为测试并与用户讨论；
5. 通过测试后再改 term/config，并更新本规范中的证据和验收标准。

任何需要修改通用 `NpEnv`、`SimBackend`、manager 生命周期或 runner 协议的方案，
都必须单独列为公共 contract 变更，不能作为 SimToolReal 迁移的顺手重构。

## 9. 总体完成标准

只有同时满足以下条件，迁移才算完成：

- 分支基于最新 1042，且只选择性移植当前任务所需内容；
- SimToolReal 使用原生 Manager-Based 配置和 term，没有 legacy seam；
- MuJoCo backend、HF 资产、工具模型池、autoreset 和 DexBench 入口均通过
  UniLab 公共 contract 接入；
- 生命周期差异已经通过行为测试解释，必要的 success/timeout 计数语义已修正；
- 原始仓库只作为证据来源，不成为运行时依赖或代码结构约束；
- 迁移临时测试已经清理，剩余测试规模与其他正常任务一致；
- 最小训练、DexBench 验证和项目 gate 全部通过。
