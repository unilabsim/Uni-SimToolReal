# SimToolReal Manager-Based Isaac 后端与 1200 工具资产对齐调研

## 1. 文档状态与结论

- 调研日期：2026-09-07。
- UniLab 分支：`feat/simtoolreal-manager-based-mujoco`。
- 调研时 HEAD：`74a4fa85`。
- 对照实现：`/home/user/ws/lemon/simtoolreal` 的 IsaacGym 与 IsaacSim task。
- 本文只记录现状、缺口、推荐方案和验收边界，不代表已经支持 IsaacGym/IsaacSim，
  也不修改任何公共 contract。

结论是：**当前 SimToolReal 不能通过切换 Hydra backend owner 直接跑 IsaacGym 或
IsaacSim。** UniLab/UniSim 已有真实的 Isaac worker 和 Manager-Based 后端切换范例，
但现有 Isaac 适配器面向“一个 self-contained MJCF、每环境一个相同 actor/articulation”
的场景。SimToolReal 需要的是固定机器人、动态工具、固定桌面和可选目标可视化组成的
多实体场景，还需要 600/1200 个工具 variant 的按环境分配、独立 object root reset、
外力/外力矩以及相应的状态布局。这些能力当前没有闭合。

资产路线建议是：

1. task 层保留唯一的、后端无关的工具物理参数/manifest 和确定性 assignment；
2. MuJoCo 在冷路径继续生成完整 MJCF variant；
3. IsaacGym 在冷路径使用机器人/桌面 URDF 和工具 URDF pool；
4. IsaacSim 在冷路径把同一批 URDF 转换、烘焙并缓存为 USD pool；
5. UniSim 负责多实体资产图、variant assignment、状态映射和 worker 协议，UniLab
   SimToolReal 只负责任务资产规格、manager terms、owner config 与注册。

因此，不建议把“1200 份完整 XML 各自转换成完整 USD 场景”作为长期生产方案。
XML 路线可以用于很小的可行性实验，但它同样需要多资产、多 actor、root-state 和
wrench 能力，并没有只增加一个 `model_files` 参数那么简单。

## 2. 审查基准和支持口径

本调研遵循以下边界：

- cleanup 分支已验证的 action/observation/reward/reset 语义仍是训练语义标准；
- `origin/dev/issue-1042-manager-based-api` 的 Manager-Based、EntityScene 和 owner
  config 风格仍是结构标准；
- 原 SimToolReal 的 Isaac 实现只用于确认资产生成、actor 拆分和 PhysX 生命周期，
  不把其 `DirectRLEnv`/VecTask 接口复制进 UniLab；
- asset/XML/URDF/USD 元数据只能在 init、materialization、cache 等冷路径访问；
- task 热路径只能调用 `SimBackend` 已声明的能力，不能通过 `getattr`/`hasattr`
  探测 backend 私有对象；
- fake worker、config compose、import 或一次 reset 不能证明真实 Isaac 训练可用。

支持等级应分开表述：

| 层级 | 能宣称的事实 |
|---|---|
| UniSim 通用 Isaac backend | 仓库已有 IsaacGym 和 IsaacSim subprocess adapter |
| G1 Manager-Based owner | 已有两个 Isaac backend 的注册和 owner YAML，可作为结构范例 |
| SimToolReal Manager-Based | 当前只注册和实现 MuJoCo |
| SimToolReal 1200-tool Isaac training | 当前未接通、未做真实训练验收 |

## 3. 当前 UniLab SimToolReal 的资产与后端路径

### 3.1 当前只允许 MuJoCo

SimToolReal 在三个边界上显式 fail-closed：

- registry factory 对非 `mujoco` 抛出 `NotImplementedError`；
- manager env factory 对非 `mujoco` 抛出 `NotImplementedError`；
- startup model-pool event 在应用 plan 前再次检查 backend type。

证据：

- `src/unilab/tasks/manipulation/simtoolreal/registry.py:44-82`；
- `src/unilab/tasks/manipulation/simtoolreal/variants.py:328-396`。

当前配置也只有：

- `src/unilab/conf/ppo/task/simtoolreal/mujoco.yaml`；
- `src/unilab/conf/rlgames_sapg/task/simtoolreal/mujoco.yaml`。

不存在 SimToolReal 的 `isaacgym.yaml` 或 `isaacsim.yaml` owner。

### 3.2 当前 600-tool MuJoCo pool

当前 task 冷路径如下：

```text
12 条 ObjectSizeDistribution
  -> 以局部 RandomState(seed=42) 采样 ToolSpec
  -> 每个 ToolSpec 向公共 scene.xml 注入一个 object/freejoint
  -> 生成一份完整、自包含的 MJCF scene
  -> ModelVariantSpec(source_model_file=...)
  -> InitRandomizationPlan(model_variants, model_assignments)
  -> MuJoCo backend 编译模型并按 env assignment 建 pool
```

`ToolSpec` 已携带工具的拓扑、几何、质量、COM、惯量和 policy 使用的 object scale；
但其 `handle_size`/`head_size` 明确是 MuJoCo half-length 表达，因此当前类型本身还不应
直接升级为跨 backend 的公共 asset contract。它可以作为 task 私有 canonical
manifest 的实现基础，补充或保留 authored full dimensions 后，再分别喂给 MJCF 与
URDF materializer。

证据：

- 12 条分布：`src/unilab/tasks/manipulation/simtoolreal/tool_catalog.py:70-216`；
- `ToolSpec` 字段和确定性采样：同文件 `:268-419`；
- 完整 MJCF 的 object 注入与临时目录：
  `src/unilab/tasks/manipulation/simtoolreal/tool_assets.py:14-159`；
- assignment 和 `ModelVariantSpec`：
  `src/unilab/tasks/manipulation/simtoolreal/variants.py:399-480`；
- MuJoCo 对 plan 的实际消费：
  `../unisim/src/unisim/backend/mujoco/backend.py:1215-1246`。

当前 owner 的 `model_pool_num_assets_per_type=50` 实际按“匹配到的 distribution”循环，
不是按六个逻辑类型循环。因此默认数量是：

```text
hammer 2 + screwdriver 2 + marker 1 + spatula 2 + eraser 1 + brush 4
= 12 distributions
12 × 50 = 600 variants
```

### 3.3 当前 scene 是 MuJoCo 单模型布局

`scene.xml`/生成后的 variant 把机器人 29 个 hinge qpos 放在前面，把动态 object 的
7 个 free-joint qpos 放在后面：

```text
qpos[0:29]  = robot joints
qpos[29:36] = object xyz + wxyz
```

机器人、桌面和 object 在一份 MuJoCo model 中由 EntityScene 分区；object 在 variant
生成时才被插入。证据：

- `src/unilab/assets/robots/kuka_sharpa/scene.xml:1-58`；
- `src/unilab/tasks/manipulation/simtoolreal/tool_assets.py:24-54`；
- Entity 声明：`src/unilab/tasks/manipulation/simtoolreal/entities.py:54-67`。

该布局对 MuJoCo backend 有效，但不能直接套入现有 Isaac subprocess 的
“7-D floating root 在前、其后是全部 DoF”的虚拟状态布局。

## 4. UniLab/UniSim 当前 XML 如何进入 Isaac 后端

### 4.1 共享 host 路径

当前 G1 已同时注册 MuJoCo、IsaacGym 和 IsaacSim，证明 registry/owner 形式本身可以
表达 backend 切换：

- `src/unilab/tasks/locomotion/g1/__init__.py:8-14`；
- `src/unilab/conf/ppo/task/g1_walk_flat/isaacgym.yaml`；
- `src/unilab/conf/ppo/task/g1_walk_flat/isaacsim.yaml`；
- backend-neutral factory 范例：
  `src/unilab/tasks/locomotion/g1/manager_terms.py:780-815`。

通用调用链是：

```text
Hydra owner 的 scene.model_file
  -> UniLab create_backend() 冷路径解析 HF robot assets
  -> unisim.create_backend(isaacgym | isaacsim)
  -> host 解析一份 MJCF 的 body/joint/keyframe/position-actuator metadata
  -> INIT 只发送一个 model_file 和一组 MJCF metadata
  -> worker materialize
  -> shared-memory NumPy state/control slots
```

证据：

- UniLab asset owner factory：`src/unilab/base/backend_factory.py:23-66`；
- UniSim backend routing：`../unisim/src/unisim/factory.py:140-207`；
- host 强制 self-contained MJCF、冷路径扫描和单 `model_file` INIT：
  `../unisim/src/unisim/backend/subprocess_ipc/backend.py:289-297,351-435`；
- MJCF metadata scanner：
  `../unisim/src/unisim/backend/subprocess_ipc/sensors.py:146-175,544-615`。

这个 host adapter 不是格式无关的 asset adapter。默认 qpos、joint 顺序、actuator gain、
sensor 和 keyframe 都依赖 parent-side MJCF scan。即使只在 worker 中增加 URDF/USD
loader，host 仍会先按 MJCF 规则读取文件，因此 native 资产路线必须同时拆分或替换这层
metadata owner。

### 4.2 IsaacGym 当前路径

IsaacGym worker：

1. 只接受 `.xml`/`.mjcf`；
2. 调用 `gym.load_asset()` 加载一份 asset；
3. 对所有 env 重用同一个 asset；
4. 每个 env 只创建一个名为 `robot` 的 actor；
5. host 从 MJCF 扫描并传入 position actuator 的 kp/kv/effort/armature/friction；
6. worker 通过 tensor API 提供 position target、body state 和 selected reset。

证据：`../unisim/src/unisim/backend/isaacgym/worker.py:81-206,208-305,371-443`。

因此，当前路径是“完整 MJCF -> IsaacGym MJCF importer”，不是原 SimToolReal 的
“robot URDF + table URDF + object URDF pool -> 多 actor”。

### 4.3 IsaacSim 当前路径

IsaacSim worker：

1. 启用 `isaacsim.asset.importer.mjcf`；
2. 用 `MjcfConverter` 把一份 `model_file` 转成 USD；
3. 用 `GridCloner` 创建 env roots；
4. 以一个 `ArticulationCfg`/`Articulation` 引用该 USD；
5. 对所有 env clone 同一个 articulation；
6. 按名称把 importer-native joint/body 顺序映射回 MJCF contract 顺序。

证据：`../unisim/src/unisim/backend/isaacsim/worker.py:215-318,353-414`。

所以 UniLab 里目前的“XML 进入 IsaacSim”准确说法是：

```text
一份完整 MJCF -> worker 内 MjcfConverter -> 一份 USD -> 同构 articulation clones
```

它不是 native USD pool 入口，也不接受原仓库生成的多个 URDF/USD variant。

## 5. 为什么现有 Isaac 通用后端不能承载 SimToolReal

### 5.1 不只是缺少多模型文件参数

SimToolReal 至少有以下实体角色：

| 角色 | 物理类型 | 每环境是否可变 | 关键能力 |
|---|---|---:|---|
| robot | fixed-base articulation | 否 | 29-D position targets、joint/body state |
| object | dynamic rigid body | 是 | 600/1200 variant、root reset、body state、wrench |
| table | fixed/kinematic rigid body | 可选 scale variant | 独立 collision/material |
| goal visualization | kinematic/no collision | 跟随 object variant | play/debug，不应改变训练物理 |

现有 Isaac worker 把整份 MJCF 当作一个 asset/一个 articulation。它没有表达上述 role、
每 role importer options、per-env object assignment 或多个 actor index 的协议。

### 5.2 状态布局不兼容

共享 subprocess backend 固定使用：

```text
qpos = [7-D actor root, all joint positions]
qvel = [6-D actor root, all joint velocities]
```

metadata scanner 也把 `joint_names` 描述为 `qpos[7:]`。证据：

- `../unisim/src/unisim/backend/subprocess_ipc/sensors.py:153-164,289-303`；
- `../unisim/src/unisim/backend/subprocess_ipc/backend.py:1068-1075`；
- IsaacGym keyframe/reset：
  `../unisim/src/unisim/backend/isaacgym/worker.py:244-305,394-443`；
- IsaacSim reset：`../unisim/src/unisim/backend/isaacsim/worker.py:584-630`。

而 SimToolReal 的动态 root 是 object，robot 是 fixed-base articulation，且 MuJoCo qpos
顺序是 robot joints 在前、object root 在后。更重要的是，native Isaac 场景应把 robot、
object 和 table 建为不同 actor。UniSim 需要为这些 actor 建立稳定的 backend-neutral
虚拟 qpos/qvel 布局，并让 `get_root_state_layout()`、joint mappings、body mappings 和
`set_state()` 对同一布局达成一致；不能让 task 根据 worker 私有 actor index 拼 tensor。

### 5.3 variant plan 当前只有 MuJoCo 实现

`SimBackend.apply_init_randomization()` 对非空 plan 默认抛
`NotImplementedError`；当前只有 MuJoCo backend 覆盖它。UniSim changelog 也把
`ModelVariantSpec.source_model_file` 定义为 MuJoCo startup model-source variant。

证据：

- `../unisim/src/unisim/backend/base.py:600-613`；
- `../unisim/src/unisim/dr/types.py:28-34,156-162`；
- `../unisim/src/unisim/backend/mujoco/backend.py:1215-1227`；
- `../unisim/CHANGELOG.md:3-9`。

现有 Isaac INIT 只有单个 `model_file`，没有 `model_variants`、`model_assignments`、
role 或每环境 asset index。即便删除 UniLab 的 backend type 检查，startup event 仍会在
UniSim fail-closed。

### 5.4 wrench 和 domain randomization 未实现

当前 SimToolReal 默认启用 object force 和 torque。action term 在 pre-physics 阶段通过
Entity 的正式 interval-randomization surface staging wrench：

- `src/unilab/conf/ppo/task/simtoolreal/mujoco.yaml:198-211`；
- `src/unilab/tasks/manipulation/simtoolreal/action.py:353-402`；
- `src/unilab/base/entity.py:1665-1744`。

两个 Isaac backend 共用的 subprocess adapter 当前：

- `get_dr_capabilities()` 返回空 capability；
- 拒绝所有非空 reset DR payload；
- 拒绝所有非空 interval randomization plan。

证据：`../unisim/src/unisim/backend/subprocess_ipc/backend.py:1046-1119`。

所以默认 SimToolReal owner 即使能构造场景，也会在 action term 初始化时因不支持
force/torque capability 而失败。若目标是 cleanup 语义 parity，不能仅在 Isaac owner
里关闭 wrench 来绕过；需要 UniSim 正式实现并做 physics-effect 测试。只有维护者明确把
“无 wrench 的 Isaac profile”定义为不同支持级别时，才可以作为有限 smoke 配置存在。

### 5.5 SAPG 入口也明确拒绝 Isaac

`rlgames_sapg` preflight 当前同时限定：

- task 必须是 `SimToolReal`；
- backend 必须是 `mujoco`；
- actor 数必须组成恰好六个 exploration blocks。

证据：`src/unilab/algos/torch/rlgames_sapg/config.py:42-76`。

因此，Isaac task/asset/backend 接通后，还需要把 backend 支持判断改为基于已注册且已验收
的 owner，而不是简单删除检查。该修改属于 execution/support 边界变化，需要维护者确认。

### 5.6 已有接口中可以复用的部分

并非所有能力都要重做。以下公共 surface 已经存在：

- backend-neutral `create_backend()` 和 registry backend owner；
- Manager-Based action/observation/reward/termination/reset 生命周期；
- EntityScene 的 joint/body/name 冷路径绑定；
- position-target control；
- body pose/velocity state；
- selected `set_state()` 和 partial reset 的 host/worker 命令；
- IsaacGym/IsaacSim native play/render 基础能力；
- asset 下载与工作树排除规则。

但这些已有能力目前只在单 asset/单 actor 状态模型上实现。它们是扩展的基础，不是
SimToolReal 已支持 Isaac 的证据。

## 6. 原 SimToolReal 的 1200-tool Isaac 资产路径

### 6.1 1200 的准确来源

原仓库默认配置选择 6 个逻辑类型，但这 6 类共匹配 12 条尺寸/拓扑分布：

```text
hammer 2 + screwdriver 2 + marker 1 + spatula 2 + eraser 1 + brush 4
= 12 distributions
12 × num_assets_per_type(100) = 1200 tools
```

证据：

- 原 IsaacSim 默认 `num_assets_per_type=100`：
  `/home/user/ws/lemon/simtoolreal/isaacsimenvs/tasks/simtoolreal/simtoolreal_env_cfg.py:55-94`；
- 原 IsaacGym 默认 `numAssetsPerType=100`：
  `/home/user/ws/lemon/simtoolreal/isaacgymenvs/tasks/simtoolreal/env.py:1632-1724`；
- 两边的 distribution 表各包含 12 条记录：
  `isaacsimenvs/tasks/simtoolreal/utils/object_size_distributions.py:86-232` 和
  `isaacgymenvs/tasks/simtoolreal/object_size_distributions.py:99-290`。

当前 Manager-Based MuJoCo 使用相同的 12 条分布和采样顺序，但
`model_pool_num_assets_per_type=50`，所以是 600，不是 1200。把该字段改为 100 只会
扩大 MuJoCo pool；它不会自动产生 Isaac 可加载的 native assets。

### 6.2 原 IsaacGym：多个 URDF asset + 每环境多 actor

原 IsaacGym task：

1. seed=42 后按每条 distribution 采样尺寸和密度；
2. 为每个工具生成单 link URDF；
3. 单独加载 robot URDF、table URDF 和全部 object URDF；
4. 每个 env 分别创建 robot、object、table 和 goal actor；
5. `object_asset_idx = env_id % len(object_assets)`；
6. 为 object 保存独立 actor/root-state index，并在运行时施加 wrench/reset。

证据：

- URDF pool 生成：
  `/home/user/ws/lemon/simtoolreal/isaacgymenvs/tasks/simtoolreal/env.py:1632-1756`；
- object URDF load：同文件 `:1188-1263`；
- robot/table/object 分别加载和创建：同文件 `:1768-1889,1985-2154`。

这与现有 UniSim IsaacGym worker 的“一个 MJCF asset、一个 robot actor”是结构性差异。

### 6.3 原 IsaacSim：URDF -> baked USD -> MultiUsdFileCfg

原 IsaacSim task：

1. 冷路径生成工具 URDF，并显式写入 mass/inertia；
2. 分别转换 robot、table 和 object URDF；
3. object 使用 `fix_base=False`，并按配置把 cylinder 替换为 capsule；
4. 对 raw USD 烘焙 role-specific PhysX 属性；
5. 用 `MultiUsdFileCfg(random_choice=False)` 对 env round-robin 分配 object USD；
6. 分别注册 `Articulation(robot)`、`RigidObject(table/object/goal_viz)`；
7. 保存 per-env asset index 和 object scale。

证据：

- URDF 中显式质量/惯量和统一 object root link：
  `/home/user/ws/lemon/simtoolreal/isaacsimenvs/tasks/simtoolreal/utils/generate_objects.py:39-112,166-259`；
- 生成、确定性 shuffle 和 assignment 约定：同文件 `:302-399`；
- URDF converter：
  `isaacsimenvs/tasks/simtoolreal/utils/scene_utils.py:1421-1449`；
- `MultiUsdFileCfg` wrapper：同文件 `:187-192`；
- pool 转换、bake、spawn 和 per-env scale：同文件 `:1638-1818`；
- 为异构 USD 关闭 physics replication/Fabric-only clone 的约束：
  `simtoolreal_env_cfg.py:568-585`。

应对齐的是这条路径的**物理语义、actor 分区和 assignment**，而不是把原仓库的
DirectRLEnv 或私有 PhysX view 调用原样搬进 UniLab。

## 7. 三种资产方案比较

| 方案 | 资产入口 | UniSim 主要改动 | 优点 | 主要问题 | 建议 |
|---|---|---|---|---|---|
| A. 完整 MJCF/XML variant | 当前每工具一份完整 scene XML | INIT 支持 variant list/assignment；worker 为每 env 选择 scene；多 actor/state/wrench 仍要实现 | 最大复用当前 MuJoCo materializer 和 MJCF metadata scan | 1200 次重复携带/转换 robot；Isaac importer parity 风险；当前 qpos/root 顺序不兼容；不贴近原 Isaac actor 结构 | 仅用于小规模 feasibility probe |
| B. 原仓库式 URDF/USD | robot/table/object 分角色，IsaacGym 读 URDF，IsaacSim 读 cached USD | 新资产图、native loader、converter/cache、assignment、multi-actor state/wrench | 最贴近原 SimToolReal PhysX 资产与 actor 语义；不重复转换整台机器人 | 公共 scene/asset contract 和 worker 协议改动较大 | 适合长期生产，但需先评审 contract |
| C. canonical manifest + backend-native materializer | task 只有物理 ToolVariant manifest；各 backend 冷路径生成自己的格式 | B 的通用能力；同时保留现有 MuJoCo materializer | 一个采样/assignment 真相，各 backend 使用稳定原生入口；最容易做数值 parity | 需要定义 cache/version/manifest 和长期 owner | **推荐** |

对“URDF/USD 是否比 XML 需要更多接口”的准确回答是：

- 是，native 路线额外需要 asset format、role、import options 和 conversion cache；
- 但 multi-asset assignment、multi-actor state/reset 和 wrench 是两条路线共同需要的；
- XML 路线省掉的主要是 native source descriptor，不会省掉 SimToolReal 的核心多实体接口；
- 长期看，native 路线减少完整 robot scene 的 1200 次重复 materialization，且更接近
  已验证的原 IsaacGym/IsaacSim 资产语义，新增接口有可复用的架构价值。

## 8. 所需接口与 owner 缺口矩阵

下表中的“公共变更”表示需要在实施前由 maintainer 确认长期维护责任；本文没有实现。

| 缺口 | 当前事实 | 目标能力 | Owner | 公共变更 |
|---|---|---|---|---:|
| SimToolReal Isaac 注册 | 只注册 MuJoCo | 分别注册 `isaacgym`/`isaacsim`，仍公开 `SimToolReal` | UniLab task | 否 |
| Isaac owner YAML | 仅有 MuJoCo owner | backend owner 显式声明设备、资产 profile、DR 差异，并保持 policy I/O parity | UniLab config | 否 |
| SAPG backend preflight | 明确只允许 MuJoCo | 只允许已注册且达到支持 gate 的 Isaac owner | UniLab runner | 是，execution/support 范围 |
| backend-neutral 工具 manifest | 当前 `ToolSpec` 含 MuJoCo half-length | 保存 authored geometry、mass/COM/inertia、scale、seed/schema version | UniLab task | 否，保持 task 私有 |
| 多实体 scene asset graph | `SceneCfg` 只有一个 `model_file` | role、asset kind、source、fixed/dynamic、import options、visual-only | UniSim scene | **是** |
| role-specific variant pool | `ModelVariantSpec` 是完整 MuJoCo model source | object role 的 variant list、assignment、metadata/hash | UniSim scene/init lifecycle | **是** |
| subprocess INIT | 只发送一个 MJCF `model_file` | 发送稳定 scene manifest、asset variants、assignment 和 cached metadata | UniSim IPC | 是，内部协议；发布兼容需评审 |
| IsaacGym native loader | 只读一个 MJCF | robot/table URDF 单次加载，object URDF pool，多 actor create | UniSim IsaacGym worker | 否于 SimBackend 方法面；实现责任新增 |
| IsaacSim native loader | 一份 MJCF 转一份 USD articulation | role-specific URDF/USD、object USD pool、RigidObject + Articulation | UniSim IsaacSim worker | 否于 SimBackend 方法面；实现责任新增 |
| converter/cache | 当前 worker 只转换单 MJCF | content-addressed URDF->USD cache，版本和 importer options 入 hash | UniSim asset layer | 可能，需要确认 cache contract |
| virtual qpos/qvel layout | 单 floating root + joints | fixed robot joints + dynamic object root 的稳定 backend-neutral layout | UniSim backend | **是或至少需正式澄清现有 contract** |
| body/joint name mapping | 单 asset 名称映射 | 跨 role 名称空间、稳定 EntityCfg resolution、同 variant signature | UniSim backend | 可能 |
| partial root reset | 单 actor root + joints | 只 reset 指定 env 的 object，同时保持 robot/table 和其他 env 不变 | UniSim worker | 否于现有 `set_state` 表面，需扩展实现 |
| object force/torque | Isaac capability 为空 | pre-step per-env、per-body world-frame force+torque，下一 step 生效 | UniSim worker | 否于方法面，已有 `apply_body_force`；需正式实现 |
| reset/interval DR | Isaac 全部 fail-closed | 至少实现 cleanup 基准启用的物理 DR；未实现项由 owner 明确关闭 | UniSim + UniLab config | 视字段而定 |
| goal visualization | 当前 SimToolReal EntityScene 无 goal asset | 与 object variant 同形、无 collision、只服务 play/debug | UniSim scene + UniLab play owner | 可能 |
| native robot/table sources | UniLab 只有 KUKA/Sharpa MJCF 和 HF meshes | 受版本管理的 URDF source、mesh 引用和 asset notices | UniLab assets/HF | 资产维护范围需确认 |
| 生成资产落盘 | MuJoCo 用 TemporaryDirectory；HF mesh 目录已 ignore | URDF/USD/cache 绝不写入受跟踪源码目录，异常/close 后可回收 | UniSim/UniLab asset owner | 否 |
| 大规模数据通路 | Isaac worker 每步 GPU->CPU->shared memory | 先证明正确性，再测 6144/24576 env 吞吐；必要时另立 tensor IPC roadmap | UniSim runtime | 若改数据 contract 则是 |

### 8.1 建议的最小资产 contract 语义

这里不预先锁定类名，但 contract 至少应表达：

```text
Scene
  assets:
    robot: articulation, fixed-base, one source
    table: rigid/kinematic, one or more source variants
    object: dynamic rigid, variant sources + env assignments
    goal_viz: visual/kinematic, follows object assignment
  state_layout:
    robot joint columns
    object root columns
  import_profile:
    source format, merge/fix-base, collision, gravity, drive, capsule options
```

这些信息必须在 materialization 前冻结。step/reset 只能使用缓存后的数字 ID、tensor slots
和 assignments，不能重新读取 manifest、URDF、USD 或 XML。

### 8.2 不接受的接法

- 在 SimToolReal task 中直接 import IsaacGym/IsaacLab 并创建 actor；
- 通过 backend 私有 `gym`、`robot`、`stage`、actor handle 或 PhysX view 完成功能；
- 用 `getattr`/`hasattr` 判断 worker 是否支持 model pool/wrench；
- 把 URDF/USD 路径塞进现有 `source_model_file`，但仍让 host 按 MJCF scanner 解析；
- 为了先跑起来，在 Isaac owner 静默关闭 wrench、改变 observation/action 维度或改 reward；
- 在每次 reset/step 转换资产、读 XML/URDF/USD metadata 或重新算 hash；
- 把 1200 份生成 URDF、USD、converter cache 或 mesh 二进制提交进 git；
- 用单 asset fake worker 测试宣称 heterogeneous real Isaac training 已通过。

## 9. 推荐实施顺序

### 阶段 0：公共 contract 决策

先由 maintainer 确认以下长期支持范围：

- UniSim 是否正式支持 manipulation multi-entity scene；
- variant 是“完整 scene variant”还是“某个 entity role 的 asset variant”；
- `SceneCfg` 是否增加 asset graph，或由另一个 backend-neutral scene manifest 承担；
- IsaacGym Preview 4（EOL）的长期支持等级；
- IsaacSim URDF->USD cache 的位置、版本与清理责任；
- 是否把大规模 zero-copy/GPU tensor 通路纳入同一 roadmap。

在这些问题确认前，不应从 SimToolReal task 私自扩展公共接口。

### 阶段 1：单工具、多实体真实物理闭环

先不做 1200 pool，用一个工具证明两种 Isaac backend 都能：

- 分别 materialize robot/object/table；
- 绑定 29 个 canonical robot joints；
- 读取 palm/fingertip/object body state；
- 独立 reset object root 和 robot joints；
- 施加 object force/torque 并在下一 physics step 观察到效果；
- partial reset 不修改未选 env；
- action 29-D、actor obs 140-D、critic obs 162-D。

这是接口正确性的最小闭环；没有它就不应先做 1200 资产优化。

### 阶段 2：两个异构工具和 assignment

至少选择质量/拓扑明显不同的 hammer 与 eraser，验证：

- env 0/1 加载不同几何和质量；
- assignment 与 task runtime 的 object scale/mass 一致；
- body/joint/entity IDs 在 variant 间满足稳定 contract；
- 同一 wrench 导致可解释的不同加速度；
- reset 一个 env 不改变另一个 env 的 asset 或 state。

### 阶段 3：1200-tool cold-path materialization/cache

- 以 12 distributions × 100 生成 deterministic manifest；
- 记录 generator schema、seed、source asset 和 importer options hash；
- IsaacGym 加载 URDF pool；IsaacSim 命中或生成 baked USD cache；
- 验证所有 1200 variant 可解析，失败必须指出具体 variant；
- assignment 覆盖整个 pool，且不在工作树产生未跟踪文件；
- close/异常路径只删除本次临时资源，不误删共享 cache。

### 阶段 4：UniLab owner 与 SAPG

- 增加 SimToolReal IsaacGym/IsaacSim owner YAML 和 registry；
- 保持 action、obs group、network 与 normalization 的 sim2sim denylist parity；
- backend 差异只放在允许的 scene/DR/device owner 字段；
- 在支持证据存在后再放开 SAPG preflight；
- 保持六 exploration blocks 训练约束，batch 规模与资产能力分开验收。

### 阶段 5：真实训练和规模验收

先做小规模正确性，再做容量/吞吐：

1. 2-8 env 的 reset/step/partial-reset/wrench physics smoke；
2. 1200 pool 全量冷路径 materialization；
3. 真实 Isaac SAPG 至少一个有有限 reward、termination 统计和 checkpoint 的 iteration；
4. 当前机器可用 `1024 × 6 = 6144` actors 验证训练闭环和全 pool assignment；
5. `4096 × 6 = 24576` 只作为目标容量/吞吐验收，不应被描述为功能正确性的唯一门槛。

如果 6144 能完成 iteration，只能宣称“缩小 batch 的真实训练闭环通过”；没有跑过
24576 时不能宣称原默认规模容量通过。

## 10. 最小验收矩阵

| 验收项 | IsaacGym | IsaacSim | 不可替代证据 |
|---|---:|---:|---|
| native runtime/worker 构造 | 必须 | 必须 | 真实 SDK，不是 mock worker |
| robot/object/table 分角色创建 | 必须 | 必须 | actor/prim 及状态读回 |
| 29-D canonical action | 必须 | 必须 | 非零 action 后 joint target/state |
| 140-D actor、162-D critic obs | 必须 | 必须 | reset 与 step 的有限值 |
| object root selected reset | 必须 | 必须 | 未选 env 保持不变 |
| force + torque physics effect | 必须 | 必须 | 下一 physics step 的状态变化 |
| 两个异构 tool per-env 隔离 | 必须 | 必须 | 几何/质量/assignment 三者一致 |
| 1200 pool 全量 materialize | 必须 | 必须 | 每 variant 有成功记录或明确失败 |
| asset/cache 不污染工作树 | 必须 | 必须 | 前后 `git status --short` 对比 |
| SAPG 一个真实 iteration | 必须 | 必须 | finite reward、done 统计、checkpoint |
| cleanup 语义 differential | 必须 | 必须 | action/obs/reward/reset 边界对照 |
| 6144 actor smoke | 目标 | 目标 | 训练闭环，不等同 24576 容量结论 |
| 24576 actor capacity | 独立 gate | 独立 gate | 只有实际运行才能宣称通过 |

还必须覆盖 success、timeout、partial reset 同时出现时的 mask，action/observation/object
delay queue 的 flush，以及 goal advance/d*/lifted/success counter 的生命周期。Isaac backend
通常不会像当前 MuJoCo pool 一样静默 engine autoreset；`get_step_autoreset_mask() is None`
可作为 backend 行为，但需要确认这表示“引擎无该机制”，而不是丢失了可报告事件。

## 11. 建议的 roadmap/issue 拆分

建议以一个新 roadmap 记录产品边界，再拆成可独立审查和回退的纵向 issue：

1. **UniSim multi-entity scene/variant contract**：只确定 scene roles、assignment、
   state layout、cache ownership 和 conformance tests；
2. **IsaacGym native multi-actor adapter**：单工具 -> 两工具 -> pool，含 wrench/reset；
3. **IsaacSim native URDF/USD multi-entity adapter**：converter/cache、RigidObject/
   Articulation、variant spawn；
4. **UniLab SimToolReal canonical asset manifest/materializers**：统一采样真相，生成 MJCF
   与 URDF，不依赖 Isaac SDK；
5. **SimToolReal Isaac owner/config/registry**：EntityScene、DR profile、sim2sim contract；
6. **SAPG support gate 与真实训练验收**：小 batch correctness、6144 smoke、独立 full-scale
   capacity benchmark；
7. **可选性能 roadmap**：只有共享内存/CPU copy 基准证明其阻塞目标吞吐时，再评审
   tensor/zero-copy contract，不与功能接通混在一起。

其中第 1、5、6 项可能新增公共 contract、execution path 或正式 support 等级，必须先获
maintainer 确认。第 2、3 项应落在 UniSim owner 层；不能作为 SimToolReal 私有 backend
旁路留在 UniLab。

## 12. 最终决策建议

- **短期可行性目标**：可以用 1-2 个工具验证多实体 native Isaac asset 和现有
  Manager-Based terms 的兼容性；不建议先投入 1200 份完整 XML 转换。
- **长期训练目标**：采用 canonical tool manifest + backend-native materializer；
  IsaacGym 使用 URDF，IsaacSim 使用由相同 URDF 冷转换/缓存的 USD。
- **需要改 UniSim 的部分**：多实体 scene/asset contract、role-specific variants、
  worker INIT/slots/actor mappings、native loaders、object root state/reset、force/torque 和
  必要 DR。
- **需要改 UniLab 的部分**：task 私有 canonical asset spec、URDF materializer、原生
  robot/table asset ownership、Isaac owner config/registry、SAPG gate 和 parity tests。
- **当前不可宣称**：不能宣称 SimToolReal 已支持 Isaac 后端，不能宣称 1200-tool pool
  已在 UniLab 的 IsaacGym/IsaacSim 中 materialize，也不能宣称真实 Isaac SAPG training
  已通过。
