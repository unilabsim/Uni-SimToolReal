# SimToolReal 独立仓库迁移计划

## 1. 状态与决策

- 计划日期：2026-09-07。
- 状态：待实施。
- 迁移源仓库：`Motphys/UniLab` 当前工作区。
- 迁移源分支：`feat/simtoolreal-manager-based-mujoco`。
- 迁移源 HEAD：`d41f0701ccb566a6f0271f9262071e027e9f634d`。
- 目标仓库：<https://github.com/unilabsim/simtoolreal_unilab>。
- 目标仓库状态：private、空仓库；实施者已确认具有 write 权限。
- UniLab 运行时基线：PyPI `unilab==1.1.0`。
- 算法 contract 基线：PyPI `unilab-rl==1.0.0`（import namespace `uni_rl`）。
- 本阶段支持边界：Manager-Based SimToolReal、MuJoCo、RL-Games SAPG、
  DexBench evaluation/playback。

最终决策是：**当前 UniLab 分支上的 7 个 SimToolReal 提交不进入 UniLab
`main`；它们作为已审查的语义和实现来源，选择性迁入独立仓库。** 新仓库通过
UniLab 已发布的第三方 task entry point 和 Hydra config search path 接入，不在
UniLab 中重新增加 task、SAPG algorithm package、CLI 特例、资产注册或 support
matrix 条目。

本计划同时固定以下 owner 边界：

- 通用 Manager-Based env、manager、registry、config adapter 和训练 helper 继续由
  `unilab` 提供；
- 算法侧环境注入、状态和 factory 公共 contract 由发布版 `unilab-rl` 的
  `uni_rl.env_contract` 提供；
- backend 公共 contract 和 MuJoCo adapter 由 `unisim-core` fork 提供；
- MuJoCo 批量 native runtime 由 `mujoco-uni-runtime` fork 提供；
- patched Source RL-Games 由现有 `unilab-simtoolreal-rl-games` fork 提供；
- SimToolReal 任务语义、资产、SAPG 集成和验证由新仓库负责。

## 2. 目标、交付边界与规模

### 2.1 目标

迁移完成后，从目标仓库的干净 clone 执行一次 `uv sync`，应能在不依赖 UniLab
源码 checkout、不要求 sibling path 布局、不修改 site-packages 的前提下完成：

1. 安装官方 `unilab==1.1.0` 和 `unilab-rl==1.0.0`；
2. 从固定 Git commit 安装 SimToolReal 的 UniSim、MuJoCoUni 和 RL-Games fork；
3. 自动发现并注册公开任务名 `SimToolReal`；
4. compose 外部 Hydra owner config；
5. 构造真实 MuJoCo 600-tool model pool；
6. 运行 SAPG training、保存 checkpoint 并进行 playback；
7. 加载 DexBench 资产、trajectory 和 Viser evaluation；
8. 将下载资产、生成 XML、训练日志和缓存隔离在源码工作树之外或显式忽略的
   runtime 目录中。

### 2.2 本阶段不做

- 不把当前 7 个提交 rebase、merge 或 cherry-pick 到 UniLab `main`；
- 不 fork 或修改 `unilabsim/unilab_rl`，不把 SAPG integration 合入其源码；
- 不修改 UniLab CLI 来识别 `rlgames_sapg`；
- 不把 fork patch 复制或 monkey-patch 到任务仓库；
- 不承诺普通 `pip install simtoolreal-rl-unilab` 能在没有 Git source/lock 信息时
  独立安装；本阶段交付方式是 clone 目标仓库后执行 `uv sync`；
- 不实现 IsaacGym、IsaacSim 或 1200-tool URDF/USD 训练；相关方案继续由现有
  Isaac 后端与资产对齐调研文档约束；
- 不宣称当前机器未运行过的 `4096×6` 训练规模已经验收。

### 2.3 预计规模和永久维护成本

当前可迁移 slice 约 54 个文件、9848 行新增文本；其中 task Python 约 3904 行，
SAPG adapter 约 724 行，SAPG 训练入口约 328 行，DexBench/Viser 两个主要入口约
843 行，其余为配置、测试、XML 和文档。移除 UniLab 专属 glue 后，目标仓库预计
维持在 50 至 60 个受控文本文件、约 9000 至 10000 行代码与测试，不携带 UniLab、
UniSim、MuJoCoUni 或 RL-Games 的源码副本，也不把大型工具和 DexBench 二进制资产
提交到 git。

永久维护责任集中在：

- SimToolReal action/observation/reward/reset/delay/success 训练语义；
- 600-tool manifest、MJCF materialization、per-env assignment 和 wrench mass；
- SAPG ABI adapter、native checkpoint 和 playback；
- Kuka Sharpa、DexBench 和工具资产的版本、license、hash 与冷路径缓存；
- 对三个 fork commit、`unilab==1.1.0` 和 `unilab-rl==1.0.0` 的组合兼容性验证。

## 3. 已确认的依赖基线

实施开始时必须重新查询远程 branch HEAD，并把最终 commit 写入根项目
`pyproject.toml`、`uv.lock` 和 provenance 文档。下表是本计划编写时已经核对的
候选基线。

| 依赖 | 来源与版本 | 候选 commit | 上游基线与状态 | SimToolReal 所需能力 |
|---|---|---|---|---|
| UniLab | PyPI `unilab==1.1.0` | release 对应 `e2a04d4af27a268487d635cb4cdc061dd38264fb` | 正式发布 | Manager-Based env、registry entry point、Hydra/config adapter、训练 helper |
| UniLab RL | PyPI `unilab-rl==1.0.0`（`uni_rl`） | release tag `v1.0.0` 对应 `ce0050ecc77ec17de84b6b581148c67e1ae03caa` | 正式发布；也是 `unilab==1.1.0` 的固定依赖 | `EnvFactory`、`EnvProtocol`、`EnvStateProtocol` 和算法侧公共 runtime contract |
| UniSim fork | `lemon-star608/unisim`，`1.1.3+simtoolreal.1` | `b7522885caa6aa1c6763e56f8303365958e225d3` | 基于官方 `f69e7b2025a301e6e0ce57021d6baaa232741e1e`，behind 0 | `ModelVariantSpec.source_model_file`、`get_step_autoreset_mask()`、MuJoCo variant adapter |
| MuJoCoUni fork | `lemon-star608/mujoco_uni`，`0.5.0+simtoolreal.1` | `06359b9ac5d73d83ea22e72278d612b447406701` | 基于官方 `d280baafba10771192e419741151da33854584f2`，behind 0 | mixed-model allocation envelope、`was_autoreset`、MuJoCo 3.11 native runtime |
| RL-Games fork | `lemon-star608/simtoolreal-rl-games`，`1.6.1+simtoolreal.2a991753.compat3` | `12c1d29c94055eab2a39d64b39304a51be4ef944` | 独立兼容分发 | 原 SimToolReal SAPG runner/player/AMP 兼容实现 |

### 3.1 根项目必须拥有最终 source selection

UniSim fork 自己的 `tool.uv.sources` 当前用 branch 指向 MuJoCoUni。依赖包内部的
uv source 配置不能代替消费项目的依赖锁；新 SimToolReal 仓库必须把
`unisim-core`、`mujoco-uni-runtime` 和 RL-Games 三个包都声明为直接依赖，并在
自己的 `tool.uv.sources` 中使用完整 commit SHA。

建议的初始依赖形式如下；实施时以重新核对后的最终 SHA 为准：

```toml
[project]
name = "simtoolreal-rl-unilab"
version = "0.1.0"
dependencies = [
    "unilab[mujoco,viser]==1.1.0",
    "unilab-rl==1.0.0",
    "unisim-core==1.1.3+simtoolreal.1",
    "mujoco-uni-runtime==0.5.0+simtoolreal.1",
    "unilab-simtoolreal-rl-games==1.6.1+simtoolreal.2a991753.compat3",
]

[tool.uv.sources]
unisim-core = { git = "https://github.com/lemon-star608/unisim.git", rev = "b7522885caa6aa1c6763e56f8303365958e225d3" }
mujoco-uni-runtime = { git = "https://github.com/lemon-star608/mujoco_uni.git", rev = "06359b9ac5d73d83ea22e72278d612b447406701" }
unilab-simtoolreal-rl-games = { git = "https://github.com/lemon-star608/simtoolreal-rl-games.git", rev = "12c1d29c94055eab2a39d64b39304a51be4ef944" }

[tool.uv]
no-build-isolation-package = ["mujoco-uni-runtime"]
no-binary-package = ["mujoco-uni-runtime"]
```

版本 `1.1.3+simtoolreal.1` 满足 UniLab 的 `unisim-core>=1.1.3`，版本
`0.5.0+simtoolreal.1` 满足 `unilab[mujoco]==1.1.0` 对
`mujoco-uni-runtime==0.5.0` 的约束。不得只给旧代码修改版本字符串；本计划列出的
两个 fork 已分别基于官方 1.1.3 和 0.5.0 main，迁移 gate 仍需验证其最终 commit。

`unilab==1.1.0` 已传递依赖 `unilab-rl==1.0.0`，但目标仓库的 SAPG adapter 会直接
import `uni_rl.env_contract`，因此必须按 direct-dependency 原则显式声明同一版本，不能
仅依赖 UniLab 的传递依赖。`unilab-rl` 使用已发布的 index 包，不增加 fork source。

### 3.2 分发口径

第一阶段只承诺：

```text
git clone https://github.com/unilabsim/simtoolreal_unilab.git
cd simtoolreal_unilab
uv sync
```

`tool.uv.sources` 不会进入构建后 wheel 的标准依赖 metadata，因此在 fork 尚未发布到
公共或内部 package index 前，不把目标仓库描述成“仅靠 PyPI 即可安装”。未来如果要
分发 standalone wheel，应先把两个 fork 的 wheel 发布到可访问的内部 index，尤其要
为 `mujoco-uni-runtime` 建立与 Python、平台和 MuJoCo 3.11 对应的 native wheel
矩阵；届时去掉强制 source build 的 `no-binary-package`。

## 4. 目标架构和 owner 边界

### 4.1 运行组合

```text
control/config path:
simtoolreal-train / simtoolreal-eval / simtoolreal-dexbench
  -> 外部 Hydra config + unilab.tasks entry point
  -> 外部 SimToolReal task factory 和 manager terms
  -> unilab ManagerBasedRlEnv / managers / EntityScene
  -> fork unisim-core MuJoCoBackend
  -> fork mujoco-uni-runtime BatchEnvPool

algorithm path:
fork rl_games runner/player/checkpoint
  -> 外部 RL-Games SAPG adapter
  -> uni_rl.env_contract EnvProtocol / EnvFactory
  -> unilab ManagerBasedRlEnv
```

新仓库拥有完整的 task vertical slice，但不重新实现其依赖包已拥有的框架能力。
“完整闭环”指新仓库与锁定依赖的组合可独立训练，不是把所有依赖源码复制进新仓库。

### 4.2 必须保留在依赖仓库的能力

以下能力不得复制到新任务仓、不得通过 runtime monkey-patch 注入：

- `ModelVariantSpec.source_model_file`；
- `SimBackend.get_step_autoreset_mask()`；
- MuJoCo backend 对 source-model variants 的编译和 assignment；
- BatchEnvPool mixed-model allocation envelope；
- BatchEnvPool `was_autoreset`；
- 通用 `ManagerBasedRlEnv`、`NpEnvState`、registry 和 manager lifecycle。
- `uni_rl.env_contract.EnvFactory`、`EnvProtocol` 和 `EnvStateProtocol`。

SAPG integration 的类型与注入边界必须面向 `uni_rl.env_contract`，不能继续把
`unilab.base.np_env.NpEnv` / `NpEnvState` 作为算法侧接口。UniLab registry 返回的真实
Manager-Based env 通过该 structural protocol 注入；RL-Games ABI 转换仍由目标仓库拥有。

如果外迁中发现还缺新的公共 backend/env/runner contract，应暂停对应实现，将问题拆到
owner 仓库确认；不得在 task 的 step/reset/DR 热路径用 `getattr`、`hasattr`、XML
解析或 backend 私有调用绕过。

### 4.3 SAPG ownership

本阶段不 fork、不修改 `unilabsim/unilab_rl`，也不把 SAPG integration 合入
`uni_rl` 源码。目标仓库把已发布的 `unilab-rl==1.0.0` 作为公共 contract 库使用；
真正的算法源码留在 RL-Games fork，SimToolReal 专属 ABI adapter、runner 组装、
checkpoint 和 player 留在新仓库。采用 `integrations/rlgames_sapg` 而不是 `algos`
命名，因为当前 adapter 固定 140-D actor observation、162-D critic observation、
29-D action、native checkpoint 和 SimToolReal/MuJoCo 配置。

这对应 UniLab 新算法文档的“算法代码放在自己的仓库”扩展层级。只有确实需要改动
共享 runner、learner、collector 或 IPC 生命周期时，才单独向 `unilab_rl` maintainer
提出 contract/实现变更；是否被第二个任务复用不是 fork 或下沉的判断条件。本次迁移
不维护目标仓库与 `unilab_rl` 内部的双份 SAPG 实现。

## 5. 目标仓库结构

建议 distribution 名为 `simtoolreal-rl-unilab`，Python import namespace 为
`simtoolreal_rl_unilab`：

```text
simtoolreal_unilab/
├── AGENTS.md
├── LICENSE
├── README.md
├── Makefile
├── pyproject.toml
├── uv.lock
├── docs/
│   ├── migration-design.md
│   ├── migration-review.md
│   ├── dependency-provenance.md
│   └── isaac-backend-asset-alignment.md
├── src/simtoolreal_rl_unilab/
│   ├── __init__.py
│   ├── assets.py
│   ├── cli.py
│   ├── conf/
│   │   ├── ppo/task/simtoolreal/mujoco.yaml
│   │   └── rlgames_sapg/
│   │       ├── config.yaml
│   │       ├── dexbench_mujoco_viser.yaml
│   │       └── task/simtoolreal/mujoco.yaml
│   ├── assets/robots/kuka_sharpa/
│   │   ├── ASSET_NOTICES.md
│   │   ├── kuka_sharpa.xml
│   │   └── scene.xml
│   ├── tasks/
│   │   ├── __init__.py
│   │   └── simtoolreal/
│   │       ├── __init__.py
│   │       ├── action.py
│   │       ├── config.py
│   │       ├── dexbench_assets.py
│   │       ├── entities.py
│   │       ├── registry.py
│   │       ├── reset.py
│   │       ├── runtime.py
│   │       ├── terms.py
│   │       ├── tool_assets.py
│   │       ├── tool_catalog.py
│   │       └── variants.py
│   ├── integrations/rlgames_sapg/
│   │   ├── __init__.py
│   │   ├── checkpoint.py
│   │   ├── config.py
│   │   ├── dependency.py
│   │   ├── env_adapter.py
│   │   ├── observer.py
│   │   ├── player.py
│   │   └── runtime.py
│   ├── entrypoints/
│   │   ├── train_sapg.py
│   │   └── dexbench.py
│   └── visualization/
│       └── dexbench_mujoco_playback.py
└── tests/
    ├── contract/
    ├── integration/
    ├── assets/
    └── slow/
```

## 6. 外部注册、配置与 CLI

### 6.1 Task entry point

新仓库使用 UniLab 1.1.0 已发布的正式第三方注册 seam：

```toml
[project.entry-points."unilab.tasks"]
simtoolreal = "simtoolreal_rl_unilab.tasks"
```

`simtoolreal_rl_unilab.tasks` 显式声明：

```python
__unilab_registry_modules__ = (
    "simtoolreal_rl_unilab.tasks.simtoolreal.registry",
)
```

leaf module 继续注册公开任务名 `SimToolReal`，本阶段只注册 `mujoco`。生产路径不使用
`UNILAB_EXTRA_REGISTRY_PACKAGES`；该环境变量只允许测试 fixture 和临时调试使用。
注册 import 必须保持轻量，不能在 decorator/import 阶段下载资产或构造 model pool；
这些动作仍由 registry factory 的冷路径执行。

### 6.2 Hydra 配置

- PPO task owner 和 SAPG config tree 都随外部 package 分发；
- 所有指向 `unilab.tasks.manipulation.simtoolreal` 的 dotted path 改为外部 namespace；
- 指向公共 `unilab.envs`、`unilab.managers`、`unilab.base`、`unilab.utils` 和
  `unisim` contract 的 import 保持依赖关系，不复制实现；SAPG 算法侧 env 类型从
  `uni_rl.env_contract` 导入；
- `training.sim_backend` 继续只作为 owner YAML 身份字段；
- backend 选择仍通过 task/backend owner config，而不是单独 override 身份字段；
- action、observation、reward、success、timeout、delay、wrench 和 model-pool 参数
  保持当前审查通过的配置值和字段顺序。

### 6.3 外部 CLI

新仓库自行提供：

```toml
[project.scripts]
simtoolreal-train = "simtoolreal_rl_unilab.cli:train_main"
simtoolreal-eval = "simtoolreal_rl_unilab.cli:eval_main"
simtoolreal-dexbench = "simtoolreal_rl_unilab.entrypoints.dexbench:main"
```

SAPG route 直接进入外部 `entrypoints/train_sapg.py`，不修改 UniLab 的 `train` CLI。
如果保留 PPO 验证入口，外部 CLI 只负责追加对应的 PPO config search path 后转发到
UniLab 已发布的 PPO entrypoint。

`unilab-rl==1.0.0` 的 `runtime_resolver` 是现有算法族的扩展 seam：PPO bundle 解析
`wrapper_cls`，APPO bundle 解析 `runner_cls` / `play_fn`。RL-Games SAPG 使用不同的
runner、adapter、配置和 checkpoint ABI，不能伪装成 RSL-RL PPO 或 APPO runtime。
除非后续发现已发布的兼容 generic host，否则继续使用目标仓库的薄入口；如果产品要求
全局 `uv run train --algo rlgames_sapg` 自动发现外部算法，应暂停实现并单独确认公共
algorithm-route contract，不能向已安装的 UniLab 包写入脚本/config 或 monkey-patch CLI。

外迁时同时去除不必要的内部耦合：

- checkpoint 模块不再 import `unilab.cli.RUN_ID_PATTERN`，在 integration 内维护
  自己的安全 run-id 规则；
- 不通过 deprecated `unilab.training` 汇总 re-export 导入新代码，分别使用
  `unilab.base.config_adapter`、`unilab.training.common`、
  `unilab.training.experiment`、`unilab.training.run`、`unilab.utils.seed` 和
  `unisim.backend.base` 的 owner API；
- type-only import 不依赖 `unilab.managers._types` 私有模块，优先使用
  `unilab.envs` 的公开 Manager-Based 类型或本地 Protocol。

## 7. 资产与 cache 迁移

### 7.1 归属

新仓库直接拥有：

- Kuka Sharpa XML、task-level scene、asset notice；
- 12 条 tool distribution 和确定性 catalog sampler；
- 600-tool canonical manifest/materializer；
- DexBench manifest/trajectory/URDF/MJCF resolver；
- 资产版本、HF repo/revision、hash、license 和完整性检查。

不再使用或修改 UniLab 的 `ROBOT_ASSET_SPECS`、`resolve_robot_asset_dir`、
`resolve_dexbench_asset_dir`，也不把下载数据写入 `src/unilab/assets`。

### 7.2 工作树零污染

小型 XML、notice、manifest 和必要测试 fixture 可以随 package 入 git。Kuka mesh、
600/1200 tools、DexBench 和生成后的完整 MJCF variant 使用 task-owned 冷路径 resolver，
默认落到用户 cache，例如 XDG cache 或显式 `SIMTOOLREAL_CACHE_DIR`，不能落到源码树。

建议 cache 结构：

```text
<cache-root>/simtoolreal/
├── robots/kuka_sharpa/<revision>/
├── dexbench/<revision>/
├── tool-pools/<manifest-hash>/
└── compiled-models/<dependency-fingerprint>/
```

其中 dependency fingerprint 至少包含：

- SimToolReal package commit/version；
- tool manifest hash；
- UniSim fork commit；
- MuJoCoUni fork commit；
- MuJoCo version；
- model-pool seed 和生成参数。

XML、asset metadata 和 hash 只能在 init/materialization/cache 冷路径读取。step、reset、
action、reward、termination 和 DR 热路径只使用已经 materialize 的只读 ID、shape、
assignment、mass vector 和数值 buffer。

### 7.3 清理策略

- 短生命周期生成目录由 cleanup handle 负责，env close 后清理；
- 可复用下载/cache 不在每次训练退出时删除，由显式 cache 命令管理；
- 训练日志和 checkpoint 默认写到仓库外或 `.gitignore` 覆盖的 `logs/`；
- 测试必须断言一次真实 asset resolution 和 DexBench Load 不改变
  `git status --short`；
- 不把 `/tmp` 绝对路径或本机 HF cache 路径写入 checkpoint contract。

## 8. 源文件迁移映射

| 当前 UniLab 内容 | 目标处理 |
|---|---|
| `src/unilab/tasks/manipulation/simtoolreal` | 迁到外部 `tasks/simtoolreal`，改 namespace 和资产 root |
| `src/unilab/algos/torch/rlgames_sapg` | 迁到外部 `integrations/rlgames_sapg` |
| `src/unilab/scripts/train_rlgames_sapg.py` | 迁到外部 `entrypoints/train_sapg.py`，使用 owner API import |
| `src/unilab/conf/rlgames_sapg` | 迁到外部的 RL-Games SAPG config tree |
| `src/unilab/conf/ppo/task/simtoolreal` | 迁到外部的 PPO SimToolReal config tree，供 task config 和 PPO smoke 使用 |
| `scripts/play_dexbench_mujoco_viser.py` | 迁到外部 DexBench entrypoint |
| `src/unilab/visualization/dexbench_mujoco_playback.py` | 迁到外部 visualization package |
| `src/unilab/assets/robots/kuka_sharpa` | XML/notice 迁移；大型 mesh 由外部 cache resolver 管理 |
| SimToolReal action/reset/runtime/terms/variant 测试 | 迁到外部长期 contract/regression tests |
| DexBench、SAPG、playback 测试 | 迁到外部 integration/slow tests |
| 当前 migration design、review 和 Isaac 调研 | 复制到外部 docs，更新路径和基线 |

以下内容明确不迁入外部包，也不进入 UniLab main：

- 当前分支对 UniLab 根 `pyproject.toml` 和 `uv.lock` 的 sibling path/source 修改；
- UniLab CLI 的 `rlgames_sapg` task-name 特例；
- UniLab `assets/hub.py` 的 SimToolReal/DexBench registry 条目；
- UniLab `tasks/__init__.py` 的 SimToolReal bootstrap 条目；
- UniLab migration/support matrix 的内置任务声明；
- 只为了在 UniLab 内接受 `src/unilab/algos` 而增加的 boundary 例外；
- 已被长期 contract tests 覆盖的一次性迁移 probe 和本机 `/tmp` 产物。

## 9. 实施阶段与提交计划

目标仓库为空。先建立一个最小可 review 的 `main`，再在迁移分支实施；提交总数控制在
7 个左右，每个功能提交同时包含其边界测试，避免最后出现一个难审查的测试大提交。

### Commit 1：仓库骨架和依赖闭环

建议标题：`chore: bootstrap simtoolreal unilab package`

- 初始化 LICENSE、README、AGENTS、Makefile、src-layout、pyproject；
- 固定 `unilab==1.1.0`、`unilab-rl==1.0.0` 和三个 fork 的版本及完整 SHA；
- 生成并提交 `uv.lock`；
- 声明 `unilab.tasks` entry point；
- 增加 dependency provenance、fresh-process entry-point discovery 和 package import test；
- 确认 `uv tree` 中不存在第二份官方 UniSim/MuJoCoUni。

### Commit 2：Manager-Based 任务语义

建议标题：`feat: add simtoolreal manager task semantics`

- 迁移 action、entities、runtime、reset 和 terms；
- 迁移 config dataclass，但把 asset root 改为外部 package/cache；
- 保持 29-D action、140-D actor、162-D critic 和 cleanup 生命周期语义；
- 同提交迁移 action、observation、reward、success、delay、partial-reset contract tests。

### Commit 3：模型池和资产闭环

建议标题：`feat: add simtoolreal model pool and asset cache`

- 迁移 tool catalog、tool materializer、variants 和 per-env wrench mass；
- 接入外部 Kuka/DexBench/HF cache resolver；
- 禁止下载到源码树；
- 同提交增加 manifest/hash、cold-path、mixed-model assignment、cache pollution、
  representative real-MuJoCo tests。

### Commit 4：注册、Hydra owner 和真实 env

建议标题：`feat: register simtoolreal mujoco manager task`

- 注册公开任务名 `SimToolReal`，只注册 MuJoCo；
- 迁移 PPO task owner 和外部 config search path；
- 增加 fresh interpreter registry、Hydra compose、factory、EntityScene、reset/step、
  final-observation 和 autoreset tests；
- 确认注册 import 不触发资产下载或 backend construction。

### Commit 5：SAPG integration

建议标题：`feat: integrate simtoolreal rlgames sapg training`

- 迁移 adapter、dependency、runtime、observer、checkpoint、player 和 config；
- adapter 和 env 注入改用 `uni_rl.env_contract`，不依赖具体 `NpEnv` 实现类型；
- 增加外部 train/eval CLI，不修改 UniLab CLI；
- 保持 checkpoint 兼容、安全路径边界和 actor/critic/action dimensions；
- 同提交增加 adapter、native runner、checkpoint、resume/weights/playback tests。

### Commit 6：DexBench evaluation 和 Viser

建议标题：`feat: add dexbench evaluation and playback`

- 迁移 DexBench task resolver、确定性 evaluation config、zero-action tick、目标工具
  visualization 和 Viser worker；
- 保持绿色目标工具、初始关节、trajectory goal 和 checkpoint Load 已修复语义；
- 同提交增加 asset、evaluation、playback、Load status 和工作树零污染测试。

### Commit 7：最终文档和迁移验收

建议标题：`docs: close simtoolreal external repository migration`

- 迁移并更新设计、审查、Isaac future-work 和依赖 provenance；
- 记录最终 `uv tree`、测试命令、真实 smoke、checkpoint 和清理结果；
- 删除/不迁入一次性 probe、过期 UniLab 路径和未被使用的 fallback；
- 更新 README 的安装、训练、评估、资产 cache、已知限制与支持声明。

如果实现中某一提交过大，只允许按可独立验证/回退的 owner 边界拆分，最终建议不超过
9 个提交；不要按文件类型机械拆成“代码、测试、格式、修复”四个提交。

## 10. 分阶段验证

所有 Python 命令使用 `uv run`。每项验证必须在目标仓库最终 head 上重新执行；当前
UniLab 分支上的通过结果只作为基线，不能替代外部 package、entry point 和 Git fork
组合的验收。

### 10.1 依赖和安装 gate

- 从无 `.venv`、无 sibling checkout 的干净 clone 执行 `uv sync`；
- `uv lock --check` 通过；
- `uv tree` 显示官方 `unilab==1.1.0`、fork `unisim-core`、fork
  `mujoco-uni-runtime`、官方 `unilab-rl==1.0.0` 和 fork RL-Games 的唯一实例；
- lock 中三个 Git source 均解析为计划记录的完整 commit；
- native runtime diagnostics 显示 MuJoCo build/runtime 均为 3.11 兼容版本；
- 新进程只 import package/registry 时不下载资产、不创建 model pool。

### 10.2 静态和 package boundary gate

- format、lint、type check 和普通 pytest 全部通过；
- package build 包含 Python、YAML、XML、notice 和必要 metadata，不包含大型下载资产；
- 全仓不存在生产 import `unilab.tasks.manipulation.simtoolreal`；
- 全仓不存在 `src/unilab/algos`、旧 `LegacyFactoryAdapter` 或旧 NpEnv factory；
- task 热路径不解析 XML/asset metadata，不调用 backend 私有 API；
- SAPG adapter 只依赖 `uni_rl.env_contract` 的算法侧 env protocol，不 import 具体
  `unilab.base.np_env.NpEnv` / `NpEnvState`；
- 外部 registry entry point 在 fresh interpreter 和 spawn process 中均可发现任务；
- 文档链接和源码路径检查通过。

### 10.3 训练语义 gate

长期 contract tests 至少覆盖：

- 29-D canonical action、clip、scale、arm/hand 字段顺序和 backend permutation；
- EMA、action delay、observation delay、object-state delay 的初始化和 flush；
- actor 140-D、critic 162-D 的字段顺序、dtype、noise 和 finite 值；
- success advance、d*、lifted、goal、success counter 和 max successes；
- reward 相对 success advance 的读取顺序；
- timeout、fall、hand-far、success 的 terminated/truncated mask；
- first reset、partial reset、timeout autoreset、engine autoreset 和 final observation；
- reset/partial reset/autoreset 后 RNG、queue、wrench、mass assignment 和 cache；
- 12 distributions、600 variants、每环境 assignment 与实际 tool mass；
- 非零 wrench 在 physics step 前 staging，并按不同 tool mass 缩放。

### 10.4 真实 MuJoCo gate

至少重新运行：

1. 六种 tool family 的 12 个代表性 variants：真实 materialize、backend construct、
   reset、step、finite observation/reward 和 assignment isolation；
2. 真实 timeout autoreset：dict final observation、mask、reset 后 delay/cache；
3. 真实 mixed-model pool：覆盖 `ngeom`/`nC` 不同的 Hammer/Eraser 等模型；
4. 真实 engine autoreset mask：覆盖 substep latch 和 runtime/cache 重新播种；
5. DexBench Hammer Load：正确初始关节、绿色目标工具、目标 orientation、有效
   checkpoint 后状态从 loading 进入 ready，并完成策略 step；
6. 资产下载和上述训练前后 `git status --short` 均为空。

### 10.5 SAPG smoke gate

当前机器不能承载 `4096×6`，外迁 gate 使用已经验证可运行的 `1024×6` 缩小规模，
但在外部仓最终 head 上重新执行：

- 默认完整 600-tool pool，6144 env，至少 2 个 native epochs；
- Hammer/Eraser 异构质量、非零 wrench，6144 env，至少 2 个 native epochs；
- 一个确定性自然 success/goal-advance 小规模实验，不用强制 timeout 代替 success；
- 一个可重复触发的 engine autoreset/substep latch 实验；
- checkpoint restore 和至少若干步真实 playback。

每次 smoke 记录完整命令、依赖 commit、配置 diff、env 数、horizon、epoch、frame、
model-pool 范围、reward、terminated/truncated、checkpoint 路径、cache/临时目录清理。
通过标准是 action/observation/reward/mask 有限、至少一个正常 episode boundary、
checkpoint 可恢复；不得只用 config compose、env reset、单步 fake backend 或
RL-Games 的 `native_result` sentinel 作为训练通过证据。

`1024×6` 通过后只能声明该规模和上述语义已经验收，不能声明 `4096×6` 容量或吞吐
已经通过。

## 11. 切换、发布和回退

### 11.1 切换条件

以下条件全部满足后，目标仓库才能成为唯一 production owner：

- 7 个计划提交或经批准的等价提交完成 review；
- 依赖、package boundary、训练语义、真实 MuJoCo、SAPG 和 DexBench gate 全部通过；
- 最终 head 的 `uv.lock` 与 provenance SHA 一致；
- 干净 clone 可以复现训练；
- README 明确只支持 MuJoCo，并说明 fork/Git/uv 安装模式；
- 当前 UniLab feature branch 与 cleanup 源只作为历史证据，不再作为运行依赖。

目标仓库为空，因此初次交付可以先建立最小 `main`，再从该 head 创建迁移分支并通过
PR 合回；也可以由 maintainer 明确批准一次 bootstrap push。后续变更遵循目标仓库
自己的 AGENTS、PR 和 CI 规则。没有明确授权时不自动创建公开 release、tag 或 push。

### 11.2 UniLab 侧收口

因为当前 SimToolReal 实现从未进入新的 UniLab main，完成外迁后不需要在 main 再提交
一次删除 PR。可选的 UniLab 后续只包括：

- 在 discussion 或第三方任务文档中链接目标仓库；
- 若发现真正通用且缺失的公共 seam，单独提出最小 contract PR；
- 不在 UniLab support matrix 中把外部任务登记成内置生产 task。

当前 `feat/simtoolreal-manager-based-mujoco` 分支在目标仓库完成验收前保留，不继续
rebase；验收后由维护者决定打历史 tag、保留只读 backup 或删除远程 feature branch。

### 11.3 回退

- 在目标仓库正式切换前，当前 UniLab feature HEAD 是可恢复的语义基线；
- 每个外迁提交必须可独立回退，不修改三个依赖 fork 的历史；
- fork 更新通过新 commit 和 lock bump 前进，不移动已经记录的 SHA；
- 如果依赖组合失败，回退目标仓的 dependency commit/lock，不在 task 层添加 fallback；
- 如果外部 package parity 失败，继续修复外部仓，不把 task 临时合入 UniLab main。

## 12. 最终验收清单

- [x] 目标仓库、distribution 和 import namespace 与本计划一致。
- [x] `unilab.tasks` entry point 在 fresh/spawn process 可发现 `SimToolReal`。
- [x] 根项目直接锁定三个 fork 的完整 commit SHA，不使用 path 或 branch source。
- [x] 根项目显式依赖 `unilab-rl==1.0.0`，SAPG 通过 `uni_rl.env_contract` 接收 env。
- [x] `uv lock --check`、静态检查、普通测试和文档检查通过。
- [x] Kuka、tool pool、DexBench 下载和运行不污染 git 工作树。
- [x] 29/140/162 action/actor/critic contract 与当前语义基线一致。
- [x] success、reward、timeout、partial reset、delay、wrench 和 autoreset 回归通过。
- [x] 12-variant 代表性真实 MuJoCo pool 通过。
- [x] 默认 600-tool pool 在 `1024×6`、至少 2 epochs 下生成有限结果和 checkpoint。
- [x] 异构质量非零 wrench 在真实 MuJoCo action staging 中通过。
- [x] fixed start/goal success/goal advance 和 engine autoreset 各有真实可重复证据。
- [x] checkpoint resume/weights/playback 通过，DexBench resolver/config 回归通过。
- [x] 临时 materialized scene 在 close 后清理，可复用 cache 保留且可显式管理。
- [x] README 和 provenance 只声明实际运行过的依赖、规模、后端和结果。
- [x] 没有把当前 7 个提交、SAPG algorithm package 或 SimToolReal support 条目合入
      UniLab main。

## 13. 参考

- 外部仓分发讨论：<https://github.com/Motphys/UniLab/discussions/1489>
- 目标仓库：<https://github.com/unilabsim/simtoolreal_unilab>
- UniSim fork：<https://github.com/lemon-star608/unisim/tree/feat/simtoolreal-model-variant-contract>
- MuJoCoUni fork：<https://github.com/lemon-star608/mujoco_uni/tree/feat/simtoolreal-minimal>
- RL-Games fork：<https://github.com/lemon-star608/simtoolreal-rl-games>
- 当前 Manager-Based 迁移规范：`docs/superpowers/specs/2026-09-03-simtoolreal-manager-based-migration-design.md`
- 当前审查与修复记录：`docs/2026-09-04-simtoolreal-manager-based-mujoco-review-fix-list.md`
- Isaac 后端与资产调研：`docs/2026-09-07-simtoolreal-manager-based-isaac-backend-asset-alignment.md`
