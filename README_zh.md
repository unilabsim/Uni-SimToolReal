# Uni-SimToolReal

[English](README.md)

| <img src="docs/demos/demo-1.gif" alt="SimToolReal demonstration" width="360"> | <img src="docs/demos/demo-2.gif" alt="SimToolReal demonstration" width="360"> |
| --- | --- |
| <img src="docs/demos/demo-3.gif" alt="SimToolReal demonstration" width="360"> | <img src="docs/demos/demo-4.gif" alt="SimToolReal demonstration" width="360"> |

Uni-SimToolReal 使用 RL-Games SAPG 训练 KUKA iiwa14 机械臂和 SHARPA 灵巧手。教师策略在 UniLab TorchEnv 和 UniSim MJWarp 上训练，随后可在 DexToolBench 随仓库提供的 24 个 MuJoCo 场景中评估。

## 训练配置

固定任务 `simtoolreal/mjwarp` 使用 FP32 精度的 E 方案。24,576 个逻辑环境映射到 1,200 个工具，按碰撞几何分组仿真，并按原顺序交给 SAPG 的 6 个探索块。求解器使用 48 条边的 EPA 工作区，每次物理调用都检查溢出。各项容量和更新流程见[架构](docs/architecture.md)。

## 环境要求

- Linux x86_64、[uv](https://docs.astral.sh/uv/) 和驱动支持 CUDA 13.0 的 NVIDIA GPU
- 单卡需容纳整个训练批次。在 48 GiB 显卡上，训练进程实测占用约 30 GiB 显存。24 GiB 显卡无法容纳该配置。
- 依赖和工作文件约需 20 GB 可用磁盘，另需为检查点和日志预留空间

## 快速开始

```bash
uv sync --locked
uv run simtoolreal-train
```

首次启动会编译 GPU 内核。每次运行都会在临时目录中构建工具场景。控制台会打印 `logs/rlgames_sapg/SimToolReal/` 下的运行目录，其中包含 `run_config.json`、逐轮记录 `history.jsonl` 和 `summaries/` 中的 TensorBoard 事件。

```bash
uv run tensorboard --logdir logs/rlgames_sapg/SimToolReal --host 127.0.0.1
```

## 检查点与回放

每 100 轮及训练正常结束时，程序会写入 `last/model.pth`。从第 100 轮开始，回合平均奖励创新高时还会写入 `best/model.pth`。只有 `last` 包含续训所需的优化器、仿真、循环网络和随机数状态。请使用可信的本地检查点。

将 `RUN` 设为训练时打印的运行目录名。下面两条命令可分别用于在新目录中续训，或在 `eval_*` 目录中录制策略视频。

```bash
RUN='replace-with-run-name'
uv run simtoolreal-train algo.load_run="$RUN" algo.checkpoint_load_mode=resume
uv run simtoolreal-play --checkpoint-file "logs/rlgames_sapg/SimToolReal/$RUN/last/model.pth" training.play_render_mode=record
```

如果只想加载模型权重和归一化统计量并从头开始训练，可使用 `algo.checkpoint_load_mode=weights`。如需选取最佳权重，可加上 `algo.checkpoint=best/model.pth`。

## DexToolBench

可用零动作打开 Viser 交互界面，也可指定运行目录和 `last` 或 `best` 进行确定性策略评估。两种方式都在 GPU 上仿真，直接加载选定的静态场景。

```bash
uv run simtoolreal-dextoolbench-interactive
uv run simtoolreal-dextoolbench-interactive --run "logs/rlgames_sapg/SimToolReal/$RUN" --checkpoint last
```

任务列表和策略控制说明见 [DexToolBench MuJoCo 评估](docs/dextoolbench-mujoco.md)。

## 验证

```bash
make check
make test
uv run simtoolreal-assets
```

[验证说明](docs/verification.md)覆盖 GPU 测试、检查点验收和训练吞吐测量。
