# MATH3708-Federated-LoRA

课程 Topic 20：研究任务/语言异质客户端上的联邦 LoRA，比较回答质量、分类准确率与通信成本。

## 当前执行依据

- [新版计划 PDF](plan_v1.pdf)：开始真实实验前的完整执行计划。
- [计划源稿](docs/plan_v1.md)：默认参数、实施缺口、运行顺序与交付要求。
- [服务器操作](docs/SERVER_GUIDE.md)：本机环境、入口和复验方式。
- [数据分布](docs/dataset_distribution.md)：公开数量、四语言选择及图表来源。
- [交接状态](docs/HANDOFF.md)：当前已完成与下一个动作。

## 当前状态

独立 `.venv` 已建立；已有 38 项离线测试及 CPU 微型模型冒烟通过。数据/模型存储目录与本地链接已准备。没有启动真实 GPU 训练，真实数据加载及训练收益尚未验证。

**计划已整理，代码尚未完整同步。** 新计划主模型是 Qwen2-0.5B-Instruct；Dolly 八任务客户端，MASSIVE 英/中/法/日四语言客户端。现有 YAML 已同步四语言，其余如底座、长度、学习率和梯度累积等仍需按计划实施，不能直接用旧配方跑新版主表。

主表是未微调底座、联邦 LoRA 与集中式 LoRA；本地独训作为后续消融。两任务独立运行。质量和成本按实际结果分别呈现，不预设联邦全面胜出。

## 本机检查

本机 `.env` 已按工作区 `AGENTS.md` 配置，不入库。换机器时以 `.env.example` 为样板填写本地存储位置。

```bash
bash scripts/server.sh check
bash scripts/server.sh test
bash scripts/server.sh smoke
bash scripts/server.sh --dry-run train dolly
```

入口固定使用项目 `.venv/bin/python`，可用 `PYTHON` 显式选择其他独立解释器。test/smoke 隐藏 GPU、禁用 Hub 联网；train/seeds 是真实运行入口，仅在实现同步和资源检查通过后使用。

## 依赖与文件

- `requirements.txt`：通用最低依赖，与项目元数据对应。
- `requirements-server-lock.txt`：本服务器通过离线验证的完整依赖快照，重建本机环境优先使用。
- `src/`、`configs/`、`scripts/`、`tests/`：实现、配置、入口与验证。
- `docs/figures/`、`docs/data_statistics/`：最终 PDF 所用图表和来源材料。
- `docs/archive/`：旧方案、候选讨论和历史环境，只供参考。

运行数据、权重、日志、虚拟环境和机器配置不入库；它们通过运行清单关联。新版 PDF 的重绘方法见服务器指南。
