# MATH3708-Federated-LoRA

课程 Topic 20：研究任务/语言异质客户端上的联邦 LoRA，比较回答质量、分类准确率与通信成本。

## 当前执行依据

- [开题报告 PDF](proposal.pdf) · [Markdown 源稿](docs/proposal.md)
- [新版计划 PDF](plan_v1.pdf)：开始真实实验前的完整执行计划。
- [计划源稿](docs/plan_v1.md)：默认参数、实施缺口、运行顺序与交付要求。
- [服务器操作](docs/SERVER_GUIDE.md)：本机环境、入口和复验方式。
- [数据分布](docs/dataset_distribution.md)：公开数量、四语言选择及图表来源。
- [交接状态](docs/HANDOFF.md)：当前已完成与下一个动作。

## 当前状态

独立 `.venv` 已建立；53 项离线测试通过，包含梯度累积与精确轮次恢复。主模型、Dolly、MASSIVE 1.1 已下载，规则筛选及真实模型两任务 CPU 单步检查通过。真实 GPU 已完成两任务 BF16 联邦/集中式小预算 gate、少量生成及 CUDA 轮次恢复对照；正式预算下的显存/吞吐与实验收益仍待验证。最新报告入口见交接状态。

**代码和配置已对齐 plan_v1。** 主模型为 Qwen2-0.5B-Instruct；Dolly 八任务客户端，MASSIVE 英/中/法/日四语言客户端。支持离线数据准备、未微调/检查点评价、联邦/集中式训练、独立检查点根和完整轮次恢复。生成与匿名评分材料入口已提供，实际 LLM 审核/评分尚未执行。

主表是未微调底座、联邦 LoRA 与集中式 LoRA；本地独训作为后续消融。两任务独立运行。质量和成本按实际结果分别呈现，不预设联邦全面胜出。

## 本机检查

本机 `.env` 已按工作区 `AGENTS.md` 配置，不入库。换机器时以 `.env.example` 为样板填写本地存储位置。

```bash
bash scripts/server.sh check
bash scripts/server.sh test
bash scripts/server.sh smoke
bash scripts/server.sh --dry-run gate dolly
```

入口固定使用项目 `.venv/bin/python`，可用 `PYTHON` 显式选择其他独立解释器。test/smoke 隐藏 GPU、禁用 Hub 联网；prepare 是不加载权重的 CPU 数据准备；gate/evaluate/train/seeds 是真实模型入口，仅在资源检查通过后使用。

## 依赖与文件

- `requirements.txt`：通用最低依赖，与项目元数据对应。
- `requirements-server-lock.txt`：本服务器通过离线验证的完整依赖快照，重建本机环境优先使用。
- `src/`、`configs/`、`scripts/`、`tests/`：实现、配置、入口与验证。
- `docs/figures/`、`docs/data_statistics/`：最终 PDF 所用图表和来源材料。
- `docs/archive/`：旧方案、候选讨论和历史环境，只供参考。

运行数据、权重、日志、虚拟环境和机器配置不入库；它们通过运行清单关联。新版 PDF 的重绘方法见服务器指南。
