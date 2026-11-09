# MATH3708-Federated-LoRA

MATH 3708 Big Data Analytics 课程项目 #20：在任务/语言异质的客户端上，研究联邦 LoRA 相比本地独训和集中式参考的效果与通信代价。

## 从这里开始

- [阶段方案 PDF](pipeline_v0.pdf)：训练数据、训练方法、评价和消融。
- [服务器交接指南](docs/SERVER_GUIDE.md)：安装、验证、启动实验和结果管理。
- [当前实现说明](docs/pipeline_v0_notes.md)：划分、指标和检查点的精确定义。
- [给下一位协作者的交接](docs/HANDOFF.md)：已完成、待完成和执行边界。

## 当前状态

38 项离线测试通过，多种子入口已用微型模型验证。真实 Qwen、数据集加载、Linux/CUDA 路径、耗时和训练收益尚未验证。服务器先跑检查，再启动完整实验。

模型为 Qwen2.5-0.5B base，冻结底座、训练 LoRA。Dolly 指令 SFT（8 类任务/客户端）与 MASSIVE 分类（10 语言/客户端、60 类意图）是独立实验，不串行微调。

| 模式 | 训练方式 |
|---|---|
| local_only | 每客户端仅训练自己的 adapter |
| federated | 本地训练后按样本量平均可训练参数 |
| centralized | 合并相同训练样本训练一个 adapter，作为参考 |

训练数据划分固定，多种子只改变训练随机性。逐轮 history 是验证成绩，最终成绩在 `final_test.json`；多种子 `summary.json` 汇总最终成绩的均值与样本标准差。

## 离线验证

安装依赖后，在项目根目录执行：

```bash
python -m pytest -q
python scripts/train.py --config configs/smoke.yaml
```

上述运行不下载模型/数据，使用随机微型模型和合成数据。正式实验入口及 GPU 安装说明见服务器指南。

## 文件与结果

`src/fedlora/` 是实现；`configs/` 是配置；`tests/` 是测试；`scripts/` 是运行入口；`docs/` 是交接和研究说明。

源码、配置、测试、说明及 PDF 入库。`outputs/`、`data/`、`hf_cache/`、虚拟环境及凭据不入库。每个实验使用独立输出目录；GitHub 不替代训练结果备份。

FedAvgM、FedProx、FFA-LoRA、DoRA 和上传量化已有入口，但不意味着已验证收益或必须全部实验。先完成三模式对照，再选一个扩展。当前上传字节为理论编码估算，非真实网络测量；集中式不保证为上界。
