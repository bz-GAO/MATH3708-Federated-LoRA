# 服务器操作指南

更新：2026-11-16。协议以 [plan_v1.md](plan_v1.md) 和根目录 [plan_v1.pdf](../plan_v1.pdf) 为准。

## 环境和本地路径

使用项目 `.venv/bin/python`（Python 3.11.15）；启动脚本清除 PYTHONPATH/PYTHONHOME 并禁用 user site-packages。无需 activate。`requirements.txt` 是通用最低依赖，`requirements-server-lock.txt` 是本服务器实测锁文件。

已有环境不要覆盖。新环境可这样建立：

```bash
unset PYTHONPATH PYTHONHOME
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-server-lock.txt -e .
```

本机 `.env` 遵循工作区 AGENTS.md，不进 Git。真实配置通过 `${变量}` 引用路径，缺失时直接报错；请设置 PRETRAINED_MODEL_DIR、MODEL_SAVE_ROOT、PROJECT_DATA_ROOT、HF_HOME、HF_DATASETS_CACHE。模型文件与下载清单的 revision/哈希绑定，加载不联网。

- data/raw：官方原始材料，保留原始发布包。
- data/processed：冻结的编码数据及规则处理报告。
- data/manifests：下载/校验清单和生成评价样本。
- outputs/checkpoints：远程检查点根的便捷链接；实际保存位置由 checkpoint_dir 决定。
- outputs/各 run_id：配置、源码差异、版本、数据划分、运行清单与指标。run_manifest.json 指向真实权重位置。

本轮未增加训练依赖。排版/绘图依赖仍使用隔离工具环境。

## 已做检查和边界

53 项离线测试通过（13.61s）；涵盖梯度累积尾组、有效 token 归一化、完整轮次恢复、生成边界、评分导入及 gate 限制。带 dropout、服务器动量和上传压缩的合成实验，恢复与连续运行的参数逐位一致。

真实模型两任务各做一次隔离 CPU FP32 更新：有限 loss、LoRA 与分类头更新通过，未初始化 CUDA。模型参数及优化器保持 FP32；正式 GPU 前向使用 BF16 autocast。后续已完成两任务联邦/集中式小预算 GPU gate、8 条短生成和真实 CUDA 恢复对照，全部退出释放 GPU；详细报告见 outputs/gates/gpu_usability/usability_report.json。正式预算下的显存、吞吐或实验收益仍未验证。

```bash
bash scripts/server.sh check
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 bash scripts/server.sh test
bash scripts/server.sh --dry-run gate dolly
```

check 只读包元数据与 nvidia-smi。test/smoke 隐藏 GPU 并启用 Hub 离线模式；线程限制仅用于 CPU 检查。

## 离线数据准备

数据已下载并完成第一版规则处理，不需要重复执行。需要重建时：

```bash
bash scripts/server.sh prepare dolly
bash scripts/server.sh prepare massive
```

prepare 隐藏 GPU，只加载本地 tokenizer，不加载模型权重。产物存在默认拒绝覆盖；仅在明确重建冻结数据时加 `--force`。数据或分词设置变化后需重建，训练入口检查配置签名、来源与内容校验。

Dolly 使用官方聊天模板、回答监督，完整序列上限 2,048；先固定 90/10，再将开发池按 90/10 划分，之后各池独立筛长，不截断回答。当前 train/val/test 为 12,127/1,343/1,491，去重 15、过长 35。

MASSIVE 直接读官方 1.1 JSONL；按英/中/法/日组织客户端，固定排序后的 60 类意图编号，保留官方划分。只在训练池去重、按每语言 4,000 封顶；当前 train/val/test 为 16,000/8,132/11,896，无过长样本。未做 LLM 语义审核，报告明确记录为 false。

## 空闲 GPU 的短程检查

Dolly 默认 GPU 0，MASSIVE 默认 GPU 1，可在 .env 覆盖，只是预设。先确认空闲，不自动选卡或抢占。

```bash
bash scripts/server.sh gate dolly
bash scripts/server.sh gate massive
bash scripts/server.sh gate dolly --set fed.mode=centralized
bash scripts/server.sh gate massive --set fed.mode=centralized
```

gate 默认每端训练最多 4 条、验证/测试各 2 条、一轮，独立输出到 outputs/gates 并记录 gate_only；不改冻结数据或正式训练预算。可用 --train-per-client / --eval-per-client 显式调整。它用于核对数值、参数更新和资源，不能放进主表。显存/吞吐应结合实际进程监控记录，不能从 CPU 检查推断。

## 主线训练与评价

完成 GPU gate、确认预算后再执行，默认前台：

```bash
bash scripts/server.sh evaluate massive --untrained
bash scripts/server.sh train massive
bash scripts/server.sh train massive --set fed.mode=centralized output_dir=outputs/massive_centralized
bash scripts/server.sh train dolly
bash scripts/server.sh train dolly --set fed.mode=centralized output_dir=outputs/dolly_centralized
```

Dolly 为 micro-batch 4、累积 4、lr 5e-5；MASSIVE 为 batch 32、累积 1、lr 1e-4。FedAvg、全参与、每端每轮一遍、暂定十轮。集中式每轮也访问合并训练池一遍，所有方法复用相同数据种子和验证/测试材料。`seeds TASK` 在预算锁定后运行 42/43/44。

未微调分类头是随机起点，不能解释为底座原生意图能力。history 是验证成绩；final_test.json 是完整测试，含逐端指标和分类宏平均。训练量、监督目标数、更新步数、时间、上下行载荷分别记录。通信是定义协议下的张量/编码数据估算，排除传输报头；底座获取/分发单列，不预设联邦必然更省。

## 检查点与恢复

初始化、每完整轮次及 final 均保存，默认先全留。run_manifest.json 给出 checkpoint_dir；latest.json 和每份 .complete.json 记录完整文件及哈希。临时文件不算恢复点。检查点只含适配参数及恢复状态，不重复保存冻结底座。

```bash
bash scripts/server.sh train dolly --resume /absolute/path/to/adapter_round0.pt
```

恢复需使用相同任务、种子、配置及原先 --set 参数；只允许调整总轮数和存储入口。恢复继续使用原日志目录、权重目录，回滚到检查点内已提交的历史。保存全局/本地状态、下一轮、Python/NumPy/Torch/CUDA 随机状态、客户端抽样状态、累计预算及策略/压缩器状态。每次本地调用重建 AdamW，因此轮次边界无需承接本地动量。轮中任意 batch 续训未实现。

## Dolly 生成和质量评分

空闲 GPU 上显式执行：

```bash
bash scripts/server.sh evaluate dolly --untrained --generate --set output_dir=outputs/dolly_baseline_eval
bash scripts/server.sh evaluate dolly --checkpoint /absolute/path/to/adapter_final.pt --generate --set output_dir=outputs/dolly_trained_eval
```

每任务冻结 30 条，共 240 条；greedy、最多 512 个新 token，记录未自然结束输出。输入只有官方模板中的问题/上下文，参考答案仅供后续评审。样本清单默认写入 data/manifests，后续方法复用，不根据结果挑题。

```bash
.venv/bin/python scripts/judge_answers.py prepare --runs baseline=outputs/dolly_baseline_eval/generations.json federated=outputs/dolly_trained_eval/generations.json --output outputs/judge_v1
.venv/bin/python scripts/judge_answers.py summarize --mapping outputs/judge_v1/private_mapping.json --scores /path/to/judge_scores.json --judge-model ACTUAL_MODEL --output outputs/judge_v1/quality.json
```

把 judge_input.json 提供给统一较强评审模型，private_mapping.json 留在本地；脚本不主动调用服务。返回 JSON 列表，每条含 blind_id、instruction_following、correctness_faithfulness、completeness_clarity 三个整数 0–2。导入拒绝缺漏、重复或越界分数，记录实际评审模型；抽查少量案例。尚未执行真实评分。

## 结果图与 PDF

分类通信曲线从验证历史生成，最终测试另存表；不混用。脚本保留 CSV、PNG、SVG 和绘图脚本。绘图/排版隔离运行：

```bash
uv run --no-project --isolated --python .venv/bin/python --with matplotlib python scripts/plot_results.py --runs federated=outputs/massive centralized=outputs/massive_centralized --output outputs/figures/main_v1
uv run --no-project --isolated --python .venv/bin/python --with reportlab python scripts/export_plan_pdf.py
```

输出目录已存在时绘图拒绝覆盖。训练输出非空时会另建 run 子目录，实际路径以终端和 run_manifest.json 为准。plan_v1.pdf 保留在项目根目录，源稿为 docs/plan_v1.md；重导后需渲染检查。旧方案在 docs/archive。
