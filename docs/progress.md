# 项目进展

## 2026-10-24

- 确定选题：题目 20 —— Parameter-Efficient Federated Learning for LLMs (LoRA)
- **选型定稿**：模型 Qwen2.5-0.5B（base）；数据集 Dolly-15k（生成式主线）+ MASSIVE（判别式）
- 搭好代码骨架：自写 FedAvg + config 驱动 + 离线冒烟测试
- 实现 MASSIVE 适配器（语言=客户端，LLM+分类头，头随 LoRA 一起联邦平均）
  —— ⚠️ 需要在服务器首次跑通验证（HF 数据集格式，本地未联网验证）
- 实现联邦策略扩展点 + 内置 FedProx（Li et al. 2020）作为第一个"复现论文"示例
- 配方改进：prompt masking（只对回答算 loss，`data.mask_prompt` 开关，可消融）
- 算法层：服务器聚合改 delta 语义（`server_update`），实现 FedAvgM 服务器动量
- 通信层：实现上传量化 int8/int4 + 误差反馈（`fed.upload_bits`），history 记录 `upload_bytes`
- PEFT 层：实现 FFA-LoRA（`model.lora.ffa`，冻结 A）；DoRA 开关（`use_dora`）
- 重构等价性验证：delta 化改造后冒烟 loss 轨迹与改造前逐位一致
- 写 docs/SERVER_GUIDE.md：给服务器 LLM 助手的自包含接手指南（状态清单/首跑 gate/实验计划/决策树）
- 本地（无 GPU）验证：pytest 33 项全绿（生成式/判别式/三模式/策略/压缩/批处理），冒烟 loss 下降
- 当时拟定的服务器流程：clone → CUDA torch → 可选镜像 → configs/a100.yaml；当前操作以 SERVER_GUIDE 为准。

## 待定事项

- [ ] 服务器首跑：`configs/a100.yaml` 冒烟 1 轮，确认模型/数据下载与显存占用
- [ ] 服务器首跑：`configs/a100_massive.yaml` 验证 MASSIVE 数据集加载
- [ ] 下游 benchmark 接入（如 lm-eval-harness，可选）

## 实验计划

- [ ] 主表：federated vs local_only vs centralized（`--set fed.mode=...` 三连）
- [ ] 非 IID 扫描：`--set data.split.alpha=...`（0.1/0.5/1/10/100）或 domain 划分
- [ ] 通信量对比表：LoRA 参数量 vs 全模型参数量（一张表 + 一段文字）
- [ ] 可选：参与率扫描、LoRA rank 扫描、客户端数扫描

## 流水账

（每次跑完实验在这里记：日期 / 配置 / 结果一句话 / 结论）

## 2026-11-09 仓库与服务器交接

- 修订 README、SERVER_GUIDE、HANDOFF 和研究动机，统一当前实现口径。
- pipeline_v0.pdf 移入项目根目录，与代码一起版本管理。
- 当前离线测试 38 项通过；多种子入口已验证；真实 GPU 和数据路径待验证。
- 仓库：bz-GAO/MATH3708-Federated-LoRA（私有）。

## 2026-11-09 本服务器配置准备

- 工作目录 `/root/gaozhiqiao/MATH3708`；Python 3.11.15；磁盘可用约 978 GiB（检查时快照）。
- 8 张 A100 80GB 均在用，每卡已用约 63–68 GiB；未启动 GPU 任务。
- 增加 `.env.example` 与 `scripts/server.sh`，预设 Dolly GPU 0、MASSIVE GPU 1，可覆盖；单进程单卡，无多卡训练或自动抢占。
- 复用既有 YAML 和 `--set`，模型大小、LoRA、batch、轮次、数据划分与评估协议数值均未改变。模型升级和预算调整留待真实 gate 后决定。
- 缓存按上级目录规范分配；无模型/数据下载。入口全程前台运行。
- 当前环境缺 peft/datasets/pytest，存在跨项目 Python 包路径；尚未建立独立环境，历史 38 项通过不能作为本服务器结果。
- 本次验证：`bash -n scripts/server.sh`、四类命令 dry-run、临时假解释器的参数/设备/离线环境传递检查、三份 YAML 解析值与 HEAD 等价检查、`git diff --check` 均通过。只读 `check` 因上述缺依赖返回 1；实际执行 `server.sh test` 报 `No module named pytest`，完整测试未能运行。

## 2026-11-09 独立 Python 环境对齐

- 已建立项目 `.venv`，Python 3.11.15，不继承其他环境的 site-packages。未修改共享 conda 环境；只借用其 Python 3.11 解释器创建 venv。
- 固定主要依赖到 `requirements-server.txt`，完整安装版本快照为 `requirements-server-lock.txt`；项目以 editable 方式安装。
- 启动入口固定使用 `.venv/bin/python`，缺失时报错，不再回退到 shell Python；保留显式 `PYTHON` 覆盖以支持其他独立环境。禁用 user site-packages，并清除 PYTHONPATH/PYTHONHOME。
- 实测核心包全部从本项目 `.venv` 导入；`pip check` 无冲突；`server.sh check` 无缺包；**38 项测试通过，耗时 12.82s**；CPU 微型模型 4 轮冒烟完成。
- CPU 验证使用 `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`，未改实验配置。环境检查确认 CUDA 未初始化；未启动 GPU 任务、未下载真实模型/数据。
- 环境快照：`outputs/environment/server-python.json`；冒烟结果：`outputs/gates/server_env_offline/`。真实模型、数据加载和 GPU 训练仍待验证。

## 2026-11-09 新版执行计划与目录整理

- 将逐项讨论收敛为 docs/plan_v1.md，并导出项目根目录 plan_v1.pdf；明确已完成、待实现及首跑校准项。
- 按工作区 AGENTS.md 准备项目专属远程模型/数据目录，建立本地 data/raw、data/processed、data/manifests、outputs/checkpoints 链接；机器路径仅保存到忽略的 .env。
- 当前训练代码尚未接入独立检查点根及完整恢复；目录准备不代表功能已经实现。
- 依赖保留 requirements.txt（通用最低约束）与 requirements-server-lock.txt（本机完整版本快照）；移除重复的 requirements-server.txt。历史进度中的同名文件记录只表示当时状态。
- 原方案、早期数据候选、旧实现说明和 Windows 环境快照移至 docs/archive；冗长讨论稿及十语言候选中间图移除。
- 保留当前分布图 PNG/SVG、统计 CSV/JSON、绘图脚本、PDF 源稿与导出脚本。尚未提交或推送。
- 整理后复验：38 项离线测试通过（6.86s），pip check 无冲突；PDF 已完成中文/英文参数混排检查。
