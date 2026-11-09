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
- 服务器流程就绪：clone → cu121 torch → HF_ENDPOINT 镜像 → configs/a100.yaml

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
