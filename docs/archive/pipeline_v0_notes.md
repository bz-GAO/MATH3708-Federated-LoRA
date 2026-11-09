# 当前流程说明（2026-11-08）

本说明覆盖旧文档中与此冲突的操作建议。真实模型、真实数据与 GPU 尚未完成验证。

## 已修正
- centralized 使用训练后的全局状态评估和保存；local_only 保存全部客户端 adapter。
- 三种模式先创建同一客户端划分，再决定训练方式；centralized 只合并训练部分。
- Dolly 官方 ID 改为 databricks/databricks-dolly-15k，8 类任务对应默认 8 客户端。
- Dolly 过滤空指令/回答、完全重复的三元组、没有回答预算的样本；记录过滤及回答截断计数。prompt 与 response 分别编码，追加 EOS 后按最大长度截断；截断回答不虚构 EOS。
- Dolly 先按类别固定留出约 5% 最终测试，剩余池在客户端内约 10% 留作验证。比例受整数取整影响；当前不包含语义去重或 AI 质量过滤。
- MASSIVE train/validation/test 保持官方边界，不再将 validation 合入训练。当前官方验证路由要求 domain 划分；其他划分先明确评价路由再扩展。
- 逐轮 history 的旧字段 mean_local_eval_* / global_eval_* 现在均指验证集，evaluation_split 标为 validation；final_test.json 才是训练结束的冻结测试结果。
- 最终分客户端测试使用其训练领域对应的测试样本；混合领域客户端的测试集可能重叠。这是按领域的诊断视角，不能当作互斥客户端样本统计。主线使用 domain 客户端。
- prompt masking 消融仍使用统一的回答部分评价口径。
- upload_bytes 为含每张量 float32 scale 的理想打包载荷估算，未含网络协议开销；download_bytes 单独记录。没有实现真实传输。FP32 到 8/4 bit 理想数值载荷缩减为 4/8 倍。
- 已有输出目录自动创建新的运行子目录，不覆盖旧结果。保存 config、软件版本、划分索引/领域、数据池哈希和过滤统计。
- checkpoint 包含 adaptation_state（包括冻结的 FFA A 等），恢复时先重建相同底座及 LoRA 结构、加载 adaptation_state，再加载 adapter 或指定 client_adapters。此检查点用于评价重建，不支持精确训练续跑；服务器动量、压缩残差和随机数状态尚未保存。

## 多种子
配置预设训练 seeds=[42,43,44]，data.seed=42 固定。scripts/train.py 仍只跑一次。
使用 scripts/run_seeds.py --config configs/a100.yaml --set fed.mode=federated 才执行多次。
每个种子独立初始化与训练，结束后读取 final_test.json；先算每次运行的客户端平均成绩，再对多次成绩求均值与样本标准差。不平均模型权重，不挑最好的一次。

## 训练口径
两套数据是独立实验，每种方法从同一预训练模型重新开始。默认冻结底座，仅训练 LoRA；MASSIVE 额外训练共享分类头。默认全参与、10 轮、每轮本地 1 epoch。每次本地调用重建 AdamW 是明确的当前设定。比较同步频率时必须另控状态重置频率和训练预算。
训练记录每轮 steps/examples_seen/tokens_seen；LM tokens 指有效回答监督 token，分类 tokens 指输入 token，二者不跨任务混比。

## 暂不声称已完成
AI 筛选、语义去重、近重复审计、生成质量人工评价、真实数据收益、GPU 显存/吞吐、方法提升和严格续训均未完成。MASSIVE 真实加载仍需服务器 gate。过滤方法只能用训练/验证信息设计，不能根据测试结果调整。
集中式是参考，不保证为上界。联邦和集中式的差距不足以单独证明客户端漂移。默认各语言样本上限相同，不声称实验已构造低资源客户端。
