> 历史选题讨论，不是当前运行规范。以 SERVER_GUIDE.md 与 pipeline_v0_notes.md 为准。

# 数据集候选（组内讨论稿）

选题是题目 20（Parameter-Efficient FL for LLMs）。数据集要在
"指标好做 / 有故事 / 不太弱智"之间取平衡，按任务形态分两类：

- **生成式**（指令微调）：评 loss / perplexity + 下游 benchmark。LLM 味最正，
  和 FedIT 等文献对齐。
- **判别式**（LLM 当分类器）：评准确率。指标最干脆，跑得最快，但"LLM 味"弱一点。

两种形态各选一个最好：一个当主线，一个当稳健性验证（正好回应"测不同 benchmark"）。

## 候选清单

| # | 数据集 | 形态 | 客户端切法 | 规模 | 优点 | 缺点 |
|---|--------|------|-----------|------|------|------|
| A | **Databricks Dolly-15k** ⭐推荐主线 | 生成式 | 8 个任务类别 = 8 客户端 | 15k 条 | 天然领域列、体量刚好、FedIT 同款玩法、现成 HF 一行加载 | 主指标是 ppl，最好再配个下游 benchmark 更直观 |
| B | **MASSIVE (Amazon)** | 判别式 | 语言 = 客户端（挑 8~13 种） | ~1 万句/语言 | 非 IID 最极端（跨语言）、数据极规整、准确率指标硬、故事新 | 60 类 intent 对 0.5B 模型有难度（有区分度也算优点） |
| C | **Multi-Domain Sentiment (Blitzer)** | 判别式 | 领域 = 客户端（books/dvd/electronics/kitchen） | 2000 条/域 | 领域自适应祖师爷数据集、跑得飞快 | 只有 4 个客户端、故事偏老；适合当快速验证 |
| D | **GSM8K / MATH 按题型切** | 生成式推理 | 题型/难度 = 客户端 | 7.5k(GSM8K) | benchmark 准确率最出彩 | 小模型 + LoRA 提升幅度有风险；eval 要生成+答案解析，工程量最大 |
| E | **中文：COIG/BELLE 按领域 + C-Eval 验证** | 生成式 | 领域 = 客户端 | 自选 | 答辩亲和（中文） | 数据清洗工作量大，不如 A 现成 |

## 推荐组合

**A（Dolly-15k）为主线 + B（MASSIVE）为第二数据集**：

- Dolly 走"联邦指令微调"：按类别切客户端（domain split），主指标
  `mean_local_eval_loss`（每客户端本地测试集 ppl），可选 lm-eval-harness 跑
  ARC-Easy 等小子集作为下游佐证。
- MASSIVE 走"跨语言联邦分类"：换一种形态、换一种指标（准确率），验证结论
  不是 Dolly 特有的——这一步就是报告里"robustness across benchmarks"一节。

## 定稿后要做的

1. 在 `src/data/tasks.py` 加 `_xxx(cfg, tokenizer)` 并注册到 `build_dataset`；
2. `configs/a100.yaml` 改 `data.task`、`data.n_clients`、`data.split.method`；
3. 在 `docs/progress.md` 记一笔。
