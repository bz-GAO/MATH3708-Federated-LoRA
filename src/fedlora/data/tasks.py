"""数据集注册表。返回统一格式：

{
  "task_type": "lm" | "cls",   # 生成式（next-token loss）或判别式（分类头 + 准确率）
  "n_classes": int,            # 仅 cls 任务需要
  "train_examples": [...],     # 待划分到客户端的训练样本
  "train_labels":   [...],     # 每个样本的领域/语言/类别标签（供划分用）
  "eval_examples":  [...],     # 全局测试集
  "eval_labels":    [...],
  "pad_id": int,
}

example 的两种形态：
  lm:  {"input_ids": List[int]}
  cls: {"input_ids": List[int], "cls": int}    # cls 为类别 id

新增数据集：写一个 _xxx(cfg, tokenizer) 函数并在 build_dataset 里注册即可。
"""
import numpy as np


def build_dataset(cfg, tokenizer=None):
    task = cfg["task"]
    if task == "mock":
        return _mock(cfg)
    if task == "mock_cls":
        return _mock_cls(cfg)
    if task == "dolly":
        return _dolly(cfg, tokenizer)
    if task == "massive":
        return _massive(cfg, tokenizer)
    raise ValueError(f"未知数据集 {task!r}：在 src/fedlora/data/tasks.py 里注册，或修改 config 的 data.task")


def _mock(cfg):
    """离线合成数据（生成式）：带领域结构的 token 序列 + 伪领域标签，不联网。

    每个伪领域偏好自己的一段 token（70% 概率抽偏好段，30% 均匀随机），
    因此"见过该领域数据的模型在其本地测试集上 loss 会下降"——冒烟才能
    验证学习是否真的发生，而不只是流水线不报错。
    """
    rng = np.random.default_rng(cfg.get("seed", 0))
    vocab = int(cfg.get("vocab_size", 256))
    pad_id = 0  # 生成 token 时避开 0/1/2（pad/bos/eos）
    seq_len = cfg.get("seq_len", 32)
    n_dom = int(cfg.get("n_pseudo_domains", 2))
    seg = 10  # 每个领域的偏好 token 段宽度
    if 3 + n_dom * seg >= vocab:
        raise ValueError(f"vocab_size={vocab} 太小，装不下 {n_dom} 个领域各 {seg} 个偏好 token")

    def gen(n):
        dom = rng.integers(0, n_dom, size=n)
        examples, labels = [], []
        for d in dom:
            pref = np.arange(3 + d * seg, 3 + (d + 1) * seg)
            biased = rng.choice(pref, size=seq_len)
            uniform = rng.integers(3, vocab, size=seq_len)
            ids = np.where(rng.random(seq_len) < 0.7, biased, uniform)
            examples.append({"input_ids": ids.tolist()})
            labels.append(f"domain{d}")
        return examples, labels

    train_x, train_y = gen(cfg.get("n_train", 64))
    eval_x, eval_y = gen(cfg.get("n_eval", 16))
    return {"task_type": "lm",
            "train_examples": train_x, "train_labels": train_y,
            "eval_examples": eval_x, "eval_labels": eval_y, "pad_id": pad_id}


def _mock_cls(cfg):
    """离线合成数据（判别式）：类别由该样本主要出现的 token 段决定，可学、不联网。"""
    rng = np.random.default_rng(cfg.get("seed", 0))
    vocab = int(cfg.get("vocab_size", 256))
    pad_id = 0
    seq_len = cfg.get("seq_len", 32)
    n_cls = int(cfg.get("n_classes", 2))
    seg = 10
    if 3 + n_cls * seg >= vocab:
        raise ValueError(f"vocab_size={vocab} 太小，装不下 {n_cls} 个类别各 {seg} 个偏好 token")

    def gen(n):
        examples, labels = [], []
        for d in rng.integers(0, n_cls, size=n):
            d = int(d)
            pref = np.arange(3 + d * seg, 3 + (d + 1) * seg)
            biased = rng.choice(pref, size=seq_len)
            uniform = rng.integers(3, vocab, size=seq_len)
            ids = np.where(rng.random(seq_len) < 0.7, biased, uniform)
            examples.append({"input_ids": ids.tolist(), "cls": d})
            labels.append(f"domain{d}")
        return examples, labels

    train_x, train_y = gen(cfg.get("n_train", 64))
    eval_x, eval_y = gen(cfg.get("n_eval", 16))
    return {"task_type": "cls", "n_classes": n_cls,
            "train_examples": train_x, "train_labels": train_y,
            "eval_examples": eval_x, "eval_labels": eval_y, "pad_id": pad_id}


def _dolly(cfg, tokenizer):
    """Databricks Dolly-15k（生成式主线）：指令微调，category 列天然构成 8 个任务类别。

    配方改进 data.mask_prompt（默认开）：只对回答部分算 loss——prompt 部分的
    label 置 -100，模型不为"学会生成问题"付出容量。批处理端按 prompt_len 屏蔽。
    首次运行会联网下载数据（国内记得 export HF_ENDPOINT=https://hf-mirror.com）。
    """
    if tokenizer is None:
        raise ValueError("dolly 需要模型自带的 tokenizer，不能用 tiny_random 冒烟配置")
    from datasets import load_dataset

    mask_prompt = cfg.get("mask_prompt", True)
    ds = load_dataset("databricks/databricks-dolly-15k", split="train").shuffle(seed=cfg.get("seed", 42))
    max_len = cfg.get("max_len", 512)
    examples, labels = [], []
    counts = {"raw": len(ds), "empty": 0, "duplicate": 0, "no_response": 0, "response_truncated": 0}
    seen = set()
    for ex in ds:
        instruction = ex["instruction"].strip()
        response = ex["response"].strip()
        context = (ex.get("context") or "").strip()
        key = (instruction, context, response)
        if not instruction or not response:
            counts["empty"] += 1
            continue
        if key in seen:
            counts["duplicate"] += 1
            continue
        seen.add(key)
        prompt = instruction + ("\n\n" + context if context else "")
        prompt_text = f"### Instruction:\n{prompt}\n\n### Response:\n"
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        response_ids = tokenizer(response, add_special_tokens=False)["input_ids"]
        if not response_ids or len(prompt_ids) >= max_len:
            counts["no_response"] += 1
            continue
        if tokenizer.eos_token_id is not None:
            response_ids.append(tokenizer.eos_token_id)
        if len(prompt_ids) + len(response_ids) > max_len:
            counts["response_truncated"] += 1
        ids = (prompt_ids + response_ids)[:max_len]
        examples.append({"input_ids": ids, "prompt_len": len(prompt_ids) if mask_prompt else 0, "response_start": len(prompt_ids)})
        labels.append(ex["category"])
    # Stratified frozen test split. Client validation is reserved separately by the loop.
    rng = np.random.default_rng(cfg.get("seed", 42))
    test_idx = set()
    for label in sorted(set(labels)):
        indices = [i for i, x in enumerate(labels) if x == label]
        rng.shuffle(indices)
        n = min(len(indices)-1, max(1, int(len(indices)*cfg.get("eval_fraction", .05))))
        test_idx.update(indices[:n])
    counts["retained"] = len(examples)
    return {"task_type": "lm",
            "train_examples": [x for i,x in enumerate(examples) if i not in test_idx],
            "train_labels": [x for i,x in enumerate(labels) if i not in test_idx],
            "eval_examples": [x for i,x in enumerate(examples) if i in test_idx],
            "eval_labels": [x for i,x in enumerate(labels) if i in test_idx],
            "filter_stats": counts, "pad_id": tokenizer.pad_token_id}


def _massive(cfg, tokenizer):
    """Amazon MASSIVE（判别式第二数据集）：51 语言 × 60 个语音助手意图。

    每种语言 = 一个客户端（语言是最极端也最真实的 non-IID）；意图标签空间
    全局共享，所以各客户端的分类头可以直接联邦平均。
    注意：整包约 1M 条（首次下载较大），用 max_per_locale 控制每客户端规模；
    全局测试集用 MASSIVE 自带的 test split。
    """
    if tokenizer is None:
        raise ValueError("massive 需要模型自带的 tokenizer，不能用 tiny_random 冒烟配置")
    from datasets import load_dataset

    languages = cfg.get("languages")
    if not languages:
        raise ValueError("massive 需要在 config 里给 data.languages，如 [en-US, zh-CN, fr-FR]")
    langs = set(languages)
    try:
        ds = load_dataset("AmazonScience/massive")
    except Exception:  # datasets 5.x 不再支持脚本数据集时，回退到 Hub 的 parquet 导出
        ds = load_dataset("AmazonScience/massive", revision="refs/convert/parquet")

    buckets = {lang: [] for lang in languages}
    for split in ("train",):
        for ex in ds[split]:
            if ex["locale"] in langs:
                buckets[ex["locale"]].append(ex)
    test_pool = [ex for ex in ds["test"] if ex["locale"] in langs]

    rng = np.random.default_rng(cfg.get("seed", 42))
    max_len = cfg.get("max_len", 64)
    examples, labels = [], []
    for lang in languages:
        pool = buckets[lang]
        rng.shuffle(pool)
        for ex in pool[: cfg.get("max_per_locale", 4000)]:
            ids = tokenizer(ex["utt"], truncation=True, max_length=max_len)["input_ids"]
            examples.append({"input_ids": ids, "cls": int(ex["intent"])})
            labels.append(lang)

    rng.shuffle(test_pool)
    eval_examples, eval_labels = [], []
    for ex in test_pool[: cfg.get("max_eval", 3000)]:
        ids = tokenizer(ex["utt"], truncation=True, max_length=max_len)["input_ids"]
        eval_examples.append({"input_ids": ids, "cls": int(ex["intent"])})
        eval_labels.append(ex["locale"])

    validation = [ex for ex in ds["validation"] if ex["locale"] in langs]
    val_examples = [{"input_ids": tokenizer(ex["utt"], truncation=True, max_length=max_len)["input_ids"],
                     "cls": int(ex["intent"])} for ex in validation]
    return {"validation_examples": val_examples,
            "validation_labels": [ex["locale"] for ex in validation],
            "task_type": "cls", "n_classes": 60,
            "train_examples": examples, "train_labels": labels,
            "eval_examples": eval_examples, "eval_labels": eval_labels,
            "pad_id": tokenizer.pad_token_id}
