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


def _read_jsonl(path):
    import json
    from pathlib import Path
    with Path(path).open(encoding="utf-8") as f:
        # Broken JSON is a source-file error; don't conceal partial/corrupt downloads.
        return [json.loads(line) for line in f if line.strip()]


def _encode_dolly(ex, tokenizer, max_len, mask_prompt):
    user = ex["instruction"] + ("\n\n" + ex["context"] if ex["context"] else "")
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}, {"role": "assistant", "content": ex["response"]}],
        tokenize=True, add_generation_prompt=False)
    if full[:len(prompt)] != prompt:
        raise RuntimeError("Chat template does not have a stable assistant supervision boundary")
    if len(full) > max_len:
        return None
    if len(full) <= len(prompt):
        raise ValueError("Empty assistant token sequence")
    return {"id": ex["id"], "input_ids": full,
            "prompt_len": len(prompt) if mask_prompt else 0,
            "response_start": len(prompt), "prompt_ids": prompt,
            "instruction": ex["instruction"], "context": ex["context"],
            "reference": ex["response"], "category": ex["category"]}


def _dolly(cfg, tokenizer):
    """Frozen 90/10, then 90/10 partitions, followed by independent length filtering."""
    if tokenizer is None or not getattr(tokenizer, "apply_chat_template", None):
        raise ValueError("Dolly requires an Instruct tokenizer with an official chat template")
    if cfg.get("source"):
        rows = _read_jsonl(cfg["source"])
    else:
        from datasets import load_dataset
        rows = list(load_dataset("databricks/databricks-dolly-15k",
                                 revision=cfg.get("revision"), split="train"))
    counts = {"raw": len(rows), "empty": 0, "duplicate": 0, "invalid": 0,
              "too_long": 0, "no_response": 0}
    clean, seen = [], set()
    for i, ex in enumerate(rows):
        try:
            values = {k: ex.get(k, "").strip() for k in ("instruction", "context", "response", "category")}
        except (AttributeError, TypeError):
            counts["invalid"] += 1
            continue
        if not values["instruction"] or not values["response"] or not values["category"]:
            counts["empty"] += 1
            continue
        key = (values["instruction"], values["context"], values["response"])
        if key in seen:
            counts["duplicate"] += 1
            continue
        seen.add(key)
        clean.append(dict(values, id=f"dolly:{i}"))
    rng = np.random.default_rng(cfg.get("seed", 42))
    pools = {"train": [], "validation": [], "eval": []}
    for label in sorted({x["category"] for x in clean}):
        group = [x for x in clean if x["category"] == label]
        rng.shuffle(group)
        n_test = max(1, int(len(group) * cfg.get("eval_fraction", .1)))
        rest = group[n_test:]
        n_val = max(1, int(len(rest) * cfg.get("local_eval_fraction", .1)))
        pools["eval"].extend(group[:n_test])
        pools["validation"].extend(rest[:n_val])
        pools["train"].extend(rest[n_val:])
    data = {"task_type": "lm", "pad_id": tokenizer.pad_token_id}
    retained = {}
    assignments = {}
    for split, pool in pools.items():
        examples, labels = [], []
        assignments[split] = [ex["id"] for ex in pool]
        for ex in pool:
            try:
                encoded = _encode_dolly(ex, tokenizer, cfg.get("max_len", 2048), cfg.get("mask_prompt", True))
            except (ValueError, TypeError, OverflowError):
                counts["invalid"] += 1
                continue
            if encoded is None:
                counts["too_long"] += 1
                continue
            examples.append(encoded)
            labels.append(ex["category"])
        data[f"{split}_examples"], data[f"{split}_labels"] = examples, labels
        retained[split] = {label: labels.count(label) for label in sorted({x["category"] for x in clean})}
        if any(n == 0 for n in retained[split].values()):
            raise ValueError(f"Dolly has an empty task in {split}: {retained[split]}")
    counts["retained"] = sum(sum(v.values()) for v in retained.values())
    data.update(filter_stats=counts, retained_by_split=retained, raw_split_ids=assignments,
                source={"path": cfg.get("source"), "revision": cfg.get("revision")})
    return data


def _massive(cfg, tokenizer):
    """Load official 1.1 JSONL files; preserve train/dev/test boundaries and stable IDs."""
    from pathlib import Path
    if tokenizer is None:
        raise ValueError("MASSIVE requires the model tokenizer")
    languages = cfg.get("languages", [])
    if not languages or len(languages) != len(set(languages)):
        raise ValueError("MASSIVE requires distinct data.languages")
    if not cfg.get("source"):
        raise ValueError("MASSIVE requires data.source pointing to official 1.1/data")
    pools = {lang: _read_jsonl(Path(cfg["source"]) / f"{lang}.jsonl") for lang in languages}
    intents = sorted({ex["intent"] for rows in pools.values() for ex in rows})
    if len(intents) != 60:
        raise ValueError(f"Expected 60 shared MASSIVE intents, got {len(intents)}")
    intent_to_id = {label: i for i, label in enumerate(intents)}
    out = {"task_type": "cls", "n_classes": 60, "pad_id": tokenizer.pad_token_id,
           "intent_to_id": intent_to_id, "source": {"path": cfg["source"], "version": cfg.get("version", "1.1")}}
    counts = {"raw": 0, "empty": 0, "invalid": 0, "duplicate": 0, "too_long": 0, "capped": 0}
    rng = np.random.default_rng(cfg.get("seed", 42))
    retained = {}
    for split, official in [("train", "train"), ("validation", "dev"), ("eval", "test")]:
        examples, labels = [], []
        retained[split] = {}
        for lang, rows in pools.items():
            encoded, seen, ids = [], set(), set()
            for ex in rows:
                if ex.get("partition") != official:
                    continue
                counts["raw"] += 1
                if ex.get("locale") != lang or ex.get("intent") not in intent_to_id or ex.get("id") is None:
                    counts["invalid"] += 1
                    continue
                uid = f"{lang}:{ex['id']}"
                if uid in ids:
                    raise ValueError(f"Repeated official ID: {uid}")
                ids.add(uid)
                text = ex.get("utt")
                if not isinstance(text, str) or not text.strip():
                    counts["empty"] += 1
                    continue
                key = (text.strip(), ex["intent"])
                # Preserve official evaluation material; train duplicates stay within their locale.
                if split == "train" and key in seen:
                    counts["duplicate"] += 1
                    continue
                seen.add(key)
                try:
                    tokens = tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]
                    if not tokens:
                        counts["empty"] += 1
                        continue
                    if len(tokens) > cfg.get("max_len", 128):
                        counts["too_long"] += 1
                        continue
                except (ValueError, TypeError, OverflowError):
                    counts["invalid"] += 1
                    continue
                encoded.append({"id": uid, "input_ids": tokens, "cls": intent_to_id[ex["intent"]],
                                "locale": lang, "text": text})
            if split == "train":
                rng.shuffle(encoded)
                limit = cfg.get("max_per_locale")
                if limit is not None:
                    counts["capped"] += max(0, len(encoded) - limit)
                    encoded = encoded[:limit]
            if not encoded:
                raise ValueError(f"Empty MASSIVE {lang}/{split}")
            retained[split][lang] = len(encoded)
            examples.extend(encoded)
            labels.extend([lang] * len(encoded))
        out[f"{split}_examples"], out[f"{split}_labels"] = examples, labels
    counts["retained"] = sum(sum(v.values()) for v in retained.values())
    out.update(filter_stats=counts, retained_by_split=retained)
    return out
