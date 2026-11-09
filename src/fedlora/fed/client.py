"""客户端本地训练与批处理。支持两种任务形态：
  lm:  next-token loss（labels 为 (B, L)，pad 处 -100）
  cls: 分类 loss（labels 为 (B,) 类别 id），模型是带分类头的 ClsModel
"""
import random

import torch


def make_batches(examples, batch_size, pad_id, shuffle=True, seed=None):
    """按最大长度 pad，返回 dict batch：input_ids / attention_mask / labels。"""
    if not examples:
        return
    order = list(range(len(examples)))
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(order)
    is_cls = "cls" in examples[0]
    for start in range(0, len(order), batch_size):
        chunk = [examples[i] for i in order[start:start + batch_size]]
        maxlen = max(len(e["input_ids"]) for e in chunk)
        input_ids = torch.full((len(chunk), maxlen), pad_id, dtype=torch.long)
        attn = torch.zeros((len(chunk), maxlen), dtype=torch.long)
        for i, e in enumerate(chunk):
            ids = e["input_ids"]
            n = len(ids)
            input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
            attn[i, :n] = 1
        if is_cls:
            labels = torch.tensor([e["cls"] for e in chunk], dtype=torch.long)
        else:
            labels = input_ids.clone()
            labels[attn == 0] = -100
            # 配方：prompt 部分不计 loss（见 tasks._dolly 的 mask_prompt），至少留 1 个监督 token
            for i, e in enumerate(chunk):
                plen = e.get("prompt_len", 0)
                if plen:
                    if int(plen) >= len(e["input_ids"]):
                        raise ValueError("No response tokens remain; filter this example before batching")
                    n_sup = int(plen)
                    if n_sup > 0:
                        labels[i, :n_sup] = -100
        yield {"input_ids": input_ids, "attention_mask": attn, "labels": labels}


def local_train(model, examples, optim_cfg, fed_cfg, pad_id, device,
                autocast_dtype=None, seed=0, strategy=None):
    """在单个客户端的数据上训练可训练参数（LoRA [+ 分类头]）。

    strategy 是联邦策略（见 strategies.py）：其 penalty(model) 会加进本地目标，
    例如 FedProx 的近端项。返回 (联邦状态 dict, 统计)。
    """
    from .agg import get_federated_state_dict

    if not examples:
        return {}, {"loss": float("nan"), "steps": 0, "num_examples": 0}

    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=optim_cfg["lr"],
                            weight_decay=optim_cfg.get("weight_decay", 0.0))
    losses, step, tokens, seen = [], 0, 0, 0
    for _epoch in range(fed_cfg["local_epochs"]):
        for batch in make_batches(examples, fed_cfg["local_batch_size"], pad_id,
                                  shuffle=True, seed=seed + step):
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=autocast_dtype or torch.float32,
                                enabled=autocast_dtype is not None):
                if batch["labels"].dim() == 1:        # 判别式：分类 loss
                    logits = model(input_ids=batch["input_ids"],
                                   attention_mask=batch["attention_mask"])
                    loss = torch.nn.functional.cross_entropy(logits, batch["labels"])
                else:                                 # 生成式：next-token loss
                    out = model(input_ids=batch["input_ids"],
                                attention_mask=batch["attention_mask"],
                                labels=batch["labels"])
                    loss = out.loss
                if strategy is not None:
                    loss = loss + strategy.penalty(model)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            tokens += int((batch["labels"][:, 1:] != -100).sum()) if batch["labels"].dim() == 2 else int(batch["attention_mask"].sum())
            seen += len(batch["input_ids"])
            loss.backward()
            if optim_cfg.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(params, optim_cfg["grad_clip"])
            opt.step()
            losses.append(loss.item())
            step += 1
    return get_federated_state_dict(model), {
        "loss": sum(losses) / max(len(losses), 1),
        "steps": step,
        "num_examples": len(examples),
        "examples_seen": seen, "tokens_seen": tokens,
    }
