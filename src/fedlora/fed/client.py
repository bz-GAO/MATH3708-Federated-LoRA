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


def validate_examples(examples):
    """Skip only individual malformed records; model/OOM/program errors remain fatal."""
    clean, skipped = [], 0
    for ex in examples:
        try:
            ids = ex['input_ids']
            valid = isinstance(ids, list) and bool(ids) and all(isinstance(x, int) and x >= 0 for x in ids)
            if 'cls' in ex:
                valid = valid and isinstance(ex['cls'], int) and ex['cls'] >= 0
            else:
                start = ex.get('prompt_len', 0)
                valid = valid and isinstance(start, int) and 0 <= start < len(ids) and len(ids) >= 2
            if not valid:
                raise ValueError('Invalid sample')
        except (KeyError, TypeError, ValueError):
            skipped += 1
            continue
        clean.append(ex)
    if not clean:
        raise ValueError('Empty client after input validation')
    return clean, skipped


def local_train(model, examples, optim_cfg, fed_cfg, pad_id, device,
                autocast_dtype=None, seed=0, strategy=None):
    """Accumulate sums, normalize by the group's supervised targets, including tails."""
    from itertools import islice
    from .agg import get_federated_state_dict

    examples, skipped = validate_examples(examples)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(optim_cfg['lr']),
                            betas=tuple(optim_cfg.get('betas', (.9, .999))),
                            eps=float(optim_cfg.get('eps', 1e-8)),
                            weight_decay=optim_cfg.get('weight_decay', 0.0))
    accumulation = int(fed_cfg.get('gradient_accumulation_steps', 1))
    if accumulation < 1 or fed_cfg['local_batch_size'] < 1 or fed_cfg['local_epochs'] < 1:
        raise ValueError('Batch size, accumulation and local epochs must be positive')
    total_loss, targets, steps, tokens, seen = 0.0, 0, 0, 0, 0
    for epoch in range(fed_cfg['local_epochs']):
        batches = iter(make_batches(examples, fed_cfg['local_batch_size'], pad_id,
                                    shuffle=True, seed=seed + epoch))
        while True:
            group = list(islice(batches, accumulation))
            if not group:
                break
            ns = [len(b['labels']) if b['labels'].dim() == 1
                  else int((b['labels'][:, 1:] != -100).sum()) for b in group]
            if any(n == 0 for n in ns):
                raise ValueError('No supervised next-token targets in training batch')
            denominator = sum(ns)
            opt.zero_grad(set_to_none=True)
            for batch, n in zip(group, ns):
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast(device_type=device.type, dtype=autocast_dtype or torch.float32,
                                    enabled=autocast_dtype is not None):
                    if batch['labels'].dim() == 1:
                        logits = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'])
                        loss = torch.nn.functional.cross_entropy(logits.float(), batch['labels'])
                    else:
                        out = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'],
                                    labels=batch['labels'], use_cache=False)
                        loss = out.loss
                    penalty = strategy.penalty(model) if strategy is not None else 0.0
                    objective = (loss + penalty) * (n / denominator)
                if not torch.isfinite(objective):
                    raise FloatingPointError('Non-finite training loss')
                objective.backward()
                total_loss += loss.item() * n
                targets += n
                tokens += int(batch['attention_mask'].sum())
                seen += len(batch['input_ids'])
            if optim_cfg.get('grad_clip'):
                torch.nn.utils.clip_grad_norm_(params, optim_cfg['grad_clip'], error_if_nonfinite=True)
            opt.step()
            steps += 1
    return get_federated_state_dict(model), {
        'loss': total_loss / targets, 'steps': steps, 'num_examples': len(examples),
        'examples_seen': seen, 'tokens_seen': tokens, 'supervised_targets': targets,
        'skipped_examples': skipped,
    }
