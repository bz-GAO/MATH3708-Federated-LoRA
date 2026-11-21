"""评估。两种任务形态：
  lm:  返回 (按非 pad token 数加权的 loss, perplexity)
  cls: 返回 (loss, accuracy)
"""
import torch

from ..fed.client import make_batches


@torch.no_grad()
def evaluate(model, examples, pad_id, device, batch_size, autocast_dtype=None):
    model.eval()
    # Always score answers, including when prompt supervision is an ablation.
    examples = [dict(e, prompt_len=e["response_start"]) if "response_start" in e else e for e in examples]
    is_cls = bool(examples) and "cls" in examples[0]
    total_loss, total_n, correct = 0.0, 0, 0
    for batch in make_batches(examples, batch_size, pad_id, shuffle=False):
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=autocast_dtype or torch.float32,
                            enabled=autocast_dtype is not None):
            if batch["labels"].dim() == 1:
                logits = model(input_ids=batch["input_ids"],
                               attention_mask=batch["attention_mask"])
                loss = torch.nn.functional.cross_entropy(logits.float(), batch["labels"])
                correct += int((logits.argmax(-1) == batch["labels"]).sum())
                n = len(batch["labels"])
            else:
                out = model(input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"],
                            labels=batch["labels"], use_cache=False)
                loss = out.loss
                n = int((batch["labels"][:, 1:] != -100).sum())
                if n == 0:
                    raise ValueError("No supervised next-token targets in evaluation batch")
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite evaluation loss")
        total_loss += loss.item() * n
        total_n += n
    avg = total_loss / max(total_n, 1)
    if is_cls:
        return avg, correct / max(total_n, 1)
    return avg, float(torch.exp(torch.tensor(avg)))
