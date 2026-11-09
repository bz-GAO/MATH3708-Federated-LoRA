"""联邦聚合：一切 requires_grad 的参数（LoRA 适配器、分类头）按样本量加权平均。

冻结的底座永远不参与传输——这就是 parameter-efficient 的含义。
"""
import torch


def get_federated_state_dict(model):
    """取出全部可训练参数（cpu 副本）。"""
    return {k: v.detach().cpu().clone()
            for k, v in model.named_parameters() if v.requires_grad}


def load_federated_state_(model, sd):
    """把一份联邦状态 dict 原地写回模型。"""
    own = dict(model.named_parameters())
    missing = [k for k in sd if k not in own]
    if missing:
        raise KeyError(f"模型中没有这些参数: {missing[:3]}")
    with torch.no_grad():
        for k, v in sd.items():
            own[k].copy_(v.to(device=own[k].device, dtype=own[k].dtype))


def fedavg(updates):
    """updates: List[(state_dict, num_examples)] -> 按样本量加权平均。"""
    if not updates:
        raise ValueError("没有收到任何客户端更新")
    total = sum(n for _, n in updates)
    if total <= 0:
        raise ValueError("客户端样本数总和为 0")
    avg = {}
    for k in updates[0][0]:
        acc = torch.zeros_like(updates[0][0][k], dtype=torch.float32)
        for sd, n in updates:
            if k not in sd:
                raise KeyError(f"客户端更新缺少参数 {k}")
            acc += sd[k].float() * (n / total)
        avg[k] = acc
    return avg
