"""联邦训练主循环，支持三种模式（这就是实验主表的三行）：

- federated:   标准联邦，各客户端本地训练，每轮聚合（策略见 strategies.py）
- local_only:  各客户端只用自己数据训练，互不通信（对照组）
- centralized: 所有数据并成一份集中训练（集中式参考）

指标含义：mean_local_eval_loss 是"各客户端在【自己本地测试集】上的平均 loss"，
federated 与 local_only 的差值就是联邦带来的提升。
判别式（cls）任务额外记录 accuracy（global_eval_acc / mean_local_eval_acc）。
"""
import json
import copy
import hashlib
import importlib.metadata
from datetime import datetime
import random
import time
from pathlib import Path

import numpy as np
import torch

from ..data.splits import dirichlet_split, domain_split, iid_split
from ..data.tasks import build_dataset
from ..eval.metrics import evaluate
from ..models.cls import ClsModel
from ..models.loader import attach_lora, build_model_and_tokenizer
from .agg import get_federated_state_dict, load_federated_state_
from .client import local_train
from .compress import build_compressor
from .strategies import build_strategy


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_clients(labels, n_clients, split_cfg):
    method = split_cfg.get("method", "iid")
    seed = split_cfg.get("seed", 0)
    if method == "iid":
        return iid_split(len(labels), n_clients, seed)
    if method == "dirichlet":
        return dirichlet_split(labels, n_clients, split_cfg["alpha"], seed)
    if method == "domain":
        return domain_split(labels, n_clients, seed)
    raise ValueError(f"未知划分方式 {method!r}（可选: iid / dirichlet / domain）")


def _autocast_dtype(name):
    return {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(name)


def run(cfg):
    cfg = copy.deepcopy(cfg)
    set_seed(cfg.get("seed", 0))
    out_dir = Path(cfg["output_dir"])
    # Never silently append/overwrite an earlier run.
    if out_dir.exists() and any(out_dir.iterdir()):
        out_dir = out_dir / (datetime.now().strftime("run_%Y%m%d_%H%M%S_%f") + "_" + cfg["fed"].get("mode", "federated"))
    out_dir.mkdir(parents=True, exist_ok=False) if not out_dir.exists() else None
    cfg["output_dir"] = str(out_dir)
    (out_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    versions = {}
    for package in ("torch", "transformers", "peft", "datasets", "numpy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    (out_dir / "versions.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")
    device = torch.device(cfg.get("device", "cpu"))
    autocast_dtype = _autocast_dtype(cfg.get("autocast"))

    model_cfg = cfg["model"]
    if cfg["data"]["task"] == "mock" or cfg["data"]["task"] == "mock_cls":
        cfg["data"].setdefault(
            "vocab_size", (model_cfg.get("tiny") or {}).get("vocab_size", 256))
    base, tok = build_model_and_tokenizer(model_cfg, seed=cfg.get("seed", 0))
    quantized = bool(model_cfg.get("load_in_4bit"))
    model = attach_lora(base, model_cfg["lora"], quantized=quantized)

    data = build_dataset(cfg["data"], tokenizer=tok)
    pad_id = data["pad_id"]
    examples, labels = data["train_examples"], data["train_labels"]
    task_type = data.get("task_type", "lm")
    extra_key = "global_eval_acc" if task_type == "cls" else "global_eval_ppl"

    # 判别式任务：挂分类头（随 LoRA 一起联邦）
    if task_type == "cls":
        model = ClsModel(model, base.config.hidden_size, data["n_classes"])
    if not quantized:
        model = model.to(device)
    elif task_type == "cls":
        model.head.to(next(model.backbone.parameters()).device)

    mode = cfg["fed"].get("mode", "federated")
    if mode not in ("federated", "local_only", "centralized"):
        raise ValueError(f"Unknown mode: {mode}")
    client_indices = split_clients(labels, cfg["data"]["n_clients"], cfg["data"]["split"])
    if "validation_examples" in data and cfg["data"]["split"]["method"] != "domain":
        raise ValueError("Official validation currently requires domain clients; define evaluation routing before using another split")
    split_rng = np.random.default_rng(cfg["data"].get("seed", 42))
    rng = np.random.default_rng(cfg.get("seed", 0))
    client_data, manifest = [], []
    for idx in client_indices:
        idx = list(idx)
        split_rng.shuffle(idx)
        k = int(len(idx) * cfg["data"].get("local_eval_fraction", .1))
        if "validation_examples" in data:
            k = 0
        domains = sorted(set(labels[i] for i in idx))
        val = [examples[i] for i in idx[:k]]
        if "validation_examples" in data:
            val = [x for x,y in zip(data["validation_examples"], data["validation_labels"]) if y in domains]
        client_data.append({"train": [examples[i] for i in idx[k:]], "test": val, "domains": domains})
        manifest.append({"train_indices": idx[k:], "validation_indices": idx[:k], "domains": domains})
    (out_dir / "split_manifest.json").write_text(json.dumps({
        "clients": manifest, "data_seed": cfg["data"].get("seed",42),
        "train_pool_sha256": hashlib.sha256(json.dumps(examples, sort_keys=True).encode()).hexdigest(),
        "test_pool_sha256": hashlib.sha256(json.dumps(data["eval_examples"], sort_keys=True).encode()).hexdigest(),
        "validation_pool_sha256": hashlib.sha256(json.dumps(data.get("validation_examples",[]), sort_keys=True).encode()).hexdigest(),
        "filter_stats": data.get("filter_stats",{})}, ensure_ascii=False, indent=2), encoding="utf-8")
    # Round metrics are validation only. The frozen test set is evaluated at the end.
    eval_set = [x for c in client_data for x in c["test"]]
    central_train = [x for c in client_data for x in c["train"]]
    fed_cfg, optim_cfg, eval_cfg = cfg["fed"], cfg["optim"], cfg["eval"]
    strategy = build_strategy(fed_cfg)
    compressor = build_compressor(fed_cfg)
    n_clients = len(client_data)
    global_adapter = get_federated_state_dict(model)
    # 通信量基准：LoRA(+头) 每轮上传量 vs 全量模型每轮上传量（fp32）
    adapter_bytes = sum(v.numel() * v.element_size() for v in global_adapter.values())
    full_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    client_adapters = [{k: v.clone() for k, v in global_adapter.items()}
                       for _ in range(n_clients)]
    history = []
    hist_path = out_dir / "history.jsonl"

    print(f"[setup] mode={mode} strategy={strategy.name} task={task_type} "
          f"upload={'int%d' % fed_cfg['upload_bits'] if compressor else 'fp32'} "
          f"clients={n_clients} "
          f"train_sizes={[len(c['train']) for c in client_data]} "
          f"local_test_sizes={[len(c['test']) for c in client_data]} "
          f"global_eval={len(eval_set)}")
    print(f"[setup] 每轮上传量：联邦状态 {adapter_bytes / 1e6:.2f} MB"
          f"（压缩后更小）vs 全量模型 {full_bytes / 1e6:.2f} MB")

    def eval_all(rnd, selected):
        client_eval, client_extra = {}, {}
        for cid in range(n_clients):
            if not client_data[cid]["test"]:
                continue
            use = client_adapters[cid] if mode == "local_only" else global_adapter
            load_federated_state_(model, use)
            loss, extra = evaluate(model, client_data[cid]["test"], pad_id, device,
                                   eval_cfg["batch_size"], autocast_dtype)
            client_eval[cid] = loss
            client_extra[cid] = extra
        glob = {}
        if eval_set and mode != "local_only":
            load_federated_state_(model, global_adapter)
            loss, extra = evaluate(model, eval_set, pad_id, device,
                                   eval_cfg["batch_size"], autocast_dtype)
            glob = {"global_eval_loss": loss, extra_key: extra}
        mean = sum(client_eval.values()) / len(client_eval) if client_eval else None
        row = {"round": rnd, "selected": list(selected), "evaluation_split": "validation",
               "client_local_eval_loss": client_eval,
               "mean_local_eval_loss": mean, **glob}
        if task_type == "cls":
            row["client_local_eval_acc"] = client_extra
            row["mean_local_eval_acc"] = (sum(client_extra.values()) / len(client_extra)
                                          if client_extra else None)
        return row

    def log_row(row):
        history.append(row)
        with open(hist_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def checkpoint(rnd):
        state = {"round": rnd, "mode": mode, "config": cfg}
        if mode == "local_only":
            state["client_adapters"] = client_adapters
        else:
            state["adapter"] = global_adapter
        # Includes frozen FFA A and classification initialization for exact reconstruction.
        state["adaptation_state"] = {k: v.detach().cpu().clone() for k,v in model.named_parameters()
                                      if "lora_" in k or k.startswith("head.")}
        return state

    log_row(eval_all(-1, []))
    init = history[-1]
    print(f"[init] mean_local_eval_loss={init['mean_local_eval_loss']} "
          f"global_eval_loss={init.get('global_eval_loss')} "
          f"{extra_key}={init.get(extra_key)}")

    for rnd in range(fed_cfg["rounds"]):
        t0 = time.time()
        if mode == "federated":
            k = max(1, round(fed_cfg.get("participation", 1.0) * n_clients))
            selected = sorted(int(c) for c in rng.choice(n_clients, size=k, replace=False))
        else:
            selected = [0] if mode == "centralized" else list(range(n_clients))

        if mode == "federated":
            strategy.set_global(global_adapter)

        train_losses, updates, upload_bytes = {}, [], 0
        budget = {"steps": 0, "examples_seen": 0, "tokens_seen": 0}
        for cid in selected:
            load_federated_state_(model, client_adapters[cid] if mode == "local_only" else global_adapter)
            sd, stats = local_train(model, central_train if mode == "centralized" else client_data[cid]["train"], optim_cfg, fed_cfg,
                                    pad_id, device, autocast_dtype,
                                    seed=cfg.get("seed", 0) + 1000 * rnd + cid,
                                    strategy=strategy if mode == "federated" else None)
            if stats["num_examples"] > 0:
                client_adapters[cid] = sd
                if mode == "centralized":
                    global_adapter = sd
            train_losses[cid] = stats["loss"]
            for key in budget:
                budget[key] += stats.get(key, 0)
            print(f"  client {cid}: train_loss={stats['loss']:.4f} steps={stats['steps']}")
            if mode == "federated" and stats["num_examples"] > 0:
                delta = {k: sd[k] - global_adapter[k] for k in sd}
                encoded_bytes = compressor.encoded_nbytes(delta) if compressor else sum(t.numel()*t.element_size() for t in delta.values())
                if compressor is not None:
                    delta = compressor.compress(cid, delta)
                updates.append((delta, stats["num_examples"]))
                upload_bytes += encoded_bytes

        if mode == "federated" and updates:
            global_adapter = strategy.server_update(global_adapter, updates)

        row = eval_all(rnd, selected)
        row["client_train_loss"] = train_losses
        row["training_budget"] = budget
        if mode == "federated":
            row["upload_bytes"] = upload_bytes
            row["download_bytes"] = adapter_bytes * len(selected)
            row["communication_is_estimate"] = True
        row["seconds"] = round(time.time() - t0, 1)
        log_row(row)
        print(f"[round {rnd + 1}/{fed_cfg['rounds']}] "
              f"mean_local_eval_loss={row['mean_local_eval_loss']} "
              f"global_eval_loss={row.get('global_eval_loss')} "
              f"{extra_key}={row.get(extra_key)} time={row['seconds']}s")

        if (rnd + 1) % eval_cfg.get("save_every_rounds", 1) == 0 or rnd == fed_cfg["rounds"] - 1:
            torch.save(checkpoint(rnd),
                       out_dir / f"adapter_round{rnd}.pt")

    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    torch.save(checkpoint(fed_cfg["rounds"]-1), out_dir / "adapter_final.pt")
    final = {"evaluation_split": "test", "clients": {}}
    if mode != "local_only" and data["eval_examples"]:
        load_federated_state_(model, global_adapter)
        loss, extra = evaluate(model, data["eval_examples"], pad_id, device, eval_cfg["batch_size"], autocast_dtype)
        final.update(loss=loss, **{"accuracy" if task_type == "cls" else "ppl": extra})
    for cid, c in enumerate(client_data):
        test = [x for x,y in zip(data["eval_examples"], data["eval_labels"]) if y in c["domains"]]
        if test:
            load_federated_state_(model, client_adapters[cid] if mode == "local_only" else global_adapter)
            loss, extra = evaluate(model, test, pad_id, device, eval_cfg["batch_size"], autocast_dtype)
            final["clients"][cid] = {"loss":loss, "accuracy" if task_type == "cls" else "ppl":extra, "n":len(test)}
    final["client_test_routing"] = "all test examples in the client's training domains; overlapping for mixed-domain clients"
    (out_dir / "final_test.json").write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] 结果已写入 {out_dir.resolve()}")
    return history
