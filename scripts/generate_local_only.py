"""Generate frozen 240 Dolly answers using each client's own adapter from a local_only checkpoint."""
import json
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fedlora.config import load_config, deep_update, parse_dot_overrides
from fedlora.models.loader import build_model_and_tokenizer, attach_lora
from fedlora.data.prepare import load_prepared, atomic_json
from fedlora.fed.agg import load_federated_state_
from fedlora.eval.generation import generation_sample


def main():
    run_dir = Path("outputs/dolly_local_s42")
    out_dir = Path("outputs/dolly_local_eval_s42")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    ckpt_path = Path(manifest["checkpoint_dir"]) / "adapter_final.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    client_adapters = ckpt["client_adapters"]

    final_test = json.loads((run_dir / "final_test.json").read_text(encoding="utf-8"))
    domain_to_cid = {}
    for cid_str, info in final_test["clients"].items():
        for dom in info["domains"]:
            domain_to_cid[dom] = int(cid_str)

    cfg = deep_update(
        load_config("configs/a100.yaml"),
        parse_dot_overrides(["eval.batch_size=2", "model.attn_implementation=sdpa"]),
    )
    device = torch.device("cuda")
    base, tok = build_model_and_tokenizer(cfg["model"], seed=cfg.get("seed", 42))
    model = attach_lora(base, cfg["model"]["lora"], quantized=False).float().to(device)
    model.eval()

    data = load_prepared(cfg, tok)
    selected = generation_sample(data, cfg["eval"].get("generation_per_category", 30), cfg["data"].get("seed", 42))
    max_new = cfg["eval"].get("max_new_tokens", 512)
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or [])

    results = []
    loaded_cid = None
    with torch.no_grad():
        for ex in selected:
            cid = domain_to_cid[ex["category"]]
            if cid != loaded_cid:
                load_federated_state_(model, client_adapters[cid])
                loaded_cid = cid
            prompt = ex["prompt_ids"]
            inputs = torch.tensor([prompt], dtype=torch.long, device=device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                generated = model.generate(
                    input_ids=inputs,
                    attention_mask=torch.ones_like(inputs),
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=max_new,
                    pad_token_id=tok.pad_token_id,
                )
            new = generated[0, len(prompt):].tolist()
            results.append({
                "id": ex["id"],
                "category": ex["category"],
                "instruction": ex["instruction"],
                "context": ex["context"],
                "reference": ex["reference"],
                "answer": tok.decode(new, skip_special_tokens=True),
                "generated_tokens": len(new),
                "ended_with_eos": bool(new and new[-1] in eos),
                "hit_max_new_tokens": len(new) >= max_new and bool(new and new[-1] not in eos),
            })
            print(f"[local_generate cid={cid}] {len(results)}/{len(selected)} {ex['id']}", flush=True)

    atomic_json(
        out_dir / "generations.json",
        {"protocol": {"do_sample": False, "max_new_tokens": max_new, "mode": "local_only"}, "records": results},
    )
    print(f"[done] wrote {len(results)} local_only generations to {out_dir / 'generations.json'}")


if __name__ == "__main__":
    main()
