"""Frozen stratified prompts and deterministic, reference-free model generation."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..data.prepare import atomic_json


def generation_sample(data, count, seed):
    groups = {}
    for ex, label in zip(data['eval_examples'], data['eval_labels']):
        groups.setdefault(label, []).append(ex)
    rng = np.random.default_rng(seed)
    selected = []
    for label in sorted(groups):
        pool = sorted(groups[label], key=lambda x: x['id'])
        if len(pool) < count:
            raise ValueError(f'{label}: fewer than {count} frozen test samples; fix the budget before scoring')
        selected.extend(pool[i] for i in sorted(rng.choice(len(pool), count, replace=False)))
    return selected


@torch.no_grad()
def generate_answers(model, tokenizer, data, cfg, out_dir, device):
    model.eval()
    options = cfg['eval']
    count, seed = options.get('generation_per_category', 30), cfg['data'].get('seed', 42)
    selected = generation_sample(data, count, seed)
    frozen = {'data_test_sha256': hashlib.sha256(json.dumps(data['eval_examples'], sort_keys=True).encode()).hexdigest(),
              'seed': seed, 'per_category': count, 'ids': [x['id'] for x in selected]}
    manifest = options.get('generation_manifest')
    if manifest:
        path = Path(manifest)
        if path.exists() and json.loads(path.read_text()) != frozen:
            raise ValueError('Frozen generation sample changed; declare a new manifest explicitly')
        if not path.exists():
            atomic_json(path, frozen)
    atomic_json(out_dir / 'generation_manifest.json', frozen)
    results = []
    max_new = options.get('max_new_tokens', 512)
    context_limit = model.config.max_position_embeddings
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    for ex in selected:
        prompt = ex['prompt_ids']
        if len(prompt) + max_new > context_limit:
            raise ValueError(f"Generation context budget exceeded for {ex['id']}")
        inputs = torch.tensor([prompt], dtype=torch.long, device=device)
        dtype = torch.bfloat16 if cfg.get('autocast') == 'bfloat16' else None
        with torch.autocast(device_type=device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
            generated = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                       do_sample=False, num_beams=1, max_new_tokens=max_new,
                                       pad_token_id=tokenizer.pad_token_id)
        new = generated[0, len(prompt):].tolist()
        results.append({'id': ex['id'], 'category': ex['category'], 'instruction': ex['instruction'],
                        'context': ex['context'], 'reference': ex['reference'],
                        'answer': tokenizer.decode(new, skip_special_tokens=True),
                        'generated_tokens': len(new), 'ended_with_eos': bool(new and new[-1] in eos),
                        'hit_max_new_tokens': len(new) >= max_new and bool(new and new[-1] not in eos)})
        print(f"[generate] {len(results)}/{len(selected)} {ex['id']}", flush=True)
    atomic_json(out_dir / 'generations.json', {'protocol': {'do_sample': False, 'max_new_tokens': max_new},
                                              'records': results})
