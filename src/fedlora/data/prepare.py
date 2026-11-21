"""Versioned local preprocessing artifacts shared by all methods and seeds."""
import hashlib
import json
import os
from pathlib import Path

from .tasks import build_dataset


def signature(cfg):
    data = {k: v for k, v in cfg['data'].items() if k != 'prepared_path'}
    model = {k: cfg['model'].get(k) for k in ('name', 'local_path', 'revision')}
    return hashlib.sha256(json.dumps({'data': data, 'model': model}, sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def source_hashes(cfg):
    path = Path(cfg['data']['source'])
    files = [path] if path.is_file() else [path / f'{lang}.jsonl' for lang in cfg['data']['languages']]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def prepare(cfg, tokenizer, force=False):
    path = Path(cfg['data']['prepared_path'])
    if path.exists() and not force:
        raise FileExistsError(f'{path}; use --force only when intentionally rebuilding frozen data')
    data = build_dataset(cfg['data'], tokenizer)
    artifact = {'schema_version': 1, 'signature': signature(cfg),
                'source_hashes': source_hashes(cfg),
                'data_sha256': hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest(), 'data': data}
    atomic_json(path, artifact)
    report = {k: data[k] for k in ('source', 'filter_stats', 'retained_by_split')}
    report.update(signature=artifact['signature'], source_hashes=artifact['source_hashes'],
                  judge_model=None, llm_filter_applied=False,
                  retention_fraction=data['filter_stats']['retained'] / data['filter_stats']['raw'],
                  retention_fraction_before_cap=(data['filter_stats']['retained'] + data['filter_stats'].get('capped', 0)) / data['filter_stats']['raw'])
    atomic_json(path.with_suffix('.report.json'), report)
    return report


def load_prepared(cfg, tokenizer):
    path = cfg['data'].get('prepared_path')
    if not path:
        return build_dataset(cfg['data'], tokenizer)
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'{path}; first run scripts/prepare_data.py --config CONFIG')
    obj = json.loads(path.read_text(encoding='utf-8'))
    if obj.get('schema_version') != 1 or obj.get('signature') != signature(cfg):
        raise ValueError('Prepared data/config mismatch; intentionally rebuild before training')
    if obj['source_hashes'] != source_hashes(cfg):
        raise ValueError('Raw source changed since preparation')
    if obj.get('data_sha256') != hashlib.sha256(json.dumps(obj['data'], sort_keys=True).encode()).hexdigest():
        raise ValueError('Prepared data checksum mismatch')
    return obj['data']
