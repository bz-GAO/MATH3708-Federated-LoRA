"""Shared-data experiments: untrained, federated, centralized, optional local-only."""
import copy
import hashlib
import importlib.metadata
import json
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from ..data.prepare import atomic_json, load_prepared
from ..data.splits import dirichlet_split, domain_split, iid_split
from ..eval.metrics import evaluate
from ..models.cls import ClsModel
from ..models.loader import attach_lora, build_model_and_tokenizer
from .agg import get_federated_state_dict, load_federated_state_
from .checkpoint import capture_rng, restore_rng, config_signature, save_checkpoint, read_checkpoint
from .client import local_train
from .compress import build_compressor
from .strategies import build_strategy


def set_seed(seed, device=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device is not None and device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)


def split_clients(labels, n_clients, split_cfg):
    method, seed = split_cfg.get('method', 'iid'), split_cfg.get('seed', 0)
    if method == 'iid':
        return iid_split(len(labels), n_clients, seed)
    if method == 'dirichlet':
        return dirichlet_split(labels, n_clients, split_cfg['alpha'], seed)
    if method == 'domain':
        return domain_split(labels, n_clients, seed)
    raise ValueError(f'Unknown split method: {method}')


def _autocast_dtype(name):
    if name not in (None, 'bfloat16'):
        raise ValueError('Supported precision: FP32 or BF16 autocast; FP16 needs a loss scaler')
    return torch.bfloat16 if name == 'bfloat16' else None


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def run(cfg):
    cfg = copy.deepcopy(cfg)
    if cfg['data']['task'] in ('mock', 'mock_cls'):
        cfg['data'].setdefault('vocab_size', (cfg['model'].get('tiny') or {}).get('vocab_size', 256))
    device = torch.device(cfg.get('device', 'cpu'))
    set_seed(cfg.get('seed', 0), device)
    resume = read_checkpoint(cfg['resume']) if cfg.get('resume') else None
    if resume and resume['config_signature'] != config_signature(cfg):
        raise ValueError('Resume config mismatch; only total rounds and storage locations may change')
    out_dir = Path(resume['config']['output_dir'] if resume else cfg['output_dir'])
    if not resume and out_dir.exists() and any(out_dir.iterdir()):
        out_dir /= datetime.now().strftime('run_%Y%m%d_%H%M%S_%f') + '_' + cfg['fed'].get('mode', 'federated')
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg['output_dir'] = str(out_dir)
    atomic_json(out_dir / 'config.json', cfg)
    versions = {}
    for package in ('torch', 'transformers', 'peft', 'datasets', 'numpy'):
        versions[package] = importlib.metadata.version(package)
    atomic_json(out_dir / 'versions.json', versions)
    model_cfg = cfg['model']
    data = load_prepared(cfg, None) if cfg['data'].get('prepared_path') else None
    base, tok = build_model_and_tokenizer(model_cfg, seed=cfg.get('seed', 0))
    quantized = bool(model_cfg.get('load_in_4bit'))
    model = attach_lora(base, model_cfg['lora'], quantized=quantized)
    if data is None:
        data = load_prepared(cfg, tok)
    if cfg.get('gate'):
        # Gate artifacts are explicitly separate from formal data/budget settings.
        cap = int(cfg['gate']['max_eval_per_client'])
        if cap < 1:
            raise ValueError('Gate evaluation cap must be positive')
        for split in ('validation', 'eval'):
            if f'{split}_examples' not in data:
                continue
            counts, selected_x, selected_y = {}, [], []
            for x, y in zip(data[f'{split}_examples'], data[f'{split}_labels']):
                if counts.get(y, 0) < cap:
                    selected_x.append(x); selected_y.append(y)
                    counts[y] = counts.get(y, 0) + 1
            data[f'{split}_examples'], data[f'{split}_labels'] = selected_x, selected_y
    pad_id = data['pad_id']
    examples, labels = data['train_examples'], data['train_labels']
    task_type = data.get('task_type', 'lm')
    extra_key = 'global_eval_acc' if task_type == 'cls' else 'global_eval_ppl'
    if task_type == 'cls':
        model = ClsModel(model, base.config.hidden_size, data['n_classes'])
    if not quantized:
        model = model.float().to(device)
    elif task_type == 'cls':
        model.head.to(next(model.backbone.parameters()).device)
    mode = cfg['fed'].get('mode', 'federated')
    if mode not in ('federated', 'centralized', 'local_only', 'untrained'):
        raise ValueError(f'Unknown mode: {mode}')
    autocast_dtype = _autocast_dtype(cfg.get('autocast'))
    client_indices = split_clients(labels, cfg['data']['n_clients'], cfg['data']['split'])
    if 'validation_examples' in data and cfg['data']['split']['method'] != 'domain':
        raise ValueError('Official validation requires domain client routing')
    split_rng = np.random.default_rng(cfg['data'].get('seed', 42))
    rng = np.random.default_rng(cfg.get('seed', 0))
    client_data, clients_manifest = [], []
    for indices in client_indices:
        idx = list(indices)
        split_rng.shuffle(idx)
        k = 0 if 'validation_examples' in data else int(len(idx) * cfg['data'].get('local_eval_fraction', .1))
        domains = sorted({labels[i] for i in idx})
        val = ([x for x, y in zip(data['validation_examples'], data['validation_labels']) if y in domains]
               if 'validation_examples' in data else [examples[i] for i in idx[:k]])
        train = [examples[i] for i in idx[k:]]
        if cfg.get('gate'):
            cap = int(cfg['gate']['max_train_per_client'])
            if cap < 1:
                raise ValueError('Gate training cap must be positive')
            train = train[:cap]
            val = val[:cfg['gate']['max_eval_per_client']]
        if not train:
            raise ValueError(f'Empty training client: {domains}')
        client_data.append({'train': train, 'test': val, 'domains': domains})
        clients_manifest.append({'train_indices': idx[k:k + len(train)], 'validation_indices': idx[:k], 'domains': domains,
                                 'train_ids': [x.get('id', i) for i, x in zip(idx[k:k + len(train)], train)],
                                 'validation_ids': [x.get('id') for x in val]})
    manifest = {'clients': clients_manifest, 'data_seed': cfg['data'].get('seed', 42),
                'train_pool_sha256': _hash(examples), 'test_pool_sha256': _hash(data['eval_examples']),
                'validation_pool_sha256': _hash(data.get('validation_examples', [])),
                'filter_stats': data.get('filter_stats', {}), 'intent_to_id': data.get('intent_to_id')}
    split_hash = _hash(manifest)
    if resume and resume['split_hash'] != split_hash:
        raise ValueError('Resume data/split mismatch')
    atomic_json(out_dir / 'split_manifest.json', manifest)
    eval_set = [x for c in client_data for x in c['test']]
    central_train = [x for c in client_data for x in c['train']]
    fed_cfg, optim_cfg, eval_cfg = cfg['fed'], cfg['optim'], cfg['eval']
    strategy, compressor = build_strategy(fed_cfg), build_compressor(fed_cfg)
    n_clients = len(client_data)
    participation = fed_cfg.get('participation', 1.0)
    if not 0 < participation <= 1 or fed_cfg['rounds'] < 0:
        raise ValueError('Invalid participation or round count')
    global_adapter = get_federated_state_dict(model)
    adapter_bytes = sum(v.numel() * v.element_size() for v in global_adapter.values())
    base_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if not p.requires_grad)
    client_adapters = [copy.deepcopy(global_adapter) for _ in client_data]
    history, start_round = [], 0
    cumulative = {k: 0 for k in ('steps', 'examples_seen', 'tokens_seen', 'supervised_targets',
                                 'skipped_examples', 'upload_bytes', 'download_bytes', 'training_seconds')}
    run_id = datetime.now().strftime('%Y%m%dT%H%M%S_%f') + f"_{cfg['data']['task']}_{mode}_s{cfg.get('seed', 0)}"
    ckpt_dir = Path(cfg['checkpoint_dir']) / run_id if cfg.get('checkpoint_dir') else out_dir
    if resume:
        ckpt_dir = Path(resume['checkpoint_dir'])
        global_adapter = resume['adapter']
        client_adapters = resume['client_adapters']
        load_federated_state_(model, resume['adaptation_state'])
        history, start_round, cumulative = resume['history'], resume['next_round'], resume['cumulative']
        if fed_cfg['rounds'] < start_round:
            raise ValueError('Requested rounds precede the completed checkpoint')
        rng.bit_generator.state = resume['client_rng']
        if hasattr(strategy, 'v'):
            strategy.v = resume['strategy_state']
        if compressor:
            compressor.err = resume['compressor_state']
        restore_rng(resume['rng'])
        run_id = resume['run_id']
    if cfg.get('evaluation_checkpoint'):
        if mode != 'untrained':
            raise ValueError('Evaluation checkpoints require evaluation-only mode')
        saved = read_checkpoint(cfg['evaluation_checkpoint'])
        if saved['split_hash'] != split_hash or saved['config']['model'] != model_cfg:
            raise ValueError('Evaluation checkpoint model/data mismatch')
        if saved['mode'] == 'local_only':
            raise ValueError('Evaluate local-only adapters via their original routed run')
        load_federated_state_(model, saved['adaptation_state'])
        global_adapter = saved['adapter']
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    source = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True)
    patch = subprocess.run(['git', 'diff', '--binary'], capture_output=True, text=True)
    (out_dir / 'source.patch').write_text(patch.stdout, encoding='utf-8')
    atomic_json(out_dir / 'run_manifest.json', {
        'run_id': run_id, 'gate_only': bool(cfg.get('gate')), 'checkpoint_dir': str(ckpt_dir.resolve()), 'output_dir': str(out_dir.resolve()),
        'model': model_cfg, 'split_hash': split_hash, 'source_commit': source.stdout.strip(),
        'prepared_data': cfg['data'].get('prepared_path'), 'base_parameter_bytes': base_bytes,
        'adapter_payload_bytes': adapter_bytes, 'communication_note': 'Tensor payload estimates; excludes transport headers. Base acquisition/distribution separate.',
        'central_upload_bytes': sum(len(json.dumps(x, ensure_ascii=False).encode('utf-8')) for x in central_train),
        'central_upload_protocol': 'One UTF-8 JSON record per encoded training sample; raw text/token fields explicitly included.'})
    hist_path = out_dir / 'history.jsonl'
    if resume:
        # Discard logs beyond the last published checkpoint after an interrupted save.
        hist_path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in history), encoding='utf-8')

    def eval_all(rnd, selected):
        client_loss, client_extra = {}, {}
        for cid, client in enumerate(client_data):
            if client['test']:
                load_federated_state_(model, client_adapters[cid] if mode == 'local_only' else global_adapter)
                loss, extra = evaluate(model, client['test'], pad_id, device, eval_cfg['batch_size'], autocast_dtype)
                client_loss[cid], client_extra[cid] = loss, extra
        glob = {}
        if eval_set and mode != 'local_only':
            load_federated_state_(model, global_adapter)
            loss, extra = evaluate(model, eval_set, pad_id, device, eval_cfg['batch_size'], autocast_dtype)
            glob = {'global_eval_loss': loss, extra_key: extra}
        row = {'round': rnd, 'selected': list(selected), 'evaluation_split': 'validation',
               'client_local_eval_loss': client_loss,
               'mean_local_eval_loss': sum(client_loss.values()) / len(client_loss) if client_loss else None, **glob}
        if task_type == 'cls':
            row['client_local_eval_acc'] = client_extra
            row['mean_local_eval_acc'] = sum(client_extra.values()) / len(client_extra) if client_extra else None
            row['macro_accuracy'] = row['mean_local_eval_acc']
        return row

    def log_row(row):
        history.append(row)
        with hist_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
        atomic_json(out_dir / 'history.json', history)

    def checkpoint(rnd, name):
        # Evaluation may leave a local adapter in the model; explicitly choose the stored state.
        load_federated_state_(model, global_adapter)
        state = {'schema_version': 1, 'round': rnd, 'next_round': rnd + 1, 'mode': mode,
                 'config': cfg, 'config_signature': config_signature(cfg), 'split_hash': split_hash,
                 'run_id': run_id, 'checkpoint_dir': str(ckpt_dir),
                 'adapter': global_adapter, 'client_adapters': client_adapters,
                 'adaptation_state': {k: v.detach().cpu().clone() for k, v in model.named_parameters()
                                      if 'lora_' in k or k.startswith('head.')},
                 'rng': capture_rng(device), 'client_rng': rng.bit_generator.state,
                 'strategy_state': getattr(strategy, 'v', None),
                 'compressor_state': compressor.err if compressor else None,
                 'cumulative': cumulative, 'history': history}
        save_checkpoint(ckpt_dir / name, state)

    print(f"[setup] mode={mode} clients={n_clients} train_sizes={[len(c['train']) for c in client_data]} checkpoint_dir={ckpt_dir}")
    if not resume:
        initial = eval_all(-1, [])
        initial['cumulative_budget'] = dict(cumulative)
        log_row(initial)
        checkpoint(-1, 'adapter_initial.pt')
    rounds = 0 if mode == 'untrained' else fed_cfg['rounds']
    for rnd in range(start_round, rounds):
        t0 = time.monotonic()
        selected = (sorted(int(c) for c in rng.choice(n_clients, max(1, round(participation * n_clients)), replace=False))
                    if mode == 'federated' else [0] if mode == 'centralized' else list(range(n_clients)))
        if mode == 'federated':
            strategy.set_global(global_adapter)
        updates, train_losses, upload_bytes = [], {}, 0
        budget = {k: 0 for k in ('steps', 'examples_seen', 'tokens_seen', 'supervised_targets', 'skipped_examples')}
        for cid in selected:
            load_federated_state_(model, client_adapters[cid] if mode == 'local_only' else global_adapter)
            state, stats = local_train(model, central_train if mode == 'centralized' else client_data[cid]['train'],
                                       optim_cfg, fed_cfg, pad_id, device, autocast_dtype,
                                       seed=cfg.get('seed', 0) + 1000 * rnd + cid,
                                       strategy=strategy if mode == 'federated' else None)
            client_adapters[cid] = state
            if mode == 'centralized':
                global_adapter = state
            train_losses[cid] = stats['loss']
            for key in budget:
                budget[key] += stats.get(key, 0)
            if mode == 'federated':
                delta = {k: state[k] - global_adapter[k] for k in state}
                upload_bytes += compressor.encoded_nbytes(delta) if compressor else sum(t.numel() * t.element_size() for t in delta.values())
                updates.append((compressor.compress(cid, delta) if compressor else delta, stats['num_examples']))
        if mode == 'federated':
            global_adapter = strategy.server_update(global_adapter, updates)
        training_seconds = time.monotonic() - t0
        row = eval_all(rnd, selected)
        row.update(client_train_loss=train_losses, training_budget=budget, training_seconds=training_seconds,
                   upload_bytes=upload_bytes, download_bytes=adapter_bytes * len(selected) if mode == 'federated' else 0,
                   communication_is_estimate=True, seconds=time.monotonic() - t0)
        for key, value in budget.items():
            cumulative[key] += value
        cumulative['upload_bytes'] += row['upload_bytes']
        cumulative['download_bytes'] += row['download_bytes']
        cumulative['training_seconds'] += training_seconds
        row['cumulative_budget'] = dict(cumulative)
        log_row(row)
        print(f"[round {rnd + 1}/{rounds}] validation_loss={row.get('global_eval_loss')} macro_accuracy={row.get('macro_accuracy')} steps={budget['steps']}")
        # Main recipes save every completed round. Optional recipes may choose a coarser interval.
        if (rnd + 1) % eval_cfg.get('save_every_rounds', 1) == 0 or rnd == rounds - 1:
            checkpoint(rnd, f'adapter_round{rnd}.pt')
    checkpoint(rounds - 1, 'adapter_final.pt')
    final = {'evaluation_split': 'test', 'clients': {}, 'mode': mode,
             'evaluated_checkpoint': cfg.get('evaluation_checkpoint'),
             'classification_baseline_note': 'Untrained classifier is a random head, not native intent understanding.' if task_type == 'cls' and mode == 'untrained' and not cfg.get('evaluation_checkpoint') else None}
    if mode != 'local_only' and data['eval_examples']:
        load_federated_state_(model, global_adapter)
        loss, extra = evaluate(model, data['eval_examples'], pad_id, device, eval_cfg['batch_size'], autocast_dtype)
        final.update(loss=loss, **{'accuracy' if task_type == 'cls' else 'ppl': extra})
    for cid, client in enumerate(client_data):
        test = [x for x, y in zip(data['eval_examples'], data['eval_labels']) if y in client['domains']]
        if test:
            load_federated_state_(model, client_adapters[cid] if mode == 'local_only' else global_adapter)
            loss, extra = evaluate(model, test, pad_id, device, eval_cfg['batch_size'], autocast_dtype)
            final['clients'][cid] = {'domains': client['domains'], 'loss': loss,
                                    'accuracy' if task_type == 'cls' else 'ppl': extra, 'n': len(test)}
    if task_type == 'cls':
        final['macro_accuracy'] = sum(x['accuracy'] for x in final['clients'].values()) / len(final['clients'])
    if mode == 'centralized':
        uploaded = sum(len(json.dumps(x, ensure_ascii=False).encode('utf-8')) for x in central_train)
        final['communication'] = {'upload_bytes': uploaded, 'download_bytes': adapter_bytes * n_clients,
                                  'protocol': 'One-time encoded training JSON upload plus final adapter distribution',
                                  'communication_is_estimate': True}
    else:
        final['communication'] = {k: cumulative[k] for k in ('upload_bytes', 'download_bytes')}
    final['cumulative_budget'] = cumulative
    if eval_cfg.get('generate'):
        if task_type != 'lm' or tok is None or mode == 'local_only':
            raise ValueError('Generation requires a real LM tokenizer and one global adapter')
        from ..eval.generation import generate_answers
        load_federated_state_(model, global_adapter)
        generate_answers(model, tok, data, cfg, out_dir, device)
    atomic_json(out_dir / 'final_test.json', final)
    print(f'[done] {out_dir.resolve()}')
    return history
