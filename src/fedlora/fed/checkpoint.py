"""Atomic, round-boundary checkpoints; never pickle a frozen pretrained backbone."""
import hashlib
import os
import random
from pathlib import Path

import numpy as np
import torch

from ..data.prepare import atomic_json


def capture_rng(device):
    state = np.random.get_state()
    return {'python': random.getstate(),
            'numpy': [state[0], state[1].tolist(), state[2], state[3], state[4]],
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if device.type == 'cuda' else []}


def restore_rng(state):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def config_signature(cfg):
    import copy
    import json
    cfg = copy.deepcopy(cfg)
    for key in ('output_dir', 'checkpoint_dir', 'resume', 'evaluation_checkpoint'):
        cfg.pop(key, None)
    cfg['fed'].pop('rounds', None)
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def save_checkpoint(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('wb') as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    # Verify the serialized state can be decoded before publishing it.
    loaded = torch.load(temp, map_location='cpu', weights_only=True)
    if loaded.get('next_round') != state['next_round']:
        raise ValueError('Incomplete checkpoint')
    temp.replace(path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    atomic_json(path.with_suffix('.complete.json'), {'file': path.name, 'sha256': sha,
                                                     'next_round': state['next_round']})
    atomic_json(path.parent / 'latest.json', {'file': path.name, 'sha256': sha,
                                            'next_round': state['next_round']})


def read_checkpoint(path):
    import json
    path = Path(path)
    marker = path.with_suffix('.complete.json')
    if not marker.is_file():
        raise ValueError(f'Checkpoint has no completion marker: {path}')
    info = json.loads(marker.read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != info['sha256']:
        raise ValueError('Checkpoint hash mismatch')
    return torch.load(path, map_location='cpu', weights_only=True)
