"""Explicit small real-model gate; output and reduced budgets cannot be mistaken for formal runs."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fedlora.config import load_config, deep_update, parse_dot_overrides
from fedlora.fed.loop import run


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True)
    ap.add_argument('--train-per-client', type=int, default=4)
    ap.add_argument('--eval-per-client', type=int, default=2)
    ap.add_argument('--set', nargs='*', default=[])
    args = ap.parse_args()
    cfg = load_config(args.config)
    cfg = deep_update(cfg, {'output_dir': f"outputs/gates/{cfg['data']['task']}", 'fed': {'rounds': 1},
                            'eval': {'generate': False}})
    cfg = deep_update(cfg, parse_dot_overrides(args.set))
    cfg['gate'] = {'max_train_per_client': args.train_per_client, 'max_eval_per_client': args.eval_per_client}
    run(cfg)


if __name__ == '__main__':
    main()
