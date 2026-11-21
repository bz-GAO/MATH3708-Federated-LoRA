"""Evaluate the unadapted baseline or a completed adapter checkpoint; never train."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fedlora.config import load_config, deep_update, parse_dot_overrides
from fedlora.fed.loop import run


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument('--untrained', action='store_true')
    source.add_argument('--checkpoint')
    ap.add_argument('--generate', action='store_true')
    ap.add_argument('--set', nargs='*', default=[])
    args = ap.parse_args()
    cfg = deep_update(load_config(args.config), parse_dot_overrides(args.set))
    cfg['fed']['mode'] = 'untrained'
    cfg['evaluation_checkpoint'] = args.checkpoint
    cfg['eval']['generate'] = args.generate
    run(cfg)


if __name__ == '__main__':
    main()
