"""CPU-only preparation; official tokenizer, fixed partitions, no model weights or GPU."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fedlora.config import load_config, deep_update, parse_dot_overrides
from fedlora.models.loader import load_tokenizer
from fedlora.data.prepare import prepare


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--set', nargs='*', default=[])
    args = ap.parse_args()
    cfg = deep_update(load_config(args.config), parse_dot_overrides(args.set))
    print(json.dumps(prepare(cfg, load_tokenizer(cfg['model']), args.force), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
