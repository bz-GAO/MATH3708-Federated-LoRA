"""训练入口：python scripts/train.py --config configs/smoke.yaml [--set key=value ...]"""
import argparse
import sys
from pathlib import Path

# 让 scripts 直接可用（无需 pip install）；正规安装用 pip install -e . 亦可
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fedlora.config import deep_update, load_config, parse_dot_overrides  # noqa: E402
from fedlora.fed.loop import run  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="YAML 配置文件路径")
    ap.add_argument("--set", nargs="*", default=[],
                    help="覆盖配置项，如 --set fed.rounds=20 data.task=dolly")
    ap.add_argument("--resume", help="完整轮次检查点路径")
    args = ap.parse_args(argv)
    cfg = deep_update(load_config(args.config), parse_dot_overrides(args.set))
    if args.resume:
        cfg["resume"] = args.resume
    run(cfg)


if __name__ == "__main__":
    main()
