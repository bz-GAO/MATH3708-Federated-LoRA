#!/usr/bin/env bash
# Foreground launcher; no downloads or training unless explicitly requested.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
set -a
if [[ -f .env ]]; then source .env; else source .env.example; fi
set +a
PYTHON=${PYTHON:-$ROOT/.venv/bin/python}
export PYTHONNOUSERSITE=1

dry_run=false
if [[ ${1:-} == --dry-run ]]; then dry_run=true; shift; fi
action=${1:-check}
if (( $# )); then shift; fi
case "$action" in
  prepare|evaluate|gate|train|seeds)
    task=${1:-}
    case "$task" in
      dolly) config=configs/a100.yaml; gpu=$DOLLY_GPU ;;
      massive) config=configs/a100_massive.yaml; gpu=$MASSIVE_GPU ;;
      *) echo 'Task must be dolly or massive' >&2; exit 2 ;;
    esac
    shift
    if [[ ! $gpu =~ ^[0-9]+$ ]]; then
      echo 'Each task must select one GPU index; multi-GPU training is not implemented.' >&2
      exit 2
    fi
    entry=scripts/train.py
    if [[ $action == seeds ]]; then entry=scripts/run_seeds.py; fi
    if [[ $action == gate ]]; then entry=scripts/gate.py; fi
    if [[ $action == prepare ]]; then entry=scripts/prepare_data.py; fi
    if [[ $action == evaluate ]]; then entry=scripts/evaluate.py; fi
    if [[ $action == prepare ]]; then gpu=; fi
    command=(env -u PYTHONPATH -u PYTHONHOME CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" -u "$entry" --config "$config" "$@")
    ;;
  smoke)
    command=(env -u PYTHONPATH -u PYTHONHOME CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 "$PYTHON" scripts/train.py --config configs/smoke.yaml "$@")
    ;;
  test)
    command=(env -u PYTHONPATH -u PYTHONHOME CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 "$PYTHON" -m pytest -q "$@")
    ;;
  check)
    if (( $# )); then echo 'check takes no arguments' >&2; exit 2; fi
    command=(env -u PYTHONPATH -u PYTHONHOME CUDA_VISIBLE_DEVICES= "$PYTHON" -)
    ;;
  *)
    echo 'Usage: bash scripts/server.sh [--dry-run] {check|test|smoke|prepare TASK|evaluate TASK|gate TASK|train TASK|seeds TASK} [arguments]' >&2
    exit 2
    ;;
esac
if $dry_run; then printf '%q ' "${command[@]}"; printf '\n'; exit 0; fi
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo 'Project Python not found. Create .venv using docs/SERVER_GUIDE.md or explicitly set PYTHON.' >&2
  exit 2
fi
if [[ $action != check ]]; then exec "${command[@]}"; fi

# Metadata only: no torch import, CUDA context, cache creation, or network access.
printf 'Project: %s\nDolly GPU: %s; MASSIVE GPU: %s (presets only)\nHF_HOME: %s\nHF_DATASETS_CACHE: %s\n' "$ROOT" "$DOLLY_GPU" "$MASSIVE_GPU" "$HF_HOME" "$HF_DATASETS_CACHE"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv
"${command[@]}" <<'PY'
import importlib.metadata
import json
import platform
import sys

versions = {"python": platform.python_version(), "executable": sys.executable}
missing = []
for package in ("torch", "transformers", "peft", "datasets", "numpy", "pyyaml", "pytest"):
    try:
        versions[package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        missing.append(package)
print(json.dumps({"versions": versions, "missing": missing}, indent=2))
sys.exit(bool(missing))
PY
