"""配置加载：YAML + 命令行点号覆盖。"""
import copy
import os
import re

import yaml


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return expand_environment(yaml.safe_load(f) or {})


def deep_update(base, updates):
    """递归合并：updates 里的键覆盖 base，其余保留。"""
    out = copy.deepcopy(base)
    for k, v in (updates or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def parse_dot_overrides(pairs):
    """["fed.rounds=3", "data.task=dolly"] -> 嵌套 dict。值按 YAML 解析，数字/布尔自动转型。"""
    out = {}
    for pair in pairs or []:
        key, sep, raw = pair.partition("=")
        if not key or not sep:
            raise ValueError(f"覆盖参数需要 key=value 形式，收到: {pair!r}")
        try:
            value = yaml.safe_load(raw)
        except yaml.YAMLError:
            value = raw
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return out


def expand_environment(value):
    """Expand machine-local paths without embedding them in tracked YAML."""
    if isinstance(value, dict):
        return {k: expand_environment(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_environment(v) for v in value]
    if isinstance(value, str):
        result = os.path.expandvars(value)
        if re.search(r"\$\{[^}]+\}", result):
            raise ValueError(f"Unset environment variable in {value!r}; source .env first")
        return result
    return value
