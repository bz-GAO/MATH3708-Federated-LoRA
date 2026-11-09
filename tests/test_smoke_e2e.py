"""端到端冒烟：微型模型 + 合成数据，CPU 上几秒跑完，验证整条流水线。全程零下载零联网。"""
from pathlib import Path

import torch

from fedlora.config import deep_update, load_config
from fedlora.fed.loop import run

ROOT = Path(__file__).resolve().parents[1]


def test_smoke_end_to_end(tmp_path):
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    cfg = deep_update(cfg, {"output_dir": str(tmp_path / "out")})
    history = run(cfg)

    assert len(history) == cfg["fed"]["rounds"] + 1  # 含 round=-1 的初始评估
    first, last = history[0], history[-1]
    assert first["mean_local_eval_loss"] is not None
    # 冒烟的核心验收：训练后 loss 必须可见地下降，否则流水线哪里接错了
    assert last["mean_local_eval_loss"] < first["mean_local_eval_loss"]
    for v in last["client_local_eval_loss"].values():
        assert v == v and abs(v) < 1e6  # 有限值
    assert (tmp_path / "out" / "history.json").exists()
    assert (tmp_path / "out" / "adapter_final.pt").exists()


def test_centralized_mode_runs(tmp_path):
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    cfg = deep_update(cfg, {"output_dir": str(tmp_path / "out"),
                            "fed": {"mode": "centralized", "rounds": 1}})
    history = run(cfg)
    assert len(history) == 2
    assert "global_eval_loss" in history[-1]


def test_local_only_mode_runs(tmp_path):
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    cfg = deep_update(cfg, {"output_dir": str(tmp_path / "out"),
                            "fed": {"mode": "local_only", "rounds": 1}})
    history = run(cfg)
    assert len(history) == 2
    assert "global_eval_loss" not in history[-1]


def test_fedavgm_and_quantized_upload_runs(tmp_path):
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    cfg = deep_update(cfg, {"output_dir": str(tmp_path / "out"),
                            "fed": {"strategy": "fedavgm", "upload_bits": 8}})
    history = run(cfg)
    last = history[-1]
    assert last["mean_local_eval_loss"] is not None
    for v in last["client_local_eval_loss"].values():
        assert v == v and abs(v) < 1e6
    assert history[-1]["upload_bytes"] > 0


def test_ffa_e2e_only_b_in_adapter_state(tmp_path):
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    cfg = deep_update(cfg, {"output_dir": str(tmp_path / "out"),
                            "model": {"lora": {"ffa": True}}})
    history = run(cfg)
    assert history[-1]["mean_local_eval_loss"] is not None
    sd = torch.load(tmp_path / "out" / "adapter_final.pt", weights_only=True)["adapter"]
    assert sd and all("lora_A" not in k for k in sd)
