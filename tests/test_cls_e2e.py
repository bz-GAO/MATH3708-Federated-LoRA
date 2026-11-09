"""判别式（cls）路径的端到端冒烟：mock_cls + 分类头，CPU 上几秒跑完。

类别由样本主要出现的 token 段决定（可学），用 iid 划分保证每个客户端的
本地测试集都含两类，准确率才有意义。
"""
from pathlib import Path

from fedlora.config import deep_update, load_config
from fedlora.fed.loop import run

ROOT = Path(__file__).resolve().parents[1]


def _cls_cfg(tmp_path, **fed_overrides):
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    updates = {"output_dir": str(tmp_path / "out"),
               "data": {"task": "mock_cls", "split": {"method": "iid"}}}
    if fed_overrides:
        updates["fed"] = fed_overrides
    return deep_update(cfg, updates)


def test_cls_end_to_end(tmp_path):
    history = run(_cls_cfg(tmp_path))
    last = history[-1]
    assert "global_eval_acc" in last and "mean_local_eval_acc" in last
    # 随机初始化的分类头起点约 0.5；可学的 token 段结构应显著超过随机
    assert last["global_eval_acc"] > 0.6, \
        f"训练后准确率 {last['global_eval_acc']:.3f} 应明显高于随机水平 0.5"


def test_cls_fedprox_runs(tmp_path):
    history = run(_cls_cfg(tmp_path, mode="federated", strategy="fedprox",
                           fedprox_mu=0.1, rounds=2))
    assert len(history) == 3
    assert history[-1]["global_eval_acc"] is not None


def test_cls_local_only_has_no_global_acc(tmp_path):
    history = run(_cls_cfg(tmp_path, mode="local_only", rounds=1))
    assert "global_eval_acc" not in history[-1]
    assert history[-1]["mean_local_eval_acc"] is not None
