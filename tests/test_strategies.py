import pytest
import torch

from fedlora.fed.strategies import FedAvg, FedAvgM, FedProx, build_strategy


class _TwoParam(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Parameter(torch.ones(3))
        self.b = torch.nn.Parameter(torch.zeros(2), requires_grad=False)


def test_fedprox_penalty_zero_at_global():
    m = _TwoParam()
    s = FedProx(mu=0.1)
    s.set_global({k: v.detach().cpu().clone() for k, v in m.named_parameters()})
    assert s.penalty(m).detach().item() == 0.0


def test_fedprox_penalty_positive_and_ignores_frozen():
    m = _TwoParam()
    s = FedProx(mu=0.1)
    # 全局参数全 0：可训练的 a 偏离 1，冻结的 b 也偏离但不应参与
    s.set_global({k: torch.zeros_like(v) for k, v in m.named_parameters()})
    expected = 0.5 * 0.1 * 3.0   # 只有 a 的 3 个元素贡献
    assert torch.allclose(s.penalty(m), torch.tensor(expected))


def test_fedprox_penalty_differentiable():
    m = _TwoParam()
    s = FedProx(mu=0.1)
    s.set_global({k: torch.zeros_like(v) for k, v in m.named_parameters()})
    s.penalty(m).backward()
    assert m.a.grad is not None and m.a.grad.abs().sum() > 0
    assert m.b.grad is None


def test_build_strategy_from_config():
    assert isinstance(build_strategy({}), FedAvg)
    assert isinstance(build_strategy({"strategy": "fedavgm"}), FedAvgM)
    assert isinstance(build_strategy({"strategy": "fedprox", "fedprox_mu": 0.5}), FedProx)
    with pytest.raises(ValueError):
        build_strategy({"strategy": "nope"})


def test_fedavg_server_update_equals_absolute_average():
    """delta 语义的 server_update 必须与旧的"加权平均绝对值"严格等价。"""
    old = {"a": torch.tensor([1.0])}
    out = FedAvg().server_update(old, [({"a": torch.tensor([1.0])}, 1),
                                       ({"a": torch.tensor([3.0])}, 3)])
    # 绝对值等价形式: (1+1)*1/4 + (1+3)*3/4 = 3.5，即 old + (1*1+3*3)/4
    assert torch.allclose(out["a"], torch.tensor([3.5]))


def test_fedavgm_momentum_accumulates():
    s = FedAvgM(beta=0.5, server_lr=1.0)
    old = {"a": torch.tensor([0.0])}
    # 第一轮：v = 0.5*0 + 2.0 = 2.0，new = old + v = 2.0
    new = s.server_update(old, [({"a": torch.tensor([2.0])}, 1)])
    assert new["a"].item() == pytest.approx(2.0)
    # 第二轮再上传 delta=2.0：v = 0.5*2 + 2 = 3.0，new = 2 + 3 = 5.0（动量在累积）
    new2 = s.server_update(new, [({"a": torch.tensor([2.0])}, 1)])
    assert new2["a"].item() == pytest.approx(5.0)
