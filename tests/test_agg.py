import pytest
import torch

from fedlora.fed.agg import fedavg, get_federated_state_dict, load_federated_state_


def test_fedavg_weighted_average():
    sd1 = {"a": torch.tensor([1.0, 2.0])}
    sd2 = {"a": torch.tensor([3.0, 4.0])}
    out = fedavg([(sd1, 1), (sd2, 3)])
    # (1*1 + 3*3)/4, (2*1 + 4*3)/4
    assert torch.allclose(out["a"], torch.tensor([2.5, 3.5]))


def test_fedavg_identical_is_idempotent():
    sd = {"a": torch.randn(3)}
    out = fedavg([(sd, 5), (sd, 7)])
    assert torch.allclose(out["a"], sd["a"])


def test_fedavg_empty_raises():
    with pytest.raises(ValueError):
        fedavg([])


def test_get_and_load_roundtrip():
    class _LoraHolder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lora_A = torch.nn.Parameter(torch.zeros(2))
            self.frozen = torch.nn.Parameter(torch.ones(2), requires_grad=False)

    holder = _LoraHolder()
    sd = get_federated_state_dict(holder)
    assert set(sd) == {"lora_A"}, "冻结参数不应被收集进联邦状态"
    load_federated_state_(holder, {"lora_A": torch.tensor([1.5, -2.5])})
    assert torch.allclose(holder.lora_A.data, torch.tensor([1.5, -2.5]))
    assert torch.allclose(holder.frozen.data, torch.ones(2)), "冻结参数不应被写回"
    back = get_federated_state_dict(holder)
    assert torch.allclose(back["lora_A"], torch.tensor([1.5, -2.5]))
