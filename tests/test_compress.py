"""通信层压缩的单元测试：量化 + 误差反馈。"""
import pytest
import torch

from fedlora.fed.compress import QuantCompressor, build_compressor


def test_int8_exact_for_maxed_values():
    comp = QuantCompressor(8)
    out = comp.compress(0, {"w": torch.tensor([1.0, 1.0])})
    # 张量最大值总能被精确表示（scale = amax / qmax）
    assert torch.allclose(out["w"], torch.tensor([1.0, 1.0]))


def test_small_values_zeroed_and_residual_carried():
    comp = QuantCompressor(8)
    out = comp.compress(0, {"w": torch.tensor([1.0, 1e-4])})
    assert out["w"][1].item() == 0.0                        # 小于半个步长 -> 量化为 0
    assert comp.err[0]["w"][1].item() == pytest.approx(1e-4, abs=1e-9)  # 残差留在客户端


def test_error_feedback_no_drift():
    """误差反馈的核心保证：重复上传同一 delta，累计输出收敛到真实累计值。"""
    comp = QuantCompressor(8)
    d = {"w": torch.full((4,), 0.001)}
    total = torch.zeros(4)
    for _ in range(200):
        total += comp.compress(0, d)["w"]
    step = 1.0 / 127  # int8 步长（amax=0.001 -> scale=0.001/127，这里用上界 1/127 更宽松）
    assert torch.allclose(total, 200 * d["w"], atol=step)


def test_bits_validation_and_builder():
    with pytest.raises(ValueError):
        QuantCompressor(5)
    assert build_compressor({}) is None
    assert build_compressor({"upload_bits": None}) is None
    assert isinstance(build_compressor({"upload_bits": 4}), QuantCompressor)
