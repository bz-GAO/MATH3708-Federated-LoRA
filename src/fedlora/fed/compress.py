"""通信层：客户端上传 delta 的量化压缩 + 误差反馈（error feedback）。

逐张量对称量化（int8/int4）。误差反馈（Karimireddy et al. 2019 的 EF 机制）
把量化残差留在客户端、下次上传时补偿——长期不丢失信息，
这是"低比特上传仍能收敛"的关键。

服务器拿到的永远是反量化后的增量（fp32），聚合逻辑无需感知压缩的存在。
"""
import torch


class QuantCompressor:
    def __init__(self, bits=8):
        if bits not in (8, 4):
            raise ValueError("upload_bits 只支持 8 或 4")
        self.bits = int(bits)
        self.err = {}  # cid -> {key: 量化残差}，按客户端记忆

    def encoded_nbytes(self, delta):
        """Estimated packed payload: per-tensor values + float32 scale; no transport headers."""
        return sum((v.numel() * self.bits + 7) // 8 + 4 for v in delta.values())

    def compress(self, cid, delta):
        """delta（fp32 dict）-> 反量化后的近似 delta。残差累积进 self.err[cid]。"""
        e = self.err.setdefault(cid, {})
        qmax = 2 ** (self.bits - 1) - 1
        out = {}
        for k, v in delta.items():
            x = v.float() + e.get(k, torch.zeros_like(v, dtype=torch.float32))
            amax = x.abs().max().item()
            scale = max(amax / qmax, 1e-12)
            dq = torch.clamp(torch.round(x / scale), -qmax, qmax) * scale
            e[k] = x - dq
            out[k] = dq
        return out


def build_compressor(fed_cfg):
    """config: fed.upload_bits ∈ {null, 8, 4}。null/缺省 = 不压缩。"""
    bits = (fed_cfg or {}).get("upload_bits")
    return QuantCompressor(bits) if bits else None
