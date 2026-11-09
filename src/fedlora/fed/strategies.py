"""联邦策略扩展点：想复现论文里的改进方法，在这里加一个类 + config 一行即可。

接口：
  set_global(state)            每轮广播后由主循环调用，注入本轮全局参数（客户端侧钩子）
  penalty(model)               加到本地 loss 上的惩罚项（标量，如 FedProx 近端项）
  server_update(old, deltas)   服务器端：由各客户端上传的增量得到新全局参数
                               deltas: List[(delta_state, num_examples)]，delta 语义
                               （量化压缩后服务器只能拿到增量，见 compress.py）

内置：
  FedAvg  默认；old + 按样本量加权平均的 delta（数学上等价于直接加权平均绝对值）
  FedAvgM 服务器动量（FedAvgM/FedAdam 思路，Reddi et al. ICLR 2021）：
          v = beta*v + avg(delta)，new = old + server_lr*v，抹平 non-IID 更新震荡
  FedProx 近端项（Li et al. MLSys 2020）：本地目标加 mu/2*||w - w_global||^2
"""
import torch

from .agg import fedavg


class FedAvg:
    name = "fedavg"

    def set_global(self, state):
        pass

    def penalty(self, model):
        return 0.0

    def server_update(self, old_state, deltas):
        avg = fedavg(deltas)
        return {k: old_state[k] + avg[k] for k in old_state}


class FedAvgM(FedAvg):
    name = "fedavgm"

    def __init__(self, beta=0.9, server_lr=1.0):
        self.beta = float(beta)
        self.server_lr = float(server_lr)
        self.v = None  # 服务器动量 buffer，跨轮持续

    def server_update(self, old_state, deltas):
        avg = fedavg(deltas)
        if self.v is None:
            self.v = {k: torch.zeros_like(avg[k]) for k in avg}
        for k in avg:
            self.v[k] = self.beta * self.v[k] + avg[k]
        return {k: old_state[k] + self.server_lr * self.v[k] for k in old_state}


class FedProx(FedAvg):
    name = "fedprox"

    def __init__(self, mu=0.01):
        self.mu = float(mu)
        self.global_state = None

    def set_global(self, state):
        self.global_state = state

    def penalty(self, model):
        if not self.global_state:
            return 0.0
        total = None
        for k, p in model.named_parameters():
            if not p.requires_grad or k not in self.global_state:
                continue
            g = self.global_state[k].to(device=p.device, dtype=p.dtype)
            d = p - g
            s = (d * d).sum()
            total = s if total is None else total + s
        return 0.5 * self.mu * total if total is not None else 0.0


def build_strategy(fed_cfg):
    fed_cfg = fed_cfg or {}
    name = fed_cfg.get("strategy", "fedavg")
    if name == "fedavg":
        return FedAvg()
    if name == "fedavgm":
        return FedAvgM(beta=fed_cfg.get("momentum_beta", 0.9),
                       server_lr=fed_cfg.get("server_lr", 1.0))
    if name == "fedprox":
        return FedProx(mu=fed_cfg.get("fedprox_mu", 0.01))
    raise ValueError(f"未知联邦策略 {name!r}：在 src/fedlora/fed/strategies.py 注册")
