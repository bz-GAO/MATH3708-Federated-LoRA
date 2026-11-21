"""判别式任务的封装：冻结底座 + LoRA 之上挂一个可训练的分类头。

分类头是小矩阵（hidden_size × n_classes，几十 KB），随 LoRA 适配器一起被
联邦平均（见 agg.get_federated_state_dict：收集一切 requires_grad 的参数）。
"""
import torch


class ClsModel(torch.nn.Module):
    def __init__(self, backbone, hidden_size, n_classes):
        super().__init__()
        self.backbone = backbone
        self.head = torch.nn.Linear(hidden_size, n_classes, bias=False)

    def forward(self, input_ids, attention_mask=None, **kw):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                            output_hidden_states=True, use_cache=False)
        h = out.hidden_states[-1]                       # (B, L, H)
        last = attention_mask.sum(1) - 1                # 每条序列最后一个非 pad 位置
        h_last = h[torch.arange(h.size(0), device=h.device), last]
        return self.head(h_last)                        # (B, n_classes)
