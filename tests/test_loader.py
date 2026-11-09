"""模型挂载相关测试：FFA-LoRA 冻结 A。"""
from transformers import LlamaConfig, LlamaForCausalLM

from fedlora.models.loader import attach_lora


def _tiny():
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=32))


def test_default_lora_trains_a_and_b():
    pm = attach_lora(_tiny(), {"r": 2, "alpha": 4, "dropout": 0.0,
                               "target_modules": ["q_proj", "v_proj"]})
    trainable = {n for n, p in pm.named_parameters() if p.requires_grad}
    assert any("lora_A" in n for n in trainable)
    assert any("lora_B" in n for n in trainable)


def test_ffa_freezes_a():
    pm = attach_lora(_tiny(), {"r": 2, "alpha": 4, "dropout": 0.0,
                               "target_modules": ["q_proj", "v_proj"], "ffa": True})
    trainable = {n for n, p in pm.named_parameters() if p.requires_grad}
    assert all("lora_A" not in n for n in trainable), "FFA 下 A 必须冻结"
    assert any("lora_B" in n for n in trainable), "FFA 下 B 仍可训练"
