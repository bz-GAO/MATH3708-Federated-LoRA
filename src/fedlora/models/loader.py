"""模型构建：本地离线微型 Llama（冒烟用，不联网）或 HF 预训练模型 + LoRA。"""
import torch


TINY_DEFAULTS = dict(
    vocab_size=256, hidden_size=32, intermediate_size=64,
    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
    max_position_embeddings=128,
)


def build_model_and_tokenizer(cfg, seed=0):
    """返回 (model, tokenizer)；微型模型路径 tokenizer 为 None。"""
    if cfg.get("tiny_random"):
        from transformers import LlamaConfig, LlamaForCausalLM

        kw = {**TINY_DEFAULTS, **(cfg.get("tiny") or {})}
        torch.manual_seed(seed)
        model = LlamaForCausalLM(LlamaConfig(
            **kw, bos_token_id=1, eos_token_id=2, pad_token_id=0))
        return model, None

    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = cfg["name"]
    kwargs = {"attn_implementation": cfg.get("attn_implementation", "eager")}
    if cfg.get("load_in_4bit"):
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def attach_lora(model, lora_cfg, quantized=False):
    from peft import LoraConfig, get_peft_model

    if quantized:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model)
    conf = LoraConfig(
        r=lora_cfg["r"], lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg.get("dropout", 0.0),
        target_modules=list(lora_cfg["target_modules"]),
        bias="none", task_type="CAUSAL_LM",
        use_dora=lora_cfg.get("use_dora", False))
    peft_model = get_peft_model(model, conf)
    if lora_cfg.get("ffa"):
        # FFA-LoRA（ICLR 2024）：A 冻结在随机初始化、不训练不聚合，只训/只聚合 B。
        # 仿真里单一模型对象天然保证所有客户端共享同一个 A；聚合按 requires_grad
        # 收集参数（agg.get_federated_state_dict），A 自动排除。
        for name, p in peft_model.named_parameters():
            if "lora_A" in name:
                p.requires_grad_(False)
    return peft_model
