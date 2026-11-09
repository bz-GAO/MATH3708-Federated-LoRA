"""批处理单元测试：prompt mask、监督 token 保护、cls 标签。"""
import pytest
from fedlora.fed.client import make_batches


def test_prompt_masking():
    examples = [
        {"input_ids": [10, 11, 12], "prompt_len": 2},
        {"input_ids": [20, 21], "prompt_len": 1},
    ]
    batch = next(make_batches(examples, batch_size=4, pad_id=0, shuffle=False))
    labels = batch["labels"]
    assert labels[0, :2].tolist() == [-100, -100]   # prompt 不计 loss
    assert labels[0, 2].item() == 12                # 回答部分保留监督
    assert labels[1, 0].item() == -100
    assert labels[1, 1].item() == 21
    assert labels[1, 2].item() == -100              # pad 部分为 -100


def test_prompt_without_response_is_rejected():
    with pytest.raises(ValueError, match="No response"):
        next(make_batches([{"input_ids": [5,6], "prompt_len": 5}],4,0))


def test_no_prompt_len_means_full_supervision():
    examples = [{"input_ids": [5, 6]}]
    batch = next(make_batches(examples, batch_size=4, pad_id=0, shuffle=False))
    assert batch["labels"][0].tolist() == [5, 6]


def test_cls_batches_have_class_labels():
    examples = [{"input_ids": [5, 6], "cls": 1}, {"input_ids": [7], "cls": 0}]
    batch = next(make_batches(examples, batch_size=4, pad_id=0, shuffle=False))
    assert batch["labels"].dim() == 1
    assert batch["labels"].tolist() == [1, 0]
