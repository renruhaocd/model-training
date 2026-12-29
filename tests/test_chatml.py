# -*- coding: utf-8 -*-
"""ChatML 渲染与掩码对齐测试（锁死多轮掩码错位 bug）。"""
import common


def test_render_exact():
    msgs = [{"role": "system", "content": "S"},
            {"role": "user", "content": "U"},
            {"role": "assistant", "content": "A"}]
    expect = ("<|im_start|>system\nS<|im_end|>\n"
              "<|im_start|>user\nU<|im_end|>\n"
              "<|im_start|>assistant\nA<|im_end|>\n")
    assert common.render(msgs) == expect


def test_mask_single_turn(real_tokenizer):
    tok = real_tokenizer
    ids = common.get_special_ids(tok)
    msgs = [{"role": "system", "content": "你是助手"},
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好呀"}]
    ex = common.encode_with_mask(msgs, tok, 512, ids)
    assert ex is not None
    sup = [t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100]
    text = tok.decode(sup)
    assert "你好呀" in text                       # assistant 内容被监督
    assert text.rstrip().endswith("<|im_end|>")   # 含结束符（学会停止）
    assert "你是助手" not in text and "你好\n" not in text  # system/user 不被监督


def test_mask_multi_turn(real_tokenizer):
    tok = real_tokenizer
    ids = common.get_special_ids(tok)
    msgs = [{"role": "user", "content": "第一问"},
            {"role": "assistant", "content": "第一答"},
            {"role": "user", "content": "第二问"},
            {"role": "assistant", "content": "第二答"}]
    ex = common.encode_with_mask(msgs, tok, 512, ids)
    sup = [t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100]
    text = tok.decode(sup)
    # 两轮 assistant 都被监督，且各自闭合；user 内容不出现
    assert "第一答" in text and "第二答" in text
    assert text.count("<|im_end|>") == 2
    assert "第一问" not in text and "第二问" not in text


def test_overlong_dropped(real_tokenizer):
    tok = real_tokenizer
    ids = common.get_special_ids(tok)
    msgs = [{"role": "user", "content": "问"},
            {"role": "assistant", "content": "答" * 500}]
    assert common.encode_with_mask(msgs, tok, 64, ids) is None   # 超长丢弃而非截断