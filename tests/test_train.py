# -*- coding: utf-8 -*-
"""训练数据组件测试：collate padding、采样器可复现（无需加载模型，快速）。"""
import common


def test_collate_padding():
    batch = [
        {"input_ids": [1, 2, 3], "labels": [-100, 2, 3], "length": 3},
        {"input_ids": [4, 5], "labels": [4, 5], "length": 2},
    ]
    out = common.collate(batch, pad_id=0)
    assert out["input_ids"].shape == (2, 3)
    assert out["input_ids"][1].tolist() == [4, 5, 0]      # 右侧 pad
    assert out["labels"][1].tolist() == [4, 5, -100]      # pad 位不计 loss
    assert out["attention_mask"][1].tolist() == [1, 1, 0]  # pad 位屏蔽


def test_sampler_reproducible():
    lengths = [10, 50, 20, 80, 30, 60, 5, 90, 40, 70] * 3
    a = list(iter(common.LengthGroupedSampler(lengths, 4, seed=42)))
    b = list(iter(common.LengthGroupedSampler(lengths, 4, seed=42)))
    assert a == b                                  # 同种子顺序一致
    assert sorted(a) == list(range(len(lengths)))  # 不丢不重


def test_sampler_groups_by_length():
    lengths = list(range(1, 101))
    batches = list(iter(common.LengthGroupedSampler(lengths, 4, seed=1)))
    # 检查每个 batch 内长度差较小（分桶生效）：平均跨度应远小于全局跨度
    spans = []
    for i in range(0, len(batches), 4):
        grp = batches[i:i + 4]
        ls = [lengths[j] for j in grp]
        spans.append(max(ls) - min(ls))
    assert sum(spans) / len(spans) < 30            # 全局跨度 99，分桶后应显著更小