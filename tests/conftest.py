# -*- coding: utf-8 -*-
"""pytest 共享夹具：路径注入、真实 tokenizer、微型模型生成、配置构造助手。"""
import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent          # 项目根
sys.path.insert(0, str(ROOT / "scripts"))              # 让测试能 import common/prepare/...

import common  # noqa: E402


@pytest.fixture(scope="session")
def real_tokenizer():
    """真实基座 tokenizer（长度过滤/掩码测试用；只读，秒级加载）。"""
    from transformers import AutoTokenizer
    cfg = common.load_config()
    return AutoTokenizer.from_pretrained(str(common.resolve_path(cfg["model"]["path"])))


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory):
    """生成微型随机初始化 Qwen3 模型（2 层 hidden64）+ 真实 tokenizer 副本。
    用于 e2e 全链路秒级跑通，不依赖 1.2GB 真实权重。会话级生成一次。"""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM, AutoTokenizer
    d = tmp_path_factory.mktemp("tiny_model")
    cfg = Qwen3Config(
        vocab_size=151936,          # 与真实词表一致，保证 tokenizer id 有效
        hidden_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=128, head_dim=16,
        max_position_embeddings=1024, tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(cfg)
    model.save_pretrained(str(d))
    # 复制真实 tokenizer（含特殊 token），使 prepare/eval 口径一致
    rcfg = common.load_config()
    tok = AutoTokenizer.from_pretrained(str(common.resolve_path(rcfg["model"]["path"])))
    tok.save_pretrained(str(d))
    return d


def make_cfg(**overrides):
    """构造测试配置：在 config.json 基础上按点号路径覆盖。
    运行时已无命令行覆盖，这是测试专用的构造助手。返回 dict。"""
    cfg = copy.deepcopy(common.load_config())
    for key, value in overrides.items():
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return cfg


@pytest.fixture
def fixture_sources():
    """小样本数据源配置（messages + query_response），供 prepare/e2e 使用。"""
    fx = ROOT / "tests" / "fixtures"
    return [
        {"name": "msg", "path": str(fx / "messages_sample.jsonl"),
         "format": "messages", "take": 100},
        {"name": "qr", "path": str(fx / "qr_sample.jsonl"),
         "format": "query_response", "take": 100},
    ]