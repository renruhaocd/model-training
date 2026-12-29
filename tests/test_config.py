# -*- coding: utf-8 -*-
"""配置优先级与校验测试。"""
import pytest
import common


def test_cli_overrides_yaml():
    # config.yaml 里 optim.lr=1e-4；CLI --set 应覆盖为最高优先级
    cfg = common.load_config(sets=["optim.lr=2e-4", "runtime.max_samples=200"])
    assert cfg["optim"]["lr"] == 2e-4
    assert cfg["runtime"]["max_samples"] == 200


def test_defaults_present():
    cfg = common.load_config(sets=[])
    assert cfg["lora"]["r"] == 16                 # 默认值来自 DEFAULTS
    assert "q_proj" in cfg["lora"]["target_modules"]


def test_invalid_lr_raises():
    cfg = common.load_config(sets=["optim.lr=-1"])
    with pytest.raises(common.ConfigError):
        common.validate_config(cfg)


def test_invalid_val_ratio_raises():
    cfg = common.load_config(sets=["data.val_ratio=0"])   # 0 无法保证验证集
    with pytest.raises(common.ConfigError):
        common.validate_config(cfg)


def test_set_type_parsing():
    cfg = common.load_config(sets=["optim.epochs=3", "runtime.resume_from="])
    assert cfg["optim"]["epochs"] == 3            # 字符串 "3" 解析为 int
    assert isinstance(cfg["optim"]["epochs"], int)


def test_set_scientific_notation():
    # 回归：无小数点科学计数法（1e-4）必须解析为 float，而非字符串
    cfg = common.load_config(sets=["optim.lr=1e-4", "optim.weight_decay=2.5e-2"])
    assert isinstance(cfg["optim"]["lr"], float) and cfg["optim"]["lr"] == 1e-4
    assert cfg["optim"]["weight_decay"] == 2.5e-2