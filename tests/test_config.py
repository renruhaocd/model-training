# -*- coding: utf-8 -*-
"""配置加载与校验测试。参数只来自 config.json（无命令行覆盖）。"""
import copy

import pytest

import common


def test_file_overrides_defaults():
    # config.json 的 optim.lr 覆盖 DEFAULTS，且保持 float
    cfg = common.load_config()
    assert isinstance(cfg["optim"]["lr"], float)
    assert cfg["optim"]["lr"] == 1e-4


def test_defaults_present():
    # 具体数值随 config.py 调整，测试只验证"默认值被合并进来且类型正确"
    cfg = common.load_config()
    assert isinstance(cfg["lora"]["r"], int) and cfg["lora"]["r"] >= 1
    assert "q_proj" in cfg["lora"]["target_modules"]   # config.py 未写此项，只能来自 DEFAULTS


def test_invalid_lr_raises():
    cfg = copy.deepcopy(common.load_config())
    cfg["optim"]["lr"] = -1
    with pytest.raises(common.ConfigError):
        common.validate_config(cfg)


def test_invalid_val_ratio_raises():
    cfg = copy.deepcopy(common.load_config())
    cfg["data"]["val_ratio"] = 0                  # 0 无法保证验证集
    with pytest.raises(common.ConfigError):
        common.validate_config(cfg)


def test_validate_collects_all_errors():
    # 一次报出全部错误，而不是遇到第一个就抛
    cfg = copy.deepcopy(common.load_config())
    cfg["optim"]["lr"] = -1
    cfg["data"]["max_length"] = 8
    with pytest.raises(common.ConfigError) as e:
        common.validate_config(cfg)
    msg = str(e.value)
    assert "optim.lr" in msg and "data.max_length" in msg


def test_load_config_is_isolated():
    # 每次都返回新对象，改一份不影响下一次加载
    a = common.load_config()
    a["optim"]["lr"] = 999
    assert common.load_config()["optim"]["lr"] != 999


def test_config_object_from_py(tmp_path):
    # .py 配置文件：能写注释，取到的是模块级字典
    p = tmp_path / "c.py"
    p.write_text(
        '# 注释随便写\n'
        'CONFIG = {\n'
        '    "a": 1,                      # 行尾注释\n'
        '    "s": "x#y",                  # 字符串里的 # 不是注释\n'
        '    "big": 4 * 1024,             # 能写表达式\n'
        '}\n', encoding="utf-8")
    data = common.load_config_object(p, "CONFIG")
    assert data == {"a": 1, "s": "x#y", "big": 4096}


def test_config_object_missing_raises(tmp_path):
    # 模块里没定义这个对象（比如写成了别的名字）必须报错，不能静默返回空配置
    p = tmp_path / "c.py"
    p.write_text('OTHER = {}\n', encoding="utf-8")
    with pytest.raises(common.ConfigError) as e:
        common.load_config_object(p, "CONFIG")
    assert "CONFIG" in str(e.value)


def test_config_syntax_error_reports_line(tmp_path):
    # 语法错误要报出文件与行号，而不是只抛原始 SyntaxError
    p = tmp_path / "c.py"
    p.write_text('CONFIG = {\n    "a": 1,\n', encoding="utf-8")   # 字典未闭合
    with pytest.raises(common.ConfigError) as e:
        common.load_config_object(p, "CONFIG")
    assert "语法错误" in str(e.value) and "行" in str(e.value)
