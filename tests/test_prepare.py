# -*- coding: utf-8 -*-
"""prepare 阶段测试：版本递增、不覆盖、长度过滤、身份替换、必有验证集。"""
import json
import logging

import pytest
import common
import prepare

log = logging.getLogger("test")


def _cfg(tmp_path, fixture_sources, **extra):
    cfg = common.load_config()
    cfg["data"]["sources"] = fixture_sources
    cfg["data"]["datasets_dir"] = str(tmp_path / "datasets")
    cfg["data"]["max_length"] = 128
    cfg["data"]["val_ratio"] = 0.2
    for k, v in extra.items():
        cfg["data"][k] = v
    return cfg


def test_produces_train_val_meta(tmp_path, fixture_sources):
    cfg = _cfg(tmp_path, fixture_sources)
    res = prepare.run(cfg, log)
    d = common.resolve_path(res["dataset_dir"])
    assert (d / "train.jsonl").exists() and (d / "val.jsonl").exists()
    assert (d / "meta.json").exists()
    assert res["val_rows"] >= 1                    # 必有验证集
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    assert meta["rows"]["train"] == res["train_rows"]
    assert "sha256" in meta and "config" in meta   # 溯源齐全


def test_version_auto_increment(tmp_path, fixture_sources):
    cfg = _cfg(tmp_path, fixture_sources)
    r1 = prepare.run(cfg, log)
    r2 = prepare.run(cfg, log)                     # 再跑一次 → 新版本
    assert r1["version"] == "v1" and r2["version"] == "v2"
    assert r1["dataset_dir"] != r2["dataset_dir"]


def test_explicit_version_no_overwrite(tmp_path, fixture_sources):
    cfg = _cfg(tmp_path, fixture_sources, version="v1")
    prepare.run(cfg, log)
    with pytest.raises(common.ConfigError):        # 已存在拒绝覆盖
        prepare.run(cfg, log)


def test_identity_replacement(tmp_path, fixture_sources):
    cfg = _cfg(tmp_path, fixture_sources)
    res = prepare.run(cfg, log)
    d = common.resolve_path(res["dataset_dir"])
    rows = list(common.read_jsonl(d / "train.jsonl")) + list(common.read_jsonl(d / "val.jsonl"))
    qr = [r for r in rows if r["src"] == "qr"]
    assert qr, "应有 query_response 来源样本"
    for r in qr:
        text = " ".join(m["content"] for m in r["messages"])
        assert "{{NAME}}" not in text and "{{AUTHOR}}" not in text
    assert any("小助手" in " ".join(m["content"] for m in r["messages"]) for r in qr)


def test_missing_source_raises(tmp_path):
    cfg = common.load_config()
    cfg["data"]["sources"] = [{"name": "x", "path": str(tmp_path / "nope.jsonl"),
                               "format": "messages", "take": 10}]
    cfg["data"]["datasets_dir"] = str(tmp_path / "ds")
    with pytest.raises(common.StageInputMissing):  # 缺输入报错，不静默降级
        prepare.run(cfg, log)