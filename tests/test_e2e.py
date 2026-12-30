# -*- coding: utf-8 -*-
"""端到端测试：微型模型上跑通 prepare→train→eval 全链路（秒级，不依赖真实权重）。"""
import json
import logging
import time

import common
import prepare
import train
import eval as eval_mod
from transformers import AutoTokenizer

log = logging.getLogger("e2e")


def test_full_pipeline_tiny(tmp_path, tiny_model_dir, fixture_sources):
    t0 = time.time()
    cfg = common.load_config()
    # 用微型模型 + 小夹具数据 + 临时输出目录，全链路隔离
    cfg["model"]["path"] = str(tiny_model_dir)
    cfg["data"]["sources"] = fixture_sources
    cfg["data"]["datasets_dir"] = str(tmp_path / "datasets")
    cfg["data"]["max_length"] = 128
    cfg["data"]["val_ratio"] = 0.2
    cfg["runtime"]["output_dir"] = str(tmp_path / "output")
    cfg["runtime"]["max_samples"] = 8
    cfg["runtime"]["threads"] = 4
    cfg["optim"]["epochs"] = 1
    cfg["optim"]["batch_size"] = 2
    cfg["optim"]["grad_accum"] = 2
    cfg["eval"]["max_new_tokens"] = 16
    cfg["eval"]["sample_prompts"] = ["你好", "介绍一下你自己"]

    # prepare
    prep = prepare.run(cfg, log)
    cfg["runtime"]["dataset_dir"] = prep["dataset_dir"]
    assert prep["train_rows"] >= 1 and prep["val_rows"] >= 1

    # train
    tr = train.run(cfg, log)
    run_dir = common.resolve_path(tr["run_dir"])
    assert (run_dir / "adapter" / "adapter_model.safetensors").exists()
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "metrics.jsonl").exists()
    assert (run_dir / "config.snapshot.json").exists()
    assert (run_dir / "run.log").exists()
    assert tr["val_loss"] == tr["val_loss"]         # 非 NaN
    assert tr["val_loss"] < 100                     # 有限合理

    # 训练过程留痕：逐步明细与汇总一致，per-epoch val 与续训血缘都在
    steps = [json.loads(x) for x in
             (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    tm = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert {"step", "epoch", "loss", "loss_win", "lr", "elapsed_s", "tok_per_s"} <= set(steps[0])
    assert len(steps) == tm["steps_done"] == tr["steps_done"] >= 1
    assert 0 < tm["steps_done"] <= tm["steps_planned"]
    assert tm["val_loss_by_epoch"] and tm["val_loss"] == tm["val_loss_by_epoch"][-1]["val_loss"]
    assert tm["params_trainable"] > 0 and tm["params_total"] > tm["params_trainable"]
    assert tm["resumed_from"] is None                        # 本次是从基座新训

    # generation_config 的 eos 必须是 <|im_end|>（回归 C11）
    gc = json.loads((run_dir / "adapter" / "generation_config.json").read_text(encoding="utf-8"))
    ids = common.get_special_ids(AutoTokenizer.from_pretrained(str(tiny_model_dir)))
    assert gc["eos_token_id"] == ids["im_end"]

    # eval
    cfg["runtime"]["run_dir"] = tr["run_dir"]
    ev = eval_mod.run(cfg, log)
    assert (run_dir / "samples.jsonl").exists()
    samples = list(common.read_jsonl(run_dir / "samples.jsonl"))
    assert len(samples) == 2 and all("reply" in s for s in samples)
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "eval" in metrics and "val_loss" in metrics["eval"]

    assert time.time() - t0 < 60, "e2e 超出 60 秒预算"