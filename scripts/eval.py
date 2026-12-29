# -*- coding: utf-8 -*-
"""
eval 阶段：对已训练的 adapter 做验证集 loss 评估 + 生成样例。

可独立运行（默认取最新 run），也可由 --stage all 在 train 后自动调用。
产物追加写入同一 run 目录：samples.jsonl + metrics.json（补充 eval 段）。
"""
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from common import (
    resolve_path, latest_run_dir, latest_dataset_dir,
    get_special_ids, render, SFTDataset, collate,
)


def generate_reply(tok, model, messages, ids, ev) -> str:
    """用与训练一致的显式 ChatML 拼提示并生成回复。"""
    prompt = render(messages) + "<|im_start|>assistant\n"
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
    kw = dict(max_new_tokens=ev["max_new_tokens"], eos_token_id=ids["im_end"],
              pad_token_id=ids["pad"], repetition_penalty=ev["repetition_penalty"])
    if ev["temperature"] > 0:                        # 温度>0 采样，否则贪心
        kw.update(do_sample=True, temperature=ev["temperature"], top_p=ev["top_p"])
    else:
        kw.update(do_sample=False)
    with torch.no_grad():
        out = model.generate(**enc, **kw)
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)


def run(cfg: dict, logger) -> dict:
    ev = cfg["eval"]
    torch.set_num_threads(cfg["runtime"]["threads"])

    # 1) 定位 run 目录与 adapter
    run_dir = Path(cfg["runtime"]["run_dir"]) if cfg["runtime"].get("run_dir") else latest_run_dir(cfg)
    run_dir = resolve_path(run_dir)
    adapter_dir = run_dir / "adapter"
    if not adapter_dir.exists():
        from common import StageInputMissing
        raise StageInputMissing(f"adapter 不存在: {adapter_dir}")

    # 2) 定位验证集：优先 run  metrics 记录的数据集，其次配置/最新
    ds_dir = None
    mp = run_dir / "metrics.json"
    if mp.exists():
        ds_dir = json.loads(mp.read_text(encoding="utf-8")).get("dataset_dir")
    ds_dir = resolve_path(ds_dir) if ds_dir else (
        resolve_path(cfg["runtime"]["dataset_dir"]) if cfg["runtime"].get("dataset_dir")
        else latest_dataset_dir(cfg))
    val_p = ds_dir / "val.jsonl"

    # 3) 加载基座 + adapter
    model_path = str(resolve_path(cfg["model"]["path"]))
    tok = AutoTokenizer.from_pretrained(model_path)
    ids = get_special_ids(tok)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.config.use_cache = True
    model.eval()

    # 4) 验证集 loss
    val_ds = SFTDataset(val_p, tok, cfg["data"]["max_length"], ids)
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(val_ds), ev["batch_size"]):
            batch = collate(val_ds.examples[i:i + ev["batch_size"]], ids["pad"])
            out = model(input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"], labels=batch["labels"])
            tot += out.loss.item()
            n += 1
    val_loss = tot / max(n, 1)
    logger.info("eval val_loss=%.6f (val=%d)", val_loss, len(val_ds))

    # 5) 生成样例（单轮，统一 system 提示）
    samples = []
    for q in ev["sample_prompts"]:
        msgs = [{"role": "system", "content": cfg["data"]["system_prompt"]},
                {"role": "user", "content": q}]
        reply = generate_reply(tok, model, msgs, ids, ev)
        samples.append({"prompt": q, "reply": reply})
        logger.info("[样例] %s -> %s", q, reply[:60].replace("\n", " "))
    with open(run_dir / "samples.jsonl", "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    # 6) 指标追加 eval 段（保留 train 段）
    metrics = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    metrics["eval"] = {"val_loss": val_loss, "val_samples": len(val_ds),
                       "n_samples_generated": len(samples)}
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    logger.info("评估完成 -> %s", run_dir)
    return {"run_dir": str(run_dir), "val_loss": val_loss}