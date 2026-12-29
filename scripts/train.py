# -*- coding: utf-8 -*-
"""
train 阶段：LoRA 监督微调（CPU 优化）。

训练循环与旧 train_sft.py 严格一致（同配置同种子 → loss 轨迹一致），差异仅：
  - 参数全部来自配置（无硬编码）；特殊 token 运行时解析
  - 产物按 run_id 隔离到 output/<时间戳>/，含日志/配置快照/指标
  - 保存的 tokenizer 改用与训练一致的显式 ChatML 模板（修复旧版 thinking 模板矛盾）
  - generation_config 的 eos 改为 <|im_end|>（对话结束符），否则模型不会停止
"""
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          GenerationConfig, get_cosine_schedule_with_warmup)
from peft import LoraConfig, get_peft_model, PeftModel

from common import (
    resolve_path, latest_dataset_dir, set_seed,
    get_special_ids, SFTDataset, collate, LengthGroupedSampler,
)

# 保存 tokenizer 时使用的显式 ChatML 模板（与 common.render 完全等价）。
# 刻意不含 think 块：0.6B 无推理能力，避免推理端 apply_chat_template 输出空思维链。
CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def run(cfg: dict, logger) -> dict:
    op, rt, lo = cfg["optim"], cfg["runtime"], cfg["lora"]
    set_seed(cfg["data"]["seed"])
    torch.set_num_threads(rt["threads"])               # CPU 并行度

    # 1) 解析数据集目录（显式指定或取最新）与 run 输出目录
    ds_dir = Path(rt["dataset_dir"]) if rt.get("dataset_dir") else latest_dataset_dir(cfg)
    ds_dir = resolve_path(ds_dir)
    train_p, val_p = ds_dir / "train.jsonl", ds_dir / "val.jsonl"
    if not train_p.exists():
        from common import StageInputMissing
        raise StageInputMissing(f"训练集不存在: {train_p}")
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")  # 时间戳即 run_id（按名排序=时间序）
    run_dir = resolve_path(rt["output_dir"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    # 给日志追加文件 handler（UTF-8，实时 flush），长任务可回看
    import logging
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S"))
    logger.addHandler(fh)
    logger.info("run_dir=%s  dataset=%s", run_dir, ds_dir)

    # 2) tokenizer + 特殊 token（动态解析，无硬编码 id）
    model_path = str(resolve_path(cfg["model"]["path"]))
    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ids = get_special_ids(tok)

    # 3) 基座模型（CPU 用 fp32：bf16 无硬件加速反而慢）+ 关 KV cache（训练不需）
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32)
    model.config.use_cache = False
    if rt.get("resume_from"):                          # 续训：挂载已有 adapter
        model = PeftModel.from_pretrained(model, resolve_path(rt["resume_from"]),
                                          is_trainable=True)
        logger.info("从 %s 续训", rt["resume_from"])
    else:                                              # 新训：注入 LoRA，冻结原权重
        model = get_peft_model(model, LoraConfig(
            r=lo["r"], lora_alpha=lo["alpha"], lora_dropout=lo["dropout"],
            target_modules=lo["target_modules"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.train()                                      # 启用 dropout

    # 4) 数据：预 tokenize + 掩码；长度分桶采样减少 padding
    train_ds = SFTDataset(train_p, tok, cfg["data"]["max_length"], ids)
    if rt["max_samples"] > 0:
        train_ds.examples = train_ds.examples[:rt["max_samples"]]
    val_ds = SFTDataset(val_p, tok, cfg["data"]["max_length"], ids)
    logger.info("train=%d  val=%d", len(train_ds), len(val_ds))

    lengths = [e["length"] for e in train_ds.examples]
    sampler = LengthGroupedSampler(lengths, op["batch_size"], cfg["data"]["seed"])
    coll = lambda b: collate(b, ids["pad"])
    dl = DataLoader(train_ds, batch_size=op["batch_size"], sampler=sampler,
                    collate_fn=coll, num_workers=0, drop_last=True)  # Windows 多进程开销大→0
    val_dl = DataLoader(val_ds, batch_size=cfg["eval"]["batch_size"],
                        shuffle=False, collate_fn=coll)

    steps_per_epoch = math.ceil(len(dl) / op["grad_accum"])
    total_steps = int(steps_per_epoch * op["epochs"])
    logger.info("steps/epoch=%d  total_steps=%d", steps_per_epoch, total_steps)

    # 5) 优化器（只含可训练 LoRA 参数）+ 余弦升温调度
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=op["lr"], weight_decay=op["weight_decay"],
                            betas=tuple(op["betas"]))
    sched = get_cosine_schedule_with_warmup(
        opt, max(1, int(total_steps * op["warmup_ratio"])), total_steps)

    # 6) 训练循环：前向→loss/累积→反向→(裁剪→步进→调度→清零)
    step = micro = 0
    t0 = time.time()
    running, n_run = 0.0, 0
    done = False
    for _ in range(math.ceil(op["epochs"])):
        if done:
            break
        for batch in dl:
            out = model(input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"], labels=batch["labels"])
            (out.loss / op["grad_accum"]).backward()   # 累积梯度（除以累积数保持期望一致）
            running += out.loss.item()
            n_run += 1
            micro += 1
            if micro % op["grad_accum"] == 0:
                torch.nn.utils.clip_grad_norm_(params, op["clip_grad"])
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)        # 置 None 比填 0 省内存
                step += 1
                if step % rt["log_every"] == 0 or step == 1:
                    el = time.time() - t0
                    eta = el / step * (total_steps - step)
                    logger.info("step %d/%d | loss %.4f | lr %.2e | %.1fm | ETA %.1fm",
                                step, total_steps, running / max(n_run, 1),
                                sched.get_last_lr()[0], el / 60, eta / 60)
                    running, n_run = 0.0, 0
                if rt["save_steps"] and step % rt["save_steps"] == 0:
                    ck = run_dir / f"checkpoint-{step}"
                    model.save_pretrained(ck)
                    tok.save_pretrained(ck)
                    logger.info("checkpoint -> %s", ck)
                if step >= total_steps:
                    done = True
                    break

    # 7) 验证（eval 模式关 dropout + no_grad 省内存）
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for batch in val_dl:
            out = model(input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"], labels=batch["labels"])
            tot += out.loss.item()
            n += 1
    val_loss = tot / max(n, 1)
    logger.info("val_loss=%.6f", val_loss)

    # 8) 保存：adapter + 一致模板的 tokenizer + 修正 eos 的 generation_config
    adapter_dir = run_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tok.chat_template = CHATML_TEMPLATE                # 修复：与训练格式一致
    tok.save_pretrained(adapter_dir)
    gc = GenerationConfig.from_pretrained(model_path)  # 只读 json，不重载权重
    gc.eos_token_id = ids["im_end"]                    # 对话结束符 <|im_end|>
    gc.pad_token_id = ids["pad"]
    gc.save_pretrained(adapter_dir)

    # 配置快照 + 指标（可复现、可对比）
    with open(run_dir / "config.snapshot.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    metrics = {"val_loss": val_loss, "total_steps": total_steps,
               "minutes": (time.time() - t0) / 60, "dataset_dir": str(ds_dir),
               "train_samples": len(train_ds), "val_samples": len(val_ds)}
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    logger.info("训练完成 -> %s (val_loss=%.6f, %.1f 分钟)",
                adapter_dir, val_loss, metrics["minutes"])
    return {"run_dir": str(run_dir), "val_loss": val_loss, "total_steps": total_steps}