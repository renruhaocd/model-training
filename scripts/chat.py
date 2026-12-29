# -*- coding: utf-8 -*-
"""
交互对话工具（非管线阶段）：加载训练后的 adapter 进行对话。

用法：
  python scripts/chat.py                          # 交互模式（exit 退出 / clear 清空上下文）
  python scripts/chat.py --test                   # 跑配置里的样例提示词
  python scripts/chat.py --test --multi-turn      # 多轮上下文测试
  python scripts/chat.py --lora output/<run>/adapter   # 指定 adapter
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from common import load_config, resolve_path, latest_run_dir, get_special_ids
from eval import generate_reply


def main():
    ap = argparse.ArgumentParser(description="Qwen3 微调模型对话工具")
    ap.add_argument("--lora", default=None, help="adapter 目录（默认取最新 run）")
    ap.add_argument("--test", action="store_true", help="跑样例提示词后退出")
    ap.add_argument("--multi-turn", action="store_true", help="多轮上下文测试（配合 --test）")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    torch.set_num_threads(cfg["runtime"]["threads"])
    ev = cfg["eval"]

    # 解析 adapter：显式 --lora 优先，否则最新 run
    adapter = resolve_path(args.lora) if args.lora else latest_run_dir(cfg) / "adapter"
    model_path = str(resolve_path(cfg["model"]["path"]))
    tok = AutoTokenizer.from_pretrained(model_path)
    ids = get_special_ids(tok)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(model, adapter)
    model.config.use_cache = True
    model.eval()

    sys_prompt = cfg["data"]["system_prompt"]
    prompts = ev["sample_prompts"]

    if args.multi_turn:                              # 多轮：累积历史
        print("=" * 60 + "\n多轮对话测试\n" + "=" * 60)
        history = [{"role": "system", "content": sys_prompt}]
        for q in prompts[:4]:
            history.append({"role": "user", "content": q})
            reply = generate_reply(tok, model, history, ids, ev)
            history.append({"role": "assistant", "content": reply})
            print(f"\n[用户] {q}\n[助手] {reply}")
        return

    if args.test:                                    # 单轮样例
        for q in prompts:
            msgs = [{"role": "system", "content": sys_prompt},
                    {"role": "user", "content": q}]
            reply = generate_reply(tok, model, msgs, ids, ev)
            print(f"\n[用户] {q}\n[助手] {reply}")
        return

    # 交互模式
    print("=" * 60 + "\nQwen3 对话（exit 退出 / clear 清空上下文）\n" + "=" * 60)
    history = [{"role": "system", "content": sys_prompt}]
    while True:
        try:
            q = input("\n[用户] ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in ("exit", "quit", "退出"):
            break
        if q.lower() == "clear":
            history = [{"role": "system", "content": sys_prompt}]
            print("[已清空上下文]")
            continue
        history.append({"role": "user", "content": q})
        reply = generate_reply(tok, model, history, ids, ev)
        history.append({"role": "assistant", "content": reply})
        print(f"[助手] {reply}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()