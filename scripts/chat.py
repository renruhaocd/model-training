# -*- coding: utf-8 -*-
"""
交互对话工具（非管线阶段）：加载训练后的 adapter 进行对话。

用法：
  python scripts/chat.py                          # 交互模式（exit 退出 / clear 清空上下文）
  python scripts/chat.py --test                   # 跑配置里的样例提示词
  python scripts/chat.py --test --multi-turn      # 多轮上下文测试
  python scripts/chat.py --lora output/<run>/adapter   # 指定 adapter

换基座 / 换适配器：改下面 BASE_MODEL、ADAPTER 两个变量（留空 = 自动），不用带参数。
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from common import load_config, resolve_path, latest_run_dir, get_special_ids
from eval import generate_reply

# ==================== 手动指定（留空 = 自动） ====================
# 改这两行就能换基座 / 换适配器，不用动 config.py，也不用带命令行参数
BASE_MODEL = ""   # 基座目录，留空 = config.py 里的 model.path
ADAPTER = ""      # 适配器目录（.../output/<run>/adapter），留空 = 最新一次训练的
# ===============================================================


def main():
    ap = argparse.ArgumentParser(description="Qwen3 微调模型对话工具")
    ap.add_argument("--lora", default=None, help="adapter 目录（默认取最新 run）")
    ap.add_argument("--test", action="store_true", help="跑样例提示词后退出")
    ap.add_argument("--multi-turn", action="store_true", help="多轮上下文测试（配合 --test）")
    args = ap.parse_args()

    cfg = load_config()
    torch.set_num_threads(cfg["runtime"]["threads"])
    ev = cfg["eval"]

    # 基座：手动指定的优先，没填就用 config.py 的 model.path
    base_dir = resolve_path(BASE_MODEL) if BASE_MODEL else resolve_path(cfg["model"]["path"])
    # 适配器：手动指定的 > --lora > 最新一次 run
    if ADAPTER:
        adapter = resolve_path(ADAPTER)
    elif args.lora:
        adapter = resolve_path(args.lora)
    else:
        adapter = latest_run_dir(cfg) / "adapter"
    if not Path(adapter).exists():
        raise SystemExit(f"适配器目录不存在：{adapter}")
    print(f"[基座]   {base_dir}")
    print(f"[适配器] {adapter}")

    tok = AutoTokenizer.from_pretrained(str(base_dir))
    ids = get_special_ids(tok)
    # 两个来源分开存：base 是完整的基座权重，model 是基座 + 适配器
    base = AutoModelForCausalLM.from_pretrained(str(base_dir), torch_dtype=torch.float32)
    try:                                             # 适配器记着训练时的基座，不一致就提醒（不阻断）
        trained_on = json.loads((Path(adapter) / "adapter_config.json")
                                .read_text(encoding="utf-8")).get("base_model_name_or_path") or ""
        if trained_on and Path(trained_on).name != Path(base_dir).name:
            print(f"[提醒] 该适配器是在「{trained_on}」上训练的，与当前基座不一致")
    except (OSError, ValueError):
        pass
    model = PeftModel.from_pretrained(base, adapter)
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