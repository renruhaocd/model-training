# -*- coding: utf-8 -*-
"""
对话推理脚本：加载微调后的 LoRA 模型。

用法:
  python chat.py                                    # 交互模式
  python chat.py --test                             # 跑内置测试用例
  python chat.py --test --multi_turn                # 多轮对话测试
"""
import argparse
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = r"D:\个人文件\models\Qwen3-0.6b-Base"
SYSTEM_PROMPT = "你是一个乐于助人的中文助手，请用简洁自然的中文回答用户的问题。"
IM_END = 151645

CASES = [
    "你好，请介绍一下你自己。",
    "什么是机器学习？用简单的话解释一下。",
    "帮我写一首关于秋天的小诗。",
    "你会做红烧肉吗？怎么做？",
    "把这句话翻译成英文：我今天很开心。",
    "给我讲个笑话。",
]


def build_model(base, lora, threads):
    torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(model, lora)
    model.config.use_cache = True
    model.eval()
    return tok, model


def generate(tok, model, messages, max_new_tokens, temperature, top_p, repetition_penalty):
    """使用与训练完全一致的显式 ChatML 格式"""
    parts = []
    for m in messages:
        parts.append("<|im_start|>%s\n%s<|im_end|>\n" % (m["role"], m["content"]))
    parts.append("<|im_start|>assistant\n")
    text = "".join(parts)
    ids = tok(text, return_tensors="pt", add_special_tokens=False)

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        eos_token_id=IM_END,
        pad_token_id=151643,
        repetition_penalty=repetition_penalty,
    )
    if temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        gen_kwargs.update(do_sample=False)

    with torch.no_grad():
        out = model.generate(**ids, **gen_kwargs)
    new_tokens = out[0][ids["input_ids"].shape[1]:]
    return tok.decode(new_tokens, skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--lora", default="output/qwen3-0.6b-chat")
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.8)
    ap.add_argument("--repetition_penalty", type=float, default=1.05)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--multi_turn", action="store_true")
    args = ap.parse_args()

    tok, model = build_model(args.base, args.lora, args.threads)

    if args.multi_turn:
        print("=" * 60)
        print("多轮对话测试")
        print("=" * 60)
        history = [{"role": "system", "content": SYSTEM_PROMPT}]
        for q in CASES[:4]:
            history.append({"role": "user", "content": q})
            resp = generate(tok, model, history, args.max_new_tokens,
                            args.temperature, args.top_p, args.repetition_penalty)
            history.append({"role": "assistant", "content": resp})
            print("\n[用户] %s" % q)
            print("[助手] %s" % resp)
        print("\n" + "=" * 60)
        return

    if args.test:
        for q in CASES:
            msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": q}]
            resp = generate(tok, model, msgs, args.max_new_tokens,
                            args.temperature, args.top_p, args.repetition_penalty)
            print("\n[用户] %s" % q)
            print("[助手] %s" % resp)
        print("\n" + "=" * 60)
        return

    print("=" * 60)
    print("Qwen3-0.6B 对话  (输入 exit 退出, clear 清空上下文)")
    print("=" * 60)
    history = [{"role": "system", "content": SYSTEM_PROMPT}]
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
            history = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("[已清空上下文]")
            continue
        history.append({"role": "user", "content": q})
        resp = generate(tok, model, history, args.max_new_tokens,
                        args.temperature, args.top_p, args.repetition_penalty)
        history.append({"role": "assistant", "content": resp})
        print("[助手] %s" % resp)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")
    main()
