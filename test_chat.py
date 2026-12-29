# -*- coding: utf-8 -*-
"""对话测试脚本：加载训练后的 LoRA 模型进行多轮测试。"""
import argparse
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

CASES = [
    "你好，请介绍一下你自己。",
    "今天天气怎么样？",
    "帮我写一首关于秋天的小诗。",
    "什么是机器学习？用简单的话解释一下。",
    "你会做红烧肉吗？怎么做？",
    "把这句话翻译成英文：我今天很开心。",
    "你是谁？",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=r"D:\个人文件\models\Qwen3-0.6b-Base")
    ap.add_argument("--lora", default="output/qwen3-0.6b-chat")
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--multi_turn", action="store_true", help="测试多轮上下文保持")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(model, args.lora)
    model.config.use_cache = True
    model.eval()

    gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        temperature=0.7,
        top_p=0.8,
        repetition_penalty=1.05,
        eos_token_id=151645,
        pad_token_id=151643,
    )

    if args.multi_turn:
        print("=" * 60)
        print("多轮对话测试")
        print("=" * 60)
        history = [{"role": "system", "content": "你是一个乐于助人的中文助手。"}]
        for q in CASES[:4]:
            history.append({"role": "user", "content": q})
            text = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
            ids = tok(text, return_tensors="pt", add_special_tokens=False)
            with torch.no_grad():
                out = model.generate(**ids, **gen_kwargs)
            resp = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
            history.append({"role": "assistant", "content": resp})
            print(f"\n[用户] {q}")
            print(f"[助手] {resp}")
    else:
        for q in CASES:
            msgs = [{"role": "system", "content": "你是一个乐于助人的中文助手。"},
                    {"role": "user", "content": q}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(text, return_tensors="pt", add_special_tokens=False)
            with torch.no_grad():
                out = model.generate(**ids, **gen_kwargs)
            resp = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
            print(f"\n[用户] {q}")
            print(f"[助手] {resp}")

    print("\n" + "=" * 60)
    print("测试结束")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
