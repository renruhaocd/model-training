# -*- coding: utf-8 -*-
"""
构建 Qwen3-0.6B-Base 对话 SFT 数据集。

数据来源（均为国内可直连，无需 HF token）：
  1. swift/Chinese-Qwen3-235B-2507-Distill-data-110k-SFT  (ModelScope, Apache-2.0)
     单轮通用对话，messages 格式，Qwen3-235B-Instruct-2507 蒸馏
  2. opencsg/smoltalk-chinese (hf-mirror, Apache-2.0 + OpenCSG 社区协议)
     everyday / role-playing / information-seeking 多轮日常对话
  3. swift/self-cognition (ModelScope, Apache-2.0)
     自我认知身份数据，{{NAME}}/{{AUTHOR}} 占位符替换

统一输出 ChatML（不使用 Qwen3 的 thinking 模板，0.6B 无推理能力）：
  <|im_start|>role\ncontent<|im_end|>\n

输出: data/sft_train.jsonl / data/sft_val.jsonl
格式: {"messages": [{"role": "...", "content": "..."}, ...], "src": "..."}
"""
import argparse
import json
import os
import random

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
DISTILL_JSONL = os.path.join(DATA_DIR, "data", "qwen3_distill_110k",
                              "qwen3_235b_2507_distill_110k.jsonl")
SMOLTALK_DIR = os.path.join(DATA_DIR, "data", "smoltalk_zh")
SELF_COGNITION_DIR = os.path.join(DATA_DIR, "data", "self_cognition")

SYSTEM_PROMPT = "你是一个乐于助人的中文助手，请用简洁自然的中文回答用户的问题。"
MODEL_NAME = "小助手"
MODEL_AUTHOR = "ModelScope"

IM_START = 151644
IM_END = 151645


def render(messages):
    """显式 ChatML 渲染，不用 thinking 模板"""
    parts = []
    for m in messages:
        parts.append("<|im_start|>%s\n%s<|im_end|>\n" % (m["role"], m["content"]))
    return "".join(parts)


def load_distill(limit):
    out = []
    if not os.path.exists(DISTILL_JSONL):
        print("[WARN] 缺少 distill 数据集:", DISTILL_JSONL)
        return out
    with open(DISTILL_JSONL, encoding="utf-8") as f:
        for line in f:
            if len(out) >= limit:
                break
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            msgs = d.get("messages")
            if msgs and len(msgs) >= 2:
                out.append({"messages": msgs, "src": "distill"})
    return out


def load_smoltalk(limit):
    import pandas as pd
    out = []
    for name in ("everyday.parquet", "role-playing.parquet", "information-seeking.parquet"):
        path = os.path.join(SMOLTALK_DIR, name)
        if not os.path.exists(path):
            print("[WARN] 缺少分片:", path)
            continue
        df = pd.read_parquet(path)
        for conv in df["conversations"]:
            if len(out) >= limit:
                break
            msgs = [{"role": m["role"], "content": m["content"]} for m in conv]
            if len(msgs) >= 2:
                out.append({"messages": msgs, "src": "smoltalk"})
        if len(out) >= limit:
            break
    return out


def load_self_cognition(limit):
    out = []
    path = os.path.join(SELF_COGNITION_DIR, "self_cognition.jsonl")
    if not os.path.exists(path):
        print("[WARN] 缺少 self-cognition 数据集:", path)
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            if len(out) >= limit:
                break
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            q = d.get("query") or d.get("question") or ""
            a = d.get("response") or d.get("answer") or ""
            if not q or not a:
                continue
            for ph, val in (("{{NAME}}", MODEL_NAME), ("{{AUTHOER}}", MODEL_AUTHOR),
                            ("{{AUTHOR}}", MODEL_AUTHOR)):
                q = q.replace(ph, val)
                a = a.replace(ph, val)
            out.append({"messages": [{"role": "user", "content": q},
                                     {"role": "assistant", "content": a}],
                        "src": "self_cognition"})
    return out


def clean(msgs):
    out = []
    for m in msgs:
        c = (m.get("content") or "").strip()
        if not c:
            continue
        out.append({"role": m["role"], "content": c})
    return out


def add_system(msgs):
    if msgs and msgs[0]["role"] == "system":
        return msgs
    return [{"role": "system", "content": SYSTEM_PROMPT}] + msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distill", type=int, default=4000)
    ap.add_argument("--smoltalk", type=int, default=4000)
    ap.add_argument("--self_cognition", type=int, default=108)
    ap.add_argument("--max_token_len", type=int, default=512,
                    help="超长样本丢弃（不截断，避免教出不会停止的模型）")
    ap.add_argument("--val_ratio", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default=os.path.join(DATA_DIR, "data"))
    args = ap.parse_args()

    random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(r"D:\个人文件\models\Qwen3-0.6b-Base")

    def ntok(msgs):
        return len(tok(render(msgs), add_special_tokens=False)["input_ids"])

    raw = []
    raw += load_distill(args.distill)
    raw += load_smoltalk(args.smoltalk)
    raw += load_self_cognition(args.self_cognition)
    print("原始载入:", {s: sum(1 for r in raw if r["src"] == s)
                        for s in ("distill", "smoltalk", "self_cognition")})

    final, dropped = [], 0
    for r in raw:
        msgs = clean(r["messages"])
        if len(msgs) < 2:
            continue
        msgs = add_system(msgs)
        try:
            if ntok(msgs) > args.max_token_len:
                dropped += 1
                continue
        except Exception:
            dropped += 1
            continue
        final.append({"messages": msgs, "src": r["src"]})

    print("长度过滤: 保留 %d, 丢弃 %d (阈值 %d tokens)"
          % (len(final), dropped, args.max_token_len))

    random.shuffle(final)
    n_val = max(1, int(len(final) * args.val_ratio))
    val, train = final[:n_val], final[n_val:]

    train_p = os.path.join(args.out_dir, "sft_train.jsonl")
    val_p = os.path.join(args.out_dir, "sft_val.jsonl")
    for path, rows in ((train_p, train), (val_p, val)):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    tot = sum(ntok(r["messages"]) for r in train)
    print("=" * 60)
    print("train:", len(train), "->", train_p)
    print("val  :", len(val), "->", val_p)
    print("来源分布:", dict(Counter(r["src"] for r in train)))
    print("训练 token 总量: %.2fM" % (tot / 1e6))


if __name__ == "__main__":
    main()
