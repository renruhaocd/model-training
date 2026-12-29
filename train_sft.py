# -*- coding: utf-8 -*-
"""
Qwen3-0.6B-Base 本地 CPU 对话 SFT 训练脚本（LoRA）。

针对本机环境优化:
  - CPU-only（i5-12450H 8核12线程 / 16GB 内存），实测 LoRA 约 28-47 tokens/s
  - 序列按长度分桶组 batch，减少 padding 浪费
  - 梯度累积模拟大 batch
  - 显式 ChatML（无 thinking 段），0.6B 无推理能力，避免输出空 think 块
  - 训练/推理 eos 统一为 <|im_end|>(151645)

用法:
  python train_sft.py --data data/sft_train.jsonl --out output/qwen3-0.6b-chat
"""
import argparse
import json
import math
import os
import random
import time

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

MODEL_PATH = r"D:\个人文件\models\Qwen3-0.6b-Base"
IM_START = 151644
IM_END = 151645


def render(messages):
    """显式 ChatML（与 prepare_data.py 保持一致）"""
    parts = []
    for m in messages:
        parts.append("<|im_start|>%s\n%s<|im_end|>\n" % (m["role"], m["content"]))
    return "".join(parts)


class SFTDataset(Dataset):
    """预 tokenize，用 token 级扫描精确标注 assistant 段为监督目标"""

    def __init__(self, path, tokenizer, max_length):
        self.examples = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                ex = self._encode(d["messages"], tokenizer, max_length)
                if ex is not None:
                    self.examples.append(ex)

    @staticmethod
    def _encode(messages, tokenizer, max_length):
        ids = tokenizer(render(messages), add_special_tokens=False)["input_ids"]
        if len(ids) > max_length:
            return None

        labels = [-100] * len(ids)
        i = 0
        n = len(ids)
        while i < n:
            if ids[i] != IM_START:
                i += 1
                continue
            # 定位 <|im_start|>assistant\n
            if (i + 2 >= n or ids[i + 1] != 77091 or ids[i + 2] != 198):
                i += 1
                continue
            # assistant 段：从 header 之后到 <|im_end|>（含）
            start = i + 3
            j = start
            while j < n and ids[j] != IM_END:
                j += 1
            if j >= n:
                break
            for k in range(start, j + 1):
                labels[k] = ids[k]
            i = j + 1

        if all(x == -100 for x in labels):
            return None
        return {"input_ids": ids, "labels": labels, "length": len(ids)}

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return self.examples[i]


def collate(batch, pad_id):
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn = [], [], []
    for b in batch:
        n = len(b["input_ids"])
        pad = maxlen - n
        input_ids.append(b["input_ids"] + [pad_id] * pad)
        labels.append(b["labels"] + [-100] * pad)
        attn.append([1] * n + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attn, dtype=torch.long),
    }


class LengthGroupedSampler(torch.utils.data.Sampler):
    """按长度分桶组 batch，减少 padding，显著加速 CPU 训练"""

    def __init__(self, lengths, batch_size, seed=42, mega=50):
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.mega = mega

    def __len__(self):
        return len(self.lengths)

    def __iter__(self):
        g = random.Random(self.seed)
        idx = list(range(len(self.lengths)))
        g.shuffle(idx)
        mega_batch = self.batch_size * self.mega
        batches = []
        for i in range(0, len(idx), mega_batch):
            chunk = sorted(idx[i:i + mega_batch], key=lambda j: self.lengths[j])
            for k in range(0, len(chunk), self.batch_size):
                batches.append(chunk[k:k + self.batch_size])
        g.shuffle(batches)
        for b in batches:
            yield from b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--data", default="data/sft_train.jsonl")
    ap.add_argument("--val_data", default="data/sft_val.jsonl")
    ap.add_argument("--out", default="output/qwen3-0.6b-chat")
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--save_steps", type=int, default=0)
    ap.add_argument("--resume_from", default="", help="从已有 LoRA 权重继续训练")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    print("[1/6] 加载 tokenizer ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print("[2/6] 加载模型 ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.config.use_cache = False

    if args.resume_from:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.resume_from, is_trainable=True)
        print("    从", args.resume_from, "继续训练", flush=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    model.train()

    print("[3/6] 准备数据 ...", flush=True)
    train_ds = SFTDataset(args.data, tok, args.max_length)
    if args.max_samples > 0:
        train_ds.examples = train_ds.examples[:args.max_samples]
    val_ds = SFTDataset(args.val_data, tok, args.max_length)
    print("    train=%d  val=%d" % (len(train_ds), len(val_ds)), flush=True)

    lengths = [e["length"] for e in train_ds.examples]
    sampler = LengthGroupedSampler(lengths, args.batch_size, args.seed)

    def coll(b):
        return collate(b, tok.pad_token_id)

    dl = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                    collate_fn=coll, num_workers=0, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=2, shuffle=False, collate_fn=coll)

    steps_per_epoch = math.ceil(len(dl) / args.grad_accum)
    total_steps = int(steps_per_epoch * args.epochs)
    print("    steps/epoch=%d  total_steps=%d" % (steps_per_epoch, total_steps), flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = get_cosine_schedule_with_warmup(
        opt, max(1, int(total_steps * args.warmup_ratio)), total_steps)

    print("[4/6] 开始训练 ...", flush=True)
    os.makedirs(args.out, exist_ok=True)
    step = 0
    micro = 0
    t0 = time.time()
    running = 0.0
    n_run = 0
    done = False

    for _ in range(math.ceil(args.epochs)):
        if done:
            break
        for batch in dl:
            out = model(input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"])
            loss = out.loss / args.grad_accum
            loss.backward()
            running += out.loss.item()
            n_run += 1
            micro += 1

            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1

                if step % 5 == 0 or step == 1:
                    el = time.time() - t0
                    eta = el / step * (total_steps - step)
                    print("  step %d/%d | loss %.4f | lr %.2e | %.1fm elapsed | ETA %.1fm"
                          % (step, total_steps, running / max(n_run, 1),
                             sched.get_last_lr()[0], el / 60, eta / 60), flush=True)
                    running, n_run = 0.0, 0

                if args.save_steps and step % args.save_steps == 0:
                    ck = os.path.join(args.out, "checkpoint-%d" % step)
                    model.save_pretrained(ck)
                    tok.save_pretrained(ck)
                    print("  saved ->", ck, flush=True)

                if step >= total_steps:
                    done = True
                    break

    print("[5/6] 验证 ...", flush=True)
    model.eval()
    tot_loss, n = 0.0, 0
    with torch.no_grad():
        for batch in val_dl:
            out = model(input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"])
            tot_loss += out.loss.item()
            n += 1
    val_loss = tot_loss / max(n, 1)
    print("    val_loss = %.4f" % val_loss, flush=True)

    print("[6/6] 保存模型 ...", flush=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    try:
        gc = AutoModelForCausalLM.from_pretrained(args.model).generation_config
        gc.eos_token_id = IM_END
        gc.pad_token_id = 151643
        gc.save_pretrained(args.out)
        print("    generation_config: eos -> %d (<|im_end|>)" % IM_END, flush=True)
    except Exception as e:
        print("    [WARN] generation_config 保存失败:", e, flush=True)

    with open(os.path.join(args.out, "train_args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "train_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"val_loss": val_loss, "total_steps": total_steps,
                   "minutes": (time.time() - t0) / 60}, f, ensure_ascii=False, indent=2)

    print("=" * 60)
    print("完成 ->", args.out)
    print("val_loss=%.4f  用时 %.1f 分钟" % (val_loss, (time.time() - t0) / 60))


if __name__ == "__main__":
    main()
