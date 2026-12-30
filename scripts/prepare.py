# -*- coding: utf-8 -*-
"""
prepare 阶段：从已下载的原始数据加工出训练/验证/评测三件套。

用法：
  python scripts/prepare.py                # 读项目根 config.py，按 data.sources 加工
  产出 data/datasets/<model.key>_v<N>/{train.jsonl, val.jsonl, test.jsonl, meta.json}

流程（内部均为独立纯函数，可单测）：
  加载各源(归一化为 messages) → 清洗 → 补 system → 长度过滤(丢弃) → 洗牌 → 切分
  评测集不参与切分：按 data.test_set 指定的题库原样复制成 test.jsonl
  - 每次运行新建版本目录（自动递增），只增不改，绝不覆盖历史数据集。
  - meta.json 记录完整溯源：来源/采样数/过滤统计/种子/生效配置/产物哈希。

与旧 prepare_data.py 行为严格对齐（同输入同种子 → 字节一致），差异仅在于：
  版本化目录 + meta.json + 原子写 + 缺输入报错（不再静默 WARN）。
"""
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from common import (
    PROJECT_ROOT, ConfigError, StageInputMissing, script_entry,
    render, resolve_path, next_version, set_seed,
    read_jsonl, read_probes, write_jsonl_atomic, sha256_file,
)


# ----------------------------------------------------------------------
# 归一化加载器：各源格式 → 统一 {"messages":[...], "src":name}
# 每个加载器只负责"读原始格式 + 采样 take 条"，不做清洗（清洗在后续统一做）。
# ----------------------------------------------------------------------
def load_messages(path: Path, take: int, name: str) -> list[dict]:
    """标准 messages jsonl（如蒸馏数据）：取前 take 条含 >=2 条消息的样本。"""
    out = []
    for d in read_jsonl(path):
        if len(out) >= take:
            break
        msgs = d.get("messages")
        if msgs and len(msgs) >= 2:
            out.append({"messages": msgs, "src": name})
    return out


def load_smoltalk_parquet(path: Path, take: int, name: str, files: list[str]) -> list[dict]:
    """smoltalk parquet 分片：conversations 列已是 role/content 列表。
    按 files 指定顺序读取，跨分片共享 take 预算，取满即止（与旧脚本一致）。"""
    import pandas as pd
    out = []
    for fname in files:
        fp = path / fname
        if not fp.exists():
            raise StageInputMissing(f"smoltalk 分片缺失: {fp}")
        df = pd.read_parquet(fp)
        for conv in df["conversations"]:
            if len(out) >= take:
                break
            msgs = [{"role": m["role"], "content": m["content"]} for m in conv]
            if len(msgs) >= 2:
                out.append({"messages": msgs, "src": name})
        if len(out) >= take:
            break
    return out


def load_query_response(path: Path, take: int, name: str, identity: dict) -> list[dict]:
    """问答对 jsonl（self_cognition）：query/response → user/assistant，
    并替换身份占位符 {{NAME}}/{{AUTHOR}}/{{AUTHOER}}（后者为源数据拼写变体）。"""
    out = []
    repl = (("{{NAME}}", identity["name"]),
            ("{{AUTHOER}}", identity["author"]),
            ("{{AUTHOR}}", identity["author"]))
    for d in read_jsonl(path):
        if len(out) >= take:
            break
        q = d.get("query") or d.get("question") or ""
        a = d.get("response") or d.get("answer") or ""
        if not q or not a:
            continue
        for ph, val in repl:
            q = q.replace(ph, val)
            a = a.replace(ph, val)
        out.append({"messages": [{"role": "user", "content": q},
                                 {"role": "assistant", "content": a}], "src": name})
    return out


# 格式 → 加载器注册表（新增格式只需在此注册）
LOADERS = {
    "messages": load_messages,
    "smoltalk_parquet": load_smoltalk_parquet,
    "query_response": load_query_response,
}


# ----------------------------------------------------------------------
# 清洗 / 补 system / 长度过滤（纯函数）
# ----------------------------------------------------------------------
def clean_messages(msgs: list[dict]) -> list[dict]:
    """去首尾空白、剔除空内容消息；保留 role。"""
    out = []
    for m in msgs:
        c = (m.get("content") or "").strip()
        if not c:
            continue
        out.append({"role": m["role"], "content": c})
    return out


def add_system(msgs: list[dict], prompt: str) -> list[dict]:
    """若无 system 段则补统一 system 提示词（置于首位）。"""
    if msgs and msgs[0]["role"] == "system":
        return msgs
    return [{"role": "system", "content": prompt}] + msgs


def filter_rows(raw: list[dict], tokenizer, max_length: int, prompt: str):
    """清洗 + 补 system + 长度过滤。超长【丢弃】而非截断（截断会教模型不停止）。
    返回 (保留列表, 丢弃数, 各源保留计数)。编码异常也计入丢弃。"""
    kept, dropped = [], 0
    per_src = Counter()
    for r in raw:
        msgs = clean_messages(r["messages"])
        if len(msgs) < 2:                            # 至少一问一答
            continue
        msgs = add_system(msgs, prompt)
        try:
            n = len(tokenizer(render(msgs), add_special_tokens=False)["input_ids"])
            if n > max_length:
                dropped += 1
                continue
        except Exception:
            dropped += 1
            continue
        kept.append({"messages": msgs, "src": r["src"]})
        per_src[r["src"]] += 1
    return kept, dropped, per_src


def split_train_val(rows: list[dict], val_ratio: float):
    """洗牌后切分：验证集取前 n_val 条（至少 1 条），其余为训练集。
    调用前须已 set_seed，保证同种子切分一致。"""
    import random
    random.shuffle(rows)
    n_val = max(1, int(len(rows) * val_ratio))
    return rows[n_val:], rows[:n_val]                # (train, val)


# ----------------------------------------------------------------------
# 阶段入口
# ----------------------------------------------------------------------
def run(cfg: dict, logger) -> dict:
    """执行 prepare：加载→加工→切分→写版本化数据集目录 + meta.json。"""
    from transformers import AutoTokenizer

    d = cfg["data"]
    set_seed(d["seed"])                              # 先设种子（与旧脚本一致）

    # 1) 加载 tokenizer（长度过滤需要；与训练侧同一模型，保证口径一致）
    model_path = resolve_path(cfg["model"]["path"])
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))

    # 2) 按配置顺序加载各源（缺文件直接报错，不静默降级）
    raw, loaded_stats = [], []
    for s in d["sources"]:
        path = resolve_path(s["path"])
        fmt = s["format"]
        if fmt == "smoltalk_parquet":
            if not path.is_dir():
                raise StageInputMissing(f"数据源目录不存在: {path}")
            files = s.get("files") or sorted(p.name for p in path.glob("*.parquet"))
            rows = LOADERS[fmt](path, s["take"], s["name"], files)
        else:
            if not path.is_file():
                raise StageInputMissing(f"数据源文件不存在: {path}")
            if fmt == "query_response":
                rows = LOADERS[fmt](path, s["take"], s["name"], d["identity"])
            else:
                rows = LOADERS[fmt](path, s["take"], s["name"])
        raw.extend(rows)
        loaded_stats.append({"name": s["name"], "path": str(s["path"]),
                             "format": fmt, "take": s["take"], "loaded": len(rows)})
        logger.info("加载 %-16s %d 条 (take=%d)", s["name"], len(rows), s["take"])

    if not raw:
        raise StageInputMissing("所有数据源加载结果为空，无法加工（检查 sources 配置）")

    # 3) 清洗 + 长度过滤
    kept, dropped, per_src = filter_rows(raw, tokenizer, d["max_length"], d["system_prompt"])
    logger.info("长度过滤: 保留 %d, 丢弃 %d (阈值 %d tokens)",
                len(kept), dropped, d["max_length"])
    if not kept:
        raise StageInputMissing("过滤后无剩余样本（max_length 过小或数据异常）")

    # 4) 切分（必有验证集）
    train, val = split_train_val(kept, d["val_ratio"])

    # 5) 确定版本目录（自动递增或显式指定；已存在则拒绝覆盖）
    ds_root = resolve_path(d["datasets_dir"])
    key = cfg["model"]["key"]
    version = d.get("version") or next_version(ds_root, key)
    out_dir = ds_root / f"{key}_{version}"
    if out_dir.exists():
        raise ConfigError(f"数据集目录已存在，拒绝覆盖: {out_dir}（换个 version 或让自动递增）")
    out_dir.mkdir(parents=True)

    # 6) 原子写 train/val（格式与旧脚本一致：{"messages":..., "src":...}）
    train_p, val_p = out_dir / "train.jsonl", out_dir / "val.jsonl"
    write_jsonl_atomic(train_p, train)
    write_jsonl_atomic(val_p, val)

    # 6.5) 评测集：把题库原样复制成 test.jsonl，与 train/val 同级一起交付。
    #      评测集不从本数据集切分（它是外部题库），所以不做洗牌、过滤、补 system。
    test_info = None
    if d.get("test_set"):
        src = resolve_path(d["test_set"])
        if not src.is_file():
            raise StageInputMissing(f"评测集源文件不存在: {src}")
        probes = read_probes(src)                    # 契约校验与评测引擎同源
        write_jsonl_atomic(out_dir / "test.jsonl", probes)
        test_info = {"source": d["test_set"], "rows": len(probes),
                     "by_type": dict(Counter(p["type"] for p in probes)),
                     "sha256": sha256_file(out_dir / "test.jsonl")}
        logger.info("评测集 %d 条 %s -> test.jsonl", len(probes), test_info["by_type"])

    # 7) 溯源清单 meta.json
    meta = {
        "model_key": key,
        "model_path": str(cfg["model"]["path"]),
        "version": version,
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "seed": d["seed"],
        "max_length": d["max_length"],
        "val_ratio": d["val_ratio"],
        "sources": loaded_stats,
        "filter": {"dropped": dropped, "kept_by_src": dict(per_src)},
        "rows": {"train": len(train), "val": len(val),
                 **({"test": test_info["rows"]} if test_info else {})},
        "sha256": {"train": sha256_file(train_p), "val": sha256_file(val_p),
                   **({"test": test_info["sha256"]} if test_info else {})},
        "test": test_info,                           # null 表示本次未配置评测集
        "config": cfg,                               # 完整生效配置快照（可复现）
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    logger.info("数据集就绪 -> %s", out_dir)
    logger.info("  train=%d  val=%d  test=%s  来源分布=%s", len(train), len(val),
                test_info["rows"] if test_info else "-", dict(per_src))
    return {"dataset_dir": str(out_dir), "version": version,
            "train_rows": len(train), "val_rows": len(val),
            "test_rows": test_info["rows"] if test_info else 0}


if __name__ == "__main__":
    script_entry(run)