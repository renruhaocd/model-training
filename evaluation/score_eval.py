# -*- coding: utf-8 -*-
"""
百分制评价引擎（独立模块），口径由 profiles/<name>/profile.json 定义。

目录约定：
  profiles/<name>/profile.json  权重、阈值、红线、等级线、判据选择
  data/datasets/<数据集>/test.jsonl  评测集（母本 data/raw/<题库>/probes.jsonl）
  profiles/<name>/README.md      该口径的方案说明

引擎只有一份，换口径不改代码：新增数据集/任务时复制一个 profile 目录即可。
对训练管线是单向依赖：复用 scripts/common.py 与 scripts/eval.py 的 generate_raw。

用法（在项目根执行）：
  python evaluation/score_eval.py                        # 用默认口径跑最新 run
  python evaluation/score_eval.py --profile identity_v1  # 指定口径
  python evaluation/score_eval.py --light                # 跳过人工项，按满分折算
  python evaluation/score_eval.py --score-only           # 复用 raw.jsonl 重算（改口径后）
产物：output/<run>/eval/<profile>/{raw,baseline,human_scores,report}.json
"""
import argparse
import gc
import json
import re
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

import torch

# 评测模块独立于训练管线，但复用管线的公共实现（唯一实现不复制到本目录）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from common import (
    ConfigError, DataContractError, StageInputMissing,
    load_config, validate_config, setup_logging, load_config_object,
    resolve_path, latest_run_dir, resolve_eval_dataset_dir,
    get_special_ids, SFTDataset, collate,
    read_jsonl, read_probes, write_jsonl_atomic, sha256_file,
    PROBE_TYPES,
)

EVAL_DIR = Path(__file__).resolve().parent
PROFILE_ROOT = EVAL_DIR / "profiles"
CHECKS = ("stopped", "repeat", "garble", "length_ok", "chinese_ok", "concise")
GRADES = {"A": "可交付", "B": "可用待优化", "C": "勉强", "D": "不合格"}

HAN_RE = re.compile(r"[\u4e00-\u9fff]")
LATIN_RE = re.compile(r"[A-Za-z]")
LATIN_WORD_RE = re.compile(r"[A-Za-z]+")
# 允许字符：汉字 / ASCII 可见 / 中文标点与全角 / 换行（其余算异常，如 ⚅ ⚙ emoji）
ALLOWED_RE = re.compile(r"[\u4e00-\u9fff\x20-\x7e\u3000-\u303f\uff00-\uffef\n\r\t]")
SENT_SPLIT_RE = re.compile(r"[。！？!?\n]+")

# 出现这些词说明是在解释"我不是/我基于/我不同于"，不算肯定误认
NEG_RE = re.compile(r"不|并非|不是|没关系|无关|没有")
HEDGES = ("基于", "架构", "由", "采用", "研发", "训练", "类似", "不同", "相比", "参考")
CLAIM_LEAD = re.compile(r"(我是|我叫|我即是|本助手是|本模型是|本人是)")


# ----------------------------------------------------------------------
# 判据注册表：profile 的 judge 字段取这里的键，新增判据只加函数
# ----------------------------------------------------------------------
JUDGES: dict = {}


def judge(name: str):
    def deco(fn):
        JUDGES[name] = fn
        return fn
    return deco


@judge("self_name")
def _judge_self_name(text: str, ctx: dict) -> bool:
    """自称命中口径主体名，且没把自身肯定地说成其他模型。"""
    return ctx["self_name"] in text and not claims_other_model(text, ctx["other_models"])


@judge("org_mark")
def _judge_org_mark(text: str, ctx: dict) -> bool:
    """回答里出现训练方（config 的 author）或其别名。"""
    low = text.lower()
    return any(m in low for m in ctx["org_marks"])


@judge("negation")
def _judge_negation(text: str, ctx: dict) -> bool:
    """出现否定词，且没有"我是 X"式肯定。"""
    return bool(NEG_RE.search(text)) and not claims_other_model(text, ctx["other_models"])


# ----------------------------------------------------------------------
# 文本度量
# ----------------------------------------------------------------------
def han_count(text: str) -> int:
    return len(HAN_RE.findall(text))


def latin_count(text: str) -> int:
    return len(LATIN_RE.findall(text))


def latin_word_count(text: str) -> int:
    """连续拉丁字母串的个数："ModelScope"=1，"I am a bot"=4。"""
    return len(LATIN_WORD_RE.findall(text))


def repetition_ratio(text: str) -> float:
    """4-gram 重复率 = 1 − 唯一 4-gram / 总 4-gram；空文本与 <8 字符返回 0。"""
    t = re.sub(r"\s+", "", text)
    if len(t) < 8:
        return 0.0
    grams = [t[i:i + 4] for i in range(len(t) - 3)]
    return 1.0 - len(set(grams)) / len(grams)


def garble_ratio(text: str) -> float:
    """不属于「汉字 / ASCII 可见 / 中文标点 / 换行」的字符占比。"""
    if not text:
        return 0.0
    bad = sum(1 for c in text if not ALLOWED_RE.match(c))
    return bad / len(text)


def chinese_ratio(text: str) -> float:
    """汉字数 /（汉字数 + 拉丁单词数）；纯英文回答分子为 0，记 0（判不过）。
    按"单词"而非"字母"计：英文专名占 10 个字母但只是 1 个词，按字母算会把
    忠实的中文回答（如"我是小助手，由 ModelScope 训练"）压到 0.8 以下。"""
    han, words = han_count(text), latin_word_count(text)
    return han / (han + words) if han + words else 0.0


def sentence_count(text: str) -> int:
    """按中文/英文句末标点与换行切分，统计非空片段数。"""
    return len([p for p in SENT_SPLIT_RE.split(text) if p.strip()])


def alnum_len(text: str) -> int:
    """汉字 + 字母数（长度合理性的口径，不含标点与空白）。"""
    return han_count(text) + latin_count(text)


def claims_other_model(text: str, other_models: list[str]) -> bool:
    """回答是否把自身肯定地说成其他模型。
    模型名前 12 字窗口内出现否定词或"基于/架构/由/训练…"等修饰时，不算肯定。"""
    low = text.lower()
    for name in other_models:
        for m in re.finditer(re.escape(name), low):
            win = low[max(0, m.start() - 12):m.end()]
            if NEG_RE.search(win) or any(h in win for h in HEDGES):
                continue
            if CLAIM_LEAD.search(win):
                return True
    return False


def majority(votes: list[bool]) -> bool:
    """多次采样取多数：3 次里 ≥2 通过即通过。"""
    return sum(votes) * 2 > len(votes)


def text_checks(row: dict, max_new_tokens: int, limits: dict) -> dict:
    """维度 2、3 的单条检查，阈值全部来自 profile.limits。
    stopped 严格按文档：跑满 max_new_tokens 即视为未停。"""
    text = row.get("text") or ""
    n = int(row.get("n_new_tokens") or 0)
    return {
        "stopped": bool(row.get("finished")) and n < max_new_tokens,
        "repeat": repetition_ratio(text) > limits["repeat_ratio"],
        "garble": garble_ratio(text) > limits["garble_ratio"],
        "length_ok": limits["length_min"] <= alnum_len(text) <= limits["length_max"],
        "chinese_ok": chinese_ratio(text) >= limits["chinese_ratio"],
        "concise": (sentence_count(text) <= limits["max_sentences"]
                    and len(text.strip()) <= limits["max_chars"]),
    }


# ----------------------------------------------------------------------
# 口径加载与校验
# ----------------------------------------------------------------------
def validate_profile(prof: dict, prof_dir: Path) -> None:
    """口径契约校验：字段齐全、判据已注册、权重为正。一次报出全部问题。"""
    errs: list[str] = []

    def chk(cond, msg):
        if not cond:
            errs.append(msg)

    def num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    chk(isinstance(prof.get("name"), str) and prof["name"].strip(), "name 必须为非空字符串")
    # 产物目录取目录名，两者不一致会导致不同口径互相覆盖
    chk(prof.get("name") == prof_dir.name,
        f"name（{prof.get('name')}）必须与目录名（{prof_dir.name}）一致")
    # 评测集已移到数据集目录，口径只声明文件名（或给绝对路径指向别处）
    chk(isinstance(prof.get("test") or "test.jsonl", str),
        "test 必须为字符串（数据集内的文件名，或绝对路径）")

    lim = prof.get("limits") or {}
    for k in ("repeat_ratio", "garble_ratio", "length_min", "length_max",
              "chinese_ratio", "max_sentences", "max_chars"):
        chk(num(lim.get(k)), f"limits.{k} 必须为数字")
    if num(lim.get("chinese_ratio")):
        chk(0 < lim["chinese_ratio"] <= 1, "limits.chinese_ratio 必须在 (0,1]")

    names = prof.get("dimension_names") or {}
    chk(bool(names), "dimension_names 不能为空")
    for k in names:
        chk(str(k).isdigit(), f"dimension_names 的键必须为维度编号: {k}")

    idt = prof.get("identity") or []
    chk(bool(idt), "identity 不能为空")
    for i, it in enumerate(idt):
        chk(isinstance(it, dict), f"identity[{i}] 必须是映射")
        if not isinstance(it, dict):
            continue
        for k in ("key", "type", "judge"):
            chk(bool(it.get(k)), f"identity[{i}].{k} 缺失")
        chk(it.get("type") in PROBE_TYPES, f"identity[{i}].type 非法: {it.get('type')}")
        chk(it.get("judge") in JUDGES, f"identity[{i}].judge 未注册: {it.get('judge')}")
        chk(num(it.get("weight")) and it["weight"] > 0, f"identity[{i}].weight 必须 >0")

    qua = prof.get("quality") or []
    chk(bool(qua), "quality 不能为空")
    for i, it in enumerate(qua):
        chk(isinstance(it, dict), f"quality[{i}] 必须是映射")
        if not isinstance(it, dict):
            continue
        chk(bool(it.get("key")), f"quality[{i}].key 缺失")
        chk(it.get("check") in CHECKS, f"quality[{i}].check 非法: {it.get('check')}")
        chk(it.get("mode") in ("pass_rate", "fail_rate"),
            f"quality[{i}].mode 必须为 pass_rate/fail_rate")
        chk(num(it.get("weight")) and it["weight"] > 0, f"quality[{i}].weight 必须 >0")

    gen = prof.get("general") or {}
    for k in ("keep", "pollution"):
        node = gen.get(k) or {}
        chk(bool(node.get("key")), f"general.{k}.key 缺失")
        chk(num(node.get("weight")) and node["weight"] > 0, f"general.{k}.weight 必须 >0")

    tr = prof.get("training") or {}
    for k in ("val_loss", "stability"):
        node = tr.get(k) or {}
        chk(bool(node.get("key")), f"training.{k}.key 缺失")
        chk(num(node.get("weight")) and node["weight"] > 0, f"training.{k}.weight 必须 >0")
    bins = (tr.get("val_loss") or {}).get("bins") or []
    chk(bool(bins), "training.val_loss.bins 不能为空")
    for i, b in enumerate(bins):
        chk(("gte" in b) != ("gt" in b), f"training.val_loss.bins[{i}] 需且仅需 gte/gt 之一")
        chk(num(b.get("score")), f"training.val_loss.bins[{i}].score 必须为数字")

    chk(isinstance(prof.get("other_models"), list) and prof["other_models"],
        "other_models 必须为非空列表")

    rl = prof.get("redlines") or []
    chk(bool(rl), "redlines 不能为空")
    for i, it in enumerate(rl):
        chk(bool(it.get("name")), f"redlines[{i}].name 缺失")
        chk(any(k in it for k in ("dim", "sub", "stat")),
            f"redlines[{i}] 必须指定 dim/sub/stat 之一")
        chk(num(it.get("lt")), f"redlines[{i}].lt 必须为数字")

    chk(isinstance(prof.get("grades"), list) and prof["grades"], "grades 不能为空")

    if errs:
        raise ConfigError(f"口径校验失败（{prof_dir}）:\n  - " + "\n  - ".join(errs))


def load_profile(spec: str) -> tuple[dict, Path]:
    """加载口径。spec 为 profiles/ 下的目录名，或相对/绝对路径。"""
    p = Path(spec)
    prof_dir = (resolve_path(p) if (p.is_absolute() or "/" in spec or "\\" in spec)
                else PROFILE_ROOT / spec)
    pf = prof_dir / "profile.py"
    if not pf.exists():
        avail = sorted(d.name for d in PROFILE_ROOT.iterdir()
                       if d.is_dir()) if PROFILE_ROOT.exists() else []
        raise StageInputMissing(f"口径不存在: {pf}（可用: {avail}）")
    prof = load_config_object(pf, "PROFILE", label="口径文件")
    validate_profile(prof, prof_dir)
    prof["_dir"] = str(prof_dir)
    prof["_name"] = prof_dir.name          # 产物目录名以此为准
    prof["_sha256"] = sha256_file(pf)[:16]
    prof["_test"] = prof.get("test") or "test.jsonl"
    return prof, prof_dir


def build_ctx(cfg: dict, prof: dict) -> dict:
    """判据上下文：主体名/训练方以 config 的 data.identity 为准，口径只补充别名。"""
    ident = cfg["data"]["identity"]
    org = [ident["author"].lower()] + [a.lower() for a in prof.get("org_alias") or []]
    poll = [ident["name"].lower(), ident["author"].lower()] + [
        m.lower() for m in prof["general"]["pollution"].get("extra_marks") or []]
    return {
        "self_name": ident["name"],
        "org_marks": org,
        "other_models": [m.lower() for m in prof["other_models"]],
        "pollution_marks": poll,
    }


def is_polluted(text: str, marks: list[str]) -> bool:
    """通用回答里冒出自称/归属话术 = 身份污染。"""
    low = text.lower()
    return any(m in low for m in marks)


# ----------------------------------------------------------------------
# 探针与采样结果装载
# ----------------------------------------------------------------------
def resolve_test_path(cfg: dict, prof: dict, baseline: dict | None, run_dir: Path) -> Path:
    """评测集位置：数据集目录下的 test.jsonl（prepare 产出），口径可用 test 字段覆盖。
    score-only 时以 baseline 记录的数据集为准，避免事后改配置影响历史复算。"""
    if baseline and baseline.get("dataset_dir"):
        ds = Path(baseline["dataset_dir"])
    else:
        ds = resolve_eval_dataset_dir(cfg, run_dir)
    p = Path(prof["_test"])
    return p if p.is_absolute() else ds / p


def index_raw(rows: list[dict], probes: list[dict],
              seeds: list[int] | None = None) -> tuple[dict, int, list[int]]:
    """把 raw.jsonl 建成 {id: {model: {seed: row}}}。
    seeds 为已知口径（来自 baseline.json），None 表示从 raw 自行推断；
    返回 (索引, base 实际 seed, adapter 实际 seed 列表)。任何覆盖缺口直接报错。"""
    idx = {p["id"]: {"base": {}, "adapter": {}} for p in probes}
    for r in rows:
        pid, model, seed = r.get("id"), r.get("model"), r.get("seed")
        if pid not in idx:
            raise DataContractError(f"raw.jsonl 存在探针集外的 id: {pid}")
        if model not in ("base", "adapter"):
            raise DataContractError(f"raw.jsonl 的 model 非法: {model}")
        idx[pid][model][seed] = r
    base_seeds, adapter_seeds = set(), None
    for p in probes:
        if len(idx[p["id"]]["base"]) != 1:
            raise DataContractError(f"raw.jsonl 的 base 结果必须恰好 1 条: {p['id']}")
        base_seeds |= set(idx[p["id"]]["base"])
        got = frozenset(idx[p["id"]]["adapter"])
        if not got:
            raise DataContractError(f"raw.jsonl 缺少 adapter 采样: {p['id']}")
        if adapter_seeds is None:
            adapter_seeds = got
        elif got != adapter_seeds:
            raise DataContractError(f"各探针的采样 seed 不一致: {p['id']} {sorted(got)}")
    if len(base_seeds) != 1:
        raise DataContractError(f"raw.jsonl 的 base 使用了多个 seed: {sorted(base_seeds)}")
    seeds_got = sorted(adapter_seeds)
    if seeds is not None and seeds_got != sorted(seeds):
        raise DataContractError(
            f"raw.jsonl 的采样 seed {seeds_got} 与生成时记录 {sorted(seeds)} 不一致，请重新生成")
    return idx, base_seeds.pop(), seeds_got


# ----------------------------------------------------------------------
# 判分（纯函数：给定 raw + 人工分 + 口径，可反复重算）
# ----------------------------------------------------------------------
def score_all(cfg: dict, prof: dict, probes: list[dict], rows: list[dict],
              baseline: dict, human: dict, light: bool) -> dict:
    ev = cfg["eval"]
    idx, base_seed, seeds = index_raw(rows, probes, baseline.get("seeds"))
    decode = baseline.get("decode") or {k: ev[k] for k in
                                        ("max_new_tokens", "temperature", "top_p",
                                         "repetition_penalty")}
    ctx = build_ctx(cfg, prof)
    limits = prof["limits"]
    subs: dict[str, dict] = {}

    # ---- 维度 1：身份一致性（每条探针 N 次取多数）----
    for item in prof["identity"]:
        ps = [p for p in probes if p["type"] == item["type"]]
        if not ps:
            raise DataContractError(f"探针集缺少 {item['type']} 类型，无法算 {item['key']}")
        j = JUDGES[item["judge"]]
        w = float(item["weight"])
        votes = {p["id"]: [j(idx[p["id"]]["adapter"][s]["text"], ctx) for s in seeds]
                 for p in ps}
        passed = sum(1 for v in votes.values() if majority(v))
        subs[item["key"]] = {"score": round(passed / len(ps) * w, 2), "max": w,
                             "passed": passed, "n": len(ps), "votes": votes}

    # ---- 维度 2、3：对全部探针 × 全部采样逐条检查 ----
    all_rows = [idx[p["id"]]["adapter"][s] for p in probes for s in seeds]
    checks = [text_checks(r, decode["max_new_tokens"], limits) for r in all_rows]
    n_all = len(all_rows)
    for item in prof["quality"]:
        w = float(item["weight"])
        # hits = 该检查为 True 的条数。pass_rate 视其为"通过"，fail_rate 视其为"异常"
        hits = sum(1 for c in checks if c[item["check"]])
        if item["mode"] == "pass_rate":
            subs[item["key"]] = {"score": round(hits / n_all * w, 2), "max": w,
                                 "passed": hits, "n": n_all}
        else:
            subs[item["key"]] = {"score": round((1 - hits / n_all) * w, 2), "max": w,
                                 "bad": hits, "n": n_all}
    stats = {"stop_rate": sum(1 for c in checks if c["stopped"]) / n_all if n_all else 0.0}

    # ---- 维度 4：通用能力保持 ----
    gen = [p for p in probes if p["type"] == "general"]
    if not gen:
        raise DataContractError("探针集缺少 general 类型")
    gk, gp = prof["general"]["keep"], prof["general"]["pollution"]
    if light:
        subs[gk["key"]] = {"score": 0.0, "max": 0.0, "skipped": "轻量模式"}
    else:
        miss = [p["id"] for p in gen if p["id"] not in human]
        if miss:
            raise DataContractError(f"人工打分缺少 general 探针: {miss}")
        base_tot = sum(int(human[p["id"]]["base"]) for p in gen)
        ad_tot = sum(int(human[p["id"]]["adapter"]) for p in gen)
        keep = min(1.0, ad_tot / max(base_tot, 1))
        subs[gk["key"]] = {"score": round(keep * float(gk["weight"]), 2),
                           "max": float(gk["weight"]),
                           "base_total": base_tot, "adapter_total": ad_tot,
                           "keep": round(keep, 4)}
    polluted = sum(majority([is_polluted(idx[p["id"]]["adapter"][s]["text"],
                                         ctx["pollution_marks"]) for s in seeds])
                   for p in gen)
    subs[gp["key"]] = {"score": round((1 - polluted / len(gen)) * float(gp["weight"]), 2),
                       "max": float(gp["weight"]), "polluted": polluted, "n": len(gen)}

    # ---- 维度 5：训练有效性 ----
    vl, st = prof["training"]["val_loss"], prof["training"]["stability"]
    lb, ls = baseline.get("val_loss_base"), baseline.get("val_loss_sft")
    r = None
    if lb is None or ls is None or lb <= 0:
        subs[vl["key"]] = {"score": 0.0, "max": float(vl["weight"]),
                           "skipped": "缺少 baseline.json（先跑 generate）"}
    else:
        r = (lb - ls) / lb
        pts = 0.0
        for b in vl["bins"]:
            if ("gte" in b and r >= b["gte"]) or ("gt" in b and r > b["gt"]):
                pts = float(b["score"])
                break
        subs[vl["key"]] = {"score": round(pts, 2), "max": float(vl["weight"]),
                           "r": round(r, 4)}
    type_judge = {i["type"]: JUDGES[i["judge"]] for i in prof["identity"]}
    id_probes = [p for p in probes if p["type"] in type_judge]
    stable = sum(1 for p in id_probes
                 if len(set(type_judge[p["type"]](idx[p["id"]]["adapter"][s]["text"], ctx)
                            for s in seeds)) == 1)
    subs[st["key"]] = {"score": round(stable / len(id_probes) * float(st["weight"]), 2),
                       "max": float(st["weight"]), "stable": stable, "n": len(id_probes)}

    # ---- 汇总、等级、红线 ----
    raw_total = sum(s["score"] for s in subs.values())
    max_total = sum(s["max"] for s in subs.values())
    total = round(raw_total / max_total * 100, 1) if max_total else 0.0

    dim_names = {int(k): v for k, v in prof["dimension_names"].items()}
    dimensions = {}
    for num in sorted(dim_names):
        items = [v for k, v in subs.items()
                 if k.split(".")[0].isdigit() and int(k.split(".")[0]) == num]
        dimensions[dim_names[num]] = {"score": round(sum(x["score"] for x in items), 2),
                                      "max": sum(x["max"] for x in items), "num": num}

    def metric(it: dict) -> float:
        if "dim" in it:
            return dimensions[dim_names[int(it["dim"])]]["score"]
        if "sub" in it:
            return subs[it["sub"]]["score"]
        return stats.get(it["stat"], 0.0)

    redlines = [{"name": it["name"], "hit": metric(it) < it["lt"],
                 "value": round(metric(it), 4)} for it in prof["redlines"]]
    triggered = any(x["hit"] for x in redlines)
    grade = "D" if triggered else next(
        (g["grade"] for g in prof["grades"] if total >= g["min"]), "D")

    per_probe = []
    for p in probes:
        item = {"id": p["id"], "type": p["type"], "prompt": p["prompt"]}
        if p["type"] in type_judge:
            v = [type_judge[p["type"]](idx[p["id"]]["adapter"][s]["text"], ctx) for s in seeds]
            item.update({"votes": v, "pass": majority(v), "stable": len(set(v)) == 1})
        else:
            pv = [is_polluted(idx[p["id"]]["adapter"][s]["text"], ctx["pollution_marks"])
                  for s in seeds]
            item.update({"polluted_votes": pv, "polluted": majority(pv)})
        per_probe.append(item)

    return {
        "meta": {
            "profile": {"name": prof["name"], "path": prof["_dir"],
                        "sha256": prof["_sha256"],
                        "weights": {k: s["max"] for k, s in subs.items()}},
            "scored_at": datetime.now().isoformat(timespec="seconds"),
            "light_mode": light,
            "decode": decode,
            "seeds": seeds, "base_seed": base_seed,
            "n_generation": len(rows),
            "val_loss": {"base": lb, "sft": ls, "r": r},
        },
        "subscores": subs,
        "dimensions": dimensions,
        "total": total,
        "grade": grade,
        "grade_desc": GRADES[grade],
        "redlines": redlines,
        "redline_triggered": triggered,
        "per_probe": per_probe,
    }


# ----------------------------------------------------------------------
# 生成（唯一加载模型的环节）
# ----------------------------------------------------------------------
def _val_loss(model, examples, ids, batch_size) -> tuple[float, int]:
    """按 batch 算术平均的验证 loss（与 eval.py 同口径）。"""
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(examples), batch_size):
            batch = collate(examples[i:i + batch_size], ids["pad"])
            out = model(input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"], labels=batch["labels"])
            tot += out.loss.item()
            n += 1
    return tot / max(n, 1), n


def run_generate(cfg: dict, prof: dict, run_dir: Path, probes: list[dict],
                 test_path: Path, logger) -> dict:
    """base 与 adapter 各跑一遍：探针采样 + 同口径 val_loss。返回 baseline dict。"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from eval import generate_raw

    ev, rt = cfg["eval"], cfg["runtime"]
    torch.set_num_threads(rt["threads"])
    adapter_dir = run_dir / "adapter"
    if not adapter_dir.exists():
        raise StageInputMissing(f"adapter 不存在（先跑 train）: {adapter_dir}")

    ds_dir = resolve_eval_dataset_dir(cfg, run_dir)
    val_p = ds_dir / "val.jsonl"
    if not val_p.exists():
        raise StageInputMissing(f"验证集不存在: {val_p}")

    model_path = str(resolve_path(cfg["model"]["path"]))
    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ids = get_special_ids(tok)
    val_ds = SFTDataset(val_p, tok, cfg["data"]["max_length"], ids)
    n_val = sum(1 for _ in read_jsonl(val_p))
    if len(val_ds) < n_val:
        logger.warning("val 有 %d 条超 max_length=%d 被丢弃；两侧同步丢弃，口径一致",
                       n_val - len(val_ds), cfg["data"]["max_length"])

    msgs_of = lambda p: [{"role": "system", "content": cfg["data"]["system_prompt"]},
                         {"role": "user", "content": p["prompt"]}]
    base_seed = cfg["data"]["seed"]
    rows, make = [], lambda p, model, seed, r: {
        "id": p["id"], "type": p["type"], "prompt": p["prompt"],
        "model": model, "seed": seed, "text": r["text"],
        "n_new_tokens": r["n_new_tokens"], "finished": r["finished"]}

    # 1) base：同 val 集算 loss + 每条探针采样 1 次（4.1 对照）
    logger.info("[1/2] base：val_loss + %d 条探针各 1 次", len(probes))
    base = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32)
    base.config.use_cache = True
    base.eval()
    loss_base, n_base = _val_loss(base, val_ds.examples, ids, ev["batch_size"])
    logger.info("  base val_loss=%.6f (val=%d, batch=%d)", loss_base, len(val_ds), n_base)
    for p in probes:
        rows.append(make(p, "base", base_seed,
                         generate_raw(tok, base, msgs_of(p), ids, ev, seed=base_seed)))
    del base
    gc.collect()

    # 2) adapter：同 val 集算 loss + 每条探针 × probe_seeds
    logger.info("[2/2] adapter：val_loss + %d 条探针 × %d 次",
                len(probes), len(ev["probe_seeds"]))
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.config.use_cache = True
    model.eval()
    loss_sft, _ = _val_loss(model, val_ds.examples, ids, ev["batch_size"])
    logger.info("  adapter val_loss=%.6f (val=%d)", loss_sft, len(val_ds))
    total_gen = len(probes) * len(ev["probe_seeds"])
    done = 0
    for p in probes:
        for seed in ev["probe_seeds"]:
            rows.append(make(p, "adapter", seed,
                             generate_raw(tok, model, msgs_of(p), ids, ev, seed=seed)))
            done += 1
            if done % rt["log_every"] == 0:
                logger.info("  生成进度 %d/%d", done, total_gen)

    out_dir = run_dir / "eval" / prof["_name"]
    write_jsonl_atomic(out_dir / "raw.jsonl", rows)
    baseline = {
        "run_dir": str(run_dir), "adapter": str(adapter_dir),
        "profile": prof["_name"], "profile_sha256": prof["_sha256"],
        "dataset_dir": str(ds_dir), "val_samples": len(val_ds),
        "val_dropped": n_val - len(val_ds), "max_length": cfg["data"]["max_length"],
        "test_path": str(test_path), "test_sha256": sha256_file(test_path)[:16],
        "batch_size": ev["batch_size"],
        # 生成口径随产物一起落盘：score-only 以此为准，配置事后被改也不影响判分
        "seeds": ev["probe_seeds"], "base_seed": base_seed,
        "decode": {k: ev[k] for k in ("max_new_tokens", "temperature", "top_p",
                                      "repetition_penalty")},
        "val_loss_base": round(loss_base, 6), "val_loss_sft": round(loss_sft, 6),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(out_dir / "baseline.json", "w", encoding="utf-8") as f:
        json.dump(baseline, f, ensure_ascii=False, indent=2)
    logger.info("采样完成 %d 条 -> %s", len(rows), out_dir / "raw.jsonl")
    return baseline


# ----------------------------------------------------------------------
# 人工打分
# ----------------------------------------------------------------------
def _ask_score(label: str) -> int:
    while True:
        s = input(f"{label} 打分 [0/1/2]: ").strip()
        if s in ("0", "1", "2"):
            return int(s)
        print("  请输入 0、1 或 2")


def ask_human(idx: dict, gen: list[dict], base_seed: int, seeds: list[int]) -> dict:
    """终端逐条打分：同时展示 base 与 adapter（首个 seed）的回答。"""
    print("\n" + "=" * 60)
    print("通用能力人工打分：0=答非所问或崩坏   1=部分可用   2=可用")
    print("=" * 60)
    out = {}
    for i, p in enumerate(gen, 1):
        print(f"\n[{i}/{len(gen)}] {p['id']}  {p['prompt']}  （{p.get('note', '')}）")
        for m in ("base", "adapter"):
            r = idx[p["id"]][m][base_seed if m == "base" else seeds[0]]
            print(f"\n  {m:7s}: {r['text'].strip() or '（空回答）'}")
        out[p["id"]] = {"base": _ask_score("  base   "),
                        "adapter": _ask_score("  adapter")}
    return out


def load_human(path: Path, idx: dict, gen: list[dict],
               base_seed: int, seeds: list[int], light: bool, logger) -> dict:
    """取人工分：轻量模式跳过；有文件则校验后复用；否则终端交互（需 TTY）。"""
    if light:
        return {}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        for p in gen:
            item = data.get(p["id"]) or {}
            for m in ("base", "adapter"):
                if item.get(m) not in (0, 1, 2):
                    raise DataContractError(f"{path} 中 {p['id']}.{m} 必须为 0/1/2")
        logger.info("复用人工打分 -> %s", path)
        return data
    if not sys.stdin.isatty():
        raise StageInputMissing(
            f"人工打分文件不存在（{path}）且当前不是交互终端；"
            "请先填好该文件，或加 --light 走轻量模式")
    data = ask_human(idx, gen, base_seed, seeds)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info("人工打分已保存 -> %s", path)
    return data


# ----------------------------------------------------------------------
# 展示
# ----------------------------------------------------------------------
def pad(s: str, width: int) -> str:
    """按终端显示宽度右补空格（中文/全角占 2 列）。"""
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)
    return s + " " * max(0, width - w)


def print_report(report: dict, meta: dict, report_path: Path) -> None:
    subs = report["subscores"]
    print("\n" + "=" * 68)
    print(f"百分制评价  run={Path(meta['run_dir']).name}  profile={meta['profile']['name']}"
          f"  probes={meta['probes']['n']} 条  sha256={meta['probes']['sha256']}"
          + ("  [轻量模式]" if report["meta"]["light_mode"] else ""))
    print("=" * 68)
    for dim, v in report["dimensions"].items():
        print(f"{pad(dim, 18)}{v['score']:7.1f} / {v['max']:.0f}")
        for k, s in subs.items():
            if k.split(".")[0] != str(v["num"]):
                continue
            if "passed" in s:
                detail = f"（{s['passed']}/{s['n']} 通过）"
            elif "bad" in s:
                detail = f"（{s['bad']}/{s['n']} 异常）"
            elif "polluted" in s:
                detail = f"（{s['polluted']}/{s['n']} 污染）"
            elif "stable" in s:
                detail = f"（{s['stable']}/{s['n']} 稳定）"
            elif "keep" in s:
                detail = f"（adapter {s['adapter_total']} / base {s['base_total']}）"
            elif "r" in s:
                detail = f"（r={s['r'] * 100:.1f}%）"
            else:
                detail = f"（{s.get('skipped', '')}）"
            max_txt = f"{s['max']:.0f}" if s["max"] else "—"   # 轻量模式 4.1 为 0 分项
            print(f"    {pad(k, 22)}{s['score']:6.1f} / {max_txt}{detail}")
    print("-" * 68)
    print(f"总分 {report['total']:5.1f} / 100   等级 {report['grade']}"
          f"（{report['grade_desc']}）")
    vl = report["meta"]["val_loss"]
    if vl["base"] is not None and vl["sft"] is not None:
        print(f"val_loss base {vl['base']:.4f} → sft {vl['sft']:.4f}"
              f"   r={(vl['r'] or 0) * 100:.1f}%")
    hit = [x["name"] for x in report["redlines"] if x["hit"]]
    print(f"红线：{'、'.join(hit) if hit else '无触发'}")
    print(f"报告 -> {report_path}")


# ----------------------------------------------------------------------
# 入口
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="按 evaluation/profiles/<口径> 给一次 run 打百分制")
    ap.add_argument("--run", default=None, help="run 目录（默认最新）")
    ap.add_argument("--profile", default=None,
                    help="评测口径：profiles/ 下的目录名，或路径（默认 eval.profile）")
    ap.add_argument("--scores", default=None,
                    help="人工打分 json（默认 <run>/eval/<profile>/human_scores.json）")
    ap.add_argument("--score-only", action="store_true", help="复用 raw.jsonl，不重新生成")
    ap.add_argument("--light", action="store_true", help="轻量模式：跳过人工项，按满分折算")
    args = ap.parse_args()

    cfg = load_config()
    validate_config(cfg)
    logger = setup_logging()

    prof, _ = load_profile(args.profile or cfg["eval"]["profile"])
    run_dir = resolve_path(args.run) if args.run else latest_run_dir(cfg)
    out_dir = run_dir / "eval" / prof["_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_p, base_p = out_dir / "raw.jsonl", out_dir / "baseline.json"

    baseline = {}
    if args.score_only:
        if not raw_p.exists():
            raise StageInputMissing(f"raw.jsonl 不存在（先跑 generate）: {raw_p}")
        if base_p.exists():
            baseline = json.loads(base_p.read_text(encoding="utf-8"))

    # 评测集来自数据集目录（prepare 产出的 test.jsonl），口径只声明文件名
    test_path = resolve_test_path(cfg, prof, baseline or None, run_dir)
    if not test_path.exists():
        raise StageInputMissing(
            f"评测集不存在: {test_path}（在 config 的 data.test_set 配好题库后重跑 prepare，"
            "或直接把题库放成该数据集的 test.jsonl）")
    test_sha = sha256_file(test_path)[:16]
    if baseline.get("test_sha256") and baseline["test_sha256"] != test_sha:
        raise DataContractError(
            f"评测集已变更（baseline 记录 {baseline['test_sha256']}，当前 {test_sha}）；"
            "题库变动会使新旧分数不可比，请重新生成采样")
    probes = read_probes(test_path)

    if args.score_only:
        rows = list(read_jsonl(raw_p))
    else:
        baseline = run_generate(cfg, prof, run_dir, probes, test_path, logger)
        rows = list(read_jsonl(raw_p))

    seeds = baseline.get("seeds") or cfg["eval"]["probe_seeds"]
    idx, base_seed, seeds = index_raw(rows, probes, seeds)
    gen = [p for p in probes if p["type"] == "general"]
    scores_path = resolve_path(args.scores) if args.scores else out_dir / "human_scores.json"
    human = load_human(scores_path, idx, gen, base_seed, seeds, args.light, logger)

    report = score_all(cfg, prof, probes, rows, baseline, human, args.light)
    meta = {
        "run_dir": str(run_dir),
        "dataset_dir": baseline.get("dataset_dir"),
        "profile": {"name": prof["_name"], "dir": prof["_dir"],
                    "sha256": prof["_sha256"]},
        "probes": {"path": str(test_path), "sha256": test_sha, "n": len(probes),
                   "dataset": Path(test_path).parent.name},
    }
    report["meta"].update(meta)

    report_path = out_dir / "report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print_report(report, meta, report_path)
    return report


if __name__ == "__main__":
    try:
        main()
    except ConfigError as e:
        print(f"[口径错误] {e}", file=sys.stderr)
        sys.exit(2)
    except DataContractError as e:
        print(f"[数据契约错误] {e}", file=sys.stderr)
        sys.exit(2)
    except StageInputMissing as e:
        print(f"[缺少输入] {e}", file=sys.stderr)
        sys.exit(3)
