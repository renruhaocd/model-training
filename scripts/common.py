# -*- coding: utf-8 -*-
"""
公共组件模块（全管线唯一实现，禁止在其他文件重复定义）。

收纳：
  - 配置：默认值 DEFAULTS / 加载合并 / 校验（优先级：默认 < config.py，无命令行覆盖）
  - 路径：项目根解析（基于 __file__，不依赖 CWD）、数据集版本管理、run 目录解析
  - ChatML：render() 唯一实现 + token 级掩码编码 encode_with_mask()
  - 特殊 token：运行时从 tokenizer 动态解析（消除硬编码 id）
  - 数据组件：SFTDataset / collate / LengthGroupedSampler
  - IO：jsonl 原子读写、sha256
  - 日志 / 随机种子 / 异常类型
"""
import hashlib
import importlib.util
import json
import logging
import os
import random
import re
import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset

# 项目根目录：scripts/ 的上一级。所有相对路径以此为基准，与 CWD 无关。
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 长度分桶采样器的"大块"因子：每 batch_size*MEGA 个样本做一次局部长度排序。
# 不全局排序是为了保留 epoch 间随机性；50 是效率与随机性的折中（经验值）。
MEGA_BATCH_FACTOR = 50


# ----------------------------------------------------------------------
# 异常类型：三类明确错误，均带可定位信息，绝不静默降级
# ----------------------------------------------------------------------
class ConfigError(Exception):
    """配置非法（类型/范围/缺失），启动时一次性报出全部问题。"""


class StageInputMissing(Exception):
    """阶段必需输入缺失（文件/目录不存在），指明缺哪个路径。"""


class DataContractError(Exception):
    """数据格式不符合契约（schema 错误），指明行号与字段。"""


# ----------------------------------------------------------------------
# 默认配置：所有参数的唯一默认值来源。config.py 只写差异项。
# 每个键的含义见注释；与 config.py 的 CONFIG 结构一一对应。
# ----------------------------------------------------------------------
DEFAULTS = {
    "model": {
        "path": "models/Qwen3-0.6B-Base",  # 基座目录（相对项目根）
        "key": "qwen3-0.6b-base",          # 逻辑名，数据集目录命名 <key>_v<N>
    },
    "data": {
        "sources": [],                     # 数据源列表（name/path/format/take[/files]）
        "system_prompt": "你是一个乐于助人的中文助手，请用简洁自然的中文回答用户的问题。",
        "identity": {"name": "小助手", "author": "ModelScope"},  # 占位符替换值
        "max_length": 512,                 # 样本 token 上限，超长丢弃
        "val_ratio": 0.02,                 # 验证集比例（至少 1 条）
        "test_set": None,                  # 评测集（探针）源文件；null 表示不产出 test.jsonl
        "seed": 42,                        # 洗牌/切分种子
        "datasets_dir": "data/datasets",   # 数据集输出根目录
        "version": None,                   # None=自动递增；指定则已存在报错
    },
    "lora": {
        "r": 16,                           # 低秩秩
        "alpha": 32,                       # 缩放（alpha/r）
        "dropout": 0.05,                   # 旁路 dropout
        # 注入 LoRA 的目标投影层：注意力 q/k/v/o + FFN gate/up/down，全覆盖
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj",
                           "gate_proj", "up_proj", "down_proj"],
    },
    "optim": {
        "lr": 1e-4,                        # 学习率
        "epochs": 2.0,                     # 轮数（可为小数）
        "batch_size": 4,                   # micro-batch 样本数
        "grad_accum": 4,                   # 梯度累积（等效 batch=batch_size*grad_accum）
        "warmup_ratio": 0.03,              # 升温步占比
        "weight_decay": 0.01,              # AdamW 衰减
        "clip_grad": 1.0,                  # 梯度裁剪范数
        "betas": [0.9, 0.95],              # AdamW 动量参数（大模型惯用 0.95）
    },
    "runtime": {
        "max_samples": 0,                  # 训练样本上限，0=全部
        "threads": 12,                     # CPU 线程数
        "save_steps": 0,                   # checkpoint 间隔步数，0=仅结束保存
        "log_every": 5,                    # 日志打印间隔步数
        "dataset_dir": None,               # None=自动取最新数据集；可显式指定
        "run_dir": None,                   # None=eval 自动取最新 run；可显式指定
        "resume_from": "",                 # 从已有 adapter 续训（空=新训）
        "output_dir": "output",            # run 产物根目录
    },
    "eval": {
        "batch_size": 2,                   # 验证前向 batch
        "max_new_tokens": 200,             # 生成样例长度
        "temperature": 0.7,                # 采样温度，0=贪心
        "top_p": 0.8,                      # nucleus 截断
        "repetition_penalty": 1.05,        # 复读抑制
        "profile": "identity_v1",          # 评测口径目录名（evaluation/profiles/<name>）
        "probe_seeds": [0, 1, 2],          # 每条探针的采样种子 = 采样次数（判定取多数）
        # 生成样例提示词（eval 与 chat --test 共用）
        "sample_prompts": [
            "你好，请介绍一下你自己。",
            "什么是机器学习？用简单的话解释一下。",
            "帮我写一首关于秋天的小诗。",
            "你会做红烧肉吗？怎么做？",
            "把这句话翻译成英文：我今天很开心。",
            "给我讲个笑话。",
        ],
    },
}

# 支持的数据源格式（解析器注册表见 prepare.py）
KNOWN_FORMATS = {"messages", "smoltalk_parquet", "query_response"}


# ----------------------------------------------------------------------
# 配置加载与合并
# ----------------------------------------------------------------------
def _deep_merge(base: dict, override: dict) -> dict:
    """递归合并：override 覆盖 base；dict 逐键合并，其余类型直接替换。"""
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config_object(path: Path, var_name: str, label: str = "配置文件") -> dict:
    """执行一个 .py 配置文件，取出其中模块级的字典对象 var_name。

    选 .py 而非 JSON/YAML：能写 # 注释、能写表达式，编辑器不会因注释标红。
    每次调用都重新执行文件，所以取到的永远是磁盘上的最新值，且两次加载互不共享。
    """
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"{label}不存在: {path}")
    spec = importlib.util.spec_from_file_location(f"_cfg_{var_name.lower()}", path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except SyntaxError as e:
        raise ConfigError(f"{label}语法错误: {path}\n  - 第 {e.lineno} 行: {e.msg}")
    obj = getattr(mod, var_name, None)
    if not isinstance(obj, dict):
        raise ConfigError(f"{label}必须在模块级定义字典对象 {var_name}: {path}")
    return obj


def load_config() -> dict:
    """合并配置：DEFAULTS < config.py（项目根，唯一配置文件）。返回生效配置 dict。
    不做命令行覆盖：要改参数就改 config.py，保证"跑的是什么"永远能从文件里看出来。"""
    cfg = _deep_merge({}, DEFAULTS)                       # 1) 代码默认值
    path = PROJECT_ROOT / "config.py"
    if path.exists():                                     # 2) 配置文件（可缺省）
        cfg = _deep_merge(cfg, load_config_object(path, "CONFIG"))
    return cfg


def validate_config(cfg: dict) -> None:
    """加载期校验：类型/范围/模型路径。一次性收集全部错误再抛出。
    数据源文件存在性在 prepare 阶段启动时检查（此处不查，避免误报）。"""
    errs: list[str] = []

    def chk(cond, msg):
        if not cond:
            errs.append(msg)

    m = cfg["model"]
    chk(isinstance(m.get("path"), str) and m["path"], "model.path 必须为非空字符串")
    chk(isinstance(m.get("key"), str) and re.fullmatch(r"[a-z0-9._-]+", m["key"] or ""),
        "model.key 只能含小写字母/数字/._-（用于目录命名）")
    if m.get("path"):
        chk(resolve_path(m["path"]).is_dir(), f"model.path 目录不存在: {m['path']}")

    d = cfg["data"]
    chk(isinstance(d["sources"], list), "data.sources 必须是列表")
    for i, s in enumerate(d["sources"]):
        chk(isinstance(s, dict), f"data.sources[{i}] 必须是映射")
        if not isinstance(s, dict):
            continue
        chk(bool(s.get("name")), f"data.sources[{i}].name 缺失")
        chk(bool(s.get("path")), f"data.sources[{i}].path 缺失")
        chk(s.get("format") in KNOWN_FORMATS,
            f"data.sources[{i}].format 非法: {s.get('format')}（可选 {sorted(KNOWN_FORMATS)}）")
        chk(isinstance(s.get("take"), int) and s["take"] >= 1,
            f"data.sources[{i}].take 必须为 >=1 的整数")
    chk(isinstance(d["max_length"], int) and d["max_length"] >= 16,
        "data.max_length 必须为 >=16 的整数")
    chk(0 < d["val_ratio"] < 1, "data.val_ratio 必须在 (0,1) 内（保证必有验证集）")
    chk(d.get("test_set") is None or (isinstance(d["test_set"], str) and d["test_set"]),
        "data.test_set 必须为 null 或非空字符串（评测集源文件路径）")
    chk(isinstance(d["seed"], int), "data.seed 必须为整数")
    chk(isinstance(d["system_prompt"], str) and d["system_prompt"],
        "data.system_prompt 必须为非空字符串")

    lo = cfg["lora"]
    chk(isinstance(lo["r"], int) and lo["r"] >= 1, "lora.r 必须 >=1")
    chk(isinstance(lo["alpha"], int) and lo["alpha"] >= 1, "lora.alpha 必须 >=1")
    chk(0 <= lo["dropout"] < 1, "lora.dropout 必须在 [0,1)")
    chk(isinstance(lo["target_modules"], list) and lo["target_modules"],
        "lora.target_modules 必须为非空列表")

    op = cfg["optim"]
    chk(0 < op["lr"] <= 1e-2, "optim.lr 必须在 (0,1e-2]")
    chk(op["epochs"] > 0, "optim.epochs 必须 >0")
    chk(isinstance(op["batch_size"], int) and op["batch_size"] >= 1, "optim.batch_size >=1")
    chk(isinstance(op["grad_accum"], int) and op["grad_accum"] >= 1, "optim.grad_accum >=1")
    chk(0 <= op["warmup_ratio"] < 1, "optim.warmup_ratio 必须在 [0,1)")
    chk(op["clip_grad"] > 0, "optim.clip_grad 必须 >0")

    rt = cfg["runtime"]
    chk(isinstance(rt["max_samples"], int) and rt["max_samples"] >= 0,
        "runtime.max_samples 必须 >=0（0=全部）")
    chk(isinstance(rt["threads"], int) and rt["threads"] >= 1, "runtime.threads >=1")
    chk(isinstance(rt["save_steps"], int) and rt["save_steps"] >= 0, "runtime.save_steps >=0")
    chk(isinstance(rt["log_every"], int) and rt["log_every"] >= 1, "runtime.log_every >=1")

    ev = cfg["eval"]
    chk(isinstance(ev["batch_size"], int) and ev["batch_size"] >= 1, "eval.batch_size >=1")
    chk(ev["max_new_tokens"] >= 1, "eval.max_new_tokens >=1")
    chk(ev["temperature"] >= 0, "eval.temperature >=0（0=贪心）")
    chk(0 < ev["top_p"] <= 1, "eval.top_p 必须在 (0,1]")
    chk(ev["repetition_penalty"] > 0, "eval.repetition_penalty 必须 >0")
    chk(isinstance(ev.get("profile"), str) and ev["profile"],
        "eval.profile 必须为非空字符串（evaluation/profiles 下的口径名）")
    chk(isinstance(ev.get("probe_seeds"), list) and ev["probe_seeds"]
        and all(isinstance(s, int) and s >= 0 for s in ev["probe_seeds"]),
        "eval.probe_seeds 必须为非空的非负整数列表")

    if errs:
        raise ConfigError("配置校验失败:\n  - " + "\n  - ".join(errs))


# ----------------------------------------------------------------------
# 路径与版本管理
# ----------------------------------------------------------------------
def resolve_path(p) -> Path:
    """相对路径 → 相对项目根；绝对路径原样返回。统一入口，杜绝 CWD 依赖。"""
    p = Path(p)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def next_version(datasets_dir: Path, key: str) -> str:
    """扫描 <key>_v<N> 目录，返回下一个版本号 v(max+1)；无则 v1。"""
    pat = re.compile(re.escape(key) + r"_v(\d+)$")
    nums = [int(m.group(1)) for d in datasets_dir.iterdir()
            if d.is_dir() and (m := pat.match(d.name))] if datasets_dir.exists() else []
    return f"v{max(nums) + 1 if nums else 1}"


def latest_dataset_dir(cfg: dict) -> Path:
    """取该模型最新版本的数据集目录（含 train.jsonl）；不存在则抛异常。"""
    root = resolve_path(cfg["data"]["datasets_dir"])
    key = cfg["model"]["key"]
    pat = re.compile(re.escape(key) + r"_v(\d+)$")
    cands = sorted((d for d in root.iterdir()
                    if d.is_dir() and (m := pat.match(d.name))),
                   key=lambda d: int(pat.match(d.name).group(1))) if root.exists() else []
    for d in reversed(cands):                       # 从最新版本往回找第一个完整的
        if (d / "train.jsonl").exists():
            return d
    raise StageInputMissing(f"未找到模型 {key} 的数据集目录（{root}），请先运行 prepare 阶段")


def latest_run_dir(cfg: dict) -> Path:
    """取最新含 adapter/ 的 run 目录（run_id 为时间戳，按名排序即时间序）。"""
    root = resolve_path(cfg["runtime"]["output_dir"])
    cands = sorted((d for d in root.iterdir() if d.is_dir() and (d / "adapter").exists()),
                   key=lambda d: d.name) if root.exists() else []
    if not cands:
        raise StageInputMissing(f"未找到含 adapter 的 run 目录（{root}），请先运行 train 阶段")
    return cands[-1]


def resolve_eval_dataset_dir(cfg: dict, run_dir) -> Path:
    """定位某次 run 对应的数据集目录（该 run 的 val 口径）。
    优先级：run/metrics.json 记录的 dataset_dir > 配置 runtime.dataset_dir > 最新数据集。
    eval 与 score_eval 必须共用此入口：换了 val 与历史 loss 就不可比。"""
    mp = Path(run_dir) / "metrics.json"
    if mp.exists():
        ds_dir = json.loads(mp.read_text(encoding="utf-8")).get("dataset_dir")
        if ds_dir:
            return resolve_path(ds_dir)
    if cfg["runtime"].get("dataset_dir"):
        return resolve_path(cfg["runtime"]["dataset_dir"])
    return latest_dataset_dir(cfg)


# ----------------------------------------------------------------------
# ChatML 渲染与掩码编码（全管线唯一实现）
# ----------------------------------------------------------------------
def render(messages: list[dict]) -> str:
    """显式 ChatML 渲染。刻意不用模型自带 chat_template（其会插入空 think 块，
    0.6B 无推理能力，训练/推理统一用此朴素格式，两边严格一致）。"""
    return "".join("<|im_start|>%s\n%s<|im_end|>\n" % (m["role"], m["content"])
                   for m in messages)


def get_special_ids(tokenizer) -> dict:
    """运行时从 tokenizer 动态解析特殊 token id（消除硬编码）。
    返回 im_start/im_end/pad/assistant/newline；任一解析失败立即报错。"""
    def one(tok_str):
        ids = tokenizer(tok_str, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            raise DataContractError(f"token {tok_str!r} 不是单 token: {ids}")
        return ids[0]

    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    unk = tokenizer.unk_token_id
    for name, tid in (("im_start", im_start), ("im_end", im_end)):
        if tid is None or tid == unk:
            raise DataContractError(f"tokenizer 缺少特殊 token <|{name}|>")
    pad = tokenizer.pad_token_id
    if pad is None:                                  # 防御：无 pad 则用 endoftext
        pad = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    return {
        "im_start": im_start,                        # <|im_start|> 段起始标记
        "im_end": im_end,                            # <|im_end|> 段结束标记（对话 eos）
        "pad": pad,                                  # padding 填充 id
        "assistant": one("assistant"),               # 角色词 assistant 的单 token id
        "newline": one("\n"),                        # 换行符单 token id
    }


def encode_with_mask(messages: list[dict], tokenizer, max_length: int,
                     ids: dict) -> dict | None:
    """编码一条样本并标注监督掩码。
    用 token 级扫描定位每轮 assistant 段（而非字符串偏移累加——后者在多轮会错位）。
    监督区间 = assistant 内容 + 结尾 <|im_end|>（必须含结束符，模型才学会停止）。
    超长返回 None（丢弃不截断）；无监督目标返回 None。"""
    input_ids = tokenizer(render(messages), add_special_tokens=False)["input_ids"]
    if len(input_ids) > max_length:
        return None
    labels = [-100] * len(input_ids)                 # -100 = 交叉熵忽略位
    n = len(input_ids)
    i = 0
    while i < n:
        if input_ids[i] != ids["im_start"]:          # 找段起始 <|im_start|>
            i += 1
            continue
        # 匹配 <|im_start|>assistant\n 三元组
        if (i + 2 >= n or input_ids[i + 1] != ids["assistant"]
                or input_ids[i + 2] != ids["newline"]):
            i += 1
            continue
        start = i + 3                                # 跳过 header，指向内容首 token
        j = start
        while j < n and input_ids[j] != ids["im_end"]:
            j += 1
        if j >= n:                                   # 未闭合（异常数据），停止扫描
            break
        for k in range(start, j + 1):                # 标注内容 + <|im_end|>
            labels[k] = input_ids[k]
        i = j + 1
    if all(x == -100 for x in labels):
        return None
    return {"input_ids": input_ids, "labels": labels, "length": len(input_ids)}


# ----------------------------------------------------------------------
# 训练数据组件
# ----------------------------------------------------------------------
class SFTDataset(Dataset):
    """预 tokenize 数据集：启动时一次性编码全部样本，训练时零编码开销。"""

    def __init__(self, path, tokenizer, max_length, ids):
        self.examples = []
        for d in read_jsonl(path):
            if "messages" not in d:
                raise DataContractError(f"{path} 缺少 messages 字段: {str(d)[:80]}")
            ex = encode_with_mask(d["messages"], tokenizer, max_length, ids)
            if ex is not None:
                self.examples.append(ex)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return self.examples[i]


def collate(batch: list[dict], pad_id: int) -> dict:
    """拼 batch：右侧 padding。labels 填 -100（不计 loss），attention_mask 填 0（屏蔽）。"""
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
    """长度分桶采样：大块内按长度排序组 batch，减少 padding 浪费（CPU 关键加速）。
    块间与 batch 间仍随机，保留 epoch 随机性。同 seed 顺序完全可复现。"""

    def __init__(self, lengths, batch_size, seed=42, mega=MEGA_BATCH_FACTOR):
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.mega = mega

    def __len__(self):
        return len(self.lengths)

    def __iter__(self):
        g = random.Random(self.seed)                 # 独立随机源，不污染全局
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


# ----------------------------------------------------------------------
# IO / 哈希 / 日志 / 种子
# ----------------------------------------------------------------------
def read_jsonl(path):
    """逐行读 jsonl（跳过空行）；格式错误抛 DataContractError 带行号。"""
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise DataContractError(f"{path}:{lineno} JSON 解析失败: {e}")


PROBE_TYPES = ("identity", "attribution", "denial", "general")


def read_probes(path):
    """读评测集（探针）并校验契约：id 唯一、type 合法、prompt 非空。
    prepare（复制进数据集）与评测引擎共用同一份校验，避免两处各写一遍。"""
    rows = list(read_jsonl(path))
    if not rows:
        raise DataContractError(f"评测集为空: {path}")
    seen = set()
    for i, r in enumerate(rows, 1):
        for k in ("id", "type", "prompt"):
            if not isinstance(r.get(k), str) or not r[k].strip():
                raise DataContractError(f"{path}:{i} 字段 {k} 缺失或为空")
        if r["type"] not in PROBE_TYPES:
            raise DataContractError(
                f"{path}:{i} type 非法: {r['type']}（可选 {PROBE_TYPES}）")
        if r["id"] in seen:
            raise DataContractError(f"{path}:{i} id 重复: {r['id']}")
        seen.add(r["id"])
    return rows


def write_jsonl_atomic(path, rows) -> int:
    """原子写 jsonl：先写 .tmp 再 os.replace，中断不留半截文件。返回行数。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


def sha256_file(path) -> str:
    """分块计算文件 sha256（大文件友好）。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_logging(log_file=None, level=logging.INFO) -> logging.Logger:
    """统一日志：控制台 + 可选文件（UTF-8）。每条 flush，长任务可实时看进度。"""
    logger = logging.getLogger("pipeline")
    logger.setLevel(level)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
    try:                                             # Windows 控制台中文防乱码
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def set_seed(seed: int) -> None:
    """统一设置随机种子（random + torch），保证可复现。"""
    random.seed(seed)
    torch.manual_seed(seed)


def script_entry(stage) -> None:
    """脚本入口统一收尾：加载配置 → 校验 → 建日志 → 执行 → 映射退出码。

    每个阶段脚本自己只写 `if __name__ == "__main__": script_entry(run)`，
    保证三个脚本的退出码与错误前缀一致（0 成功 / 2 配置或数据契约 / 3 缺输入）。
    """
    try:
        cfg = load_config()
        validate_config(cfg)
        stage(cfg, setup_logging())
    except ConfigError as e:
        print(f"[配置错误] {e}", file=sys.stderr)
        sys.exit(2)
    except DataContractError as e:
        print(f"[数据契约错误] {e}", file=sys.stderr)
        sys.exit(2)
    except StageInputMissing as e:
        print(f"[缺少输入] {e}", file=sys.stderr)
        sys.exit(3)