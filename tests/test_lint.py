# -*- coding: utf-8 -*-
"""防回退 lint：scripts/ 下禁止绝对路径字面量与裸特殊 token id。"""
import re
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def test_no_absolute_paths():
    pat = re.compile(r"[A-Za-z]:[\\/]")            # 盘符绝对路径，如 D:\ 或 C:/
    offenders = []
    for f in SCRIPTS.glob("*.py"):
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if pat.search(line):
                offenders.append(f"{f.name}:{i}: {line.strip()}")
    assert not offenders, "scripts/ 出现绝对路径:\n" + "\n".join(offenders)


def test_no_bare_token_ids():
    pat = re.compile(r"\b15164\d\b")               # Qwen 特殊 token id 段（应动态解析）
    offenders = []
    for f in SCRIPTS.glob("*.py"):
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if pat.search(line):
                offenders.append(f"{f.name}:{i}: {line.strip()}")
    assert not offenders, "scripts/ 出现裸 token id:\n" + "\n".join(offenders)