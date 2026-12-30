# -*- coding: utf-8 -*-
"""防回退 lint：scripts/ 与 evaluation/ 下禁止绝对路径字面量与裸特殊 token id。"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE_DIRS = (ROOT / "scripts", ROOT / "evaluation")    # 所有手写代码区统一受守护


def _scan(pat: re.Pattern) -> list[str]:
    offenders = []
    for d in CODE_DIRS:
        for f in sorted(d.glob("*.py")):
            for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                if pat.search(line):
                    offenders.append(f"{d.name}/{f.name}:{i}: {line.strip()}")
    return offenders


def test_no_absolute_paths():
    offenders = _scan(re.compile(r"[A-Za-z]:[\\/]"))   # 盘符绝对路径，如 D:\ 或 C:/
    assert not offenders, "代码区出现绝对路径:\n" + "\n".join(offenders)


def test_no_bare_token_ids():
    offenders = _scan(re.compile(r"\b15164\d\b"))      # Qwen 特殊 token id 段（应动态解析）
    assert not offenders, "代码区出现裸 token id:\n" + "\n".join(offenders)
