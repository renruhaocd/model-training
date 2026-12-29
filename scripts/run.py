# -*- coding: utf-8 -*-
"""
管线统一入口。

用法：
  python scripts/run.py --stage prepare                 # 加工数据集（自动递增版本）
  python scripts/run.py --stage train                   # 训练（默认取最新数据集）
  python scripts/run.py --stage eval                    # 评估（默认取最新 run）
  python scripts/run.py --stage all                     # prepare → train → eval 全链路
  python scripts/run.py --stage train --set optim.lr=2e-4 --set runtime.max_samples=200
  python scripts/run.py --stage prepare --set data.version=v3   # 指定版本（已存在则报错）

配置优先级：代码默认值 < config.yaml < CLI --set（key.path=value）。
"""
import argparse
import importlib
import sys
from pathlib import Path

# 确保 scripts/ 在导入路径上（各阶段模块用 `from common import ...`）
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import load_config, validate_config, setup_logging, ConfigError

# 阶段名 → 模块名（懒加载：用到哪个才导入哪个，避免缺模块时整体崩溃）
STAGES = {"prepare": "prepare", "train": "train", "eval": "eval"}


def run_stage(name: str, cfg: dict, logger) -> dict:
    """导入并执行单个阶段，返回其产物信息 dict。"""
    mod = importlib.import_module(STAGES[name])
    logger.info("=== [%s] 开始 ===", name)
    result = mod.run(cfg, logger)
    logger.info("=== [%s] 完成 ===", name)
    return result


def main():
    ap = argparse.ArgumentParser(description="Qwen3 微调通用加工管线")
    ap.add_argument("--stage", required=True, choices=[*STAGES, "all"],
                    help="要执行的阶段；all=prepare→train→eval")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="覆盖配置项（点号路径），可多次；优先级最高")
    ap.add_argument("--config", default=None, help="配置文件路径（默认项目根 config.yaml）")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)           # 合并三层配置
    validate_config(cfg)                               # 启动即校验，一次报全错
    logger = setup_logging()

    if args.stage == "all":
        # 全链路：阶段间通过配置传递产物路径（磁盘即接口）
        prep = run_stage("prepare", cfg, logger)
        cfg["runtime"]["dataset_dir"] = prep["dataset_dir"]   # 传给 train
        tr = run_stage("train", cfg, logger)
        cfg["runtime"]["run_dir"] = tr["run_dir"]             # 传给 eval
        run_stage("eval", cfg, logger)
    else:
        run_stage(args.stage, cfg, logger)


if __name__ == "__main__":
    try:
        main()
    except ConfigError as e:
        print(f"[配置错误] {e}", file=sys.stderr)
        sys.exit(2)