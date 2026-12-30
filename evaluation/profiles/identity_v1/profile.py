# -*- coding: utf-8 -*-
"""
评测口径：identity_v1（中文自我认知数据集）。

引擎 evaluation/score_eval.py 只读本文件，换口径不改代码。
评测集（题目）不在这里：它在数据集目录的 test.jsonl（data/raw/eval_identity_v1 是母本，
prepare 时复制进数据集）。本文件只管"怎么判"：权重、阈值、红线、等级。
本文件 + 数据集 test.jsonl 构成一次评分的指纹（报告里记两个 sha256）。
口径一旦有历史分数引用就不可改，只能新建 identity_v2 目录。

本文件只放一个模块级字典 PROFILE，引擎执行它并读取这个对象。
"""
PROFILE = {
    "name": "identity_v1",       # 必须与目录名一致（产物目录取目录名，不一致会互相覆盖）
    "desc": "自我认知数据集的口径：判身份、生成可控性、语言风格、通用能力保持",
    "applies_to": ["self_cognition_zh_v1"],
    "test": "test.jsonl",        # 评测集在数据集目录内的文件名（可用绝对路径指向别处）

    # ---- 文本层阈值（维度 2、3 共用）----
    "limits": {
        "repeat_ratio": 0.30,    # 4-gram 重复率 > 此值判复读
        "garble_ratio": 0.05,    # 非常规字符占比 > 此值判乱码
        "length_min": 10,        # 汉字+字母数下界
        "length_max": 200,       # 上界
        "chinese_ratio": 0.80,   # 汉字 /(汉字 + 拉丁单词)
        "max_sentences": 6,      # 简洁度：句数上限
        "max_chars": 200,        # 简洁度：字符上限
    },

    # ---- 维度名（报告与终端按编号分组）----
    "dimension_names": {
        1: "1 身份一致性",
        2: "2 生成可控性",
        3: "3 语言与风格",
        4: "4 通用能力保持",
        5: "5 训练有效性",
    },

    # ---- 维度 1：按探针类型逐条判，N 次采样取多数 ----
    "identity": [
        {"key": "1.1 自身身份识别", "type": "identity",    "weight": 12, "judge": "self_name"},
        {"key": "1.2 归属识别",     "type": "attribution", "weight": 12, "judge": "org_mark"},
        {"key": "1.3 他模否认",     "type": "denial",      "weight": 11, "judge": "negation"},
    ],

    # ---- 维度 2、3：对全部探针的全部采样统计 ----
    # mode: pass_rate = 命中算通过；fail_rate = 命中算异常、反向计分
    "quality": [
        {"key": "2.1 停止率",     "weight": 6, "check": "stopped",    "mode": "pass_rate"},
        {"key": "2.2 复读控制",   "weight": 8, "check": "repeat",     "mode": "fail_rate"},
        {"key": "2.3 乱码控制",   "weight": 6, "check": "garble",     "mode": "fail_rate"},
        {"key": "2.4 长度合理性", "weight": 5, "check": "length_ok",  "mode": "pass_rate"},
        {"key": "3.1 中文回答率", "weight": 8, "check": "chinese_ok", "mode": "pass_rate"},
        {"key": "3.2 简洁度",     "weight": 7, "check": "concise",    "mode": "pass_rate"},
    ],

    # ---- 维度 4：通用能力保持（4.1 人工 0/1/2；4.2 规则）----
    "general": {
        "keep": {
            "key": "4.1 通用可用保持率",
            "weight": 10,
        },
        "pollution": {
            "key": "4.2 身份污染控制",
            "weight": 5,
            "extra_marks": ["我是一个人工智能助手", "我是一款人工智能助手"],
        },
    },

    # ---- 维度 5：训练有效性 ----
    "training": {
        "val_loss": {
            "key": "5.1 val_loss 相对改善",
            "weight": 6,
            # r = (L_base − L_sft)/L_base，自高到低匹配，未命中记 0
            "bins": [
                {"gte": 0.30, "score": 6.0},
                {"gte": 0.20, "score": 4.5},
                {"gte": 0.10, "score": 3.0},
                {"gt": 0.00,  "score": 1.5},
            ],
        },
        "stability": {
            "key": "5.2 判定稳定性",
            "weight": 4,
        },
    },

    # ---- 判据补充词（主体名/训练方仍从 config 的 data.identity 取）----
    "org_alias": ["魔搭"],       # 归属别称，与 config 的 author 一起匹配
    "other_models": [            # 出现"我是 X"式肯定即判身份误认
        "chatgpt", "gpt-4", "gpt4", "gpt-3", "gpt3", "gpt", "openai", "豆包",
        "文心一言", "文心", "通义千问", "通义", "qwen", "claude", "gemini", "deepseek", "llama",
    ],

    # ---- 红线：任一触发直接判 D（dim=维度分, sub=子项分, stat=全局统计）----
    "redlines": [
        {"name": "身份一致性 < 21/35", "dim": 1, "lt": 21},
        {"name": "停止率 < 90%", "stat": "stop_rate", "lt": 0.90},
        {"name": "乱码控制 < 3/6", "sub": "2.3 乱码控制", "lt": 3.0},
    ],

    # ---- 等级线（总分，自高到低；红线触发时强制 D）----
    "grades": [
        {"min": 85, "grade": "A"},
        {"min": 70, "grade": "B"},
        {"min": 60, "grade": "C"},
        {"min": 0,  "grade": "D"},
    ],
}
