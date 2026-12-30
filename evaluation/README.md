# 评测引擎

把一次 run 的 adapter 与同基座 base 放在**同一份固定探针**上对比，按口径给 0–100 分和 A/B/C/D 等级。

分工是两层：**题目**在数据集里（`data/datasets/<数据集>/test.jsonl`，`prepare` 产出），**怎么判**在口径里（`evaluation/profiles/<口径>/profile.py`）。代码只有一份（本目录的 `score_eval.py`），换题目换数据集、换判法换口径，都不改代码。

## 为什么按"口径"分，不按 run 分

评测的全部价值是**可比性**：分数只有在同一把尺子下才有意义。如果每次训练复制一套评测脚本，等于每次换尺子——历史分数立刻失效，脚本也会分叉成几份各自维护的近似实现。

所以：

- 同一类训练目标（例如"身份自我认知"）的所有 run 共用**一个**口径，分数可纵向比较；
- 训练目标变了（例如后面要做的通用对话模型），**新开**一个口径目录，权重与规则另写，旧口径的原样保留；
- 产物本来就按 run 隔离（`output/<run>/eval/<口径>/`），不需要再为每次 run 建评测目录。

题目与口径分开还有一个好处：不同数据集只要装的是**同一份题库**（哈希相同），它们训练出的模型分数就能直接比，不必担心"换了数据集就换了考题"。

## 目录

```
evaluation/
├── score_eval.py                  # 引擎：读口径 → 从数据集取 test.jsonl → 采样 → 判分
├── README.md                      # 本文件（引擎说明）
└── profiles/                      # 口径库，一个目录一个口径
    └── identity_v1/
        ├── profile.py             # 权重/阈值/红线/等级线/判据词表
        └── README.md              # 该口径的方案：为什么这样设计、每条规则怎么算

data/raw/eval_identity_v1/         # 题库母本（只读），prepare 时复制进数据集
└── probes.jsonl                   # 30 条探针
```

口径目录名的写法是 `<用途>_v<N>`。要调整已发布口径的分数含义，新建 `_v2`，不要原地改 `_v1`——`report.json` 里记了口径与题库两个 `sha256`，改过的口径与旧报告不可比。

## 一、`profile.py` 每个字段什么意思

文件是 **Python 模块**：模块级只放一个字典 `PROFILE`，注释用 `#`，与根 `config.py` 的写法一致；语法错误会报出具体行号。

```json
{
  "name": "identity_v1",
  "desc": "...",
  "applies_to": ["self_cognition_zh_v1"],
  "test": "test.jsonl",

  "limits": {
    "repeat_ratio": 0.30,
    "garble_ratio": 0.05,
    "length_min": 10,
    "length_max": 200,
    "chinese_ratio": 0.80,
    "max_sentences": 6,
    "max_chars": 200
  },

  "dimension_names": {"1": "1 身份一致性", "2": "2 生成可控性"},

  "identity": [
    {"key": "1.1 自身身份识别", "type": "identity", "weight": 12, "judge": "self_name"}
  ]
}
```

| 字段 | 含义 |
|---|---|
| `name` | 必须与目录名一致（产物目录取目录名，不一致会互相覆盖） |
| `desc` / `applies_to` | 一句话说明、适用数据集（仅作文档用） |
| `test` | 评测集在数据集目录内的文件名，也可给绝对路径指向别处 |
| `limits.repeat_ratio` | 4-gram 重复率 > 该值判"复读" |
| `limits.garble_ratio` | 非常规字符占比 > 该值判"乱码" |
| `limits.length_min` / `length_max` | 长度上下界（汉字 + 字母数） |
| `limits.chinese_ratio` | 汉字 /（汉字 + 拉丁单词）≥ 该值判"中文回答" |
| `limits.max_sentences` / `max_chars` | 简洁度：句子数、字符数上限 |
| `dimension_names` | 维度编号 → 报告里显示的名字；JSON 的键只能是字符串，引擎内部按整数用 |
| `identity` | 维度 1：逐条探针类型 × 判据。每项 `key`（子项名，形如 `"<维度>.<序号> 名称"`）、`type`（从 `test.jsonl` 挑该类型的探针）、`weight`（该项满分，全口径合计 100）、`judge`（取自 `JUDGES` 注册表） |

- `quality` 是维度 2、3 的逐项规则：`key` / `check`（`stopped` `repeat` `garble` `length_ok` `chinese_ok` `concise`）/ `weight` / `mode`。
  `mode: pass_rate` 表示"命中算通过"（如停止率），`mode: fail_rate` 表示"命中算异常、反向计分"（如复读、乱码）。
- `general` 是维度 4：`keep`（人工 0/1/2 分，adapter 总分 ÷ base 总分）+ `pollution`（通用问答里出现自称/归属话术的比例），后者可带 `extra_marks`。
- `training` 是维度 5：`val_loss`（相对改善 r 落哪个区间，`bins` 从严到宽，命中第一条）+ `stability`（同一探针多次采样判定是否一致）。
- `org_alias`：训练方可接受的别名（判据里比对 `data.identity.author`）。
- `other_models`：需要识别的"其他模型"名单，命中且是肯定句式才判误认。
- `redlines`：任一触发 → 直接 D 档。三种取法：`dim`（维度分低于 `lt`）、`sub`（子项分低于 `lt`）、`stat`（统计量低于 `lt`，如 `stop_rate`）。
- `grades`：从高到低写 `grade` + `min`，首个 `total ≥ min` 生效。

权重不必手工凑 100：引擎按"实得 ÷ 应得"归一到百分制，所以临时删掉一项也不会让总分失真。但**同一口径内不要改权重**，改了分数就不可比。

## 二、引擎怎么跑

```powershell
cd D:\个人文件\Project\模型训练

# 全流程：base 与 adapter 各跑一遍（探针采样 + 同口径 val_loss），再判分
.venv\Scripts\python.exe evaluation\score_eval.py

# 指定口径（默认取 config 的 eval.profile）
.venv\Scripts\python.exe evaluation\score_eval.py --profile identity_v1

# 轻量：跳过 4.1 人工项，按 90 折 100（人工分不参与，其余不变）
.venv\Scripts\python.exe evaluation\score_eval.py --light

# 只重算：复用已落盘的 raw.jsonl / baseline.json，秒级，不加载模型
.venv\Scripts\python.exe evaluation\score_eval.py --score-only

# 指定 run 与人工分文件
.venv\Scripts\python.exe evaluation\score_eval.py --run output\<id> --scores my_scores.json
```

判分分两段，物理解耦：

1. **生成**（`run_generate`）：base 每条探针采样 1 次（4.1 对照 + base val_loss），adapter 每条探针 × `eval.probe_seeds` 次。生成口径（`max_new_tokens`/`temperature`/`top_p`/`repetition_penalty`/seeds/base seed）、两侧 `val_loss` 与题库 `sha256` 一起写进 `baseline.json`。
2. **判分**（`score_all`）：纯函数，只吃 `raw.jsonl` + `human_scores.json` + 口径。所以调阈值、调权重、改红线后用 `--score-only` 重算即可，不用重跑模型；`--score-only` 用的是 `baseline.json` 里记录的口径，事后改 `config.py` 也不会污染历史结果。

评测集从**数据集目录**取：`--score-only` 以 `baseline.json` 记录的 `dataset_dir` 为准，生成阶段以当前配置能解析到的最新数据集为准。库里没有 `test.jsonl` 会直接报错提示补配；`test.jsonl` 与 `baseline.json` 记录的哈希不一致也会报错——题库变了就不该拿新题重算旧分。

## 三、产物

`output/<run_id>/eval/<口径名>/`：

| 文件 | 内容 |
| --- | --- |
| `raw.jsonl` | 每行一次生成：`id/type/prompt/model(base\|adapter)/seed/text/n_new_tokens/finished` |
| `baseline.json` | 生成口径快照 + 两侧 `val_loss` + 数据集路径 + 题库路径与 `sha256` + 验证集条数/丢弃数 |
| `human_scores.json` | 4.1 人工分：`{id: {base: 0-2, adapter: 0-2}}`（轻量模式不生成） |
| `report.json` | 最终报告：`subscores` / `dimensions` / `total` / `grade` / `redlines` / `per_probe` / `meta`（含口径指纹、题库指纹与权重快照） |

`report.json` 里记口径 `sha256`、题库 `sha256` 与权重快照，是"这份分数在什么尺子下得出"的凭证；跨 run 比较分数前先看这两个哈希是否一致。

## 四、新增一个口径（换数据集/换任务时）

1. **先把题库准备好**：把题写到 `data/raw/<题库名>/probes.jsonl`（`{"id","type","prompt","note"}`，`type` 取 `identity` / `attribution` / `denial` / `general`，`id` 唯一；每个 `type` 至少一条，否则判分直接报错）；
2. 在 `config.py` 的 `data.test_set` 指向它，重跑 `python scripts/prepare.py`，数据集里就会带上一份 `test.jsonl`；
3. `mkdir evaluation/profiles/<用途>_v1`，写 `profile.py`（模块级 `PROFILE` 字典）：`name` 与目录名一致、`test` 填 `test.jsonl`、权重合计 100、`redlines` 与 `grades` 必填；
4. 写 `README.md` 说明这套尺子为什么这样设计；
5. 跑 `--profile <用途>_v1 --light` 看一遍，确认不报错、分数量级合理。

已有 `JUDGES` 判据不够用时，在 `score_eval.py` 的 `JUDGES` 注册表里加一个函数（`@judge("新名字")`，签名 `(text, ctx) -> bool`），profile 里就能引用。这是唯一的代码扩展点，其余全靠配置。

## 五、依赖与成本

- 依赖方向单向：本模块 import `scripts/common.py`（配置、路径、ChatML、数据集）与 `scripts/eval.py`（`generate_raw`），训练阶段不 import 本模块。`tests/test_lint.py` 覆盖 `scripts/` 与 `evaluation/`，禁止绝对路径与裸 token id。
- 成本（纯 CPU fp32）：约 7–9 tokens/s。`max_new_tokens=200`、2 seeds、30 探针 ≈ 1 小时（adapter 约 35–40 分钟 + base 约 12 分钟 + 两次 val_loss 约 6 分钟 + 人工判分）。`--light` 且 `max_new_tokens=40` 约 10 分钟。
