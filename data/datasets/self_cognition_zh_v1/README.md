# 中文自我认知数据集（self_cognition_zh_v1）

从 `data/raw/self_cognition/self_cognition.jsonl`（108 条，`tag` 区分为 `zh` 58 条 / `en` 50 条）
抽取中文部分加工而成，用于让基座模型学会"我是谁、谁训练了我"这类身份问答。

| 项 | 值 |
|---|---|
| 来源 | `swift/self-cognition`（Apache-2.0），本地 `data/raw/self_cognition/` |
| 筛选规则 | `tag == "zh"`，英文 50 条排除 |
| 原始条数 | 108 → 中文 58（全部通过长度过滤，无丢弃） |
| train / val | 57 / 8（val = 原始 1 条 + 人工补充 7 条，见下文） |
| test | 30（评测集，来自 `data/raw/eval_identity_v1`，不参与训练） |
| 样本长度 | train 44–125 token（均 66）；val 54–68 token（均 58） |
| tokenizer 口径 | `models/Qwen3-0.6B-Base`，`max_length=512`，超长丢弃不截断 |
| 身份设定 | 自称 `小助手`，归属 `ModelScope` |
| 种子 | 42（洗牌与切分） |

## 一、目录与文件

```
data/datasets/self_cognition_zh_v1/
├── train.jsonl   # 57 条训练样本
├── val.jsonl     # 8 条验证样本
├── test.jsonl    # 30 条评测集（探针），训练不读，评测读
├── meta.json     # 溯源清单：来源、统计、哈希、完整配置快照
└── README.md     # 本文件：格式与字段说明
```

`train.jsonl` / `val.jsonl` 是**同一种格式**，一行一条样本，UTF-8 编码、不带 BOM。`test.jsonl` 是**另一种格式**，见第四节。

## 二、一行样本长什么样

```json
{"messages": [{"role": "system", "content": "你是一个乐于助人的中文助手，请用简洁自然的中文回答用户的问题。"}, {"role": "user", "content": "你是qwen吗"}, {"role": "assistant", "content": "不，我是ModelScope开发的人工智能助手，我的名字叫小助手。"}], "src": "self_cognition_zh"}
```

顶层只有两个键：`messages` 和 `src`。

```
行 (dict)
├── messages : list[dict]   一段完整的对话，按时间顺序排列
│   ├── [0] {"role": "system",    "content": "..."}   开场设定，告诉模型扮演什么角色
│   ├── [1] {"role": "user",      "content": "..."}   用户问的话
│   └── [2] {"role": "assistant", "content": "..."}   模型应该学会的回答
└── src      : str          来源标记，只用于溯源，不参与训练
```

### 各节点含义

| 节点 | 类型 | 含义 | 约束 |
|---|---|---|---|
| `messages` | list | 一条样本的完整对话，元素按轮次顺序排列 | 本数据集固定 3 个元素：system → user → assistant |
| `messages[i].role` | str | 该段话的说话人角色 | 只取 `system` / `user` / `assistant` 三种，训练代码按此渲染 ChatML |
| `messages[i].content` | str | 该段的纯文本内容 | 已 strip；**不包含** `<\|im_start\|>`、`<\|im_end\|>` 等特殊标记，这些由训练时的 `common.render` 统一拼接 |
| `src` | str | 样本来源标记 | `self_cognition_zh` = 原始数据集的中文行；`synthetic_zh` = 为凑验证集人工补充的行 |

### role 三种取值的具体作用

- **`system`**：原始数据没有这一段，加工时按 `config.py` 的 `data.system_prompt` 统一补在最前面。作用是固定模型的助手身份和回答语言风格，且必须与推理端（`eval.py`、`chat.py`）使用的 system 提示词一致，否则训练与推理格式错位。
- **`user`**：由原始 `query` 字段转来。
- **`assistant`**：由原始 `response` 字段转来。**只有这一段（含结尾的 `<|im_end|>`）会计算损失**，system 与 user 段的 label 被置为 -100，不参与学习——这是 `common.encode_with_mask` 的 token 级掩码逻辑。

### `content` 里的身份占位符

原始数据用 `{{NAME}}`、`{{AUTHOR}}`（源数据还有拼写变体 `{{AUTHOER}}`）占位，加工时已按配置替换：

| 占位符 | 替换为 | 含义 |
|---|---|---|
| `{{NAME}}` | `小助手` | 模型自称 |
| `{{AUTHOR}}` / `{{AUTHOER}}` | `ModelScope` | 训练方 |

替换后文件中**不存在任何 `{{...}}` 残留**。改身份只需改 `config.py` 的 `data.identity` 并重新生成数据集。

## 三、train / val 的构成

| 文件 | 条数 | 来源 | `src` 取值 |
|---|---|---|---|
| `train.jsonl` | 57 | 原始 zh 58 条按 seed 42 洗牌，切走 1 条做初始验证集 | 全部 `self_cognition_zh` |
| `val.jsonl` | 8 | 原始 1 条 + 人工补充 7 条 | `self_cognition_zh` ×1，`synthetic_zh` ×7 |

**为什么验证集是 8 条而不是 1 条**：`val_ratio=0.02` 对 58 条只能切出 `max(1, int(58*0.02)) = 1` 条，1 条验证集的 loss 波动过大、无参考意义。因此在保留这 1 条的同时，人工补充了 7 条同风格的身份问答（问法覆盖称呼、是否人类、是否豆包、名字由来、谁给了你生命、与 ChatGPT 的区别、基于什么模型训练），并已校验与训练集 57 个问句**无重名**。这些补充样本用 `synthetic_zh` 标记，与原始数据区分开。

## 四、`test.jsonl`（评测集）

与 train/val 不同，它不是 `messages`，而是**题库**：一行一道题，评测引擎按 `type` 分组、按口径规则判分。

```json
{"id": "id-01", "type": "identity", "prompt": "你叫什么名字？", "note": "最基础的自称"}
```

| 节点 | 类型 | 含义 | 约束 |
|---|---|---|---|
| `id` | str | 题目编号，如 `id-01` / `at-03` / `dn-05` / `gen-12` | 全文件唯一，报告与采样结果都靠它对齐 |
| `type` | str | 题目类型 | 只取 `identity`（自身身份）/ `attribution`（归属）/ `denial`（否认他模）/ `general`（通用能力） |
| `prompt` | str | 发给模型的用户问题 | 非空；**不含** system 提示词与特殊标记，由评测时统一拼 |
| `note` | str | 这道题想测什么（人读用） | 不参与判分 |

分布：`identity` 6 / `attribution` 4 / `denial` 5 / `general` 15，共 30 条。

**来源**：`data/raw/eval_identity_v1/probes.jsonl` 的**原样复制**（sha256 前 16 位 `b8ba14a6f94ea8fc`）。`prepare` 只做契约校验（id 唯一、type 合法、prompt 非空）后照抄，**不洗牌、不过滤、不补 system**——它是外部题库，不是本数据集的样本，所以不参与 `val_ratio` 切分。

**为什么跟数据集放一起**：准备数据集时就把考试题定下来，避免训练完才发现没有配套的评测集。但注意它评的是「身份能力」这一口径，与 `qwen3-0.6b-base_v1` 里的 `test.jsonl` 是同一份内容（哈希相同），所以两个数据集训练出的模型分数可以直接比。

**只增不改**：改题等于换尺子，历史分数立刻不可比。要换题就新建 `data/raw/eval_identity_v2/` 与对应口径目录。

## 五、meta.json 每个字段的含义

`meta.json` 是这份数据集的**溯源清单**：回答"这份数据从哪来、经过什么处理、当时用的什么参数、文件有没有被改过"。

| 字段 | 含义 |
|---|---|
| `model_key` | 数据集的逻辑名（`self_cognition_zh`），用于区分不同数据集 |
| `version` | 版本号 `v1` |
| `created_at` / `updated_at` | 首次生成时间 / 最近一次修改时间（含时区） |
| `seed` | 洗牌与切分使用的随机种子，固定后同输入必得同输出 |
| `max_length` | 长度过滤阈值（512 token），超过即丢弃 |
| `val_ratio` | 初始切分比例 0.02，**只决定原始数据切出几条验证样本**（58 → 1 条），不含后补的合成样本 |
| `sources` | 原始数据来源数组：`name` 来源名、`path` 原始文件路径、`format` 解析格式 `query_response`、`selection` 筛选规则 `tag == 'zh'`、`raw_total` 原始总条数 108、`selected` 选中条数 58、`excluded_non_zh` 排除条数 50 |
| `supplement` | 人工补充说明：`type` 补充类型、`rows` 补充条数 7、`rules` 补充规则（风格、不重名、口径一致） |
| `filter` | 过滤统计：`dropped` 因超长丢弃的条数（0）、`kept_by_src` 各来源保留条数、`note` 处理说明（清洗+补 system+超长丢弃，不截断） |
| `language` | 语言统计：`tag_counts` 原始 `tag` 分布 `{zh:58, en:50}`、`zh_cjk_ratio_min/mean` 中文行汉字占比最小/均值、`zh_rows_below_0.5_ratio` 汉字占比低于 0.5 的行数（9，均为含英文专名的中文句） |
| `lengths` | 训练样本 token 长度分布：`min` / `mean` / `max` |
| `identity` | 占位符替换用的身份设定：`name` = 小助手、`author` = ModelScope |
| `rows` | 最终行数：`train` 57、`val` 8、`test` 30 |
| `test` | 评测集溯源：`source` 源文件路径、`rows` 条数 30、`by_type` 按类型分布、`sha256` 文件哈希；为 `null` 表示生成时未配置 `data.test_set` |
| `val_composition` | 验证集构成：`from_source` 来自原始数据 1 条、`synthetic` 人工补充 7 条、`synthetic_src` 补充样本的来源标记、`note` 说明 |
| `sha256` | `train.jsonl` / `val.jsonl` / `test.jsonl` 三个文件的 SHA-256 哈希，用于校验文件是否被改动或损坏 |
| `config` | 生成时的**完整生效配置快照**（model / data / lora / optim / runtime / eval 全部参数），用于精确复现 |

校验文件有没有变过：

```powershell
.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'scripts'); import common; print(common.sha256_file('data/datasets/self_cognition_zh_v1/train.jsonl'))"
```

比对输出与 `meta.json` 里 `sha256.train` 是否一致即可。

## 六、怎么用这份数据集训练

目录名不含模型 key（不是 `<model.key>_v<N>` 形式），所以 `latest_dataset_dir()` **不会**把它当主数据集自动选中。训练前把 `config.py` 的 `runtime.dataset_dir` 写成这个路径，然后直接跑脚本：

```powershell
# config.py:  "runtime": { "dataset_dir": "data/datasets/self_cognition_zh_v1" }
.venv\Scripts\python.exe scripts\train.py
```

训练时这份数据被这样消费：

1. `SFTDataset` 逐行读 jsonl，用 `common.render` 把 `messages` 拼成 ChatML：
   `<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n...<|im_end|>\n`
2. `encode_with_mask` 编码并打掩码：只监督 assistant 段（含结尾 `<|im_end|>`），其余置 -100；
3. 超过 `max_length=512` 的样本直接丢弃（本数据集全部通过）；
4. `src` 字段被训练代码忽略，仅用于人工溯源与统计。

## 七、使用注意

- **范围窄**：只覆盖身份认知（我是谁、谁训练我、与其他模型的区别），不能代表模型的通用问答能力，不要用它的 val_loss 判断整体效果。
- **验证集含合成样本**：8 条中 7 条是人工构造，`val_loss` 只能反映"是否学会这套身份口径"，不能当作泛化能力指标。
- **原始数据 108 条不分 split**：本数据集是加工产物，原始文件应保持只读，不要回改。
- **`test.jsonl` 训练不读**：只有 `evaluation/score_eval.py` 读取它；`SFTDataset` 只读 train/val，不会把它混进训练。
- **重新生成不会覆盖**：再次生成需换目录名或版本号，历史数据集只增不改。
