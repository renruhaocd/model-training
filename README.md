# Qwen3-0.6B-Base 本地中文对话微调（通用加工管线）

在**纯 CPU**（无 GPU）环境下，用 LoRA 把 `Qwen3-0.6B-Base` 微调成能简单对话的中文助手。
项目重构为**解耦的三阶段管线**：`prepare`（加工数据）→ `train`（训练）→ `eval`（评估），
各阶段可独立运行、组合、测试；所有参数集中在唯一配置文件 `config.py`。

## 环境概况

| 项 | 值 |
|---|---|
| CPU | Intel i5-12450H（8 核 12 线程），**无 NVIDIA GPU** |
| 内存 | 16 GB |
| Python | 3.12.4（venv：`.venv`） |
| torch | 2.16.0+cpu |
| transformers / peft | 5.27.1 / 0.22.0 |
| 基座模型 | `models/Qwen3-0.6B-Base`（junction → `D:\个人文件\models\Qwen3-0.6b-Base`） |

实测吞吐：全参微调 ~13 tokens/s，**LoRA ~28–47 tokens/s**，因此采用 LoRA。

## 目录结构

```
模型训练/
├── config.py                # 唯一配置文件（模块级一个 CONFIG 字典，带注释）
├── models/
│   └── Qwen3-0.6B-Base/     # 基座模型（只读，junction 指向外部权重）
├── data/
│   ├── raw/                 # 原始下载数据（只读，永不修改）
│   │   ├── qwen3_distill_110k/  smoltalk_zh/  self_cognition/
│   │   └── eval_identity_v1/    # 评测集母本 probes.jsonl（30 条探针，只增不改）
│   └── datasets/            # 加工产物，按 <模型key>_v<N> 版本化（只增不改）
│       └── qwen3-0.6b-base_v1/{train.jsonl, val.jsonl, test.jsonl, meta.json}
├── output/                  # 训练产物，按 run_id（时间戳）隔离
│   └── <YYYYmmdd-HHMMSS>/{adapter/, metrics.json, metrics.jsonl, config.snapshot.json, run.log, eval/}
├── scripts/
│   ├── common.py            # 公共组件（配置/路径/ChatML/掩码/数据组件/日志，唯一实现）
│   ├── prepare.py  train.py  eval.py   # 三个阶段，各自有入口，可直接 python 执行
│   └── chat.py              # 交互对话工具（非管线阶段）
├── evaluation/              # 独立评测模块（引擎一份 + 口径库，对管线单向依赖）
│   ├── README.md            # 引擎说明：口径字段、命令、产物、如何新增口径
│   ├── score_eval.py        # 评测引擎：读口径 → 取数据集 test.jsonl → 采样 → 判分
│   └── profiles/            # 口径库，一个目录一套尺子（权重 + 阈值 + 方案）
│       └── identity_v1/     # 身份自我认知口径
│           ├── profile.py   # 权重/阈值/红线/等级线（改规则只改这里）
│           └── README.md    # 该口径的方案：维度/权重/判定规则/红线/成本
└── tests/                   # 单元 + 集成 + e2e + lint 测试（pytest）
```

**目录边界**：`models/` 只读输入；`data/raw` 只读、`data/datasets` 只增不改；
`output/` 按 run 隔离；`scripts/` 与 `evaluation/` 纯代码（禁止绝对路径与裸 token id，有 lint 测试守护）。
**数据集三件套**：`train.jsonl`（训练）/ `val.jsonl`（训练时监控）/ `test.jsonl`（评测用题库，训练不读），
`prepare` 一次产出全部三件；题库由 `config.py` 的 `data.test_set` 指定。

## 快速开始

```bash
# 0. 依赖（已装好可跳过）
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install "transformers>=4.51.0" accelerate peft datasets pytest

# 1. 加工数据集（自动递增版本 v1, v2, ...；产出 train + val + test + meta）
.venv/Scripts/python.exe scripts/prepare.py

# 2. 训练（默认取最新数据集；产物落到 output/<时间戳>/）
.venv/Scripts/python.exe scripts/train.py

# 3. 评估该 run（val_loss + 生成样例，默认取最新 run）
.venv/Scripts/python.exe scripts/eval.py

# 4. 对话
.venv/Scripts/python.exe scripts/chat.py --test          # 跑样例
.venv/Scripts/python.exe scripts/chat.py --test --multi-turn
.venv/Scripts/python.exe scripts/chat.py                 # 交互模式
# 换基座 / 换适配器：改 scripts/chat.py 顶部的 BASE_MODEL、ADAPTER 两个变量（留空 = 自动）

# 5. 百分制评价（口径默认 eval.profile=identity_v1，规则见 evaluation/README.md）
.venv/Scripts/python.exe evaluation/score_eval.py                 # 生成 + 判分，general 进终端打分
.venv/Scripts/python.exe evaluation/score_eval.py --profile identity_v1   # 显式指定口径
.venv/Scripts/python.exe evaluation/score_eval.py --light         # 轻量模式：跳过人工项
.venv/Scripts/python.exe evaluation/score_eval.py --score-only    # 复用已有采样，秒级重算
```

训练目标变化时不要改已有口径，在 `evaluation/profiles/` 下新建 `<用途>_v1`（详见 `evaluation/README.md` 第四节）。

## 配置

所有参数在项目根的 `config.py`，**没有命令行覆盖**：要改参数就改文件，改完直接跑对应脚本。

```
代码默认值(scripts/common.py DEFAULTS)  <  config.py 的 CONFIG
```

文件是 **Python 模块**：模块级只放一个字典 `CONFIG`，注释用 `#`，值还能写表达式（`4 * 1024`）。引擎（`common.load_config_object`）执行该文件并取 `CONFIG`，所以不需要额外的格式转换，编辑器也不会因注释标红；语法错误会报出具体行号。启动时统一校验（类型/范围/路径），非法配置一次性报出全部错误。

文件内的注释是白话说明（面向"这条管什么"），下表是精确定义（面向"技术上是什么"），两处信息对应同一份配置。

**`model`**

| 字段 | 含义 |
|---|---|
| `path` | 基座模型目录（相对项目根） |
| `key` | 模型逻辑名，数据集目录命名为 `<key>_v<N>` |

**`data`**

| 字段 | 含义 |
|---|---|
| `sources` | 数据源数组，按顺序加载。每项：`name`（写入样本 `src` 字段，溯源用）、`path`、`format`、`take`（该源采样条数上限）、`files`（可选，parquet 分片读取顺序） |
| `sources[].format` | `messages` = 标准 jsonl 对话；`smoltalk_parquet` = parquet 的 `conversations` 列；`query_response` = 问答对（替换占位符） |
| `system_prompt` | 统一插入的 system 提示词，须与推理端一致 |
| `identity.name` / `identity.author` | `query_response` 源的占位符替换值（`{{NAME}}` 自称、`{{AUTHOR}}`/`{{AUTHOER}}` 训练方） |
| `max_length` | 样本 token 上限，超长**丢弃**而非截断（截断会教模型不停止） |
| `val_ratio` | 验证集比例，至少保证 1 条 |
| `test_set` | 评测集母本路径；`prepare` 时原样复制成数据集里的 `test.jsonl`，`null` 则不产出 |
| `seed` | 洗牌/切分随机种子 |
| `datasets_dir` / `version` | 仅在 DEFAULTS 中：输出根目录；版本号 `null` = 自动递增 `v1,v2,...` |

**`lora`**

| 字段 | 含义 |
|---|---|
| `r` / `alpha` / `dropout` | 低秩秩、缩放系数（实际缩放 = `alpha/r`）、旁路 dropout |
| `target_modules` | 仅在 DEFAULTS 中：覆盖 q/k/v/o + gate/up/down 七个投影层 |

**`optim`**

| 字段 | 含义 |
|---|---|
| `lr` | 学习率（LoRA 常用 1e-4，全参微调需 1e-5） |
| `epochs` | 训练轮数 |
| `batch_size` / `grad_accum` | 每步样本数与梯度累积，等效 batch = `batch_size × grad_accum` |
| `warmup_ratio` | 前若干比例步线性升温 |
| `weight_decay` / `clip_grad` | AdamW 权重衰减、梯度裁剪范数上限 |
| `betas` | 仅在 DEFAULTS 中：AdamW 动量参数 |

**`runtime`**

| 字段 | 含义 |
|---|---|
| `max_samples` | 训练样本上限，`0` = 全部；CPU 上控制耗时的主要手段 |
| `threads` | torch CPU 线程数 |
| `save_steps` | 每 N 个优化器步存 checkpoint，`0` = 仅结束时保存 |
| `log_every` | 每 N 步打印一次 loss/lr/ETA |
| `dataset_dir` / `run_dir` | `null` = 自动解析最新数据集 / 最新 run；填路径则强制指定 |
| `resume_from` | 已有 adapter 目录，用于续训；空字符串 = 从基座新训 |
| `output_dir` | 仅在 DEFAULTS 中：run 产物根目录 |

**`eval`**

| 字段 | 含义 |
|---|---|
| `batch_size` | 验证集前向 batch |
| `max_new_tokens` / `temperature` / `top_p` / `repetition_penalty` | 生成口径，会随采样一起写进 `baseline.json` |
| `profile` | 评测口径目录名（`evaluation/profiles/<name>`） |
| `probe_seeds` | 每条探针的采样种子，个数即采样次数（判定取多数） |
| `sample_prompts` | 仅在 DEFAULTS 中：`eval.py` 与 `chat.py --test` 的示例提示词 |

```bash
# 小规模冒烟（约几分钟）：改 config.py 的 runtime.max_samples / optim.epochs，然后
.venv/Scripts/python.exe scripts/train.py

# 指定数据集 / 续训：改 config.py 的 runtime.dataset_dir / runtime.resume_from，然后
.venv/Scripts/python.exe scripts/train.py
```

文件里的六段是按"东西属于哪一块"分的：`model`（模型路径/key）、`data`（数据源/提示词/长度/切分/评测集）、
`lora`、`optim`（优化）、`runtime`（样本上限/线程/日志/指定数据集）、`eval`（验证与生成/评测口径）。

按"它影响什么"分则是四类，遇到问题按这张表找参数：

| 类别 | 影响什么 | 参数 |
|---|---|---|
| 训练效果 | 模型学得好不好 | `optim.lr` `optim.epochs` `optim.warmup_ratio` `optim.weight_decay` `optim.clip_grad` `lora.r` `lora.alpha` `lora.dropout` `lora.target_modules` `data.max_length` `data.system_prompt` `data.identity` `data.sources`（内容与配比） |
| 时间与内存 | 跑多久、占多少内存 | `runtime.max_samples` `runtime.threads` `runtime.save_steps` `optim.batch_size` `optim.grad_accum` `eval.batch_size` `data.max_length` |
| 管线编排 | 用哪份数据、从哪接着练、产物去哪 | `model.path` `model.key` `data.sources[].path/format/files` `data.test_set` `data.val_ratio` `data.seed` `data.datasets_dir` `runtime.dataset_dir` `runtime.run_dir` `runtime.resume_from` `runtime.output_dir` |
| 评测口径 | 只影响分数，不改变模型 | `eval.profile` `eval.probe_seeds` `eval.temperature` `eval.top_p` `eval.repetition_penalty` `eval.max_new_tokens` |

三个参数同时属于两类，动之前要意识到：

- `data.max_length`：放宽 → 少丢样本（效果）但也更慢更吃内存（资源）；
- `optim.batch_size`：主要吃内存（资源），但小数据下调大等于步数变少（间接影响效果）；
- `runtime.max_samples`：砍样本省时间（资源），但砍多了就是训练不足（效果）。

常见症状对应的调整方向：

| 症状 | 先动这些 |
|---|---|
| 分数低、身份话术学不会 | `optim.epochs` ↑、`optim.lr` ↑；先确认 `data.system_prompt` 与 `data.identity` 没写错 |
| 分数涨了，换个问法就露馅（背答案） | `optim.epochs` ↓、`lora.r` ↓、`lora.dropout` ↑；看 `val_loss` 是否开始回升 |
| loss 变 NaN 或剧烈震荡 | `optim.lr` ↓、`optim.clip_grad` ↓、`optim.warmup_ratio` ↑ |
| 训练太慢 | `runtime.max_samples` ↓、`runtime.threads` ↑、`optim.batch_size` ↑ |
| 内存不够 | `optim.batch_size` ↓ 同时 `optim.grad_accum` ↑（保持等效 batch 不变）、`data.max_length` ↓ |
| 想接着上次的成果练 | `runtime.resume_from` 填旧 adapter、`runtime.dataset_dir` 换新数据集；注意 `lora` 段会整段失效 |
| 模型没重训，分数却变了 | 检查 `eval.profile`、`data.test_set`、`eval.probe_seeds` 有没有被动过 |

标准顺序是 `prepare → train → eval → score_eval`；四个脚本各自独立，没有统一入口，也不会互相调用——它们通过磁盘产物对接（新数据集目录、新 run 目录），所以你可以只重跑其中一步。

## 数据来源（raw 已就绪，管线从加工开始）

| 数据集 | 来源 | 规模 | 格式 | 许可证 |
|---|---|---|---|---|
| `swift/Chinese-Qwen3-235B-2507-Distill-data-110k-SFT` | ModelScope | 110,000 | jsonl `messages` | Apache-2.0 |
| `opencsg/smoltalk-chinese`（everyday/role-playing/information-seeking） | HF 镜像 | 47,070 | parquet `conversations` | Apache-2.0 + OpenCSG 社区协议 |
| `swift/self-cognition` | ModelScope | 108 | jsonl `query`/`response` | Apache-2.0 |

如需重新下载原始数据到 `data/raw/`：

```bash
modelscope download --dataset swift/Chinese-Qwen3-235B-2507-Distill-data-110k-SFT --local_dir data/raw/qwen3_distill_110k
modelscope download --dataset swift/self-cognition --local_dir data/raw/self_cognition
HF_ENDPOINT=https://hf-mirror.com python -c "
from huggingface_hub import hf_hub_download
for f in ['everyday.parquet','role-playing.parquet','information-seeking.parquet']:
    hf_hub_download('opencsg/smoltalk-chinese', f, repo_type='dataset', local_dir='data/raw/smoltalk_zh')"
```

## 关键实现细节

1. **显式 ChatML（唯一实现 `common.render`）**：不用模型自带 thinking 模板（会插空 think 块，
   0.6B 无推理能力）。训练与推理格式严格一致；保存的 tokenizer 模板也同步替换。
2. **token 级掩码扫描（`common.encode_with_mask`）**：在 token 序列里定位每轮
   `<|im_start|>assistant\n` 并标注到 `<|im_end|>` 为止，多轮对话逐轮精确监督
   （修复了旧版「偏移累加」在多轮上的错位 bug）。特殊 token id 运行时从 tokenizer 动态解析，无硬编码。
3. **eos = `<|im_end|>`**：保存时自动改写 `generation_config`，否则模型不会停止。
4. **超长丢弃而非截断**：截断会教模型「话说一半就停」。默认过滤 `> 512 tokens`。
5. **长度分桶组 batch（`LengthGroupedSampler`）**：减少 padding 浪费，CPU 关键加速。
6. **版本化 + 溯源**：每次 prepare 新建 `<key>_v<N>` 目录，`meta.json` 记录来源/采样/过滤统计/
   种子/完整配置/产物哈希；run 目录存 `config.snapshot.json`，可复现。
7. **训练过程留痕（`metrics.jsonl` + `metrics.json`）**：每个优化器步追加一行到
   `metrics.jsonl`（写完即 flush，训练中断也有已跑完的步），每轮末在验证集上算一次
   `val_loss`。字段含义：

   | 文件 | 字段 | 含义 |
   |---|---|---|
   | metrics.jsonl | `step` | 第几个优化器步（从 1 开始，累积满 `grad_accum` 才 +1） |
   | metrics.jsonl | `epoch` | 该步属于第几轮 |
   | metrics.jsonl | `loss` | **本步**（本累积窗口内）的平均 loss，就是日志里每步打印的值 |
   | metrics.jsonl | `loss_win` | 自上次打印日志以来的平均（约 `log_every` 步），就是 `run.log` 里打印的那个 loss |
   | metrics.jsonl | `lr` | 本步实际学习率（warmup + 余弦退火后的值） |
   | metrics.jsonl | `elapsed_s` | 从开训到本步的累计秒数 |
   | metrics.jsonl | `tok_per_s` | 本步吞吐（本窗口 token 数 / 本步耗时） |
   | metrics.json | `val_loss` | 最后一轮的验证 loss（与 `val_loss_by_epoch` 末项一致） |
   | metrics.json | `val_loss_by_epoch` | 每轮末的验证 loss 列表，用于看是否开始过拟合 |
   | metrics.json | `steps_planned` / `steps_done` | 计划步数（估算，供调度器用）/ 实际跑完的步数 |
   | metrics.json | `params_trainable` / `params_total` | 可训练参数 / 总参数，对应日志的 `trainable%` |
   | metrics.json | `resumed_from` | 本次是否为续训；从基座新训为 `null`，续训则是起点适配器路径 |

## 测试

```bash
.venv/Scripts/python.exe -m pytest tests -q
```

覆盖：ChatML 渲染与多轮掩码对齐、配置优先级与校验、prepare 版本递增/不覆盖/过滤/身份替换、
collate/采样器可复现、防硬编码 lint、训练留痕（`metrics.jsonl` 行数 == `steps_done`、
`val_loss` 与 `val_loss_by_epoch` 末项一致、参数量与续训血缘），以及**微型模型 e2e 全链路**
（秒级，不依赖真实权重）。
重构前后行为一致性已验证：prepare 产物字节一致；同配置训练 val_loss 差值为 0。

## 合并 LoRA 权重（可选）

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = "models/Qwen3-0.6B-Base"
m = AutoModelForCausalLM.from_pretrained(base, torch_dtype="auto")
m = PeftModel.from_pretrained(m, "output/<run>/adapter")
m.merge_and_unload().save_pretrained("output/merged")
AutoTokenizer.from_pretrained(base).save_pretrained("output/merged")
```

## 注意事项

- **许可证**：主语料与自我认知为 Apache-2.0；`opencsg/smoltalk-chinese` 附 OpenCSG 社区协议，
  **商用需邮件 lorraineg@opencsg.com 取得许可**。
- 本机直连 `huggingface.co` 超时，下载需 `HF_ENDPOINT=https://hf-mirror.com`。
- 回滚：重构前基线已打 git tag `pre-refactor`（`git checkout pre-refactor` 可恢复旧脚本）。