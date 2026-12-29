# Qwen3-0.6B-Base 本地中文对话微调（通用加工管线）

在**纯 CPU**（无 GPU）环境下，用 LoRA 把 `Qwen3-0.6B-Base` 微调成能简单对话的中文助手。
项目重构为**解耦的三阶段管线**：`prepare`（加工数据）→ `train`（训练）→ `eval`（评估），
各阶段可独立运行、组合、测试；所有参数集中在唯一配置文件 `config.yaml`。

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
├── config.yaml              # 唯一配置文件（所有参数，带注释）
├── models/
│   └── Qwen3-0.6B-Base/     # 基座模型（只读，junction 指向外部权重）
├── data/
│   ├── raw/                 # 原始下载数据（只读，永不修改）
│   │   ├── qwen3_distill_110k/  smoltalk_zh/  self_cognition/
│   └── datasets/            # 加工产物，按 <模型key>_v<N> 版本化（只增不改）
│       └── qwen3-0.6b-base_v1/{train.jsonl, val.jsonl, meta.json}
├── output/                  # 训练产物，按 run_id（时间戳）隔离
│   └── <YYYYmmdd-HHMMSS>/{adapter/, metrics.json, config.snapshot.yaml, run.log, samples.jsonl}
├── scripts/
│   ├── run.py               # 统一入口 --stage prepare|train|eval|all
│   ├── common.py            # 公共组件（配置/路径/ChatML/掩码/数据组件/日志，唯一实现）
│   ├── prepare.py  train.py  eval.py   # 三个原子阶段
│   └── chat.py              # 交互对话工具（非管线阶段）
└── tests/                   # 单元 + 集成 + e2e + lint 测试（pytest）
```

**目录边界**：`models/` 只读输入；`data/raw` 只读、`data/datasets` 只增不改；
`output/` 按 run 隔离；`scripts/` 纯代码（禁止绝对路径与裸 token id，有 lint 测试守护）。

## 快速开始

```bash
# 0. 依赖（已装好可跳过）
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install "transformers>=4.51.0" accelerate peft datasets pyyaml pytest

# 1. 加工数据集（自动递增版本 v1, v2, ...；必产出 train + val + meta）
.venv/Scripts/python.exe scripts/run.py --stage prepare

# 2. 训练（默认取最新数据集；产物落到 output/<时间戳>/）
.venv/Scripts/python.exe scripts/run.py --stage train

# 3. 评估（默认取最新 run：val_loss + 生成样例）
.venv/Scripts/python.exe scripts/run.py --stage eval

# 全链路一条命令
.venv/Scripts/python.exe scripts/run.py --stage all

# 4. 对话
.venv/Scripts/python.exe scripts/chat.py --test          # 跑样例
.venv/Scripts/python.exe scripts/chat.py --test --multi-turn
.venv/Scripts/python.exe scripts/chat.py                 # 交互模式
```

## 配置与覆盖

所有参数在 `config.yaml`（每项带注释）。覆盖优先级（低→高）：

```
代码默认值(scripts/common.py DEFAULTS)  <  config.yaml  <  CLI --set
```

快速实验**不改文件**，用 `--set 点号路径=值`（可多次）：

```bash
# 小规模冒烟（约几分钟）
.venv/Scripts/python.exe scripts/run.py --stage train \
  --set runtime.max_samples=24 --set optim.epochs=1 \
  --set optim.batch_size=2 --set optim.grad_accum=2 --set data.max_length=384

# 指定数据集版本 / 指定 run / 续训
.venv/Scripts/python.exe scripts/run.py --stage prepare --set data.version=v3
.venv/Scripts/python.exe scripts/run.py --stage train --set runtime.dataset_dir=data/datasets/qwen3-0.6b-base_v1
.venv/Scripts/python.exe scripts/run.py --stage train --set runtime.resume_from=output/<run>/adapter
```

参数分六类：`model`（模型路径/key）、`data`（数据源/提示词/长度/切分）、`lora`、
`optim`（优化）、`runtime`（样本上限/线程/日志）、`eval`（验证与生成）。
启动时统一校验（类型/范围/路径），非法配置一次性报出全部错误。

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
   种子/完整配置/产物哈希；run 目录存 `config.snapshot.yaml`，可复现。

## 测试

```bash
.venv/Scripts/python.exe -m pytest tests -q
```

覆盖：ChatML 渲染与多轮掩码对齐、配置优先级与校验、prepare 版本递增/不覆盖/过滤/身份替换、
collate/采样器可复现、防硬编码 lint、以及**微型模型 e2e 全链路**（秒级，不依赖真实权重）。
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