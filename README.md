# Qwen3-0.6B-Base 本地中文对话微调

在**纯 CPU**（无 GPU）环境下，用 LoRA 把 `Qwen3-0.6B-Base` 微调成能简单对话的中文助手。

## 环境概况

| 项 | 值 |
|---|---|
| CPU | Intel i5-12450H（8 核 12 线程），**无 NVIDIA GPU** |
| 内存 | 16 GB |
| Python | 3.12.4（venv：`.venv`） |
| torch | 2.16.0+cpu |
| transformers / peft / trl | 5.27.1 / 0.22.0 / 1.20.0 |
| 模型路径 | `D:\个人文件\models\Qwen3-0.6b-Base` |
| 镜像 | HF 直连超时 → `HF_ENDPOINT=https://hf-mirror.com`；ModelScope 可直连 |

实测吞吐：全参微调 ~13 tokens/s，**LoRA ~28–47 tokens/s**（取决于序列长度），因此采用 LoRA。

## 文件结构

```
模型训练/
├── prepare_data.py      # 下载/合并/清洗数据集 -> sft_train.jsonl / sft_val.jsonl
├── train_sft.py         # LoRA SFT 训练脚本
├── chat.py              # 推理：交互模式 / --test / --multi_turn
├── data/
│   ├── qwen3_distill_110k/   # ModelScope 下载的原始蒸馏数据
│   ├── smoltalk_zh/          # hf-mirror 下载的多轮对话分片
│   ├── self_cognition/       # ModelScope 自我认知数据
│   ├── sft_train.jsonl       # 训练集
│   └── sft_val.jsonl         # 验证集
└── output/qwen3-0.6b-chat/   # 训练产物（LoRA 权重）
```

## 数据来源

全部为**国内可直连**的社区数据集，无需 HF token。

| 数据集 | 来源 | 规模 | 格式 | 许可证 | 用途 |
|---|---|---|---|---|---|
| `swift/Chinese-Qwen3-235B-2507-Distill-data-110k-SFT` | ModelScope | 110,000 | jsonl `messages` | Apache-2.0 | 主语料。Qwen3-235B-Instruct-2507 蒸馏，风格与 Qwen3 家族一致 |
| `opencsg/smoltalk-chinese`（everyday / role-playing / information-seeking） | HF 镜像 | 47,070 | parquet `conversations` | Apache-2.0 + OpenCSG 社区协议 | 多轮日常对话。作者的 AlignBench 对比中中文得分最高（3.00 vs Magpie 2.49） |
| `swift/self-cognition` | ModelScope | 108 | jsonl `query`/`response` | Apache-2.0 | 身份认知，`{{NAME}}`/`{{AUTHOR}}` 占位符替换 |

### 下载命令

```bash
modelscope download --dataset swift/Chinese-Qwen3-235B-2507-Distill-data-110k-SFT \
  --local_dir data/qwen3_distill_110k
modelscope download --dataset swift/self-cognition --local_dir data/self_cognition

# HF 数据需走镜像
HF_ENDPOINT=https://hf-mirror.com python -c "
from huggingface_hub import hf_hub_download
for f in ['everyday.parquet','role-playing.parquet','information-seeking.parquet']:
    hf_hub_download('opencsg/smoltalk-chinese', f, repo_type='dataset', local_dir='data/smoltalk_zh')
"
```

## 关键实现细节

### 1. 显式 ChatML，不使用 Qwen3 的 thinking 模板

模型自带的 `chat_template` 会插入 `<think>\n\n</think>\n\n`，但 0.6B 没有推理能力，
会白白消耗 token 且容易让模型输出空 think 段。训练与推理统一改用显式 ChatML：

```
<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n...<|im_end|>\n
```

### 2. loss 掩码用 token 级扫描定位

初版用「prompt 长度 + 累计偏移」计算 assistant 段位置，**在多轮对话上会错位**
（第一轮的 assistant 回答被标到了后面的位置上）。现改为在 token 序列中扫描
`<|im_start|>assistant\n`（151644, 77091, 198）并标注到 `<|im_end|>`（151645）为止，
每轮 assistant 回答都精确监督。

### 3. eos token 必须是 `<|im_end|>`

基座的 `generation_config.json` 里 `eos_token_id = 151643`（`<|endoftext|>`），
但对话模型结束于 `<|im_end|>`（151645）。训练脚本保存时会自动改写。

### 4. 超长样本丢弃而非截断

截断会导致 assistant 回答没有结尾，模型学不会停止。默认过滤 `> 512 tokens` 的样本。

### 5. 长度分桶组 batch

`LengthGroupedSampler` 把长度相近的样本放进同一 batch，减少 padding 浪费，
在 CPU 上这是最有效的加速手段之一。

## 快速开始

```bash
# 1. 安装依赖
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install "transformers>=4.51.0" accelerate peft trl datasets "modelscope[dataset]" addict

# 2. 构建数据集
.venv/Scripts/python.exe prepare_data.py

# 3. 训练
.venv/Scripts/python.exe train_sft.py \
  --data data/sft_train.jsonl --val_data data/sft_val.jsonl \
  --out output/qwen3-0.6b-chat \
  --max_samples 800 --epochs 2 --batch_size 4 --grad_accum 4 \
  --max_length 512 --lr 1e-4

# 4. 推理
.venv/Scripts/python.exe chat.py --test
.venv/Scripts/python.exe chat.py --multi_turn
.venv/Scripts/python.exe chat.py            # 交互模式
```

## 训练参数说明

| 参数 | 默认 | 说明 |
|---|---|---|
| `--max_samples` | 0（全部） | 限制训练条数。CPU 上控制耗时的主要手段 |
| `--epochs` | 2.0 | 小数据集上 2–3 轮即可，过多会过拟合 |
| `--batch_size` | 4 | 内存充足可加到 8 |
| `--grad_accum` | 4 | 等效 batch = 16 |
| `--max_length` | 512 | 超过则丢弃样本 |
| `--lr` | 1e-4 | LoRA 常用 1e-4；全参微调需降到 1e-5 |
| `--lora_r` / `--lora_alpha` | 16 / 32 | 作用于 q/k/v/o/gate/up/down 全部投影 |
| `--resume_from` | — | 从已有 LoRA 权重继续训练 |

## 合并 LoRA 权重（可选）

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = r"D:\个人文件\models\Qwen3-0.6b-Base"
m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32)
m = PeftModel.from_pretrained(m, "output/qwen3-0.6b-chat")
merged = m.merge_and_unload()
merged.save_pretrained("output/qwen3-0.6b-chat-merged")
tok = AutoTokenizer.from_pretrained(base)
tok.save_pretrained("output/qwen3-0.6b-chat-merged")
```

## 注意事项

- **许可证**：主语料与自我认知数据为 Apache-2.0；`opencsg/smoltalk-chinese` 附 OpenCSG
  社区协议，**商用需邮件联系 lorraineg@opencsg.com 取得许可**。
- **不要引入** `BAAI/Infinity-Instruct`（HF 上 gated 需 token + CC-BY-SA 传染性协议）、
  OpenHermes / smoltalk / ultrachat / tulu-3（纯英文）、firefly（任务型非对话型）。
- 本机直连 `huggingface.co` 会超时，务必设置 `HF_ENDPOINT=https://hf-mirror.com`；
  Git 操作需 `-c http.sslBackend=openssl`（沙箱内 schannel 不可用）。
