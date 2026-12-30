# -*- coding: utf-8 -*-
"""
整条流水线的唯一设置面板。改这里就等于改所有脚本的行为，改完存盘、直接跑脚本即可。

参数按"它影响什么"分四类，遇到问题时按类别找，别乱动：

  【改效果】决定模型学得好不好
      optim.lr / optim.epochs / optim.warmup_ratio / optim.weight_decay / optim.clip_grad
      lora.r / lora.alpha / lora.dropout
      data.max_length / data.system_prompt / data.identity / data.sources
      症状：分数低、学不会、学歪了、练到一半崩了

  【改速度】只决定跑多久、占多少内存，不改变学出来的效果（除非动得太狠）
      runtime.max_samples / runtime.threads / runtime.save_steps
      optim.batch_size / optim.grad_accum / eval.batch_size
      症状：跑得太久、内存不够

  【改流程】决定用哪份数据、从哪接着练、产物放哪
      model.path / model.key / data.sources 里的 path·format·files
      data.test_set / data.val_ratio / data.seed / data.datasets_dir
      runtime.dataset_dir / runtime.resume_from / runtime.output_dir
      症状：想换数据集、想接着上次练、产物找不到了

  【只改分数】评测时的生成方式，只影响打出来的分，不改变模型本身
      eval.profile / eval.probe_seeds / eval.temperature / eval.top_p
      eval.repetition_penalty / eval.max_new_tokens
      症状：模型没重训，分数却变了 —— 先查这一组

最常改的三处：
  1. runtime.dataset_dir —— 这次用哪份训练数据（空着 = 自动用最新生成的那份）
  2. optim.epochs / optim.lr —— 同一套题练几遍、每次改多大（练不够就调大 epochs）
  3. runtime.resume_from —— 接着上次的成果继续练，还是从模型本体重新开始

其他参数一般不用动。每条后面都写了它管什么，用大白话。
路径都相对项目文件夹，写成 "data/xxx" 这样就行。
"""
CONFIG = {
    "model": {
        "path": "models/Qwen3-0.6B-Base",   # 模型本体放哪。换掉它就是换了一个"底子"，以前练出的成果不能直接搬过来用
        "key": "qwen3-0.6b-base",           # 模型的短名。自动生成的数据集文件夹会叫 <短名>_v1、<短名>_v2…
    },

    "data": {
        # 教材从哪来：按顺序读下面几个来源，每个来源用 take 限定最多取多少条。
        # format 说明教材长什么样，决定用哪种读法打开。
        # 加工好的教材放 data/datasets，文件夹自动编号 v1、v2…；想指定编号就加 "version": "v3"
        "sources": [
            {
                "name": "distill",              # 给这份教材起个名，会写进每条样本里，方便日后追查"这条是哪来的"
                "path": "data/raw/qwen3_distill_110k/qwen3_235b_2507_distill_110k.jsonl",
                "format": "messages",           # 一问一答的标准格式，每条已经是完整对话，jsonl
                "take": 4000,                   # 这份最多取 4000 条（控制训练时长）
            },
            {
                "name": "smoltalk",
                "path": "data/raw/smoltalk_zh",  # 一个文件夹，里面是切成好几片的表格文件
                "format": "smoltalk_parquet",   # 表格文件里"对话"那一列，parquet
                "take": 4000,                   # 几片加起来最多取 4000 条，取满就停
                "files": [                      # 先读哪几片、按什么顺序读（顺序写死，每次结果才一样）
                    "everyday.parquet",
                    "role-playing.parquet",
                    "information-seeking.parquet",
                ],
            },
            {
                "name": "self_cognition",
                "path": "data/raw/self_cognition/self_cognition.jsonl",
                "format": "query_response",     # 只有"问题"和"答案"两列的问答对，jsonl
                "take": 108,
            },
        ],
        "system_prompt": "你是一个乐于助人的中文助手，请用简洁自然的中文回答用户的问题。",
                                                # 每道题前面都先垫这一句，告诉它"你是谁、该用什么语气"。这句必须和考试、聊天时用的一致，否则它会觉得题目变了样
        "identity": {                           # 上面问答对里的占位符（{NAME} 之类）替换成什么
            "name": "小助手",                    # 希望它自称的名字
            "author": "ModelScope",             # 希望它说自己是哪家做的
        },
        "max_length": 512,                      # 一道题最多允许多长。超出的整条扔掉，不切一半，切一半会让它学会"话说一半就停"
        "val_ratio": 0.02,                      # 留多少当随堂小测（看有没有死记硬背），至少保证 1 条
        "test_set": "data/raw/eval_identity_v1/probes.jsonl",
                                                # 期末题库。准备数据时会原样复制一份进训练集文件夹，保证以后每次考的都是同一套题；留空（None）就不复制
        "seed": 42,                             # 抽题洗牌用的随机种子。固定一个数，每次重跑得到同样的划分
    },

    "lora": {
        "r": 8,                                # "便签纸"的厚度：越大能记住的越多，练起来也越慢。
                                                # 6 亿参数的小模型 8~32 就够
        "alpha": 16,                            # 修正力度系数，习惯设成 r 的 2 倍（这里 16×2）
        "dropout": 0.05,                        # 练习时随机"遮住"一小部分，防止死记硬背（0.05 = 遮 5%）
        # 便签贴在哪些部位：注意力层四个投影 + 前馈层三个投影，现在全贴（七个名字在 scripts/common.py 的默认值里，不用在这里写）
    },

    "optim": {
        "lr": 1.0e-4,                           # 每次修正的幅度。太大容易把原来会的改坏，太小练不动。微调常用 0.0001（也就是 1e-4）
        "epochs": 4,                            # 同一套题反复练几遍。数据少就多练几遍，练太多会变成背答案
        "batch_size": 4,                        # 一次同时看几道题。越大越快，越吃内存
        "grad_accum": 4,                        # 攒几批再统一改一次便签。4×4 相当于一次看 16 题，但内存只按 4 题占
        "warmup_ratio": 0.03,                   # 开头几步先用很小的幅度试水，避免第一下就改崩（0.03 = 总步数的前 3%）
        "weight_decay": 0.01,                   # 给每个格子一点"往回拉"的力，防止被改得过分极端
        "clip_grad": 1.0,                       # 单次修正的上限，防止一步改太多把模型带偏
    },

    "runtime": {
        "max_samples": 800,                     # 最多用多少条来练（0 = 全部）。CPU 上想缩短时间主要就调这个
        "threads": 12,                          # 用几个 CPU 核心
        "save_steps": 0,                        # 每隔几步存一个中途存档（0 = 只在结束时存）
        "log_every": 5,                         # 每隔几步在日志里报一次进度
        "dataset_dir": "data/datasets/self_cognition_zh_v1",
                                                # 这次用哪份训练数据。空着（None）= 自动用最新生成的那份
        "resume_from": "",                      # 接着练时，"便签纸"在哪个目录：填某个 run 下的 adapter，空着（""）= 从模型本体重新练
                                                # 注意：这里只能填 adapter 目录，不能填模型本体路径
    },

    "eval": {
        "batch_size": 2,                        # 算验证集 loss 时，一次塞几条进模型（不是考题数量！）
        "max_new_tokens": 200,                  # 让它最多说多长就强制停（防止没完没了说下去）
        "temperature": 0.7,                     # 说话的发散程度。0 = 每次都说最保险的那句，越大越随机
        "top_p": 0.8,                           # 只在最有把握的一小撮候选词里挑，砍掉那些很离谱的
        "repetition_penalty": 1.05,             # 防它一句话来回重复（小模型常犯这毛病）
        "profile": "identity_v1",               # 用哪套评分标准（evaluation/profiles 下的文件夹名）
        "probe_seeds": [0, 1, 2],               # 每道考题让它答 3 遍，3 遍里多数算过（数字个数 = 答几遍）
    },
}
