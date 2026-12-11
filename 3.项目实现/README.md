# 基于序列模型与预训练语言模型的文学文本生成

课程项目：以《安娜·卡列尼娜》(Anna Karenina, Project Gutenberg 纯文本) 为语料，
从零实现字符级 LSTM 语言模型，并与预训练语言模型 GPT-2 做同风格生成对比。

> 本目录是仓库的"项目实现"章节，代码可直接运行。
> 语料、GPT-2 权重、checkpoint 因体积/版权原因未入库，补齐方法见[根 README 第 7 节](../README.md#7-哪些东西没有入库)。

## 1. 目录结构

```
3.项目实现/
├── requirements.txt
├── README.md
├── src/
│   ├── data.py                  # 裁剪/清洗/分词/固定长度序列(train·val·test)
│   ├── models.py                # 从零实现: Embedding + 多层 LSTM/GRU + FC
│   ├── train.py                 # 训练循环、验证、checkpoint、损失曲线
│   ├── generate.py              # 采样生成(temperature / top-k / top-p) + 生成指标
│   ├── metrics.py               # PPL / BPC / ROUGE / distinct / 重复率
│   ├── pretrained.py            # GPT-2 零样本提示词生成 + 从零实现的 LoRA 微调
│   ├── run_experiments.py       # 一键复现 E1~E3 实验
│   ├── aggregate.py             # 汇总表格与对比图
│   └── make_ppt.py              # 由 results/ 生成 10 页汇报 PPT
├── data/processed/              # 只保留 preprocess_stats.json（清洗文本不入库）
├── checkpoints/                 # 运行时生成（不入库）
├── models/gpt2/                 # 需自行下载（不入库）
└── results/
    ├── figures/                 # 损失曲线、对比图
    ├── samples/                 # 各模型生成样例(md 可直接贴 PPT)
    ├── metrics/                 # 每个实验的 json/csv 指标
    ├── logs/                    # 训练日志
    ├── summary.md               # 实验汇总报告(自动生成)
    ├── human_eval.md            # 人工评估样例表
    ├── PPT_文本生成实验汇报.pptx # 10 页汇报 PPT
    └── PPT_文本生成实验汇报.pdf  # 同内容 PDF(便于预览)
```

## 2. 环境与算力

- Python 3.10.22, PyTorch 2.7.1 + CUDA 11.8, transformers 5.20.2
- 单卡 RTX 4070 Laptop (8GB)
- 全部实验为本地训练，无任何外部 API 调用
- 依赖见 `requirements.txt`；GPT-2 权重放在 `models/gpt2/`（`AutoModelForCausalLM.from_pretrained` 本地加载）

## 3. 复现步骤

```bash
# 0) 数据清洗(生成 data/processed/anna_clean.txt)
python -m src.data

# 1) 训练基准字符级 LSTM(Embedding + 2 层 LSTM + FC)
python -m src.train --name lstm_char_base --seq-len 128 --batch-size 128 --max-steps 3500

# 2) 采样生成(可指定 temperature / top-k / top-p)
python -m src.generate --ckpt checkpoints/lstm_char_base_best.pt --name lstm_char_base \
    --prime "happy families are all alike" --temps 0.7,1.0 --top-k 0,20 --num 3 --length 600

# 3) GPT-2 零样本提示词生成 / LoRA 微调 / BPC 评估
python -m src.pretrained --mode zero_shot
python -m src.pretrained --mode finetune --epochs 8 --lr 1e-3 --lora-r 8
python -m src.pretrained --mode eval

# 4) 一键跑完全部 LSTM 对比实验 + 生成样例 + 汇总
python -m src.run_experiments
python -m src.aggregate

# 5) 生成汇报 PPT（需要 python-pptx）
python -m src.make_ppt
```

## 4. 数据处理

1. **裁正文**：截掉 `*** END OF THIS PROJECT GUTENBERG EBOOK ***` 之后的版权/捐赠声明；
2. **清洗**：去掉斜体标记 `_`、反引号，统一引号/破折号为 ASCII，去掉 `Chapter N`/`PART X`
   标题行，把硬换行段落重排为整段，段落间保留空行；英文统一小写；
3. **分词**：主实验用字符级（词表 49，含 `<unk>`），对比实验用词级（`[a-z]+|[0-9]+|标点`，min_freq=3，词表 6,040；min_freq=1 时 12,462）；
4. **序列构造**：把语料切成 `seq_len+1` 的片段，`x = chunk[:-1]`，`y = chunk[1:]`（错一位标签）；
5. **切分**：按文本位置 90% / 5% / 5% 划 train / val / test，词表只在训练段统计，避免泄漏。

清洗后：1,961,419 字符，7,430 段（原始 1,985,223 字符 → 去版权页正文 1,966,144 字符）。

## 5. 模型

**CharRNN（从零实现）**：`Embedding(embed_dim) → Dropout → N × LSTM(手动堆叠，层间 dropout) → Dropout → Linear(vocab)`，
输入是稠密的嵌入向量（不是 one-hot），默认 2 层、hidden 512，参数量 3,447,473。
训练：Adam + 3% 线性 warmup + 余弦退火，梯度裁剪 5.0，交叉熵损失。

**GPT-2（124M）**：
- 零样本：直接用小说开头作为提示词续写；
- 轻量微调：冻结全部 124M 参数，从零实现 LoRA（`r=8, alpha=16`）挂在每个 block 的
  `c_attn / c_proj / c_fc` 上，共替换 48 个 `Conv1D` 投影层
  （可训练参数 1,179,648，占总参数 0.94%），fp16 混合精度训练。

## 6. 评估

- **困惑度 PPL**：`exp(交叉熵)`；字符级与词级 token 粒度不同，直接比 PPL 不公平；
- **Bits-per-character (BPC)**：`总负对数似然 / (字符数 × ln2)`，把词级模型与 GPT-2 的
  BPE token 损失按覆盖字符数归一化，得到可跨模型比较的指标；
- **ROUGE-1/2/L**：生成文本与测试集参考文段的词汇/最长公共子序列重合度（取最大参考）；
- **distinct-1/2、5-gram 重复率**：衡量多样性与"复读"程度；
- **人工评估**：`results/human_eval.md` 给出同提示词下各系统的样例与打分空表。

## 7. 主要结果（详见 `results/summary.md`）

测试集（最后 5%，96k 字符）上的统一口径 **BPC（每字符比特数，越低越好）**：

| 实验 | 配置 | 参数量 | 测试 PPL | 测试 BPC |
|---|---|---|---|---|
| 基准 | char, seq128, 2×512 | 3,447,473 | 3.35 | 1.745 |
| E1 序列长度 | char, seq64 / seq256 | 3,447,473 | 3.40 / 3.30 | 1.765 / 1.722 |
| E2 层数/容量 | 1 层 / 3 层 / hidden 256 | 1,346,225 / 5,548,721 / 940,465 | 3.36 / 3.33 / 3.86 | 1.749 / 1.735 / 1.949 |
| E3 分词粒度 | word, seq64, 词表 6,040 | 7,287,704 | 82.46 (按词) | **1.370** |
| E3 词表大小 | word, min_freq=1, 词表 12,462 | 11,404,206 | 148.46 (按词) | 1.552 |
| E4 GPT-2 零样本 | 无训练 | 124M | 33.07 (按 BPE) | 1.208 |
| E4 GPT-2 + LoRA | 0.94% 可训练 | 1,179,648 | 24.57 (按 BPE) | **1.106** |

注意：字符级 PPL、词级 PPL、GPT-2 的 token 级 PPL 量纲不同，**不能横向比较**，
必须换算成 BPC 后才有可比性；这正是本项目坚持报告 BPC 的原因。

完整实验表、生成质量指标与结论见 [`results/summary.md`](results/summary.md)。
