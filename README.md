# 从 CNN 到 RNN/LSTM：从图像分类到文学文本生成

> 上一个项目：[struggling-with-cat-dog-classification](https://github.com/yukhughkui/struggling-with-cat-dog-classification)
> —— 用 CNN 与 ResNet18 迁移学习做猫狗二分类。
> 这一个项目把同样的 PyTorch 训练流程，从**空间上的视觉特征**推进到**时间上的序列规律**：
> 字符级 LSTM 从零训练、GPT-2 零样本与 LoRA 微调、四组对比实验、BPC/ROUGE 评测，最后再换中文语料《龙族》做一次完整复现。

---

## 1. 项目要解决什么

给定一段文学文本，让模型学会"下一个字符/词是什么"，然后从一句开头（prime）自回归地续写下去。

- **主线语料**：《安娜·卡列尼娜》Project Gutenberg 纯文本（清洗后 1,961,419 字符，7,430 段）；
- **拓展语料**：江南《龙族》五册 EPUB（清洗后 1,862,864 字符，其中汉字 1,586,328 个，26,599 段）；
- **必做**：从零实现 `Embedding → ≥2 层 LSTM → 全连接` 的字符级语言模型，报告损失曲线与生成样例；
- **必做**：应用预训练 GPT-2，做提示词（零样本）生成与轻量微调，并与自建 LSTM 对比；
- **选做**：换作家/换语言（中文《龙族》）做跨风格对比；用 PPL、BPC、ROUGE、distinct、重复率做自动评估。

本项目所有训练都在本地完成（单卡 RTX 4070 Laptop 8GB），**没有调用任何外部生成 API**。

---

## 2. 与上一个 CNN 项目的关系

| 维度 | Project 1：猫狗分类 | Project 2：文本生成 |
|---|---|---|
| 输入 | 图像 `[3, 224, 224]` | token 序列 `[B, T]` |
| 核心结构 | 卷积核在**空间**上滑动，提取局部纹理/边缘 | 循环层在**时间**上传递隐状态，记住前文 |
| 参数共享 | 同一个卷积核扫过整张图 | 同一组 LSTM 权重处理每个时间步 |
| 输出 | 二分类 logits + softmax | 词表大小 logits + softmax（逐 token 分类） |
| 损失 | 交叉熵 | 交叉熵（错一位标签，本质仍是分类） |
| 迁移学习 | ImageNet 预训练 ResNet18，冻结 + 解冻微调 | 预训练 GPT-2，冻结 124M 参数 + LoRA 低秩适配 |
| 评估 | 准确率、混淆矩阵、错误样本 | PPL、BPC、ROUGE、distinct、重复率 + 人工评分 |
| 实验方法 | 固定划分、多种子、控制变量 | 固定划分、固定步数/字符预算、控制变量 |

一句话：**CNN 学"这张图里有什么"，RNN/LSTM 学"上一句之后该写什么"；两者共用同一套"数据管道 → 模型 → 训练循环 → 评估出图"的工程骨架。** Project 1 里手写的 `Dataset/DataLoader`、`train/eval` 循环、`seed` 固定、结果汇总脚本，在本项目里被原样迁移到了序列任务上。

---

## 3. 关键结果

### 3.1 安娜·卡列尼娜：LSTM 四组对比 + GPT-2

统一在测试集（最后 5%，约 9.6 万字符）上报告 **BPC（bits-per-character，每字符比特数，越低越好）**。
字符级、词级、BPE 的 PPL 量纲不同，不能直接横比，因此全部换算到 BPC。

| 实验 | 配置 | 参数量 | 测试 PPL | 测试 BPC |
|---|---|---|---|---|
| 基准 | char, seq128, 2×512 | 3,447,473 | 3.35 | 1.745 |
| E1 序列长度 | char, seq64 | 3,447,473 | 3.40 | 1.765 |
| E1 序列长度 | char, seq256 | 3,447,473 | 3.30 | **1.722** |
| E2 层数 | char, 1 层 | 1,346,225 | 3.36 | 1.749 |
| E2 层数 | char, 3 层 | 5,548,721 | 3.33 | 1.735 |
| E2 容量 | char, hidden 256 | 940,465 | 3.86 | 1.949 |
| E3 分词粒度 | word, 词表 6,040 | 7,287,704 | 82.46（按词） | **1.370** |
| E3 词表大小 | word, min_freq=1, 词表 12,462 | 11,404,206 | 148.46（按词） | 1.552 |
| E4 预训练 | GPT-2 124M 零样本 | 0 可训练 | 33.07（按 BPE） | 1.208 |
| E4 预训练 | GPT-2 + LoRA（48 个投影层） | 1,179,648 可训练（0.94%） | 24.57（按 BPE） | **1.106** |

结论：

- **序列长度**：64→128→256 的 BPC 为 1.765→1.745→1.722，收益递减；seq256 单步耗时约为 seq64 的 2.4 倍（相同 tokens/step），性价比要权衡。
- **层数与容量**：1/2/3 层是 1.749/1.745/1.735，加深收益很小；但 hidden 从 512 降到 256 后 BPC 恶化到 1.949，**瓶颈在容量而不是层数**。
- **分词粒度**：词级 BPC 1.370 明显低于字符级 1.745（约 −21%），生成句法更自然；代价是词表从 49 涨到 6,040、参数从 3.45M 涨到 7.29M，且无法生成词表外新词。词表继续扩到 12,462 反而退化到 1.552，因为训练段没出现的词在测试段全部变成 `<unk>`。
- **预训练模型**：GPT-2 零样本 1.208 已优于字符级 LSTM，LoRA 微调后 1.106 为全表最低；定性上看，零样本容易"跑题"，LoRA 后语域明显贴合 19 世纪小说英译。

### 3.2 龙族：中文字符级 LSTM vs 中文 GPT-2 + LoRA

| 模型 | 可训练参数 | 训练字符数 | 训练耗时 | 验证 BPC | 测试 BPC | 验证 PPL/token |
|---|---|---|---|---|---|---|
| char-LSTM（从零） | 9,611,918 | 61,440,000 | 422.3 s | 5.307 | 5.355 | 39.58 |
| GPT-2 Chinese + LoRA（r=8，仅 c_attn） | 294,912 | 6,144,000 | 691.0 s | 4.077 | 4.072 | 18.51 |
| GPT-2 Chinese + LoRA（r=16，c_attn/c_proj/c_fc） | 2,359,296 | 6,144,000 | 657.4 s | 3.867 | **3.892** | 15.93 |

- 中文 GPT-2 主干约 1.02 亿参数，LoRA r=16 只训练 2.36M（约 2.3%），测试 BPC 仍从 5.355 降到 3.892，**降低约 27%**；
- 扩 LoRA 的秩与作用模块（r8/c_attn → r16/三处投影）带来 4.072→3.892 的稳定提升；
- LSTM 侧参数更多、看了 10 倍字符，但 BPC 更差，说明**预训练带来的语言先验比"从零多训"更值钱**；
- 定性上，LSTM 能学到"路明非""诺诺""师兄"等人物与对话格式，但长句容易崩；GPT-2+LoRA 的句子更连贯，但也会出现事实错乱（把角色关系写反），这也是只报告 BPC 不够、必须配人工评估的原因。

### 3.3 生成质量（ROUGE / 多样性 / 重复率）

同一提示词下每系统取 2 条样本：

| 系统 | ROUGE-1 | ROUGE-2 | ROUGE-L | distinct-2 | 5-gram 重复率 |
|---|---|---|---|---|---|
| LSTM char | 0.268 | 0.036 | 0.148 | 0.934 | 0.000 |
| LSTM word | 0.271 | 0.058 | 0.150 | 0.928 | 0.000 |
| GPT-2 零样本 | 0.194 | 0.019 | 0.094 | 0.991 | 0.000 |
| GPT-2 + LoRA | 0.264 | 0.024 | 0.134 | 0.985 | 0.000 |

ROUGE 在这里衡量"与测试集参考段落的词汇重合度"，不是正确率；它偏爱复用原文高频词，所以 LSTM 的 ROUGE 不一定低。真正区分系统的是**长程连贯性与语域贴合度**，这部分放在 [人工评估表](3.项目实现/results/human_eval.md) 里。

图表与完整报告：

- [results/summary.md](3.项目实现/results/summary.md)
- [BPC 对比图](3.项目实现/results/figures/fig_bpc_comparison.png)
- [验证损失曲线](3.项目实现/results/figures/fig_lstm_val_curves.png)
- [生成质量指标图](3.项目实现/results/figures/fig_generation_quality.png)
- [10 页汇报 PPT](3.项目实现/results/PPT_文本生成实验汇报.pptx) / [PDF 预览](3.项目实现/results/PPT_文本生成实验汇报.pdf)

---

## 4. 目录树

```
from-cnn-to-rnn-lstm/
├─ README.md                       # 本文件
├─ .gitignore                      # 语料/权重/checkpoint 排除规则
├─ 1.前置学习/
│  ├─ 01-从CNN到序列模型-前置知识.md
│  ├─ 02-字符级LSTM入门-Notebook精讲.md
│  └─ Character_Level_RNN_Exercise.ipynb     # 课程 char-RNN 练习（英文）
├─ 2.项目要求及方案/
│  ├─ 03-项目要求与评分标准解读.md
│  ├─ 04-项目实现方案.md
│  └─ 深度学习基础课程文字生成项目说明与评分标准.docx
├─ 3.项目实现/                     # 安娜·卡列尼娜主线
│  ├─ README.md                    # 原项目 README（已按真实数值校正）
│  ├─ requirements.txt
│  ├─ src/
│  │  ├─ data.py                   # 裁剪/清洗/分词/固定长度序列
│  │  ├─ models.py                 # Embedding + 多层 LSTM/GRU + FC
│  │  ├─ train.py                  # 训练、验证、checkpoint、曲线
│  │  ├─ generate.py               # temperature / top-k / top-p 采样
│  │  ├─ metrics.py                # PPL / BPC / ROUGE / distinct / 重复率
│  │  ├─ pretrained.py             # GPT-2 零样本 + 从零实现 LoRA
│  │  ├─ run_experiments.py        # E1~E3 一键训练 + 生成
│  │  ├─ aggregate.py              # 汇总表格、对比图、人工评估表
│  │  └─ make_ppt.py               # 从 results/ 动态生成 10 页 PPT
│  ├─ data/processed/preprocess_stats.json
│  └─ results/
│     ├─ figures/                  # 损失曲线、BPC/序列长度/质量对比图
│     ├─ samples/                  # 各系统生成样例（md + json）
│     ├─ metrics/                  # 每个实验的 json + summary.csv
│     ├─ logs/                     # 训练/生成/下载日志
│     ├─ summary.md                # 自动汇总报告
│     ├─ human_eval.md             # 人工评估样例与打分空表
│     └─ PPT_文本生成实验汇报.pptx/.pdf
├─ 4.代码精讲/
│  ├─ 05-代码讲解-00-整体.md
│  ├─ 06~14-代码讲解-01~09（data/models/train/generate/metrics/pretrained/
│  │                        run_experiments/aggregate/make_ppt）
├─ 5.项目使用指南/
│  ├─ 15-环境与复现指南.md
│  ├─ 16-换机器运行指南.md
│  └─ 17-答辩问答速记.md
└─ 6.拓展-龙族中文语料/
   ├─ README.md
   ├─ requirements.txt             # 额外依赖：lxml / Flask / peft
   ├─ 启动龙族续写.bat              # 双击启动本地网页
   ├─ 停止服务.bat                  # 双击停止服务
   ├─ src/
   │  ├─ epub.py                   # 按 OPF spine 解析 EPUB
   │  ├─ clean.py                  # 文件级/块级/行内三层清洗
   │  ├─ preprocess.py             # EPUB → raw → clean + 统计
   │  ├─ data.py                   # 中文字符级词表与序列
   │  ├─ models.py / train.py      # 字符级 LSTM
   │  ├─ generate.py               # 中文续写采样
   │  ├─ metrics.py                # 字符级 ROUGE / distinct / 重复率
   │  ├─ pretrained.py             # 中文 GPT-2 + LoRA（peft）
   │  ├─ compare.py                # LSTM vs GPT-2 并排样例 + BPC
   │  ├─ app.py                    # Flask 本地网页应用
   │  ├─ launch.py / stop.py       # 双击启动/停止
   │  └─ web/index.html            # 前端页面
   ├─ data/processed/preprocess_stats.json
   └─ results/
      ├─ figures/                  # 损失曲线、BPC 对比
      ├─ samples/                  # 中英文对照样例
      ├─ metrics/                  # 每个实验的 json
      └─ logs/
```

---

## 5. 环境

本机实测：

| 组件 | 版本 |
|---|---|
| OS / GPU | Windows 11 / RTX 4070 Laptop 8GB |
| Python | 3.10.22 |
| PyTorch | 2.7.1 + cu118 |
| transformers | 5.20.2 |
| peft（仅龙族拓展） | 0.21.3 |
| Flask / lxml（仅龙族网页） | 3.1.3 / 6.1.3 |
| matplotlib / numpy | 3.10.9 / 2.2.6 |
| python-pptx（生成 PPT） | 装在 base 环境 |

安装：

```bash
# 主线
cd 3.项目实现
pip install -r requirements.txt

# 龙族拓展（在主线依赖之上）
cd ../6.拓展-龙族中文语料
pip install -r requirements.txt
```

---

## 6. 复现步骤

> 数据与权重不入库，先按第 7 节补齐，再执行下面的命令。
> 所有命令都在对应章节目录下执行（`python -m src.xxx` 依赖该目录为工作目录）。

### 6.1 安娜·卡列尼娜主线

```bash
cd 3.项目实现

# 0) 预处理：裁掉 Gutenberg 版权页 → 清洗 → 落盘 data/processed/anna_clean.txt
python -m src.data

# 1) 一键跑 E1~E3 的 8 个 LSTM 实验 + 生成样例 + 汇总
python -m src.run_experiments

# 2) GPT-2 零样本生成
python -m src.pretrained --mode zero_shot

# 3) GPT-2 + LoRA 微调（8 epoch，r=8，alpha=16）
python -m src.pretrained --mode finetune --epochs 8 --lr 1e-3 --lora-r 8

# 4) 在测试集上计算零样本 / LoRA 的 BPC
python -m src.pretrained --mode eval

# 5) 重新汇总（表格 / CSV / 图 / 人工评估表）
python -m src.aggregate

# 6) 生成 10 页汇报 PPT（需要 python-pptx）
python -m src.make_ppt
```

单个实验也可以手跑：

```bash
python -m src.train --name lstm_char_base --seq-len 128 --batch-size 128 --max-steps 3500
python -m src.generate --ckpt checkpoints/lstm_char_base_best.pt --name lstm_char_base \
    --prime "happy families are all alike" --temps 0.7,1.0 --top-k 0,20 --num 3 --length 600
```

### 6.2 龙族拓展

```bash
cd 6.拓展-龙族中文语料

# 0) EPUB → data/raw/longzu_raw.txt → data/processed/longzu_clean.txt
python -m src.preprocess

# 1) 字符级 LSTM（5000 步，约 7 分钟）
python -m src.train --name char_lstm --max-steps 5000

# 2) 中文 GPT-2 + LoRA（r=16，作用在 c_attn/c_proj/c_fc）
python -m src.pretrained --name gpt2_lora_r16 --steps 3000 \
    --lora-r 16 --target-modules c_attn,c_proj,c_fc

# 3) 并排生成样例 + BPC 对照
python -m src.compare

# 4) 本地网页续写器（自动打开浏览器，端口 7860）
python -m src.app
```

不想敲命令时，双击 `启动龙族续写.bat` / `停止服务.bat`。注意 bat 里写死了本机解释器路径
`D:\DeepStudy\Anaconda\envs\torch_env\python.exe`，换机器时要改，详见
[16-换机器运行指南](5.项目使用指南/16-换机器运行指南.md)。

---

## 7. 哪些东西没有入库

以下文件体积大或涉及版权，已写入 `.gitignore`，**克隆后需要自己放回原位**：

| 路径 | 大小 | 来源 |
|---|---|---|
| `3.项目实现/anna.txt` | 2.0 MB | Project Gutenberg《Anna Karenina》纯文本 |
| `3.项目实现/data/processed/anna_clean.txt` | 1.9 MB | 运行 `python -m src.data` 生成 |
| `3.项目实现/models/gpt2/` | 约 550 MB | `openai-community/gpt2` 权重与分词器 |
| `3.项目实现/checkpoints/` | 约 200 MB | 训练产生（best/last + LoRA） |
| `6.拓展-龙族中文语料/龙族全套…epub` | 3.3 MB | 自有 EPUB，请自行放置 |
| `6.拓展-龙族中文语料/data/raw/`、`data/processed/*.txt` | 约 5.5 MB | 运行 `python -m src.preprocess` 生成 |
| `6.拓展-龙族中文语料/models/gpt2-chinese-cluecorpussmall/` | 约 420 MB | `uer/gpt2-chinese-cluecorpussmall` |
| `6.拓展-龙族中文语料/checkpoints/` | 约 40 MB + LoRA 适配器 | 训练产生 |

下载 GPT-2：

```python
# 在 3.项目实现 目录下执行
from huggingface_hub import snapshot_download
snapshot_download("openai-community/gpt2", local_dir="models/gpt2")
```

```python
# 在 6.拓展-龙族中文语料 目录下执行
from huggingface_hub import snapshot_download
snapshot_download("uer/gpt2-chinese-cluecorpussmall",
                  local_dir="models/gpt2-chinese-cluecorpussmall")
```

保留在仓库里的只有**可复现实验所需的代码、指标 JSON、日志、图表、生成样例和 PPT**，不含任何语料原文或模型权重。

---

## 8. 章节导航

| 章 | 内容 | 适合谁 |
|---|---|---|
| [1. 前置学习](1.前置学习/) | 从 CNN 到序列模型的直觉、字符级 LSTM notebook 精讲 | 刚学完 CNN、第一次做文本生成 |
| [2. 项目要求及方案](2.项目要求及方案/) | 评分标准逐条解读、四组实验与评估口径的设计 | 想知道"为什么这样设计实验" |
| [3. 项目实现](3.项目实现/) | 可直接运行的源码、requirements、结果与 PPT | 想跑代码/看结果 |
| [4. 代码精讲](4.代码精讲/) | 10 篇按文件拆解的讲解：数据、模型、训练、采样、指标、LoRA、汇总、PPT | 想读懂每一行代码 |
| [5. 项目使用指南](5.项目使用指南/) | 环境与复现、换机器要改哪里、答辩问答 | 要复现/答辩/交接 |
| [6. 龙族拓展](6.拓展-龙族中文语料/) | 中文 EPUB 清洗、中文 LSTM、中文 GPT-2+LoRA、本地网页 | 想看跨语言/跨风格复现 |

推荐阅读顺序：`1 → 2 → 3（先跑起来）→ 4（再读代码）→ 5 → 6`。

---

## 9. 引用与来源

- 语料：Project Gutenberg *Anna Karenina*（公有领域）；《龙族》五册 EPUB 为个人学习用，未入库。
- 预训练权重：`openai-community/gpt2`（124M）、`uer/gpt2-chinese-cluecorpussmall`（约 102M），均通过 Hugging Face 本地加载。
- LoRA：主线为**从零实现**（包装 GPT-2 的 `Conv1D`，不依赖 peft）；龙族拓展使用 `peft` 官方实现。
- 字符级 LSTM 的入门写法参考课程 notebook `Character_Level_RNN_Exercise.ipynb` 与 Andrej Karpathy 的 char-rnn 思路；本项目的模块化实现、训练脚本、评估指标、实验编排与网页应用均为自行编写。
- 图表与 PPT 均由 `src/aggregate.py`、`src/make_ppt.py` 从 `results/` 的真实指标动态生成，未手工改数。

## 10. 已知局限

1. **PPL 不可横比**：字符级、词级、BPE 的 token 粒度不同，本项目只用 BPC 做跨模型比较。
2. **ROUGE 不是正确率**：开放式生成没有唯一答案，ROUGE 只反映词汇重合，需配合人工评分。
3. **单种子**：LSTM 对比均为 seed=42 单次运行，结论是趋势性的，未报均值±标准差（CNN 项目做了 3 种子）。
4. **生成长度有限**：LSTM 在 500 字符后容易出现人物关系错乱；GPT-2+LoRA 更连贯但仍会事实漂移。
5. **中文 BPC 数值整体偏高**（3.9~5.4）：中文词表 4,494、字与字之间不确定性远高于英文小写字母表（49），不同语料的 BPC 不应直接对比，只用于同语料内比较。
