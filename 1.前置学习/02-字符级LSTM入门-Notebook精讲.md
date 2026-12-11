# 02 · 字符级 LSTM 入门：课程 Notebook 精讲

> 文件：[`Character_Level_RNN_Exercise.ipynb`](Character_Level_RNN_Exercise.ipynb)
> 这是课程提供的练习 notebook（英文），思路来自 Andrej Karpathy 的 char-rnn。
> 它用《安娜·卡列尼娜》训练一个字符级 LSTM，然后逐字符采样新文本。
> 本项目的主线代码是在它的基础上**工程化重写**的，不是直接复制。
>
> 注意：这个 ipynb 是练习版，部分 cell 留了 `TODO` 需要自己填；notebook 里引用的
> `assets/sequence_batching@1x.png`、`assets/charRNN.png` 两张示意图没有随文件提供，
> 不影响运行。仓库里保留它，是为了让你对照"教学版"和"工程版"的差别。

---

## 一、Notebook 的七步流程

| 步骤 | Cell 在做什么 | 关键代码/概念 |
|---|---|---|
| 1. 载入数据 | 读 `anna.txt`，看前 100 个字符 | `open(...).read()` |
| 2. 分词 | 建 `char2int` / `int2char` 两个字典 | 字符级词表 |
| 3. 预处理 | 把整本书编码成整数数组 | `np.array([char2int[ch] ...])` |
| 4. 造 batch | `get_batches` 把一维序列切成 `[batch_size, seq_length]` | 错一位标签 |
| 5. 定义网络 | `nn.Embedding` 或 one-hot → `nn.LSTM` → `nn.Linear` | `n_hidden`、`n_layers`、`drop_prob` |
| 6. 训练 | Adam + 交叉熵，每个 batch 前 detach 隐状态 | `loss.backward()`、`clip_grad_norm_` |
| 7. 采样 | 给一个起始字符，循环预测下一个字符 | `predict` / `sample` |

### 1.1 数据与词表

notebook 读的是原始 `anna.txt`（含 Gutenberg 版权页），字符表直接取 `set(text)`。
这带来两个问题，也是本项目 `src/data.py` 要解决的第一件事：

1. 版权声明、目录、页眉会进入训练语料，模型会学会生成 "Project Gutenberg"；
2. 大小写、弯引号、下划线斜体标记会让词表虚高，且同一语义被拆成多个 token。

本项目的处理：`strip_boilerplate()` 裁正文 → `clean_text()` 统一标点/去章节标题/重排段落/小写化 → 词表 49（48 个字符 + `<unk>`）。

### 1.2 `get_batches`：notebook 版 vs 工程版

notebook 的 `get_batches` 是"整本书切成 batch 条并行流"：

```
把 ids 截成 batch_size 的整数倍
reshape 成 [batch_size, -1]
每次取 seq_length 个时间步，y 是 x 右移一位
```

好处是一个 epoch 能覆盖很多不重叠片段；缺点是 epoch 边界和验证集口径不固定。

本项目的 `make_sequences()` 改成了**不重叠的固定长度块**：

```
arr = ids[: n_chunks * (seq_len + 1)].reshape(n_chunks, seq_len + 1)
x = arr[:, :-1]
y = arr[:, 1:]
```

这样验证集的 chunk 数、每个 chunk 的字符数都是确定的，PPL/BPC 可复现；
同时用 DataLoader 做 shuffle，训练时仍然是随机 batch。

### 1.3 网络结构

notebook 建议的结构：

```python
self.lstm = nn.LSTM(input_size, n_hidden, n_layers,
                    dropout=drop_prob, batch_first=True)
self.fc = nn.Linear(n_hidden, n_chars)
```

本项目 `src/models.py` 的差别：

| 点 | notebook | 本项目 |
|---|---|---|
| 输入 | one-hot（`input_size = vocab`） | `nn.Embedding(vocab, 128)` |
| 堆叠 | `nn.LSTM(num_layers=N)` 内置 | 手动 `ModuleList` 堆叠，层间插 Dropout |
| 初始化 | PyTorch 默认 | Xavier（`weight_ih`）+ 正交（`weight_hh`）+ 遗忘门偏置 1 |
| 输出 | 每个时间步 `Linear` | 同左，`[B, T, vocab]` |
| 生成 | `predict` 单步 | `generate_text` 支持 temperature/top-k/top-p |

为什么不用 one-hot：词表 49 时 one-hot 只有 49 维，看似不贵；但词级实验词表 6,040，
one-hot 会让第一层矩阵变成 6,040×512，且无法表达"相似词"。Embedding 是更通用的做法。

### 1.4 训练循环

notebook 的要点：

- 每个 batch 开始前 `hidden = tuple([h.data for h in hidden])`，把隐状态从计算图里摘出来，否则 BPTT 会跨 batch 累积、显存爆炸；
- `optimizer.zero_grad()` → 前向 → 交叉熵 → 反向 → `clip_grad_norm_` → `step()`；
- 打印训练/验证损失，靠人眼看是否过拟合。

本项目 `src/train.py` 在此之上加了：

- 按 **optimizer step** 而不是 epoch 控制预算，不同序列长度/不同 batch 的实验看到相同数量的字符，对比才公平；
- 3% 线性 warmup + 余弦退火（`lr_factor`）；
- 每个 epoch 结束在验证集上算 CE/PPL/BPC，按验证 CE 保存 `best.pt`；
- 训练结束保存 `last.pt`、完整 `history.json`、损失曲线 png、指标 json。

### 1.5 采样

notebook 的 `sample`：喂入 prime 的第一个字符，得到概率分布，`torch.multinomial` 采一个，
再把采到的字符喂回去，循环 `n_chars` 次。

本项目的 `src/generate.py` 增加了：

- `temperature` 缩放 logits；
- `top-k` 截断；
- `top-p`（nucleus）截断；
- 词级模型禁用 `<unk>`，避免生成占位符；
- 固定 seed，保证样例可复现；
- 自动产出 `results/samples/{name}_gen.md`（可直接贴 PPT）和 json（供汇总脚本读）。

---

## 二、从 Notebook 到工程：差在哪

| 能力 | Notebook | 本项目 |
|---|---|---|
| 数据清洗 | 基本没有 | 裁版权页、去章节标题、统一标点、段落重排 |
| 数据切分 | 无独立验证/测试 | 90/5/5 按位置切分，词表只看训练段 |
| 实验管理 | 改 cell 里的超参 | `--name/--seq-len/--num-layers/...` 命令行参数 |
| 对比实验 | 手动记录 | `run_experiments.py` 批量跑，`aggregate.py` 自动出表出图 |
| 评估 | 看 loss、读生成文本 | PPL/BPC/ROUGE/distinct/重复率 + 人工评估表 |
| 预训练模型 | 无 | GPT-2 零样本 + 从零实现 LoRA |
| 复现性 | 随机种子不固定 | seed 固定、checkpoint 含完整配置与词表 |
| 交付物 | notebook | 模块化代码 + 指标 json + 图 + PPT |

一句话：notebook 帮你建立"字符级 LSTM 能干什么"的直觉；本项目回答"怎么把它做成一个可复现、可对比、能答辩的实验"。

---

## 三、建议的动手顺序

1. 先跑 notebook（把 `TODO` 补完），确认能训练、能采样；
2. 读 [04-项目实现方案](../2.项目要求及方案/04-项目实现方案.md)，理解为什么要做四组对比；
3. 跑 `python -m src.data` 和 `python -m src.train --name smoke --max-steps 100`，确认工程版能跑通；
4. 再读 [06~09 代码精讲](../4.代码精讲/)，对照 notebook 看每一处改动的原因。
