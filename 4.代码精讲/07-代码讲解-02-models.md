# 07 · 代码讲解 02：`src/models.py` 模型结构

> 文件：[`src/models.py`](../3.项目实现/src/models.py)
> 职责：定义 `Embedding → N×LSTM/GRU → Dropout → Linear` 的字符/词级语言模型。
> 全文件不到 100 行，但每一行都值得对照 notebook 看一遍。

---

## 一、配置：`ModelConfig`

```python
@dataclass
class ModelConfig:
    vocab_size: int
    embed_dim: int = 128
    hidden_size: int = 512
    num_layers: int = 2
    dropout: float = 0.25
    rnn_type: str = "lstm"       # "lstm" | "gru"
    tie_weights: bool = False
```

- `vocab_size` 没有默认值，必须在建模型时传入（来自 tokenizer）；
- `num_layers=2` 满足作业"≥2 层循环层"的要求；
- `rnn_type` 允许切成 GRU，便于做对照；
- `tie_weights` 预留给"输入/输出共享 embedding 矩阵"的词级实验，当前实现没有启用。

配置会随 checkpoint 一起保存（`asdict(cfg)`），加载时不用手写超参。

---

## 二、`CharRNN.__init__`

```python
self.embed = nn.Embedding(cfg.vocab_size, cfg.embed_dim)
self.drop = nn.Dropout(cfg.dropout)

rnn_cls = nn.LSTM if cfg.rnn_type == "lstm" else nn.GRU
self.rnn_layers = nn.ModuleList()
for i in range(cfg.num_layers):
    in_dim = cfg.embed_dim if i == 0 else cfg.hidden_size
    self.rnn_layers.append(
        rnn_cls(in_dim, cfg.hidden_size, num_layers=1, batch_first=True)
    )

self.fc = nn.Linear(cfg.hidden_size, cfg.vocab_size)
```

三个关键点：

1. **第一层输入维度是 `embed_dim`，后面都是 `hidden_size`**。如果照抄 `nn.LSTM(embed_dim, hidden, num_layers=N)`，
   第二层会自动用 `hidden` 作为输入，这点没问题；但手动堆叠时必须自己写 `in_dim`。
2. **每个 `nn.LSTM` 的 `num_layers=1`**，层数由外层 `ModuleList` 控制。这样才能在层间插 Dropout。
3. **`batch_first=True`**：输入形状是 `[B, T, D]`，与 DataLoader 的 batch 维度一致，避免反复 transpose。

### 2.1 为什么不用 `nn.LSTM(num_layers=2, dropout=0.25)`

PyTorch 的 `nn.LSTM` 确实支持 `num_layers` 和 `dropout`，但：

- 它的 dropout 只作用在层间输出上，且当 `num_layers=1` 时会警告；
- 手动堆叠更直观，方便你改"只在第 2 层后加 dropout""某层冻结"这类实验；
- 作业要求"手动实现多层循环层"，手动堆叠更符合题意。

---

## 三、初始化：`_init_weights`

```python
nn.init.uniform_(self.embed.weight, -0.1, 0.1)
for layer in self.rnn_layers:
    for name, param in layer.named_parameters():
        if "weight_ih" in name:
            nn.init.xavier_uniform_(param)
        elif "weight_hh" in name:
            nn.init.orthogonal_(param)
        elif "bias" in name:
            nn.init.zeros_(param)
            n = param.size(0)
            param.data[n // 4 : n // 2].fill_(1.0)   # 遗忘门偏置 = 1
nn.init.zeros_(self.fc.bias)
nn.init.uniform_(self.fc.weight, -0.1, 0.1)
```

为什么这样初始化：

| 参数 | 初始化 | 理由 |
|---|---|---|
| Embedding | U(-0.1, 0.1) | 小随机数，避免初始 logits 过大 |
| `weight_ih` | Xavier | 保持前向/反向方差稳定 |
| `weight_hh` | 正交 | 循环矩阵正交，连乘不发散，缓解梯度消失 |
| bias | 0，遗忘门段置 1 | 训练初期"默认记住"，是 LSTM 的经典技巧 |
| FC | U(-0.1, 0.1)，bias 0 | 输出层小权重，初始分布接近均匀 |

### 3.1 遗忘门偏置为什么是 `n//4 : n//2`

PyTorch LSTM 的 bias 排列是 `[i, f, g, o]` 四段，每段 `hidden_size`。
`n = 4 * hidden_size`，所以 `n//4 : n//2` 正好是遗忘门 `f` 那一段。

---

## 四、前向：`forward`

```python
def forward(self, x, hidden=None):
    emb = self.drop(self.embed(x))          # [B, T, E]
    states = []
    for i, layer in enumerate(self.rnn_layers):
        h0 = None if hidden is None else hidden[i]
        emb, h = layer(emb, h0)              # [B, T, H], h
        if i < len(self.rnn_layers) - 1:     # 最后一层后不再 dropout
            emb = self.drop(emb)
        states.append(h)
    logits = self.fc(self.drop(emb))         # [B, T, V]
    return logits, states
```

形状变化（以基准配置为例）：

```
x        [B, 128]          token id
embed    [B, 128, 128]     E=128
LSTM 1   [B, 128, 512]
LSTM 2   [B, 128, 512]
fc       [B, 128, 49]      V=49
```

- 返回 `logits` 和每层的隐状态 `states`；
- 训练时 `hidden=None`，每段序列从头开始（不跨 batch 传状态）；
- 生成时把上一步的 `states` 传回来，实现"记住前文"。

### 4.1 为什么训练时不传 hidden

训练样本是互不相关的固定长度块，跨块传状态会让梯度沿块边界累积，显存和数值都不稳定。
生成时才需要连续传状态。

---

## 五、`init_hidden`

```python
def init_hidden(self, batch_size, device):
    shape = (1, batch_size, self.cfg.hidden_size)
    out = []
    for _ in range(self.cfg.num_layers):
        if self.cfg.rnn_type == "lstm":
            out.append((torch.zeros(*shape, device=device),
                        torch.zeros(*shape, device=device)))
        else:
            out.append(torch.zeros(*shape, device=device))
    return out
```

- LSTM 每层返回 `(h, c)` 两个张量，GRU 只返回 `h`；
- 第一维是 `num_layers=1`（因为我们每层是独立 `nn.LSTM`），不是 `cfg.num_layers`；
- 生成时 batch=1，`shape=(1, 1, 512)`。

---

## 六、参数量：手算一遍

以 `vocab=49, embed=128, hidden=512, layers=2` 为例：

| 部分 | 公式 | 参数量 |
|---|---|---|
| Embedding | `49 × 128` | 6,272 |
| LSTM 第 1 层 | `4 × 512 × (128 + 512) + 2 × 4 × 512` | 1,314,816 |
| LSTM 第 2 层 | `4 × 512 × (512 + 512) + 2 × 4 × 512` | 2,101,248 |
| 输出层 | `512 × 49 + 49` | 25,137 |
| **合计** | | **3,447,473** |

和 `results/metrics/lstm_char_base.json` 里的 `params` 完全一致。
`num_parameters` 只统计 `requires_grad=True` 的参数，所以 LoRA 场景下也能用。

> LSTM 参数公式：`4 × hidden × (input + hidden) + 8 × hidden`。
> 其中 `4` 是四个门，`8 × hidden` 是两组 bias（`bias_ih` + `bias_hh`，各 `4 × hidden`）。

---

## 七、改模型时去哪改

| 想做的事 | 改哪里 |
|---|---|
| 换 GRU | 命令行 `--rnn gru`，不用改代码 |
| 改层数 | `--num-layers` |
| 改隐藏维度 | `--hidden-size` |
| 改 embedding 维度 | `--embed-dim` |
| 改 dropout | `--dropout` |
| 加残差连接 | `forward` 里 `emb = emb + shortcut` |
| 换初始化 | `_init_weights` |
| 加 weight tying | `self.fc.weight = self.embed.weight`（需 shape 匹配） |

---

## 八、和 GPT-2 的结构对照

| 组件 | CharRNN | GPT-2 |
|---|---|---|
| token 表示 | Embedding + 位置靠 LSTM 隐式编码 | token embedding + 可学习位置编码 |
| 序列建模 | LSTM 循环 | 多头自注意力 + FFN |
| 层数 | 2 | 12 |
| 参数量 | 3.45M | 124M |
| 输出 | Linear(hidden, vocab) | `lm_head`（与 embedding 共享） |
| 训练方式 | 全量训练 | 冻结 + LoRA |

两者输出层本质相同：都是 `[B, T, vocab]` 的 logits + 交叉熵。
所以 `train.py::evaluate` 的 BPC 公式可以直接复用到 GPT-2（`pretrained.py::evaluate_bpc`）。

下一篇：[08-代码讲解-03-train](08-代码讲解-03-train.md)。
