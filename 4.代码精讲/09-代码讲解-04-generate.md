# 09 · 代码讲解 04：`src/generate.py` 采样生成

> 文件：[`src/generate.py`](../3.项目实现/src/generate.py)
> 职责：加载 checkpoint，按 temperature / top-k / top-p 逐字符采样，批量产出样例与指标。
> 训练教模型"给概率"，这一篇讲怎么"按概率写出来"。

---

## 一、函数地图

| 行 | 函数 | 作用 |
|---|---|---|
| 31 | `load_checkpoint` | 恢复模型 + 词表 |
| 44 | `_filter_logits` | 禁用 `<unk>`、top-k、top-p |
| 64 | `generate_text` | 单条自回归采样 |
| 98 | `reference_paragraphs` | 从测试集抽 ROUGE 参考段 |
| 110 | `run` | 多组参数批量生成 + 写 md/json |
| 155 | `parse_args` | 命令行 |

---

## 二、`load_checkpoint`：三行恢复

```python
ckpt = torch.load(path, map_location=device, weights_only=False)
cfg = ModelConfig(**ckpt["model_config"])
model = CharRNN(cfg).to(device)
model.load_state_dict(ckpt["model_state"])
model.eval()
tokenizer = Tokenizer.from_json(ckpt["tokenizer"])
```

- `map_location=device`：GPU 存的权重可以加载到 CPU，反之亦然；
- `weights_only=False`：checkpoint 里有 dict/list 等非张量对象，PyTorch 2.6+ 默认 `weights_only=True` 会报错；
- `eval()`：关闭 Dropout，采样才稳定；
- 返回 `(model, tokenizer, ckpt)`，`ckpt` 里有训练配置和指标，方便追溯。

---

## 三、`_filter_logits`：三种截断

```python
def _filter_logits(logits, top_k, top_p, ban_id=None):
    if ban_id is not None:
        logits = logits.clone()
        logits[..., ban_id] = float("-inf")
    if top_k and top_k > 0:
        k = min(top_k, logits.size(-1))
        kth = torch.topk(logits, k).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p and 0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        remove = cum - probs > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
    return logits
```

### 3.1 禁用 `<unk>`

词级模型如果采到 `<unk>`，生成文本里会出现占位符，直接毁掉可读性。
把它的 logit 设为 `-inf`，softmax 后概率为 0。

### 3.2 top-k

取第 k 大的 logit 作为阈值，小于它的全部设 `-inf`。
`k=0` 表示不启用。

### 3.3 top-p（nucleus）

按概率降序累加，保留"累计概率首次超过 p"之前的 token。
`remove = cum - probs > top_p` 确保至少保留一个 token（累计概率刚超过 p 的那个）。
`top_p=1.0` 表示不启用。

> 为什么 top-p 比 top-k 好：固定 k 在不同分布下不灵活。分布平坦时 k=50 可能截掉合理候选；
> 分布尖锐时 k=50 又保留了太多垃圾。top-p 按概率质量截断，自适应。

---

## 四、`generate_text`：逐字符循环

```python
ids = tokenizer.encode(prime)
x = torch.tensor([ids], dtype=torch.long, device=device)
hidden = model.init_hidden(1, device)
logits, hidden = model(x)
logits = logits[:, -1, :] / max(temperature, 1e-6)

out = list(ids)
for _ in range(n_tokens):
    step_logits = _filter_logits(logits, top_k, top_p, ban)
    probs = torch.softmax(step_logits, dim=-1)
    nxt = torch.multinomial(probs, num_samples=1)
    out.append(int(nxt.item()))
    logits, hidden = model(nxt, hidden)
    logits = logits[:, -1, :] / max(temperature, 1e-6)
return tokenizer.decode(out)
```

逐步拆解：

1. **编码 prime**：`"happy families"` → `[12, 5, 20, ...]`；
2. **整段喂一次**：得到最后一个位置的 logits，同时建立隐状态；
3. **只取最后一步**：`logits[:, -1, :]`，因为前面的位置已经有真实 token，不需要预测；
4. **温度缩放**：`logits / T`。`T<1` 让分布更尖（保守），`T>1` 更平（随机）；
5. **截断 + softmax + 采样**：`multinomial` 按概率抽一个；
6. **单步前向**：把采到的 token 作为输入，隐状态继续传；
7. **拼到输出**：最后 `decode`。

### 4.1 为什么 prime 只前向一次

LSTM 是因果的，喂整段 `[1, L]` 后，最后一个位置的输出就包含了前 `L` 个 token 的全部信息。
不需要像 naive 实现那样逐字符喂 prime，速度快很多。

### 4.2 `temperature=0` 会怎样

代码里 `max(temperature, 1e-6)` 防止除零，但 `T=1e-6` 会让 logits 放大 100 万倍，
softmax 近似 one-hot，等价于贪心。实际使用建议 `T>=0.1`，否则容易复读。

### 4.3 seed

```python
if seed is not None:
    torch.manual_seed(seed)
```

`run()` 里用 `seed=1000+i`，保证"第 i 条样例"可复现。同一 seed 下，
`temperature/top-k` 不同会得到不同文本，但每次重跑结果一致。

---

## 五、`reference_paragraphs`：ROUGE 的参考从哪来

```python
cleaned = read_clean_text()
_, _, test_text = split_text(cleaned)
paras = [p for p in test_text.split("\n\n") if len(p) > 200]
step = max(1, len(paras) // k)
return [paras[i * step] for i in range(k)]
```

- 只从**测试集**抽，模型训练时没见过；
- 取长度 >200 的段落，避免短句让 ROUGE 虚高；
- 等间隔抽 6 段，覆盖测试集不同位置；
- `generate.py` 与 `pretrained.py` 共用这个函数，保证 LSTM 和 GPT-2 的 ROUGE 参考完全一致。

---

## 六、`run`：批量生成与落盘

```python
for temp in temps:
    for k in top_ks:
        texts = []
        for i in range(num):
            txt = generate_text(..., seed=1000 + i)
            texts.append(txt)
        m = evaluate_generations(texts, refs)
        summary["settings"].append({...})
```

输出两个文件：

- `results/samples/{name}_gen.md`：人类可读，带参数、样例、指标，可直接贴 PPT；
- `results/samples/{name}_gen.json`：机器可读，`aggregate.py` 用它算平均 ROUGE。

md 的结构：

````markdown
# lstm_char_base 生成样例

- checkpoint: `checkpoints/lstm_char_base_best.pt`
- 提示词(prime): `happy families are all alike`
- 每条生成长度: 500 字符
- 采样参数: temperature=[0.7, 1.0], top_k=[0, 20], top_p=1.0

## temperature=0.7, top_k=0

**[sample 1]**

```text
happy families are all alike ...
```

指标: {"rouge1_f": 0.27, ...}
````

### 6.1 为什么要跑多组参数

同一模型，`T=0.7` 和 `T=1.0` 的生成风格差异很大：

- 低温：更保守、更通顺，但容易重复；
- 高温：更多样，但可能出现语法错误。

报告里同时给多组，让读者看到"参数如何影响质量"，而不是只挑一条最好看的。

---

## 七、命令行

```bash
python -m src.generate \
    --ckpt checkpoints/lstm_char_base_best.pt \
    --name lstm_char_base \
    --prime "happy families are all alike" \
    --length 500 \
    --temps 0.7,1.0 \
    --top-k 0,20 \
    --top-p 1.0 \
    --num 3
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--ckpt` | 必填 | checkpoint 路径 |
| `--name` | 空 | 输出文件名，默认取 ckpt 文件名 |
| `--prime` | `happy families are all alike` | 开头 |
| `--length` | 600 | 生成长度（字符/词） |
| `--temps` | `0.7,1.0` | 逗号分隔的 temperature 列表 |
| `--top-k` | `0,40` | 逗号分隔的 top-k 列表 |
| `--top-p` | 1.0 | nucleus 阈值 |
| `--num` | 3 | 每组参数生成几条 |
| `--out-dir` | `results/samples` | 输出目录 |

---

## 八、生成结果的读法

以 `results/samples/lstm_char_base_gen.md` 为例：

```
happy families are all alike this brother and the better and beginning to drive
towards the position with her papers of his arms ...
```

- 开头两句能对上原著节奏（"happy families are all alike" 是著名开篇）；
- 后面开始出现"this brother and the better"这类语法正确但语义漂移的句子；
- 人名、对话格式基本正确，但长程逻辑会断。

这不是"模型坏了"，而是字符级 LSTM + 3500 步 + 3.45M 参数的真实能力边界。
GPT-2+LoRA 的样例明显更连贯，原因在下一篇讲。

---

## 九、常见坑

| 坑 | 现象 | 处理 |
|---|---|---|
| 忘记 `model.eval()` | 输出随机、重复 | 加载后立刻 eval |
| 词级不禁 `<unk>` | 文本里出现 `<unk>` | `ban_id=tokenizer.unk_id` |
| `top_k` 大于词表 | `topk` 报错 | 代码里 `min(top_k, V)` |
| prime 为空 | `encode` 返回空 | 回退到 `unk_id` |
| 固定 seed 但换设备 | 结果略有差异 | 报告里注明设备 |
| 只报一条最好样例 | 误导 | 每组参数都报，附指标 |

下一篇：[10-代码讲解-05-metrics](10-代码讲解-05-metrics.md)。
