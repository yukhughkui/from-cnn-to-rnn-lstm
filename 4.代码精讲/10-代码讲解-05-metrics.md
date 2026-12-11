# 10 · 代码讲解 05：`src/metrics.py` 评估指标

> 文件：[`src/metrics.py`](../3.项目实现/src/metrics.py)
> 职责：纯 Python 实现 PPL/BPC、ROUGE-1/2/L、distinct、重复率，不依赖 `rouge-score` 等第三方库。
> 为什么自己写：指标口径必须完全可控，答辩时能解释每一个除法。

---

## 一、函数地图

| 行 | 函数 | 作用 |
|---|---|---|
| 23 | `tokenize` | 小写后按 `[a-z0-9']+` 切词 |
| 30 | `ppl_from_ce` | `exp(CE)` |
| 34 | `bpc_from_ce` | `CE / ln2`（token 与字符一一对应时） |
| 39 | `bpc_from_nll` | `总NLL / (字符数 × ln2)` |
| 46 | `_ngrams` | 生成 n-gram 计数器 |
| 50 | `rouge_n` | ROUGE-N 的 P/R/F |
| 61 | `_lcs` | 最长公共子序列长度（滚动数组） |
| 73 | `rouge_l` | ROUGE-L 的 P/R/F |
| 87 | `distinct_n` | 不重复 n-gram 比例 |
| 98 | `repetition_rate` | 重复 n-gram 比例 |
| 110 | `evaluate_generations` | 对一组生成文本算全部指标 |

---

## 二、PPL 与 BPC

```python
def ppl_from_ce(ce):
    return math.exp(ce)

def bpc_from_ce(ce):
    return ce / math.log(2.0)

def bpc_from_nll(total_nll_nats, n_chars):
    return total_nll_nats / (max(n_chars, 1) * math.log(2.0))
```

关系：

```
CE (nats/token) --exp--> PPL
CE (nats/token) --/ln2--> BPC   （仅当 1 token = 1 字符）
总NLL (nats) --/(字符数×ln2)--> BPC  （通用）
```

### 2.1 数值示例

字符级基准：

```
test CE = 1.2097510488409744 nats/char
PPL     = exp(1.2097510488409744) = 3.3526
BPC     = 1.2097510488409744 / 0.693147 = 1.7453
```

与 `results/metrics/lstm_char_base.json` 完全一致。

GPT-2：

```
test CE = 3.201396592458089 nats/token
PPL     = exp(3.201396592458089) = 24.5668   （按 BPE token）
BPC     = 总NLL / (96,070 字符 × ln2) = 1.1055
```

注意 GPT-2 的 PPL 24.57 和 LSTM 的 PPL 3.35 **不能直接比**，但 BPC 1.106 vs 1.745 可以比。

### 2.2 为什么 BPC 的分母必须是字符数

词级模型一个 token 可能覆盖 6 个字符，GPT-2 一个 BPE token 平均覆盖约 4 个字符。
如果按 token 算，词级模型天然占便宜。按字符算，分母统一，才是公平比较。

---

## 三、ROUGE-N

```python
def rouge_n(hyp, ref, n=1):
    h, r = _ngrams(tokenize(hyp), n), _ngrams(tokenize(ref), n)
    overlap = sum((h & r).values())
    p = overlap / max(sum(h.values()), 1)
    rec = overlap / max(sum(r.values()), 1)
    f = 2 * p * rec / (p + rec) if p + rec > 0 else 0.0
    return {"p": p, "r": rec, "f": f}
```

`Counter` 的 `&` 取交集，值取较小者，天然处理重复 n-gram。

例子：

```
hyp = "the happy family"
ref = "the happy family"
ROUGE-1: p=r=f=1.0
```

```
hyp = "the happy family"
ref = "the unhappy family"
ROUGE-1: 交集 {"the":1, "family":1, "happy":0, "unhappy":0} → 2/3
```

注意 `_WORD_RE = [a-z0-9']+` 会去掉标点，所以 `"family."` 和 `"family"` 算同一个词。
这是有意的：标点差异不应影响词汇重合度。

---

## 四、ROUGE-L

```python
def _lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]
```

标准 LCS 动态规划，用两行滚动数组，空间 `O(len(b))`，时间 `O(len(a) × len(b))`。
ROUGE-L 用 LCS 长度算 P/R/F，衡量"句序"而不是"词袋"。

### 4.1 为什么不用现成库

- `rouge-score` 默认按句切分、有 stemming，口径不透明；
- 本项目只需要"生成文本 vs 参考段落"的简单重合度，自己写 20 行足够；
- 答辩时能逐行解释，不会出现"库说 0.26 但不知道为什么"。

---

## 五、distinct 与重复率

```python
def distinct_n(texts, n=1):
    all_grams, uniq = 0, set()
    for t in texts:
        toks = tokenize(t)
        grams = [tuple(toks[i:i+n]) for i in range(len(toks)-n+1)]
        all_grams += len(grams)
        uniq.update(grams)
    return len(uniq) / max(all_grams, 1)

def repetition_rate(text, n=5):
    toks = tokenize(text)
    grams = [tuple(toks[i:i+n]) for i in range(len(toks)-n+1)]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)
```

- `distinct-2` 越高，二元组越多样；GPT-2 的 0.985~0.991 明显高于 LSTM 的 0.918~0.946；
- `rep5` 是"重复 5-gram 的比例"，LSTM 全部为 0.000，说明这批样例没有明显复读；
  但 `word_mf1` 是 0.005，说明大词表模型反而更容易陷入局部重复。

> 注意：distinct 高不一定是好事，胡言乱语也能很高。它必须和 ROUGE、人工评分一起看。

---

## 六、`evaluate_generations`：对参考取最大

```python
def evaluate_generations(generated, references):
    r1 = [max(rouge_n(g, r, 1)["f"] for r in references) for g in generated]
    r2 = [max(rouge_n(g, r, 2)["f"] for r in references) for g in generated]
    rl = [max(rouge_l(g, r)["f"] for r in references) for g in generated]
    return {
        "rouge1_f": sum(r1) / len(r1),
        "rouge2_f": sum(r2) / len(r2),
        "rougeL_f": sum(rl) / len(rl),
        "distinct1": distinct_n(generated, 1),
        "distinct2": distinct_n(generated, 2),
        "rep5": sum(repetition_rate(g, 5) for g in generated) / len(generated),
        "n_words": sum(len(tokenize(g)) for g in generated) / len(generated),
    }
```

为什么对 6 个参考段取 `max`：

- 开放式生成没有唯一正确答案；
- 生成文本可能碰巧贴近测试集的某一段；
- 取最大值 = "至少和某一个参考段有多像"，比取平均更宽容，也更符合"风格贴合"的语义。

这个口径必须在报告里写清楚，否则读者会误以为 ROUGE 是"正确率"。

---

## 七、结果怎么读

| 系统 | ROUGE-1 | ROUGE-2 | ROUGE-L | distinct-2 | rep5 |
|---|---|---|---|---|---|
| LSTM char | 0.268 | 0.036 | 0.148 | 0.934 | 0.000 |
| LSTM word | 0.271 | 0.058 | 0.150 | 0.928 | 0.000 |
| GPT-2 零样本 | 0.194 | 0.019 | 0.094 | 0.991 | 0.000 |
| GPT-2 + LoRA | 0.264 | 0.024 | 0.134 | 0.985 | 0.000 |

三个反直觉点：

1. **GPT-2 零样本 ROUGE 最低**：它写的是"自己的英语"，不是 19 世纪小说英语，词汇重合自然低；
2. **LSTM 的 ROUGE 不低**：它大量复用训练集高频词（"he""she""the"），词汇重合高，但句子可能不通；
3. **distinct 与质量不是正相关**：零样本 distinct 最高，但跑题最严重。

所以结论只能这样下：**BPC 看拟合，ROUGE 看词汇贴近，distinct/rep 看退化，人工看连贯**，四者缺一不可。

---

## 八、常见坑

| 坑 | 现象 | 处理 |
|---|---|---|
| 用 PPL 横比不同粒度 | 词级 PPL 82 看着很差 | 换 BPC |
| ROUGE 参考用训练集 | 分数虚高 | 只用测试集参考段 |
| 不分词直接算字符重合 | 英文 ROUGE 偏高 | 先 `tokenize` |
| distinct 只算一条样本 | 方差大 | 对多条样本汇总 |
| 重复率用 1-gram | 几乎总是 0 | 用 5-gram 才有区分度 |

下一篇：[11-代码讲解-06-pretrained](11-代码讲解-06-pretrained.md)。
