"""文本生成质量评估指标(纯 Python 实现, 不依赖第三方评分库)。

包含:
    * perplexity / bits-per-character: 从交叉熵换算;
    * ROUGE-1 / ROUGE-2 / ROUGE-L: 生成文本与参考文段的 n-gram / 最长公共子序列重合度;
    * distinct-1 / distinct-2: 生成文本的多样性;
    * repetition: 重复 5-gram 的比例, 用于衡量 LSTM 常见的"复读"退化。

由于开放式生成没有唯一参考答案, ROUGE 这里采用"生成文本 vs 测试集若干参考文段取最大值"
的做法, 用于衡量风格/词汇贴合程度, 而不是判断正确与否。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Sequence

_WORD_RE = re.compile(r"[a-z0-9']+")


def tokenize(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


# --------------------------------------------------------------------------- #
# 1. 交叉熵 -> PPL / BPC
# --------------------------------------------------------------------------- #
def ppl_from_ce(ce_nats_per_token: float) -> float:
    return math.exp(ce_nats_per_token)


def bpc_from_ce(ce_nats_per_token: float) -> float:
    """bits per character = nats/token / ln2 (token 与字符一一对应时)。"""
    return ce_nats_per_token / math.log(2.0)


def bpc_from_nll(total_nll_nats: float, n_chars: int) -> float:
    return total_nll_nats / (max(n_chars, 1) * math.log(2.0))


# --------------------------------------------------------------------------- #
# 2. ROUGE
# --------------------------------------------------------------------------- #
def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def rouge_n(hyp: str, ref: str, n: int = 1) -> Dict[str, float]:
    h, r = _ngrams(tokenize(hyp), n), _ngrams(tokenize(ref), n)
    if not h or not r:
        return {"p": 0.0, "r": 0.0, "f": 0.0}
    overlap = sum((h & r).values())
    p = overlap / max(sum(h.values()), 1)
    rec = overlap / max(sum(r.values()), 1)
    f = 2 * p * rec / (p + rec) if p + rec > 0 else 0.0
    return {"p": p, "r": rec, "f": f}


def _lcs(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def rouge_l(hyp: str, ref: str) -> Dict[str, float]:
    ha, rb = tokenize(hyp), tokenize(ref)
    if not ha or not rb:
        return {"p": 0.0, "r": 0.0, "f": 0.0}
    lcs = _lcs(ha, rb)
    p = lcs / len(ha)
    rec = lcs / len(rb)
    f = 2 * p * rec / (p + rec) if p + rec > 0 else 0.0
    return {"p": p, "r": rec, "f": f}


# --------------------------------------------------------------------------- #
# 3. 多样性与重复度
# --------------------------------------------------------------------------- #
def distinct_n(texts: List[str], n: int = 1) -> float:
    """不同 n-gram 占全部 n-gram 的比例, 越高越多样。"""
    all_grams, uniq = 0, set()
    for t in texts:
        toks = tokenize(t)
        grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
        all_grams += len(grams)
        uniq.update(grams)
    return len(uniq) / max(all_grams, 1)


def repetition_rate(text: str, n: int = 5) -> float:
    """重复 n-gram 的比例(1 - distinct_n)。"""
    toks = tokenize(text)
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


# --------------------------------------------------------------------------- #
# 4. 综合评估
# --------------------------------------------------------------------------- #
def evaluate_generations(
    generated: List[str], references: List[str]
) -> Dict[str, float]:
    """对一组生成文本计算 ROUGE(对参考取最大)、多样性、重复度。"""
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
