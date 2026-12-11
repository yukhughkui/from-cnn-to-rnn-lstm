"""中文生成质量指标(字符级, 纯 Python 实现)。

    * distinct-1/2: 不重复字符/字符二元组的比例, 衡量多样性;
    * repetition: 重复 8-gram 的比例, 用来量化 LSTM 常见的"复读"退化;
    * ROUGE-1/2/L: 生成文本与测试集参考段落(字符级 n-gram / 最长公共子序列)的重合度,
      开放式生成没有唯一答案, 这里取"与若干参考段落的最大值", 只用于衡量文风贴合度。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Sequence

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def tokenize(text: str) -> List[str]:
    """按字符切分, 去掉所有空白。"""
    return [ch for ch in text if not ch.isspace()]


def cjk_ratio(text: str) -> float:
    toks = tokenize(text)
    if not toks:
        return 0.0
    return sum(1 for ch in toks if _CJK_RE.match(ch)) / len(toks)


def ppl_from_ce(ce_nats_per_token: float) -> float:
    return math.exp(ce_nats_per_token)


def bpc_from_nll(total_nll_nats: float, n_chars: int) -> float:
    return total_nll_nats / (max(n_chars, 1) * math.log(2.0))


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
    p, rec = lcs / len(ha), lcs / len(rb)
    f = 2 * p * rec / (p + rec) if p + rec > 0 else 0.0
    return {"p": p, "r": rec, "f": f}


def distinct_n(texts: List[str], n: int = 1) -> float:
    total, uniq = 0, set()
    for t in texts:
        toks = tokenize(t)
        grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
        total += len(grams)
        uniq.update(grams)
    return len(uniq) / max(total, 1)


def repetition_rate(text: str, n: int = 8) -> float:
    toks = tokenize(text)
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


def evaluate_generations(generated: List[str], references: List[str]) -> Dict[str, float]:
    r1 = [max(rouge_n(g, r, 1)["f"] for r in references) for g in generated]
    r2 = [max(rouge_n(g, r, 2)["f"] for r in references) for g in generated]
    rl = [max(rouge_l(g, r)["f"] for r in references) for g in generated]
    return {
        "rouge1_f": sum(r1) / len(r1),
        "rouge2_f": sum(r2) / len(r2),
        "rougeL_f": sum(rl) / len(rl),
        "distinct1": distinct_n(generated, 1),
        "distinct2": distinct_n(generated, 2),
        "rep8": sum(repetition_rate(g, 8) for g in generated) / len(generated),
        "cjk_ratio": sum(cjk_ratio(g) for g in generated) / len(generated),
        "n_chars": sum(len(tokenize(g)) for g in generated) / len(generated),
    }
