"""数据预处理与序列构造模块。

流程:
    原始 Gutenberg 文本
        -> 裁掉版权/捐赠声明等非正文内容
        -> 清洗(去斜体标记/换行重排/去掉章节标题/可选小写化)
        -> 分词(字符级 or 词级)
        -> 按 (seq_len + 1) 切分为固定长度片段, x = [0:seq_len], y = [1:seq_len+1]
        -> train / val / test 按文本位置切分(避免信息泄漏)

所有函数都不依赖框架, 便于单元测试和复用。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Gutenberg 正文结束标记
END_MARKERS = [
    "*** END OF THIS PROJECT GUTENBERG EBOOK",
    "***END OF THIS PROJECT GUTENBERG EBOOK",
    "End of the Project Gutenberg",
]
START_MARKERS = [
    "*** START OF THIS PROJECT GUTENBERG EBOOK",
    "***START OF THIS PROJECT GUTENBERG EBOOK",
]

# 章节标题行, 例如 "Chapter 12" / "PART TWO"
_HEADING_RE = re.compile(r"^(?:chapter\s+\d+|part\s+[ivxl]+|part\s+[a-z]+)\s*$", re.IGNORECASE)
_WS_RE = re.compile(r"[ \t]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")


# --------------------------------------------------------------------------- #
# 1. 原始读取 + 正文裁剪
# --------------------------------------------------------------------------- #
def read_raw(path: str | Path) -> str:
    """读取文本, 统一换行为 \\n。"""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def strip_boilerplate(text: str) -> str:
    """裁掉 Gutenberg 版权 / 捐赠声明等非正文内容。

    优先用官方 START/END 标记; 若文件已被裁剪过(无 START 标记),
    则从第一个 "Chapter 1" 开始, 到 END 标记为止。
    """
    upper = text
    # 结束位置
    end_idx = len(upper)
    for marker in END_MARKERS:
        pos = upper.upper().find(marker.upper())
        if pos != -1:
            end_idx = min(end_idx, pos)
            break

    # 起始位置: 有 START 标记则用标记后的内容, 否则定位 "Chapter 1"
    start_idx = 0
    for marker in START_MARKERS:
        pos = upper.upper().find(marker.upper())
        if pos != -1:
            start_idx = upper.find("\n", pos) + 1
            break
    if start_idx == 0:
        m = re.search(r"(?im)^chapter\s+1\s*$", upper)
        if m:
            start_idx = m.start()

    return upper[start_idx:end_idx].strip("\n")


# --------------------------------------------------------------------------- #
# 2. 清洗
# --------------------------------------------------------------------------- #
def clean_text(text: str, lowercase: bool = True) -> str:
    """清洗并重排段落。

    - 去掉 Gutenberg 的斜体标记 ``_`` 与反引号 `` ` ``
    - 去掉 "Chapter N" / "PART X" 这类章节标题行(仅保留正文)
    - 把硬换行(hard wrap)的段落重新拼回一行, 段落之间保留一个空行
    - 合并多余空白, 统一为 ASCII 标点
    - 可选小写化(英文字母统一大小写)
    """
    text = text.replace("_", "").replace("`", "")
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2014", "--").replace("\u2013", "-")
    text = text.replace("\xa0", " ")

    paragraphs: List[str] = []
    for block in re.split(r"\n\s*\n", text):
        lines = [ln.strip() for ln in block.split("\n")]
        lines = [ln for ln in lines if ln]
        if not lines:
            continue
        # 丢弃纯章节标题段落
        if len(lines) <= 2 and all(_HEADING_RE.match(ln) for ln in lines):
            continue
        para = " ".join(lines)
        para = _WS_RE.sub(" ", para).strip()
        if para:
            paragraphs.append(para)

    cleaned = "\n\n".join(paragraphs)
    cleaned = _MULTI_NL_RE.sub("\n\n", cleaned)
    if lowercase:
        cleaned = cleaned.lower()
    return cleaned


# --------------------------------------------------------------------------- #
# 3. 分词器
# --------------------------------------------------------------------------- #
@dataclass
class Tokenizer:
    """极简分词器: 字符级 / 词级, 带 <unk>。"""

    itos: List[str]
    level: str = "char"          # "char" | "word"

    def __post_init__(self) -> None:
        self.stoi: Dict[str, int] = {s: i for i, s in enumerate(self.itos)}
        self.unk_id = self.stoi.get("<unk>", 0)

    def __len__(self) -> int:
        return len(self.itos)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    # ---- 编码 ----
    def encode(self, text: str) -> List[int]:
        if self.level == "char":
            return [self.stoi.get(ch, self.unk_id) for ch in text]
        return [self.stoi.get(w, self.unk_id) for w in word_tokenize(text)]

    def decode(self, ids: Sequence[int]) -> str:
        if self.level == "char":
            return "".join(self.itos[i] for i in ids)
        return " ".join(self.itos[i] for i in ids)

    def to_json(self) -> Dict:
        return {"level": self.level, "itos": self.itos}

    @classmethod
    def from_json(cls, obj: Dict) -> "Tokenizer":
        return cls(itos=obj["itos"], level=obj["level"])


_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)*|[0-9]+|[^\sa-z0-9']|'")


def word_tokenize(text: str) -> List[str]:
    """词级分词: 单词(保留 don't / oblonsky's 这类缩写) / 数字 / 单个标点。"""
    return _WORD_RE.findall(text.lower())


def build_char_tokenizer(text: str) -> Tokenizer:
    chars = sorted(set(text))
    return Tokenizer(itos=chars + ["<unk>"], level="char")


def build_word_tokenizer(text: str, min_freq: int = 3) -> Tokenizer:
    from collections import Counter

    counter = Counter(word_tokenize(text))
    words = sorted([w for w, c in counter.items() if c >= min_freq])
    return Tokenizer(itos=["<unk>"] + words, level="word")


# --------------------------------------------------------------------------- #
# 4. 固定长度序列 + 错一位目标
# --------------------------------------------------------------------------- #
def make_sequences(ids: Sequence[int], seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """把一维 id 序列切成 (n_chunks, seq_len+1) 的片段。

    x = chunk[:-1] (输入), y = chunk[1:] (错一位的目标标签)。
    步长 = seq_len, 即互不重叠的滑动窗口, 保证验证集困惑度可复现。
    """
    n_chunks = len(ids) // (seq_len + 1)
    if n_chunks <= 0:
        raise ValueError(f"文本太短: {len(ids)} 个 token, seq_len={seq_len}")
    arr = np.asarray(ids[: n_chunks * (seq_len + 1)], dtype=np.int64)
    arr = arr.reshape(n_chunks, seq_len + 1)
    return arr[:, :-1], arr[:, 1:]


class SequenceDataset(Dataset):
    """固定长度序列数据集; 同时记录每个片段对应的原始字符数(用于 BPC)。"""

    def __init__(self, x: np.ndarray, y: np.ndarray, char_lens: np.ndarray | None = None):
        self.x = torch.as_tensor(x, dtype=torch.long)
        self.y = torch.as_tensor(y, dtype=torch.long)
        if char_lens is None:
            char_lens = np.ones(len(x), dtype=np.int64)
        self.char_lens = torch.as_tensor(char_lens, dtype=torch.long)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx], self.char_lens[idx]


def chunk_char_lens(n_chars: int, seq_len: int, n_chunks: int) -> np.ndarray:
    """字符级: 每个片段固定对应 seq_len 个字符。"""
    assert n_chars >= n_chunks * seq_len
    return np.full(n_chunks, seq_len, dtype=np.int64)


def chunk_char_lens_word(text: str, seq_len: int, n_chunks: int) -> np.ndarray:
    """词级: 统计每个片段覆盖的原始字符数, 用于计算 bits-per-character。

    纯标点也会被当作一个 token, 为了让 char_lens 与 token 对齐,
    这里按 word_tokenize 的顺序累计每个 token 消耗的字符数(含尾部空白)。
    """
    tokens = list(_WORD_RE.finditer(text.lower()))
    lens = np.zeros(n_chunks, dtype=np.int64)
    prev_end = 0
    for i, m in enumerate(tokens):
        chunk = i // seq_len
        if chunk >= n_chunks:
            break
        lens[chunk] += m.end() - prev_end   # 包含 token 之间的空格
        prev_end = m.end()
    return lens


# --------------------------------------------------------------------------- #
# 5. 构建数据集
# --------------------------------------------------------------------------- #
def build_datasets(
    cleaned_text: str,
    tokenizer: Tokenizer,
    seq_len: int,
    val_frac: float = 0.05,
    test_frac: float = 0.05,
) -> Tuple[SequenceDataset, SequenceDataset, SequenceDataset, Dict]:
    """按文本位置切分 train/val/test, 再分别切成固定长度序列。"""
    n = len(cleaned_text)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    train_text = cleaned_text[: n - n_val - n_test]
    val_text = cleaned_text[n - n_val - n_test : n - n_test]
    test_text = cleaned_text[n - n_test :]

    ids_train = tokenizer.encode(train_text)
    ids_val = tokenizer.encode(val_text)
    ids_test = tokenizer.encode(test_text)

    x_tr, y_tr = make_sequences(ids_train, seq_len)
    x_va, y_va = make_sequences(ids_val, seq_len)
    x_te, y_te = make_sequences(ids_test, seq_len)

    def lens(ids_len: int, n_chunks: int) -> np.ndarray:
        if tokenizer.level == "char":
            return chunk_char_lens(ids_len, seq_len, n_chunks)
        raise ValueError("词级 char_lens 需传入原文")

    if tokenizer.level == "char":
        ds_tr = SequenceDataset(x_tr, y_tr, lens(len(ids_train), len(x_tr)))
        ds_va = SequenceDataset(x_va, y_va, lens(len(ids_val), len(x_va)))
        ds_te = SequenceDataset(x_te, y_te, lens(len(ids_test), len(x_te)))
    else:
        ds_tr = SequenceDataset(x_tr, y_tr, chunk_char_lens_word(train_text, seq_len, len(x_tr)))
        ds_va = SequenceDataset(x_va, y_va, chunk_char_lens_word(val_text, seq_len, len(x_va)))
        ds_te = SequenceDataset(x_te, y_te, chunk_char_lens_word(test_text, seq_len, len(x_te)))

    stats = {
        "n_chars_clean": n,
        "n_train_tokens": int(len(ids_train)),
        "n_val_tokens": int(len(ids_val)),
        "n_test_tokens": int(len(ids_test)),
        "vocab_size": tokenizer.vocab_size,
        "tokenizer": tokenizer.level,
        "seq_len": seq_len,
        "n_train_chunks": int(len(ds_tr)),
        "n_val_chunks": int(len(ds_va)),
        "n_test_chunks": int(len(ds_te)),
        "train_chars": int(sum(ds_tr.char_lens).item()),
        "val_chars": int(sum(ds_va.char_lens).item()),
        "test_chars": int(sum(ds_te.char_lens).item()),
    }
    return ds_tr, ds_va, ds_te, stats


def split_text(
    cleaned_text: str, val_frac: float = 0.05, test_frac: float = 0.05
) -> Tuple[str, str, str]:
    """按文本位置顺序切分 train/val/test (与 build_datasets 完全一致)。"""
    n = len(cleaned_text)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    return (
        cleaned_text[: n - n_val - n_test],
        cleaned_text[n - n_val - n_test : n - n_test],
        cleaned_text[n - n_test :],
    )


def load_pipeline(
    raw_path: str | Path = PROJECT_ROOT / "anna.txt",
    out_dir: str | Path = PROJECT_ROOT / "data" / "processed",
    lowercase: bool = True,
) -> Tuple[str, Dict]:
    """完整预处理流水线: 读取 -> 裁正文 -> 清洗 -> 落盘, 返回清洗文本和统计。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = read_raw(raw_path)
    body = strip_boilerplate(raw)
    cleaned = clean_text(body, lowercase=lowercase)
    (out_dir / "anna_clean.txt").write_text(cleaned, encoding="utf-8")

    stats = {
        "raw_chars": len(raw),
        "body_chars": len(body),
        "clean_chars": len(cleaned),
        "paragraphs": cleaned.count("\n\n") + 1,
        "vocab_char": len(set(cleaned)),
        "lowercase": lowercase,
    }
    (out_dir / "preprocess_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return cleaned, stats


def read_clean_text(path: str | Path = PROJECT_ROOT / "data" / "processed" / "anna_clean.txt") -> str:
    return Path(path).read_text(encoding="utf-8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Anna Karenina 预处理")
    parser.add_argument("--raw", default=str(PROJECT_ROOT / "anna.txt"))
    parser.add_argument("--keep-case", action="store_true", help="不做小写化")
    args = parser.parse_args()
    _, st = load_pipeline(args.raw, lowercase=not args.keep_case)
    print(json.dumps(st, ensure_ascii=False, indent=2))
    tok = build_char_tokenizer(read_clean_text())
    print("char vocab:", tok.vocab_size, "".join(tok.itos))
    wtok = build_word_tokenizer(read_clean_text())
    print("word vocab(min_freq=3):", wtok.vocab_size)
