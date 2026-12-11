"""中文字符级数据: 词表、固定长度序列、train/val/test 切分。

与安娜项目的 data.py 结构一致, 但按中文适配:
    * 字符级分词(中文没有空格, 字符级最自然), 词表 = 训练集中出现过的字符;
    * 不再做小写化/英文标点归一化, 保留中文标点(它们携带语气信息);
    * 按文本位置顺序切分 train/val/test, 避免同一段落横跨两个集合造成信息泄漏。
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_TXT = PROJECT_ROOT / "data" / "processed" / "longzu_clean.txt"

UNK = "<unk>"


# --------------------------------------------------------------------------- #
# 1. 字符级分词器
# --------------------------------------------------------------------------- #
@dataclass
class Tokenizer:
    itos: List[str]
    level: str = "char"

    def __post_init__(self) -> None:
        self.stoi: Dict[str, int] = {s: i for i, s in enumerate(self.itos)}
        self.unk_id = self.stoi.get(UNK, 0)

    def __len__(self) -> int:
        return len(self.itos)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> List[int]:
        return [self.stoi.get(ch, self.unk_id) for ch in text]

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self.itos[i] for i in ids)

    def to_json(self) -> Dict:
        return {"level": self.level, "itos": self.itos}

    @classmethod
    def from_json(cls, obj: Dict) -> "Tokenizer":
        return cls(itos=obj["itos"], level=obj.get("level", "char"))


def build_char_tokenizer(text: str, min_freq: int = 1) -> Tokenizer:
    """按字符频次建词表; 训练集里出现次数 < min_freq 的字符归为 <unk>。"""
    counter = Counter(text)
    chars = sorted(ch for ch, c in counter.items() if c >= min_freq)
    return Tokenizer(itos=[UNK] + chars, level="char")


# --------------------------------------------------------------------------- #
# 2. 文本切分
# --------------------------------------------------------------------------- #
def split_text(
    text: str, val_frac: float = 0.05, test_frac: float = 0.05
) -> Tuple[str, str, str]:
    n = len(text)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    return (
        text[: n - n_val - n_test],
        text[n - n_val - n_test : n - n_test],
        text[n - n_test :],
    )


# --------------------------------------------------------------------------- #
# 3. 固定长度序列 + 错一位标签
# --------------------------------------------------------------------------- #
def make_sequences(ids: Sequence[int], seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """切成不重叠的 (seq_len + 1) 片段, x = 前 seq_len 个, y 错一位。"""
    n_chunks = len(ids) // (seq_len + 1)
    if n_chunks <= 0:
        raise ValueError(f"文本太短: {len(ids)} 个 token, seq_len={seq_len}")
    arr = np.asarray(ids[: n_chunks * (seq_len + 1)], dtype=np.int64)
    arr = arr.reshape(n_chunks, seq_len + 1)
    return arr[:, :-1], arr[:, 1:]


class SequenceDataset(Dataset):
    """字符级片段数据集, 同时记录每段对应的字符数(用于 bits-per-character)。"""

    def __init__(self, x: np.ndarray, y: np.ndarray, char_lens: np.ndarray | None = None):
        self.x = torch.as_tensor(x, dtype=torch.long)
        self.y = torch.as_tensor(y, dtype=torch.long)
        if char_lens is None:
            char_lens = np.full(len(x), x.shape[1], dtype=np.int64)
        self.char_lens = torch.as_tensor(char_lens, dtype=torch.long)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx], self.char_lens[idx]


def build_datasets(
    text: str,
    tokenizer: Tokenizer,
    seq_len: int,
    val_frac: float = 0.05,
    test_frac: float = 0.05,
) -> Tuple[SequenceDataset, SequenceDataset, SequenceDataset, Dict]:
    train_text, val_text, test_text = split_text(text, val_frac, test_frac)
    parts = {}
    for name, split in (("train", train_text), ("val", val_text), ("test", test_text)):
        ids = tokenizer.encode(split)
        x, y = make_sequences(ids, seq_len)
        parts[name] = (SequenceDataset(x, y), len(ids))

    stats = {
        "n_chars_clean": len(text),
        "n_train_tokens": parts["train"][1],
        "n_val_tokens": parts["val"][1],
        "n_test_tokens": parts["test"][1],
        "vocab_size": tokenizer.vocab_size,
        "seq_len": seq_len,
        "n_train_chunks": len(parts["train"][0]),
        "n_val_chunks": len(parts["val"][0]),
        "n_test_chunks": len(parts["test"][0]),
    }
    return parts["train"][0], parts["val"][0], parts["test"][0], stats


# --------------------------------------------------------------------------- #
# 4. 读写
# --------------------------------------------------------------------------- #
def read_clean_text(path: str | Path = CLEAN_TXT) -> str:
    return Path(path).read_text(encoding="utf-8")


def read_stats(path: str | Path = PROJECT_ROOT / "data" / "processed" / "preprocess_stats.json") -> Dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
