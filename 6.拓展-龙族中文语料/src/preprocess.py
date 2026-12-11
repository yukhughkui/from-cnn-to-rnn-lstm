"""预处理流水线: EPUB -> 原始文本 -> 清洗文本 + 统计。

用法:
    python -m src.preprocess                 # 保留章节标题(默认)
    python -m src.preprocess --no-headings   # 只保留正文段落
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .clean import clean_sections
from .epub import DEFAULT_EPUB, extract_sections, sections_to_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_TXT = PROJECT_ROOT / "data" / "raw" / "longzu_raw.txt"
CLEAN_TXT = PROJECT_ROOT / "data" / "processed" / "longzu_clean.txt"
STATS_JSON = PROJECT_ROOT / "data" / "processed" / "preprocess_stats.json"


def run(epub_path: str | Path = DEFAULT_EPUB, keep_headings: bool = True) -> dict:
    sections = extract_sections(epub_path)
    raw_text = sections_to_text(sections)
    RAW_TXT.parent.mkdir(parents=True, exist_ok=True)
    RAW_TXT.write_text(raw_text, encoding="utf-8")

    cleaned, stats = clean_sections(
        [(sec.title, sec.blocks) for sec in sections], keep_headings=keep_headings
    )
    CLEAN_TXT.parent.mkdir(parents=True, exist_ok=True)
    CLEAN_TXT.write_text(cleaned, encoding="utf-8")

    stats.update({
        "epub": Path(epub_path).name,
        "sections": len(sections),
        "raw_chars": len(raw_text),
        "keep_headings": keep_headings,
    })
    STATS_JSON.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="龙族 EPUB 文本抽取与清洗")
    ap.add_argument("--epub", default=str(DEFAULT_EPUB))
    ap.add_argument("--no-headings", action="store_true", help="丢弃章节标题段")
    args = ap.parse_args()
    stats = run(args.epub, keep_headings=not args.no_headings)
    print(json.dumps({k: v for k, v in stats.items() if k != "dropped_files"},
                     ensure_ascii=False, indent=2))
    print("dropped files:", stats["dropped_files"])


if __name__ == "__main__":
    main()
