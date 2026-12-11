"""正文清洗: 去掉目录页/版权页/网站水印/广告/页码/脚注, 保留章节标题(可选)。

清洗是"文件级过滤 + 块级过滤 + 行内清理"三层:
    1. 文件级: 目录、封面、版权页整文件丢弃(在 preprocess.py 中按 <title> 判断);
    2. 块级: 匹配水印/广告/出版社信息/脚注/孤立页码的段落丢弃;
    3. 行内: 去掉 [1] 这类脚注标记、零宽字符、多余空白。

正文里的"微博"“下载”“出版”等词是剧情内容, 因此不用宽泛关键词,
而用能精确命中水印的短语(bookdna、浙江出版集团、ISBN、成为作者 等)。
"""

from __future__ import annotations

import re
from typing import Iterable, List, Sequence, Tuple

# ---- 文件级: 这些 <title> 的文件整份不要 ----
SKIP_FILE_TITLES = {"丛书目录", "目录", "目 录", "封面", "cover", "版权页", "书名页"}

# ---- 块级: 命中任一即整块丢弃 ----
WATERMARK_PATTERNS = [
    r"bookdna",                      # 出版方网址/邮箱
    r"浙江出版集团",                  # 出版社信息
    r"互联网出版许可证",
    r"©\s*zhejiang",
    r"no\.\s*347\s*tiyuchang",
    r"isbn\s*[：:]",
    r"纸质版编目数据",
    r"版权信息",
    r"bookdna\.cn",
    r"成为作者",
    r"to be an author",
    r"本唐在线出版",
    r"新浪微博\s*[：:]",
    r"微信公众号\s*[：:]",
    r"如您发现本书内容错讹",
    r"z-?lib(rary)?\.?(sk|org|com|is)",
    r"\b1lib\b",
    r"^the end$",
    r"^全文完$",
    r"江南\s*著$",
    r"^龙族[ⅠⅡⅢⅣiv0-9]*[·・]",
]
_WATERMARK_RE = re.compile("|".join(f"(?:{p})" for p in WATERMARK_PATTERNS), re.IGNORECASE)

# 脚注块: 以 [1] / [1][2] 开头
_FOOTNOTE_RE = re.compile(r"^\[\d{1,3}\](?:\s*\[\d{1,3}\])*\s*")
# 行内脚注标记
_INLINE_FOOTNOTE_RE = re.compile(r"\[\d{1,3}\]")
# 孤立页码: 12 / · 12 · / — 12 — / 12 /80
_PAGE_NUM_RE = re.compile(r"^[\s\-—–·、.,，]*(?:第\s*)?\d{1,4}\s*(?:页)?[\s\-—–·、.,，]*$")
# 章节标题(用于可选的标题保留/过滤)
_HEADING_RE = re.compile(r"^(?:第[一二三四五六七八九十百零〇\d]+[幕章回]|序\s*[章幕言]|楔子|尾\s*声|开\s*篇|前传|正传|外传)")


def should_skip_file(title: str, blocks: Sequence[Tuple[str, str]]) -> bool:
    """目录/封面/版权页整文件跳过。"""
    t = title.strip().lower()
    if not blocks:
        return True
    if t in SKIP_FILE_TITLES or "目录" in t:
        return True
    if "版权" in t or "编目" in t:
        return True
    return False


def is_watermark(text: str) -> bool:
    return bool(_WATERMARK_RE.search(text))


def clean_block(text: str) -> str:
    """行内清理 + 去掉脚注/页码, 返回空串表示该块应丢弃。"""
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = text.replace("\u3000", " ")
    text = _INLINE_FOOTNOTE_RE.sub("", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = text.strip()
    if not text:
        return ""
    if _PAGE_NUM_RE.match(text):
        return ""
    if _FOOTNOTE_RE.match(text):
        return ""
    if is_watermark(text):
        return ""
    # 只剩标点的块(如单独的 "……")保留: 它们是原文的停顿, 对语言模型有用
    return text


def clean_sections(
    sections: Iterable[Tuple[str, Sequence[Tuple[str, str]]]],
    keep_headings: bool = True,
) -> Tuple[str, dict]:
    """把 (title, blocks) 序列清洗成用空行分隔的段落文本。

    返回 (清洗文本, 统计)。
    """
    paragraphs: List[str] = []
    dropped_files: List[str] = []
    n_blocks_in = n_blocks_out = 0
    n_headings = 0

    for title, blocks in sections:
        if should_skip_file(title, blocks):
            dropped_files.append(title or "<无标题>")
            continue
        for kind, text in blocks:
            n_blocks_in += 1
            cleaned = clean_block(text)
            if not cleaned:
                continue
            if kind == "h":
                if not keep_headings:
                    continue
                n_headings += 1
            # 连续重复段落去重(多卷合订本偶尔重复)
            if paragraphs and paragraphs[-1] == cleaned:
                continue
            paragraphs.append(cleaned)
            n_blocks_out += 1

    cleaned_text = "\n\n".join(paragraphs)
    stats = {
        "paragraphs": len(paragraphs),
        "headings_kept": n_headings,
        "blocks_in": n_blocks_in,
        "blocks_out": n_blocks_out,
        "dropped_files": dropped_files,
        "chars": len(cleaned_text),
        "cjk_chars": sum(1 for ch in cleaned_text if "\u4e00" <= ch <= "\u9fff"),
        "unique_chars": len(set(cleaned_text)),
    }
    return cleaned_text, stats


def strip_headings(text: str) -> str:
    """事后去掉以章节标题开头的整段(备用: 想只要正文时)。"""
    kept = [p for p in text.split("\n\n") if not _HEADING_RE.match(p)]
    return "\n\n".join(kept)
