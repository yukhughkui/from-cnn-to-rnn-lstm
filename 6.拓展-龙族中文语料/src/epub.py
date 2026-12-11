"""EPUB 解析: 按 spine 顺序抽取每个 XHTML 文件的标题与文本块。

用法:
    python -m src.epub --info        # 打印每个文件的标题/标题层级/首段, 便于核对结构
    python -m src.epub --dump raw.txt  # 导出未清洗的原始文本(块之间空行分隔)

设计:
    * 只依赖标准库 zipfile + lxml.html, 不引入 ebooklib;
    * 使用 OPF 的 manifest/spine 决定阅读顺序(而不是文件名排序);
    * 块级抽取(p / h1-h6 / li / blockquote), 保留段落边界,
      相邻的标题块(h1/h2/h3)合并成一行标题, 例如 "第一幕 卡塞尔之门 The Gate to Cassell"。
"""

from __future__ import annotations

import argparse
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from lxml import etree, html as LH

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_EPUB = (
    PROJECT_ROOT.parent
    / "龙族全套 共5册（龙族1火之晨曦 龙族2悼亡者之瞳 龙族3黑月之潮上册 "
      "龙族3黑月之潮中册 龙族3黑月之潮下册） (江南 [江南]) (z-library.sk, 1lib.sk, z-lib.sk).epub"
)

_NS = {
    "opf": "http://www.idpf.org/2007/opf",
    "cnt": "urn:oasis:names:tc:opendocument:xmlns:container",
}

_BLOCK_TAGS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "pre"}
_DROP_TAGS = {"head", "style", "script", "img", "svg", "image"}

_WS_RE = re.compile(r"[ \t\r\f\v]+")
_ZW_RE = re.compile("[\u200b\u200c\u200d\ufeff\u00ad]")


@dataclass
class Section:
    """一个 XHTML 文件对应的文档段(可能是一章、目录页或版权页)。"""

    href: str
    title: str
    blocks: List[Tuple[str, str]] = field(default_factory=list)   # (kind, text), kind: "h" | "p"

    @property
    def text(self) -> str:
        return "\n\n".join(t for _, t in self.blocks)


# --------------------------------------------------------------------------- #
# 1. OPF / spine
# --------------------------------------------------------------------------- #
def _opf_path(zf: zipfile.ZipFile) -> str:
    container = etree.fromstring(zf.read("META-INF/container.xml"))
    rootfile = container.find(".//cnt:rootfile", _NS)
    if rootfile is None:
        raise ValueError("container.xml 中找不到 rootfile")
    return rootfile.get("full-path")


def _spine_hrefs(zf: zipfile.ZipFile, opf_path: str) -> List[str]:
    opf = etree.fromstring(zf.read(opf_path))
    base = Path(opf_path).parent
    manifest: Dict[str, str] = {}
    for item in opf.findall(".//opf:manifest/opf:item", _NS):
        manifest[item.get("id")] = item.get("href")
    hrefs: List[str] = []
    for itemref in opf.findall(".//opf:spine/opf:itemref", _NS):
        href = manifest.get(itemref.get("idref"))
        if href:
            hrefs.append((base / href).as_posix())
    return hrefs


# --------------------------------------------------------------------------- #
# 2. 单个 XHTML -> blocks
# --------------------------------------------------------------------------- #
def _clean_inline(text: str) -> str:
    text = _ZW_RE.sub("", text)
    text = text.replace("\xa0", " ").replace("\u3000", " ")
    text = _WS_RE.sub(" ", text)
    return text.strip()


def _has_block_ancestor(el) -> bool:
    parent = el.getparent()
    while parent is not None:
        if isinstance(parent.tag, str) and parent.tag.lower() in _BLOCK_TAGS:
            return True
        parent = parent.getparent()
    return False


def parse_xhtml(raw: bytes) -> Tuple[str, List[Tuple[str, str]]]:
    """返回 (文档 <title>, blocks)。"""
    doc = LH.fromstring(raw)
    title_el = doc.find(".//title")
    title = _clean_inline(title_el.text or "") if title_el is not None else ""

    for el in list(doc.iter()):
        if isinstance(el.tag, str) and el.tag.lower() in _DROP_TAGS:
            el.drop_tree()

    body = doc.find(".//body")
    if body is None:
        return title, []

    blocks: List[Tuple[str, str]] = []
    for el in body.iter():
        if not isinstance(el.tag, str):
            continue
        tag = el.tag.lower()
        if tag not in _BLOCK_TAGS:
            continue
        if _has_block_ancestor(el):
            continue
        text = _clean_inline("".join(el.itertext()))
        if not text:
            continue
        kind = "h" if tag.startswith("h") and len(tag) == 2 and tag[1].isdigit() else "p"
        blocks.append((kind, text))

    # 相邻标题块合并成一行 (h1 幕 + h2/h3 章节名 + 英文副标题)
    merged: List[Tuple[str, str]] = []
    for kind, text in blocks:
        if kind == "h" and merged and merged[-1][0] == "h":
            merged[-1] = ("h", f"{merged[-1][1]} {text}")
        else:
            merged.append((kind, text))
    return title, merged


# --------------------------------------------------------------------------- #
# 3. 整本书
# --------------------------------------------------------------------------- #
def extract_sections(epub_path: str | Path = DEFAULT_EPUB) -> List[Section]:
    sections: List[Section] = []
    with zipfile.ZipFile(epub_path) as zf:
        for href in _spine_hrefs(zf, _opf_path(zf)):
            try:
                raw = zf.read(href)
            except KeyError:      # 少数包 spine 里引用了不存在的文件
                continue
            if not href.lower().endswith((".xhtml", ".html", ".htm")):
                continue
            title, blocks = parse_xhtml(raw)
            sections.append(Section(href=href, title=title, blocks=blocks))
    return sections


def sections_to_text(sections: List[Section]) -> str:
    parts: List[str] = []
    for sec in sections:
        if sec.blocks:
            parts.append("\n\n".join(t for _, t in sec.blocks))
    return "\n\n".join(parts)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="EPUB 结构与文本抽取")
    ap.add_argument("--epub", default=str(DEFAULT_EPUB))
    ap.add_argument("--info", action="store_true", help="打印每个文件的摘要")
    ap.add_argument("--dump", default="", help="导出未清洗文本到指定路径")
    args = ap.parse_args()

    sections = extract_sections(args.epub)
    if args.info:
        print(f"{'href':38s} {'title':34s} blocks  first-line")
        for sec in sections:
            first = sec.blocks[0][1][:40] if sec.blocks else ""
            print(f"{Path(sec.href).name:38s} {sec.title[:32]:34s} {len(sec.blocks):6d}  {first}")
        total = sum(len(sec.text) for sec in sections)
        print(f"\nsections={len(sections)} total_chars={total:,}")
    if args.dump:
        out = Path(args.dump)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(sections_to_text(sections), encoding="utf-8")
        print(f"dumped -> {out}")


if __name__ == "__main__":
    main()
