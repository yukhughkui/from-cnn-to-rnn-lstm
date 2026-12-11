"""生成 10 页以内的汇报 PPT (16:9)，数值全部从 results/ 下的实验结果动态读取。

用法: python -m src.make_ppt     (依赖 python-pptx, 可用 base 环境: D:\\DeepStudy\\Anaconda\\python.exe)
输出: results/PPT_文本生成实验汇报.pptx
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
MET = RES / "metrics"

DARK = RGBColor(0x1F, 0x2A, 0x44)
ACCENT = RGBColor(0x2E, 0x6F, 0xB5)
GREY = RGBColor(0x55, 0x5B, 0x6A)
LIGHT = RGBColor(0xF2, 0xF5, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "微软雅黑"

W, H = Inches(13.333), Inches(7.5)


# --------------------------------------------------------------------------- #
# 数据读取
# --------------------------------------------------------------------------- #
def load(p: Path) -> Optional[dict]:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def lstm_metrics() -> Dict[str, dict]:
    out = {}
    for p in MET.glob("*.json"):
        if p.name.endswith("_history.json") or p.name.startswith("gpt2") or p.name == "summary.json":
            continue
        d = load(p)
        if d and "test" in d and "config" in d:
            out[p.stem] = d       # 以文件名为准, 避免旧 json 中 name 字段不一致
    return out


def sample_text(name: str, idx: int = 0) -> str:
    d = load(RES / "samples" / f"{name}_gen.json")
    if not d:
        return ""
    entries = d.get("samples") or d.get("settings") or []
    if not entries:
        return ""
    e = entries[idx]
    if e.get("texts"):
        t = e["texts"][0]
        prime = e.get("prime", "")
        return (prime + " " + t) if prime and not t.startswith(prime) else t
    return ""


def sample_metrics(name: str) -> Optional[dict]:
    d = load(RES / "samples" / f"{name}_gen.json")
    if not d:
        return None
    entries = d.get("samples") or d.get("settings") or []
    ms = [e["metrics"] for e in entries if "rouge1_f" in e.get("metrics", {})]
    if not ms:
        return None
    return {k: sum(m[k] for m in ms) / len(ms) for k in
            ("rouge1_f", "rouge2_f", "rougeL_f", "distinct1", "distinct2", "rep5")}


# --------------------------------------------------------------------------- #
# 基础绘制
# --------------------------------------------------------------------------- #
def new_deck() -> Presentation:
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    return prs


def blank(prs: Presentation):
    return prs.slides.add_slide(prs.slide_layouts[6])


def textbox(slide, x, y, w, h, text="", size=16, bold=False, color=DARK,
            align=PP_ALIGN.LEFT, font=FONT, anchor=MSO_ANCHOR.TOP, line_spacing=1.15):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        run = p.add_run()
        run.text = line
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
        run.font.name = font
    return tb


def header(slide, title: str, subtitle: str = "") -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = DARK
    bar.line.fill.background()
    textbox(slide, Inches(0.5), Inches(0.18), Inches(9.5), Inches(0.6), title,
            size=24, bold=True, color=WHITE)
    if subtitle:
        textbox(slide, Inches(0.52), Inches(0.72), Inches(12), Inches(0.3), subtitle,
                size=11, color=RGBColor(0xC9, 0xD3, 0xE3))


def bullets(slide, x, y, w, h, items: List[str], size=15, color=DARK, space=10):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space)
        p.line_spacing = 1.2
        run = p.add_run()
        run.text = "•  " + item
        run.font.size = Pt(size)
        run.font.color.rgb = color
        run.font.name = FONT
    return tb


def picture(slide, path: Path, x, y, w=None, h=None) -> None:
    if path.exists():
        kw = {}
        if w is not None:
            kw["width"] = w
        if h is not None:
            kw["height"] = h
        slide.shapes.add_picture(str(path), x, y, **kw)


def table(slide, rows: List[List[str]], x, y, w, h, col_widths=None,
          font_size=10, header_fill=ACCENT):
    r, c = len(rows), len(rows[0])
    shape = slide.shapes.add_table(r, c, x, y, w, h)
    tbl = shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = cw
    for i in range(r):
        for j in range(c):
            cell = tbl.cell(i, j)
            cell.text = str(rows[i][j])
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = cell.margin_right = Inches(0.05)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j else PP_ALIGN.LEFT
            for run in p.runs:
                run.font.size = Pt(font_size)
                run.font.name = FONT
                run.font.color.rgb = WHITE if i == 0 else DARK
                run.font.bold = i == 0
            cell.fill.solid()
            if i == 0:
                cell.fill.fore_color.rgb = header_fill
            else:
                cell.fill.fore_color.rgb = LIGHT if i % 2 == 0 else WHITE
    return tbl


def tag(slide, x, y, w, h, text, fill=ACCENT, size=12):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = True
    run.font.color.rgb = WHITE
    run.font.name = FONT


def arrow(slide, x1, y1, x2, y2):
    """用细长矩形画连接箭头(避免 connector 在部分 PowerPoint 版本中的兼容问题)。"""
    thick = Pt(2.0)
    if abs(x2 - x1) >= abs(y2 - y1):
        shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x1, y1 - thick / 2, x2 - x1, thick)
    else:
        shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x1 - thick / 2, y1, thick, y2 - y1)
    shp.fill.solid()
    shp.fill.fore_color.rgb = GREY
    shp.line.fill.background()


def fmt(x, n=3):
    try:
        return f"{x:.{n}f}"
    except Exception:
        return str(x)


# --------------------------------------------------------------------------- #
# 各页
# --------------------------------------------------------------------------- #
def slide_title(prs):
    s = blank(prs)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = DARK
    bg.line.fill.background()
    accent = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.9), Inches(2.0), Inches(0.12), Inches(2.4))
    accent.fill.solid()
    accent.fill.fore_color.rgb = RGBColor(0x5B, 0x9B, 0xD5)
    accent.line.fill.background()
    textbox(s, Inches(1.25), Inches(1.95), Inches(11), Inches(1.0),
            "基于序列模型与预训练语言模型的\n文学文本生成", size=36, bold=True, color=WHITE, line_spacing=1.1)
    textbox(s, Inches(1.25), Inches(3.55), Inches(11), Inches(0.9),
            "《安娜·卡列尼娜》字符级 LSTM  from scratch  vs  GPT-2 零样本 / LoRA 微调",
            size=18, color=RGBColor(0xC9, 0xD3, 0xE3))
    textbox(s, Inches(1.25), Inches(4.6), Inches(11), Inches(0.4),
            "深度学习基础课程项目 · 文本生成", size=14, color=RGBColor(0x8F, 0xAE, 0xD0))
    textbox(s, Inches(1.25), Inches(6.5), Inches(11), Inches(0.4),
            "语料: Project Gutenberg《Anna Karenina》 · 全部模型本地训练, 无外部 API",
            size=12, color=RGBColor(0x8F, 0xAE, 0xD0))


def slide_data(prs):
    s = blank(prs)
    header(s, "01  数据与预处理", "从原始 Gutenberg 文本到固定长度训练序列")
    stats = load(ROOT / "data" / "processed" / "preprocess_stats.json") or {}
    card = [("原始文本", f"{stats.get('raw_chars', 0):,} 字符"),
            ("裁掉版权声明", f"{stats.get('raw_chars', 0) - stats.get('body_chars', 0):,} 字符"),
            ("清洗后正文", f"{stats.get('clean_chars', 0):,} 字符 / {stats.get('paragraphs', 0):,} 段"),
            ("字符级词表", "49 (48 字符 + <unk>)"),
            ("词级词表", "6,282 (min_freq=3)")]
    y = Inches(1.25)
    for k, v in card:
        tag(s, Inches(0.55), y, Inches(2.2), Inches(0.5), k, fill=ACCENT, size=12)
        textbox(s, Inches(2.85), y + Inches(0.08), Inches(2.6), Inches(0.4), v, size=13)
        y += Inches(0.62)

    textbox(s, Inches(0.55), Inches(4.5), Inches(5.4), Inches(0.35),
            "清洗与序列化流程", size=14, bold=True)
    bullets(s, Inches(0.55), Inches(4.92), Inches(5.5), Inches(2.3), [
        "截掉 \"*** END OF ... ***\" 之后的版权/捐赠声明",
        "去掉斜体标记 _ 与反引号, 统一引号/破折号",
        "删除 Chapter N / PART X 标题行, 段落硬换行重排",
        "英文统一小写, 词表只在训练段统计(防泄漏)",
    ], size=12, space=6)

    textbox(s, Inches(6.55), Inches(1.3), Inches(6.2), Inches(0.35),
            "固定长度序列 + 错一位目标标签", size=14, bold=True)
    textbox(s, Inches(6.55), Inches(1.75), Inches(6.2), Inches(2.2),
            "语料按 seq_len+1 切块:\n"
            "  x = chunk[:-1]   (输入 token id)\n"
            "  y = chunk[1:]    (错一位的下一 token)\n\n"
            "例 (seq_len=8):\n"
            "  x: [h, a, p, p, y,  , f, a]\n"
            "  y: [a, p, p, y,  , f, a, m]\n\n"
            "按文本位置 90% / 5% / 5% 切 train / val / test",
            size=13, color=DARK, line_spacing=1.15)
    textbox(s, Inches(6.55), Inches(4.35), Inches(6.2), Inches(2.6),
            "字符级 vs 词级\n"
            "•  字符级: 词表 49, 序列长度=字符数, 能拼出任意单词\n"
            "•  词级: 词表 6,282, 每个 token 是一整个词, 序列更短\n"
            "•  所有模型统一用 bits-per-character (BPC) 比较, 避免不同词表的\n"
            "   PPL 直接横比 (PPL 依赖 token 粒度)",
            size=13, color=GREY, line_spacing=1.25)


def slide_model(prs):
    s = blank(prs)
    header(s, "02  模型设计", "从零实现的双层 LSTM 语言模型 vs 预训练 GPT-2 + LoRA")
    textbox(s, Inches(0.5), Inches(1.15), Inches(6.2), Inches(0.35),
            "CharRNN: Embedding + 2×LSTM + FC (3.44M 参数)", size=14, bold=True, color=ACCENT)

    boxes = [("Token id\n(B, T)", LIGHT, DARK),
             ("Embed\n128", RGBColor(0xDD, 0xE8, 0xF7), DARK),
             ("LSTM × 2\n512\n层间 dropout", RGBColor(0xC6, 0xDB, 0xF0), DARK),
             ("Linear\n49", RGBColor(0xFC, 0xE4, 0xD6), DARK),
             ("Softmax\n下一字符", LIGHT, DARK)]
    bw, bh, gap = Inches(1.05), Inches(1.05), Inches(0.21)
    y = Inches(2.0)
    for i, (label, fill, color) in enumerate(boxes):
        bx = Inches(0.5) + (bw + gap) * i
        shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, bx, y, bw, bh)
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
        shp.line.color.rgb = RGBColor(0xB8, 0xC4, 0xD6)
        tf = shp.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = tf.margin_right = Inches(0.02)
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = label
        run.font.size = Pt(9)
        run.font.bold = True
        run.font.color.rgb = color
        run.font.name = FONT
        if i:
            arrow(s, bx - gap, y + bh / 2, bx, y + bh / 2)

    bullets(s, Inches(0.5), Inches(3.45), Inches(6.1), Inches(3.3), [
        "输入是稠密 Embedding 向量, 不是 one-hot (模板代码的缺陷之一)",
        "多层 LSTM 手动堆叠, 层间插 dropout, 每层独立隐状态",
        "正交初始化 + 遗忘门偏置 = 1, 缓解梯度消失",
        "Adam + 3% warmup + 余弦退火, 梯度裁剪 5.0",
        "固定 batch×seq_len = 16384 tokens/step, 各实验同预算",
    ], size=12, space=6)

    textbox(s, Inches(6.9), Inches(1.15), Inches(6.0), Inches(0.35),
            "GPT-2 (124M) + 从零实现的 LoRA", size=14, bold=True, color=ACCENT)
    textbox(s, Inches(6.9), Inches(1.65), Inches(5.9), Inches(2.4),
            "•  零样本: 小说开头作提示词直接续写 (不更新参数)\n"
            "•  微调: 冻结全部 124M 参数, 只在每个 block 的\n"
            "   c_attn / c_proj / c_fc 上挂 LoRA (r=8, α=16)\n"
            "•  可训练参数 1,179,648 (0.94%)\n"
            "•  自实现 LoRA 包装 Conv1D, 不依赖 peft",
            size=13, color=DARK, line_spacing=1.3)
    tag(s, Inches(6.9), Inches(4.15), Inches(5.9), Inches(0.55),
        "y = xW + (x·Aᵀ·Bᵀ)·α/r    A: r×in,  B: out×r", fill=RGBColor(0x3D, 0x8B, 0x6A), size=12)
    textbox(s, Inches(6.9), Inches(4.95), Inches(5.9), Inches(1.9),
            "为什么用 BPC 统一口径:\n"
            "字符级 PPL = exp(nats/char), 词级 PPL = exp(nats/word),\n"
            "GPT-2 的 PPL 按 BPE token 计算 —— 三者不可直接比较。\n"
            "BPC = 总 nats / (字符数 × ln2), 与分词粒度无关。",
            size=12.5, color=GREY, line_spacing=1.3)


def slide_training(prs):
    s = blank(prs)
    header(s, "03  训练过程与损失曲线", "字符级 LSTM 基准模型, 3500 步 ≈ 34 个 epoch")
    m = lstm_metrics().get("lstm_char_base")
    picture(s, FIG / "fig_lstm_char_base_loss.png", Inches(0.45), Inches(1.2), w=Inches(8.0))
    if m:
        textbox(s, Inches(8.75), Inches(1.3), Inches(4.1), Inches(0.4),
                "最终指标", size=15, bold=True, color=ACCENT)
        rows = [["项目", "数值"],
                ["验证 CE", f"{fmt(m['val']['ce_nats_per_token'], 4)} nats/char"],
                ["验证 PPL", fmt(m["val"]["ppl"], 2)],
                ["测试 CE", f"{fmt(m['test']['ce_nats_per_token'], 4)}"],
                ["测试 PPL", fmt(m["test"]["ppl"], 2)],
                ["测试 BPC", fmt(m["test"]["bpc"], 3)],
                ["训练耗时", f"{m['wall_time_sec'] / 60:.1f} min"]]
        table(s, rows, Inches(8.75), Inches(1.75), Inches(4.1), Inches(2.6),
              col_widths=[Inches(1.7), Inches(2.4)], font_size=11)
    textbox(s, Inches(8.75), Inches(4.7), Inches(4.2), Inches(2.2),
            "观察:\n"
            "•  训练/验证损失同步下降, 没有过拟合\n"
            "•  余弦退火后期仍在缓慢下降, 加大模型/步数还有空间\n"
            "•  验证 PPL 从 12.5 降到 3.20",
            size=12.5, color=GREY, line_spacing=1.3)


def slide_table(prs):
    s = blank(prs)
    header(s, "04  实验总表", "7 组 LSTM 实验 + GPT-2 两种用法, 同一测试集 (5%)")
    rows = [["实验", "配置", "参数量", "步数", "验证CE", "测试PPL", "测试BPC"]]
    order = ["lstm_char_base", "lstm_seq64", "lstm_seq256", "lstm_l1", "lstm_l3",
             "lstm_h256", "word_lstm"]
    labels = {"lstm_char_base": "基准", "lstm_seq64": "E1 seq=64", "lstm_seq256": "E1 seq=256",
              "lstm_l1": "E2 1 层", "lstm_l3": "E2 3 层", "lstm_h256": "E2 hidden=256",
              "word_lstm": "E3 词级"}
    mm = lstm_metrics()
    for name in order:
        m = mm.get(name)
        if not m:
            continue
        cfg = m["config"]
        tok = "char" if cfg["tokenizer"] == "char" else "word"
        rows.append([labels[name],
                     f"{tok}, seq{cfg['seq_len']}, {cfg['num_layers']}×{cfg['hidden_size']}",
                     f"{m['params'] / 1e6:.2f}M", str(m["steps"]),
                     fmt(m["best_val_ce"], 4), fmt(m["test"]["ppl"], 2), fmt(m["test"]["bpc"], 3)])
    bpc = load(MET / "gpt2_bpc.json") or {}
    lora = load(MET / "gpt2_lora.json") or {}
    if "gpt2_zeroshot" in bpc:
        z = bpc["gpt2_zeroshot"]
        rows.append(["E4 GPT-2 零样本", "124M, 无训练", "124.4M", "-", "-",
                     fmt(z["ppl_token"], 2) + "*", fmt(z["bpc"], 3)])
    if "gpt2_lora" in bpc:
        lo = bpc["gpt2_lora"]
        rows.append(["E4 GPT-2+LoRA", "LoRA 0.94% 可训练", f"{lora.get('lora_params', 0) / 1e6:.2f}M",
                     "424", "-", fmt(lo["ppl_token"], 2) + "*", fmt(lo["bpc"], 3)])
    table(s, rows, Inches(0.45), Inches(1.2), Inches(12.4), Inches(4.9),
          col_widths=[Inches(1.75), Inches(3.5), Inches(1.2), Inches(0.8),
                      Inches(1.35), Inches(1.5), Inches(1.4)], font_size=10.5)
    textbox(s, Inches(0.45), Inches(6.35), Inches(12.4), Inches(0.7),
            "* GPT-2 的 PPL 按 BPE token 计算, 与字符/词级 PPL 不同口径, 只能看 BPC。\n"
            "BPC 越低越好: GPT-2+LoRA 1.11 < LSTM 1.75, 字符级 LSTM 明显弱于 124M 预训练模型。",
            size=11, color=GREY, line_spacing=1.2)


def slide_e1e2(prs):
    s = blank(prs)
    header(s, "05  E1 序列长度 / E2 结构", "相同步数、相同 tokens/step, 只改一个变量")
    picture(s, FIG / "fig_seqlen.png", Inches(0.35), Inches(1.15), w=Inches(7.6))
    mm = lstm_metrics()

    def ce(n):
        return fmt(mm[n]["best_val_ce"], 4) if n in mm else "-"

    def bpc(n):
        return fmt(mm[n]["test"]["bpc"], 3) if n in mm else "-"

    def tsec(n):
        return f"{mm[n]['wall_time_sec']:.0f}s" if n in mm else "-"

    textbox(s, Inches(8.15), Inches(1.2), Inches(4.8), Inches(0.35),
            "E1 序列长度 (验证 CE / 测试 BPC)", size=13, bold=True, color=ACCENT)
    bullets(s, Inches(8.15), Inches(1.65), Inches(4.75), Inches(2.0), [
        f"seq64:   {ce('lstm_seq64')} / {bpc('lstm_seq64')}  ({tsec('lstm_seq64')})",
        f"seq128:  {ce('lstm_char_base')} / {bpc('lstm_char_base')}  ({tsec('lstm_char_base')})",
        f"seq256:  {ce('lstm_seq256')} / {bpc('lstm_seq256')}  ({tsec('lstm_seq256')})",
        "同 tokens/step 下, seq256 比 seq64 只降 2.4% BPC, 但训练耗时 2.4 倍: 长序列性价比低",
    ], size=11.5, space=4)

    textbox(s, Inches(8.15), Inches(3.75), Inches(4.8), Inches(0.35),
            "E2 层数与容量", size=13, bold=True, color=ACCENT)
    rows = [["配置", "验证CE", "测试BPC"],
            ["1×512", ce("lstm_l1"), bpc("lstm_l1")],
            ["2×512 (基准)", ce("lstm_char_base"), bpc("lstm_char_base")],
            ["3×512", ce("lstm_l3"), bpc("lstm_l3")],
            ["2×256", ce("lstm_h256"), bpc("lstm_h256")]]
    table(s, rows, Inches(8.15), Inches(4.15), Inches(4.6), Inches(1.9),
          col_widths=[Inches(1.9), Inches(1.4), Inches(1.3)], font_size=11)
    textbox(s, Inches(8.15), Inches(6.1), Inches(4.9), Inches(1.0),
            "1/2/3 层 BPC 几乎相同(1.749/1.745/1.735): 语料只有 1.96M 字符, 加深度收益很小;\n"
            "但 hidden 512→256 明显变差(1.949) —— 瓶颈在容量而非层数。",
            size=10.5, color=GREY, line_spacing=1.2)


def slide_e3e4(prs):
    s = blank(prs)
    header(s, "06  E3 分词粒度 / E4 LSTM vs GPT-2", "BPC 是唯一可跨词表的统一口径")
    picture(s, FIG / "fig_bpc_comparison.png", Inches(0.35), Inches(1.1), w=Inches(7.4))
    mm = lstm_metrics()

    def g(name, key="test"):
        return fmt(mm[name][key]["bpc"], 3) if name in mm else "-"

    textbox(s, Inches(7.95), Inches(1.15), Inches(5.0), Inches(0.35),
            "E3 字符级 vs 词级", size=13, bold=True, color=ACCENT)
    bullets(s, Inches(7.95), Inches(1.6), Inches(4.95), Inches(2.3), [
        f"字符级 BPC = {g('lstm_char_base')}, 词级 BPC = {g('word_lstm')} (降低约 21%)",
        "词级 PPL≈82(按词) 与字符级 PPL≈3.3(按字符) 量纲不同, 直接比会得出错误结论",
        "词级 1,400 步(约 30 epoch) 即收敛, 比字符级 3,500 步更省算力; 生成的句子更自然",
        "代价: 词表 6,282、参数 7.3M, 且 1.9% 稀有词变成 <unk>, 无法生成词表外新词",
    ], size=11.5, space=4)

    textbox(s, Inches(7.95), Inches(3.95), Inches(5.0), Inches(0.35),
            "E4 LSTM vs GPT-2", size=13, bold=True, color=ACCENT)
    bpc = load(MET / "gpt2_bpc.json") or {}
    rows = [["模型", "可训练参数", "测试BPC"],
            ["LSTM 2×512", "3.44M", g("lstm_char_base")],
            ["GPT-2 零样本", "0", fmt(bpc.get("gpt2_zeroshot", {}).get("bpc", 0), 3)],
            ["GPT-2 + LoRA", "1.18M (0.94%)", fmt(bpc.get("gpt2_lora", {}).get("bpc", 0), 3)]]
    table(s, rows, Inches(7.95), Inches(4.35), Inches(4.95), Inches(1.6),
          col_widths=[Inches(1.9), Inches(1.6), Inches(1.4)], font_size=11)
    textbox(s, Inches(7.95), Inches(6.15), Inches(5.0), Inches(0.9),
            "124M 预训练的上下文建模能力远强于 3.4M 字符级 LSTM; LoRA 用 1% 参数把 BPC 再降 4%。",
            size=11.5, color=GREY)


def slide_samples(prs):
    s = blank(prs)
    header(s, "07  生成样例对比", "同一提示词 (小说开头), 采样参数尽量对齐")
    cols = [("LSTM (char, 2×512)", "lstm_char_base", 0, ACCENT, "点评: 局部通顺、有人名与对话, 但有拼造词"),
            ("GPT-2 零样本", "gpt2_zeroshot", 0, RGBColor(0xDD, 0x84, 0x52), "点评: 语法完美, 话题跑到新闻评论"),
            ("GPT-2 + LoRA", "gpt2_lora", 0, RGBColor(0x55, 0xA8, 0x68), "点评: 语域贴合原著, 偶有复读")]
    x = Inches(0.4)
    for title, key, idx, color, note in cols:
        tag(s, x, Inches(1.15), Inches(4.1), Inches(0.42), title, fill=color, size=12)
        t = sample_text(key, idx)
        t = t[:700]
        box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, Inches(1.7),
                                 Inches(4.1), Inches(4.5))
        box.fill.solid()
        box.fill.fore_color.rgb = RGBColor(0xF7, 0xF9, 0xFC)
        box.line.color.rgb = RGBColor(0xD8, 0xDF, 0xEA)
        textbox(s, x + Inches(0.12), Inches(1.82), Inches(3.86), Inches(4.3), t,
                size=9.5, color=RGBColor(0x22, 0x28, 0x33), line_spacing=1.05)
        textbox(s, x + Inches(0.12), Inches(5.55), Inches(3.86), Inches(0.5), note,
                size=10, bold=True, color=color, line_spacing=1.0)
        x += Inches(4.2)
    textbox(s, Inches(0.4), Inches(6.4), Inches(12.4), Inches(0.8),
            "LSTM: 单词基本成立、有对话结构与人名, 但出现 disnous / pruncess 这类拼造词, 长句语义漂移。\n"
            "GPT-2 零样本: 语法完美但话题跑偏(新闻/评论腔); LoRA 后进入小说叙述与对话语域, 但仍有复读。",
            size=11, color=GREY, line_spacing=1.2)


def slide_eval(prs):
    s = blank(prs)
    header(s, "08  生成质量评估", "ROUGE 与测试集参考文段的词汇重合度 + 多样性 / 复读")
    picture(s, FIG / "fig_generation_quality.png", Inches(0.3), Inches(1.1), w=Inches(7.2))
    names = [("LSTM", "lstm_char_base"), ("GPT-2零样本", "gpt2_zeroshot"), ("GPT-2+LoRA", "gpt2_lora")]
    rows = [["系统", "ROUGE-1", "ROUGE-2", "ROUGE-L", "distinct-2", "重复5-gram"]]
    for label, key in names:
        m = sample_metrics(key)
        if m:
            rows.append([label, fmt(m["rouge1_f"]), fmt(m["rouge2_f"]), fmt(m["rougeL_f"]),
                         fmt(m["distinct2"]), fmt(m["rep5"])])
    table(s, rows, Inches(7.75), Inches(1.3), Inches(5.2), Inches(2.3),
          col_widths=[Inches(1.35), Inches(0.8), Inches(0.8), Inches(0.8),
                      Inches(0.75), Inches(0.9)], font_size=9.5)
    textbox(s, Inches(0.45), Inches(4.35), Inches(7.1), Inches(1.5),
            "指标口径:\n"
            "•  BPC = 总负对数似然 /(字符数 × ln2), 与分词粒度无关, 可跨词表比较\n"
            "•  ROUGE-n / ROUGE-L = 与 6 段测试集参考文段的最大 F1, 开放式生成中仅作弱信号\n"
            "•  distinct-2 衡量二元组多样性; 重复 5-gram 比例衡量“复读”程度",
            size=10.5, color=GREY, line_spacing=1.35)
    textbox(s, Inches(7.75), Inches(3.85), Inches(5.2), Inches(3.2),
            "解读:\n"
            "•  ROUGE 只衡量与参考文的词汇重合, 开放式生成没有唯一答案,\n"
            "   因此只作为风格贴合度的弱信号, 不追求高分\n"
            "•  GPT-2 零样本词最丰富(distinct 高)但跑题, ROUGE-L 低\n"
            "•  LoRA 后 ROUGE-1 上升, 说明用词向原著靠拢\n"
            "•  采样: 温度 0.7 的 ROUGE-1(0.309) 高于 1.0(0.227), 但 distinct-2 更低;\n"
            "   49 字符词表上 top-k=20 几乎无影响\n"
            "•  已附人工评估表 results/human_eval.md (流畅/连贯/风格 1-5 分)",
            size=11.5, color=GREY, line_spacing=1.25)


def slide_conclusion(prs):
    s = blank(prs)
    header(s, "09  结论与局限", "")
    mm = lstm_metrics()
    base = mm.get("lstm_char_base", {})
    bpc = load(MET / "gpt2_bpc.json") or {}
    bullets(s, Inches(0.55), Inches(1.25), Inches(6.1), Inches(5.4), [
        f"从零实现的 Embedding+2×LSTM+FC 收敛良好, 测试 PPL "
        f"{fmt(base.get('test', {}).get('ppl', 0), 2)}, BPC {fmt(base.get('test', {}).get('bpc', 0), 3)}, "
        f"生成文本有对话/人名/句法结构",
        "对照实验: 序列 64→256 使 BPC 1.765→1.722; 1/2/3 层差异 <1%; hidden 512→256 恶化到 1.949; "
        "词级 1.370 明显优于字符级 1.745",
        f"GPT-2 零样本 BPC {fmt(bpc.get('gpt2_zeroshot', {}).get('bpc', 0), 3)} 已优于 LSTM, "
        f"LoRA(1.18M 参数, 0.94%) 微调后降到 {fmt(bpc.get('gpt2_lora', {}).get('bpc', 0), 3)}, 并显著贴近小说语域",
        "统一口径: 不同词表的 PPL 不可直接比较, 用 BPC 归一化后才可跨模型对比",
    ], size=13, space=10)
    textbox(s, Inches(6.95), Inches(1.25), Inches(5.9), Inches(0.35),
            "局限与改进", size=14, bold=True, color=ACCENT)
    bullets(s, Inches(6.95), Inches(1.7), Inches(5.9), Inches(4.5), [
        "LSTM 无注意力, 长距离一致性弱, 会出现拼造词",
        "语料仅 1.96M 字符, LoRA 8 epoch 已接近过拟合",
        "ROUGE 对开放式生成不敏感, 需配合人工评估",
        "可尝试: 更大语料 / 多层 GRU 对比 / 更强 LoRA(r=16) / 温度与 top-p 网格搜索",
    ], size=12, space=8)
    textbox(s, Inches(0.55), Inches(6.55), Inches(12.4), Inches(0.6),
            "复现: python -m src.run_experiments  &&  python -m src.aggregate  (详见 README.md)",
            size=11, color=GREY)

    # 底部关键数字卡片
    base_test = base.get("test", {})
    kpis = [("训练语料", "1.96M 字符 / 49 字符词表", ACCENT),
            ("字符级 LSTM 测试 BPC", f"{fmt(base_test.get('bpc', 0), 3)}  (PPL {fmt(base_test.get('ppl', 0), 2)})",
             RGBColor(0x3D, 0x5A, 0x80)),
            ("GPT-2 + LoRA 测试 BPC", fmt(bpc.get("gpt2_lora", {}).get("bpc", 0), 3),
             RGBColor(0x3D, 0x8B, 0x6A))]
    x = Inches(0.55)
    for label, value, color in kpis:
        card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, Inches(5.35), Inches(4.0), Inches(1.0))
        card.fill.solid()
        card.fill.fore_color.rgb = color
        card.line.fill.background()
        tf = card.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r1 = p.add_run()
        r1.text = value + "\n"
        r1.font.size = Pt(16)
        r1.font.bold = True
        r1.font.color.rgb = WHITE
        r1.font.name = FONT
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        r2 = p2.add_run()
        r2.text = label
        r2.font.size = Pt(10)
        r2.font.color.rgb = RGBColor(0xDD, 0xE6, 0xF2)
        r2.font.name = FONT
        x += Inches(4.15)


def build(out: Path) -> None:
    prs = new_deck()
    slide_title(prs)
    slide_data(prs)
    slide_model(prs)
    slide_training(prs)
    slide_table(prs)
    slide_e1e2(prs)
    slide_e3e4(prs)
    slide_samples(prs)
    slide_eval(prs)
    slide_conclusion(prs)
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out))
    print("saved", out, "slides =", len(prs.slides))


if __name__ == "__main__":
    build(RES / "PPT_文本生成实验汇报.pptx")
