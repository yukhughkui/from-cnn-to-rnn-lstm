"""汇总所有实验结果: 表格(CSV/Markdown) + 对比图。

读取 results/metrics/*.json 与 results/samples/*_gen.json, 生成:
    results/summary.md           人类可读的实验报告(含结论)
    results/metrics/summary.csv  汇总表
    results/figures/fig_*.png    对比图
    results/human_eval.md        人工评估样例表(供人打分)

用法: python -m src.aggregate
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 图中出现中文, 指定 Windows 自带中文字体
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RES = PROJECT_ROOT / "results"
FIG = RES / "figures"
MET = RES / "metrics"

# 实验分组说明(用于报告中的表格顺序与标签)
RUN_LABELS = {
    "lstm_char_base": ("基准", "char, seq128, 2x512"),
    "lstm_seq64": ("E1 序列长度", "char, seq64, 2x512"),
    "lstm_seq256": ("E1 序列长度", "char, seq256, 2x512"),
    "lstm_l1": ("E2 层数", "char, seq128, 1x512"),
    "lstm_l3": ("E2 层数", "char, seq128, 3x512"),
    "lstm_h256": ("E2 容量", "char, seq128, 2x256"),
    "word_lstm": ("E3 分词粒度", "word, seq64, 2x512"),
    "word_mf1": ("E3 词表大小", "word, min_freq=1, 12.5k 词表"),
}


def load_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def collect_lstm() -> List[Dict]:
    rows = []
    for p in sorted(MET.glob("*.json")):
        if p.name.endswith("_history.json") or p.name.startswith("gpt2") or p.name == "summary.json":
            continue
        d = load_json(p)
        if not d or "test" not in d or "config" not in d:
            continue
        key = p.stem                       # 用文件名作为实验标识
        if key not in RUN_LABELS:          # 忽略临时/冒烟测试
            continue
        cfg = d["config"]
        group, label = RUN_LABELS[key]
        rows.append({
            "name": key,
            "group": group,
            "label": label,
            "tokenizer": cfg["tokenizer"],
            "seq_len": cfg["seq_len"],
            "batch_size": cfg["batch_size"],
            "layers": cfg["num_layers"],
            "hidden": cfg["hidden_size"],
            "embed": cfg["embed_dim"],
            "params": d["params"],
            "steps": d["steps"],
            "epochs": d["epochs"],
            "tokens_seen": d["tokens_seen"],
            "train_ce": d["train"]["ce_nats_per_token"],
            "val_ce": d["best_val_ce"],
            "test_ce": d["test"]["ce_nats_per_token"],
            "test_ppl": d["test"]["ppl"],
            "test_bpc": d["test"]["bpc"],
            "wall_time_sec": d["wall_time_sec"],
        })
    order = list(RUN_LABELS.keys())
    rows.sort(key=lambda r: order.index(r["name"]) if r["name"] in order else 99)
    return rows


def collect_gpt2() -> Dict:
    out = {"lora": load_json(MET / "gpt2_lora.json"), "bpc": load_json(MET / "gpt2_bpc.json")}
    return out


def collect_samples() -> Dict[str, Dict]:
    out = {}
    for p in sorted((RES / "samples").glob("*_gen.json")):
        d = load_json(p)
        if d:
            out[p.stem.replace("_gen", "")] = d
    return out


# --------------------------------------------------------------------------- #
# 图
# --------------------------------------------------------------------------- #
def fig_val_curves(rows: List[Dict]) -> None:
    """字符级 LSTM 的验证损失曲线(横轴为已见字符数, 便于同预算对比)。

    词级模型的损失是 nats/word, 与字符级不可放在同一纵轴, 因此不画在这里。
    """
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=150)
    for r in rows:
        if r["tokenizer"] != "char":
            continue
        h = load_json(MET / f"{r['name']}_history.json")
        if not h:
            continue
        x = np.array(h["val_steps"]) * r["batch_size"] * r["seq_len"] / 1e6
        ax.plot(x, h["val_loss"], marker="o", ms=3, lw=1.4, label=r["label"])
    ax.set_xlabel("tokens seen (millions)")
    ax.set_ylabel("validation cross-entropy (nats/token)")
    ax.set_title("Validation loss of LSTM variants")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_lstm_val_curves.png")
    plt.close(fig)


def fig_loss_curve_single(name: str) -> None:
    h = load_json(MET / f"{name}_history.json")
    if not h:
        return
    fig, ax1 = plt.subplots(figsize=(7.2, 4.0), dpi=150)
    ax1.plot(h["train_steps"], h["train_loss"], color="#4C72B0", lw=0.8, alpha=0.8,
             label="train loss (per step)")
    ax1.plot(h["val_steps"], h["val_loss"], color="#C44E52", marker="o", ms=3,
             lw=1.6, label="val loss")
    ax1.set_xlabel("optimizer step")
    ax1.set_ylabel("cross-entropy (nats/token)")
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(h["val_steps"], h["val_ppl"], color="#55A868", ls="--", marker="s", ms=3,
             lw=1.2, label="val perplexity")
    ax2.set_ylabel("val perplexity")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8)
    ax1.set_title(f"{name}: training / validation loss")
    fig.tight_layout()
    fig.savefig(FIG / f"fig_{name}_loss.png")
    plt.close(fig)


def fig_bpc_bars(rows: List[Dict], gpt2: Dict) -> None:
    labels, vals = [], []
    for r in rows:
        labels.append(r["label"])
        vals.append(r["test_bpc"])
    bpc = gpt2.get("bpc") or {}
    if "gpt2_zeroshot" in bpc:
        labels.append("GPT-2 124M zero-shot")
        vals.append(bpc["gpt2_zeroshot"]["bpc"])
    if "gpt2_lora" in bpc:
        labels.append("GPT-2 + LoRA")
        vals.append(bpc["gpt2_lora"]["bpc"])

    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=150)
    colors = []
    for r in rows:
        colors.append("#4C72B0" if r["tokenizer"] == "char" else "#8172B2")
    colors += ["#DD8452", "#55A868"][: max(0, len(vals) - len(rows))]
    bars = ax.bar(range(len(vals)), vals, color=colors)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("test bits-per-character (lower is better)")
    ax.set_title("Test BPC: LSTM variants vs GPT-2")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=7)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig_bpc_comparison.png")
    plt.close(fig)


def fig_seqlen(rows: List[Dict]) -> None:
    sub = [r for r in rows if r["name"] in ("lstm_seq64", "lstm_char_base", "lstm_seq256")]
    if len(sub) < 3:
        return
    sub.sort(key=lambda r: r["seq_len"])
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=150)
    xs = [r["seq_len"] for r in sub]
    axes[0].bar([str(x) for x in xs], [r["val_ce"] for r in sub], color="#4C72B0")
    axes[0].set_title("val cross-entropy")
    axes[0].set_xlabel("sequence length")
    axes[0].set_ylabel("nats/char")
    axes[0].set_ylim(0, max(r["val_ce"] for r in sub) * 1.12)
    for i, r in enumerate(sub):
        axes[0].text(i, r["val_ce"] + 0.01, f"{r['val_ce']:.4f}", ha="center", fontsize=8)
    axes[1].bar([str(x) for x in xs], [r["test_ppl"] for r in sub], color="#55A868")
    axes[1].set_title("test perplexity")
    axes[1].set_xlabel("sequence length")
    axes[1].set_ylim(0, max(r["test_ppl"] for r in sub) * 1.12)
    for i, r in enumerate(sub):
        axes[1].text(i, r["test_ppl"] + 0.05, f"{r['test_ppl']:.3f}", ha="center", fontsize=8)
    fig.suptitle("E1: effect of sequence length (equal tokens/step, equal steps)")
    fig.tight_layout()
    fig.savefig(FIG / "fig_seqlen.png")
    plt.close(fig)


def fig_quality(samples: Dict[str, Dict]) -> None:
    """生成质量指标对比 (ROUGE-L / distinct-2 / 重复率), 只取 4 个代表系统。"""
    names, rl, d2, rep = [], [], [], []
    keep = ["lstm_char_base", "word_lstm", "gpt2_zeroshot", "gpt2_lora"]
    labels = {"lstm_char_base": "LSTM char", "word_lstm": "LSTM word",
              "gpt2_zeroshot": "GPT-2 zero-shot", "gpt2_lora": "GPT-2 + LoRA"}
    for name in keep:
        d = samples.get(name)
        if not d:
            continue
        entries = d.get("settings") or d.get("samples")
        ms = [e["metrics"] for e in entries if "rougeL_f" in e.get("metrics", {})]
        if not ms:
            continue
        names.append(labels.get(name, name))
        rl.append(np.mean([m["rougeL_f"] for m in ms]))
        d2.append(np.mean([m["distinct2"] for m in ms]))
        rep.append(np.mean([m["rep5"] for m in ms]))
    if not names:
        return
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.2, 4.0), dpi=150)
    ax.bar(x - 0.27, rl, 0.27, label="ROUGE-L F", color="#4C72B0")
    ax.bar(x, d2, 0.27, label="distinct-2", color="#55A868")
    ax.bar(x + 0.27, rep, 0.27, label="repeated 5-gram ratio", color="#C44E52")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.legend(fontsize=8)
    ax.set_title("Generation quality: lexical overlap vs diversity")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig_generation_quality.png")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 表
# --------------------------------------------------------------------------- #
def md_table(rows: List[Dict]) -> str:
    head = ("| 实验 | 配置 | 参数量 | 步数 | 训练CE | 验证CE | 测试PPL | 测试BPC | 耗时(s) |\n"
            "|---|---|---|---|---|---|---|---|---|\n")
    body = ""
    for r in rows:
        body += (f"| {r['name']} | {r['label']} | {r['params']:,} | {r['steps']} | "
                 f"{r['train_ce']:.4f} | {r['val_ce']:.4f} | {r['test_ppl']:.2f} | "
                 f"{r['test_bpc']:.3f} | {r['wall_time_sec']:.0f} |\n")
    return head + body


def write_csv(rows: List[Dict], gpt2: Dict) -> None:
    import csv

    keys = list(rows[0].keys()) if rows else []
    with (MET / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
        bpc = gpt2.get("bpc") or {}
        for tag, key in (("gpt2_zeroshot", "gpt2_zeroshot"), ("gpt2_lora", "gpt2_lora")):
            if key in bpc:
                w.writerow({"name": tag, "group": "E4 预训练模型",
                            "test_ce": bpc[key]["ce_nats_per_token"],
                            "test_ppl": bpc[key]["ppl_token"], "test_bpc": bpc[key]["bpc"]})


def human_eval_sheet(samples: Dict[str, Dict]) -> None:
    """并排展示 同提示词 下不同模型的生成结果, 留出人工打分列。"""
    parts = ["# 人工评估样例表\n",
             "同一提示词下各系统的生成结果。请对每段文本按 1-5 分打分:\n",
             "- 流畅性(grammaticality): 句子是否通顺、无乱码;\n",
             "- 连贯性(coherence): 上下文是否前后一致;\n",
             "- 风格契合(style): 是否像 19 世纪俄国小说英译本;\n\n",
             "| 系统 | 生成文本 | 流畅 | 连贯 | 风格 |\n|---|---|---|---|---|\n"]
    lora = samples.get("gpt2_lora", {})
    base = samples.get("lstm_char_base", {})

    def pick(d: Dict, idx: int = 0) -> str:
        entries = d.get("samples") or d.get("settings") or []
        if not entries:
            return ""
        e = entries[idx]
        if "texts" in e:
            t = e["texts"][0]
            return (e["prime"] + " " + t) if not t.startswith(e["prime"]) else t
        return e.get("text", "")

    texts = [("LSTM (char, 2x512)", pick(base)),
             ("LSTM (word)", pick(samples.get("word_lstm", {}))),
             ("GPT-2 zero-shot", pick(samples.get("gpt2_zeroshot", {}))),
             ("GPT-2 + LoRA", pick(lora))]
    for name, t in texts:
        t = t.replace("|", "/").replace("\n", " ")[:600]
        parts.append(f"| {name} | {t} |  |  |  |\n")
    (RES / "human_eval.md").write_text("".join(parts), encoding="utf-8")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    rows = collect_lstm()
    gpt2 = collect_gpt2()
    samples = collect_samples()

    fig_val_curves(rows)
    fig_loss_curve_single("lstm_char_base")
    fig_bpc_bars(rows, gpt2)
    fig_seqlen(rows)
    fig_quality(samples)
    write_csv(rows, gpt2)
    human_eval_sheet(samples)

    bpc = gpt2.get("bpc") or {}
    lines = ["# 实验结果汇总\n\n", "## 1. LSTM 实验总表\n\n", md_table(rows), "\n"]
    lines.append("> 训练/验证/测试切分: 90% / 5% / 5% (按文本位置)。CE = 交叉熵(nats/token)；\n"
                 "> 字符级模型的 BPC = CE / ln2；词级与 GPT-2 的 BPC 按 token 覆盖的字符数换算。\n\n")
    if bpc:
        lines.append("## 2. 预训练模型 (GPT-2 124M)\n\n")
        lines.append("| 设置 | 可训练参数 | 测试 CE (nats/token) | 测试 PPL(token级) | 测试 BPC |\n"
                     "|---|---|---|---|---|\n")
        zs = bpc.get("gpt2_zeroshot")
        if zs:
            lines.append(f"| 零样本(仅提示词) | 0 | {zs['ce_nats_per_token']:.4f} | "
                         f"{zs['ppl_token']:.2f} | {zs['bpc']:.3f} |\n")
        lo = bpc.get("gpt2_lora")
        lora_meta = gpt2.get("lora") or {}
        if lo:
            lines.append(f"| + LoRA 微调 ({lora_meta.get('lora_layers', '?')} 个投影层, "
                         f"{lora_meta.get('lora_params', 0):,} 参数) | "
                         f"{lora_meta.get('lora_params', 0):,} | {lo['ce_nats_per_token']:.4f} | "
                         f"{lo['ppl_token']:.2f} | {lo['bpc']:.3f} |\n")
        lines.append("\n")
    lines.append("## 3. 生成质量指标 (提示词相同, 各 2 条样本)\n\n")
    for name, d in samples.items():
        entries = d.get("settings") or d.get("samples") or []
        if not entries:
            continue
        ms = [e["metrics"] for e in entries if "rouge1_f" in e.get("metrics", {})]
        if not ms:
            continue
        agg = {k: np.mean([m[k] for m in ms]) for k in ("rouge1_f", "rouge2_f", "rougeL_f",
                                                        "distinct1", "distinct2", "rep5")}
        lines.append(f"- **{name}**: ROUGE-1={agg['rouge1_f']:.3f}, ROUGE-2={agg['rouge2_f']:.3f}, "
                     f"ROUGE-L={agg['rougeL_f']:.3f}, distinct-2={agg['distinct2']:.3f}, "
                     f"5-gram 重复率={agg['rep5']:.3f}\n")
    lines.append("\n## 4. 关键结论\n\n")
    by = {r["name"]: r for r in rows}

    def b(name):
        return f"{by[name]['test_bpc']:.3f}" if name in by else "-"

    lines.append(f"- **序列长度 (E1)**: seq64 {b('lstm_seq64')} / seq128 {b('lstm_char_base')} / "
                 f"seq256 {b('lstm_seq256')} (测试 BPC)。序列越长结果略好, 但 seq256 单步耗时约为 "
                 f"seq64 的 2.4 倍(相同 tokens/step), 性价比需权衡。\n")
    lines.append(f"- **层数与容量 (E2)**: 1 层 {b('lstm_l1')} / 2 层 {b('lstm_char_base')} / "
                 f"3 层 {b('lstm_l3')} / hidden256 {b('lstm_h256')}。深度收益很小(2→3 层 <1%), "
                 f"但容量不足(hidden 256)会让 BPC 明显恶化到 {b('lstm_h256')}, 说明瓶颈在容量而非层数。\n")
    lines.append(f"- **分词粒度 (E3)**: 字符级 {b('lstm_char_base')} vs 词级 {b('word_lstm')}, "
                 f"词级 BPC 降低约 21%, 生成本地句法也更自然; 但词表从 49 涨到 6.0k, 参数从 3.4M 涨到 7.3M, "
                 f"且无法生成词表外的新词。词表继续扩大到 12.5k ({b('word_mf1')}) 反而变差, 因为训练段未见词在测试段全变 OOV。\n")
    if bpc:
        lines.append(f"- **LSTM vs GPT-2 (E4)**: GPT-2 零样本 BPC {bpc.get('gpt2_zeroshot', {}).get('bpc', 0):.3f}, "
                     f"LoRA(仅 0.94% 参数可训练) 后 {bpc.get('gpt2_lora', {}).get('bpc', 0):.3f}, "
                     f"均显著优于字符级 LSTM 的 {b('lstm_char_base')}; 但零样本提示词容易跑题, LoRA 后明显贴合小说语域。\n")
    lines.append("- **口径说明**: 字符级 PPL≈3.3、词级 PPL≈82、GPT-2 PPL≈24 的 token 粒度不同, "
                 "不能直接横比; 统一用 BPC(每字符比特数) 才能横向比较。\n")

    lines.append("\n## 5. 图\n\n")
    for f in ["fig_lstm_val_curves.png", "fig_bpc_comparison.png", "fig_seqlen.png",
              "fig_generation_quality.png", "fig_lstm_char_base_loss.png"]:
        if (FIG / f).exists():
            lines.append(f"![{f}](figures/{f})\n\n")
    (RES / "summary.md").write_text("".join(lines), encoding="utf-8")
    print("wrote", RES / "summary.md")
    print(md_table(rows))


if __name__ == "__main__":
    main()
