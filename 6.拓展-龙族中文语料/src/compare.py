"""字符级 LSTM 与中文预训练 GPT-2(LoRA 微调) 的生成与 bpc 对照。

用法:
    python -m src.compare

产物:
    results/samples/comparison.md    并排样例 + bpc 表
    results/samples/comparison.json  机器可读结果
    results/figures/bpc_compare.png  bpc 柱状对比

说明:
    如果有多次 LoRA 实验(如 gpt2_lora / gpt2_lora_r16), 自动选测试 bpc 最低的那次。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from .data import PROJECT_ROOT
from .generate import generate_text, load_checkpoint

BASE_MODEL = PROJECT_ROOT / "models" / "gpt2-chinese-cluecorpussmall"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
SAMPLES_DIR = PROJECT_ROOT / "results" / "samples"
FIG_DIR = PROJECT_ROOT / "results" / "figures"
GPT2_RUNS = ["gpt2_lora_r16", "gpt2_lora"]

PRIMES = ["路明非", "“哥哥”", "雨夜里的高架路上", "他站在东京的街头"]
TEMPERATURE = 0.8
TOP_K = 50
LENGTH = 200

_CJK = "\u4e00-\u9fff\u3000-\u303f\uff00-\uffef"
_CJK_SPACE_RE = re.compile(rf"(?<=[{_CJK}])\s+(?=[{_CJK}])")


def despace_cjk(text: str) -> str:
    """中文 BERT 分词器 decode 会在字与字间插空格, 这里去掉(保留中英文之间的空格)。"""
    return _CJK_SPACE_RE.sub("", text)


def pick_best_gpt2() -> Tuple[str, Dict, Path]:
    best = None
    for name in GPT2_RUNS:
        path = METRICS_DIR / f"{name}.json"
        if not path.exists():
            continue
        m = json.loads(path.read_text(encoding="utf-8"))
        adapter = Path(m.get("adapter_dir") or "")
        if not adapter.exists():
            continue
        if best is None or m["test"]["bpc"] < best[1]["test"]["bpc"]:
            best = (name, m, adapter)
    if best is None:
        raise FileNotFoundError("没有找到可用的 GPT-2 LoRA 适配器")
    return best


def load_gpt2(adapter_dir: Path, device: torch.device):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.to(device).eval()
    return model, tokenizer


@torch.no_grad()
def gpt2_generate(model, tokenizer, prime: str, n_chars: int, device: torch.device,
                  temperature: float = 0.8, top_k: int = 50, seed: int = 1000) -> str:
    torch.manual_seed(seed)
    ids = tokenizer.encode(prime, return_tensors="pt").to(device)
    out = model.generate(
        input_ids=ids,
        max_new_tokens=int(n_chars * 1.1) + 8,
        do_sample=True,
        temperature=temperature,
        top_k=top_k,
        top_p=1.0,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.eos_token_id,
    )
    text = tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    return prime + despace_cjk(text)[:n_chars]


def _load_metrics(name: str) -> Dict:
    return json.loads((METRICS_DIR / f"{name}.json").read_text(encoding="utf-8"))


def plot_bpc(rows: List[Dict], out: Path) -> None:
    labels = [r["model"] for r in rows]
    val = [r["val_bpc"] for r in rows]
    test = [r["test_bpc"] for r in rows]
    x = range(len(rows))
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=150)
    w = 0.36
    ax.bar([i - w / 2 for i in x], val, width=w, label="val bpc", color="#4C72B0")
    ax.bar([i + w / 2 for i in x], test, width=w, label="test bpc", color="#C44E52")
    for i, (v, t) in enumerate(zip(val, test)):
        ax.text(i - w / 2, v + 0.03, f"{v:.3f}", ha="center", fontsize=8)
        ax.text(i + w / 2, t + 0.03, f"{t:.3f}", ha="center", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("bits per character (lower = better)")
    ax.set_title("Longzu corpus: LSTM (scratch) vs GPT-2 (LoRA)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def run() -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lstm, lstm_tok, _ = load_checkpoint(PROJECT_ROOT / "checkpoints" / "char_lstm_best.pt", device)
    gpt2_name, gpt2_m, gpt2_adapter = pick_best_gpt2()
    gpt2, gpt2_tok = load_gpt2(gpt2_adapter, device)
    print(f"using GPT-2 adapter: {gpt2_name} ({gpt2_adapter})")

    samples: Dict[str, List[str]] = {"lstm": [], "gpt2": []}
    for i, prime in enumerate(PRIMES):
        samples["lstm"].append(generate_text(lstm, lstm_tok, prime, LENGTH, temperature=TEMPERATURE,
                                             top_k=TOP_K, seed=2000 + i, device=device))
        samples["gpt2"].append(gpt2_generate(gpt2, gpt2_tok, prime, LENGTH, device,
                                             temperature=TEMPERATURE, top_k=TOP_K, seed=2000 + i))

    lstm_m = _load_metrics("char_lstm")
    rows = [
        {
            "model": "char-LSTM (from scratch)",
            "val_bpc": lstm_m["val"]["bpc"],
            "test_bpc": lstm_m["test"]["bpc"],
            "val_ppl_or_token": lstm_m["val"]["ppl"],
            "trainable_params": lstm_m["params"],
            "tokens_seen": lstm_m["tokens_seen"],
            "wall_time_sec": lstm_m["wall_time_sec"],
        },
        {
            "model": f"GPT-2 Chinese + LoRA ({gpt2_m['mode']})",
            "val_bpc": gpt2_m["val"]["bpc"],
            "test_bpc": gpt2_m["test"]["bpc"],
            "val_ppl_or_token": gpt2_m["val"]["ppl_per_token"],
            "trainable_params": gpt2_m["trainable_params"],
            "tokens_seen": gpt2_m["tokens_seen"],
            "wall_time_sec": gpt2_m["wall_time_sec"],
        },
    ]
    plot_bpc(rows, FIG_DIR / "bpc_compare.png")

    lines: List[str] = ["# 龙族语料: 字符级 LSTM vs 中文 GPT-2(LoRA) 对照\n",
                        f"- 采样参数: temperature={TEMPERATURE}, top_k={TOP_K}, 每条 {LENGTH} 字符\n",
                        "\n## bpc / 规模对比\n\n",
                        "| 模型 | 可训练参数 | 训练 token 数 | 训练耗时(s) | val bpc | test bpc | val ppl/token |\n",
                        "|---|---|---|---|---|---|---|\n"]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['trainable_params']:,} | {r['tokens_seen']:,} | "
            f"{r['wall_time_sec']} | {r['val_bpc']:.4f} | {r['test_bpc']:.4f} | "
            f"{r['val_ppl_or_token']:.2f} |\n"
        )
    lines.append("\n> bpc = 测试集总负对数似然(bit) / 字符数, 两边口径一致; 越低越好。\n")

    for i, prime in enumerate(PRIMES):
        lines.append(f"\n## 开头: `{prime}`\n")
        lines.append(f"\n**char-LSTM**\n\n```text\n{samples['lstm'][i]}\n```\n")
        lines.append(f"\n**GPT-2 + LoRA**\n\n```text\n{samples['gpt2'][i]}\n```\n")

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    (SAMPLES_DIR / "comparison.md").write_text("".join(lines), encoding="utf-8")
    result = {"rows": rows, "primes": PRIMES, "samples": samples,
              "gpt2_run": gpt2_name,
              "settings": {"temperature": TEMPERATURE, "top_k": TOP_K, "length": LENGTH}}
    (SAMPLES_DIR / "comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved -> {SAMPLES_DIR / 'comparison.md'}")
    return result


if __name__ == "__main__":
    run()
