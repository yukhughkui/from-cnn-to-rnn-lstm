"""从 checkpoint 采样生成中文段落。

用法(命令行):
    python -m src.generate --ckpt checkpoints/char_lstm_best.pt --name char_lstm
    python -m src.generate --ckpt checkpoints/char_lstm_best.pt --name char_lstm \
        --prime "路明非推开宿舍的门" --length 400 --temps 0.7,0.9 --top-k 0,50 --num 3

用法(Python):
    from src.generate import load_checkpoint, generate_text
    model, tok, meta = load_checkpoint("checkpoints/char_lstm_best.pt")
    print(generate_text(model, tok, "路明非", n_chars=300, temperature=0.8, top_k=50))

采样策略: temperature 缩放 + top-k / top-p 截断, 逐字符自回归, 隐状态在步与步之间传递。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch

from .data import PROJECT_ROOT, Tokenizer, read_clean_text, split_text
from .metrics import evaluate_generations
from .models import CharRNN, ModelConfig

DEFAULT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_checkpoint(path: str | Path, device: torch.device = DEFAULT_DEVICE):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["model_config"])
    model = CharRNN(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    tokenizer = Tokenizer.from_json(ckpt["tokenizer"])
    return model, tokenizer, ckpt


def _filter_logits(logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    if top_k and top_k > 0:
        k = min(top_k, logits.size(-1))
        kth = torch.topk(logits, k).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p and 0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        remove = cum - probs > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
    return logits


@torch.no_grad()
def generate_text(
    model: CharRNN,
    tokenizer: Tokenizer,
    prime: str = "路明非",
    n_chars: int = 300,
    temperature: float = 0.9,
    top_k: int = 50,
    top_p: float = 1.0,
    device: torch.device = DEFAULT_DEVICE,
    seed: int | None = None,
    return_continuation: bool = False,
) -> str:
    """给定开头 prime, 续写 n_chars 个字符。"""
    if seed is not None:
        torch.manual_seed(seed)
    ids = tokenizer.encode(prime) or [tokenizer.unk_id]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    hidden = model.init_hidden(1, device)
    logits, hidden = model(x)
    logits = logits[:, -1, :] / max(temperature, 1e-6)

    out = list(ids)
    for _ in range(n_chars):
        step_logits = _filter_logits(logits, top_k, top_p)
        probs = torch.softmax(step_logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)
        out.append(int(nxt.item()))
        logits, hidden = model(nxt, hidden)
        logits = logits[:, -1, :] / max(temperature, 1e-6)
    text = tokenizer.decode(out)
    return text[len(prime):] if return_continuation else text


def reference_paragraphs(k: int = 6) -> List[str]:
    """从测试集(模型未见过)抽参考段落, 用于 ROUGE 风格对比。"""
    cleaned = read_clean_text()
    _, _, test_text = split_text(cleaned)
    paras = [p for p in test_text.split("\n\n") if len(p) > 150]
    step = max(1, len(paras) // k)
    return [paras[i * step] for i in range(k)]


def run(ckpt: str, name: str, prime: str, length: int, temps: List[float],
        top_ks: List[int], top_p: float, num: int, out_dir: Path) -> Dict:
    model, tokenizer, meta = load_checkpoint(ckpt)
    refs = reference_paragraphs()

    lines = [f"# {name} 生成样例(龙族语料)\n",
             f"- checkpoint: `{ckpt}`\n",
             f"- 开头(prime): `{prime}`\n",
             f"- 每条续写: {length} 字符\n",
             f"- 采样参数: temperature={temps}, top_k={top_ks}, top_p={top_p}\n"]
    summary: Dict = {"name": name, "prime": prime, "length": length,
                     "model": meta["model_config"], "settings": []}

    for temp in temps:
        for k in top_ks:
            texts = []
            lines.append(f"\n## temperature={temp}, top_k={k}\n")
            for i in range(num):
                txt = generate_text(model, tokenizer, prime, length, temperature=temp,
                                    top_k=k, top_p=top_p, seed=1000 + i)
                texts.append(txt)
                lines.append(f"\n**[sample {i + 1}]**\n\n```text\n{txt}\n```\n")
            m = evaluate_generations(texts, refs)
            m.update({"temperature": temp, "top_k": k})
            summary["settings"].append(m)
            lines.append(f"\n指标: {json.dumps(m, ensure_ascii=False)}\n")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}_gen.md").write_text("".join(lines), encoding="utf-8")
    (out_dir / f"{name}_gen.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved -> {out_dir / f'{name}_gen.md'}")
    return summary


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="从 checkpoint 续写中文文本")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--name", default="")
    p.add_argument("--prime", default="路明非")
    p.add_argument("--length", type=int, default=300, help="续写字符数")
    p.add_argument("--temps", default="0.7,0.9")
    p.add_argument("--top-k", default="0,50")
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--num", type=int, default=3)
    p.add_argument("--out-dir", default=str(PROJECT_ROOT / "results" / "samples"))
    return p.parse_args(argv)


if __name__ == "__main__":
    a = parse_args()
    run(
        ckpt=a.ckpt,
        name=a.name or Path(a.ckpt).stem,
        prime=a.prime,
        length=a.length,
        temps=[float(t) for t in a.temps.split(",")],
        top_ks=[int(k) for k in a.top_k.split(",")],
        top_p=a.top_p,
        num=a.num,
        out_dir=Path(a.out_dir),
    )
