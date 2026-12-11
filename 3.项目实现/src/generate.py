"""文本采样生成 + 生成质量指标计算。

用法:
    python -m src.generate --ckpt checkpoints/char_l128_best.pt --name char_l128
    python -m src.generate --ckpt checkpoints/char_l128_best.pt --name char_l128 \
        --temps 0.7,1.0 --top-k 0,40 --num 3 --length 600

采样策略:
    temperature 缩放 logits, top-k 截断, top-p(nucleus) 截断;
    模型逐字符/逐词自回归生成, 隐状态在时间步之间传递。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch import nn

from .data import PROJECT_ROOT, Tokenizer, read_clean_text, split_text
from .metrics import evaluate_generations
from .models import CharRNN, ModelConfig


# --------------------------------------------------------------------------- #
# 加载
# --------------------------------------------------------------------------- #
def load_checkpoint(path: str | Path, device: torch.device = torch.device("cuda")):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["model_config"])
    model = CharRNN(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    tokenizer = Tokenizer.from_json(ckpt["tokenizer"])
    return model, tokenizer, ckpt


# --------------------------------------------------------------------------- #
# 采样
# --------------------------------------------------------------------------- #
def _filter_logits(logits: torch.Tensor, top_k: int, top_p: float,
                   ban_id: int | None = None) -> torch.Tensor:
    if ban_id is not None:
        logits = logits.clone()
        logits[..., ban_id] = float("-inf")
    if top_k and top_k > 0:
        k = min(top_k, logits.size(-1))
        kth = torch.topk(logits, k).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p and 0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        remove = cum - probs > top_p          # 保留累计概率首次超过 p 的那个 token
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
    return logits


@torch.no_grad()
def generate_text(
    model: CharRNN,
    tokenizer: Tokenizer,
    prime: str,
    n_tokens: int,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    device: torch.device = torch.device("cuda"),
    seed: int | None = None,
) -> str:
    if seed is not None:
        torch.manual_seed(seed)
    ids = tokenizer.encode(prime)
    if not ids:
        ids = [tokenizer.unk_id]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    hidden = model.init_hidden(1, device)
    logits, hidden = model(x)
    logits = logits[:, -1, :] / max(temperature, 1e-6)

    out = list(ids)
    # 词级模型采样时禁止输出 <unk>, 避免生成文本里出现占位符
    ban = tokenizer.unk_id if tokenizer.level == "word" else None
    for _ in range(n_tokens):
        step_logits = _filter_logits(logits, top_k, top_p, ban)
        probs = torch.softmax(step_logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)
        out.append(int(nxt.item()))
        logits, hidden = model(nxt, hidden)
        logits = logits[:, -1, :] / max(temperature, 1e-6)
    return tokenizer.decode(out)


def reference_paragraphs(k: int = 6) -> List[str]:
    """从测试集(模型没见过的部分)抽取参考文段, 用于 ROUGE 对比。"""
    cleaned = read_clean_text()
    _, _, test_text = split_text(cleaned)
    paras = [p for p in test_text.split("\n\n") if len(p) > 200]
    step = max(1, len(paras) // k)
    return [paras[i * step] for i in range(k)]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def run(
    ckpt: str,
    name: str,
    prime: str,
    length: int,
    temps: List[float],
    top_ks: List[int],
    top_p: float,
    num: int,
    out_dir: Path,
) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, meta = load_checkpoint(ckpt, device)
    refs = reference_paragraphs()

    lines = [f"# {name} 生成样例\n", f"- checkpoint: `{ckpt}`\n",
             f"- 提示词(prime): `{prime}`\n",
             f"- 每条生成长度: {length} {'词' if tokenizer.level == 'word' else '字符'}\n",
             f"- 采样参数: temperature={temps}, top_k={top_ks}, top_p={top_p}\n"]
    summary: Dict = {"name": name, "prime": prime, "length": length,
                     "models": [meta["model_config"]], "settings": []}

    for temp in temps:
        for k in top_ks:
            texts = []
            lines.append(f"\n## temperature={temp}, top_k={k}\n")
            for i in range(num):
                txt = generate_text(model, tokenizer, prime, length, temperature=temp,
                                    top_k=k, top_p=top_p, device=device, seed=1000 + i)
                texts.append(txt)
                lines.append(f"\n**[sample {i + 1}]**\n\n```text\n{txt}\n```\n")
            m = evaluate_generations(texts, refs)
            m.update({"temperature": temp, "top_k": k})
            summary["settings"].append({"prime": prime, "temperature": temp,
                                        "top_k": k, "texts": texts, "metrics": m})
            lines.append(f"\n指标: {json.dumps(m, ensure_ascii=False)}\n")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}_gen.md").write_text("".join(lines), encoding="utf-8")
    (out_dir / f"{name}_gen.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved -> {out_dir / f'{name}_gen.md'}")
    return summary


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="从 checkpoint 采样生成文本")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--name", default="")
    p.add_argument("--prime", default="happy families are all alike")
    p.add_argument("--length", type=int, default=600)
    p.add_argument("--temps", default="0.7,1.0")
    p.add_argument("--top-k", default="0,40")
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--num", type=int, default=3)
    p.add_argument("--out-dir", default=str(PROJECT_ROOT / "results" / "samples"))
    return p.parse_args(argv)


if __name__ == "__main__":
    a = parse_args()
    nm = a.name or Path(a.ckpt).stem
    run(
        ckpt=a.ckpt,
        name=nm,
        prime=a.prime,
        length=a.length,
        temps=[float(t) for t in a.temps.split(",")],
        top_ks=[int(k) for k in a.top_k.split(",")],
        top_p=a.top_p,
        num=a.num,
        out_dir=Path(a.out_dir),
    )
