"""预训练语言模型 GPT-2 的应用: 零样本提示词生成 + 轻量 LoRA 微调。

实验设计:
    1. zero-shot: 直接用风格提示词(prompt)让 GPT-2 续写, 不更新任何参数;
    2. LoRA: 冻结 GPT-2 全部 124M 参数, 只在注意力和 MLP 的投影矩阵上加低秩适配器
       (r=8, 约 0.3M 可训练参数), 在《安娜·卡列尼娜》上做轻量微调;
    3. 用 bits-per-character 在同一尺度上和字符级 LSTM 比较(per-token PPL 因
       分词粒度不同而不可比)。

LoRA 是从零实现的(不依赖 peft): GPT-2 使用 Conv1D 而非 nn.Linear,
因此包装类按权重形状 [in, out] 构造 A(r×in)、B(out×r), 冻结原权重。

用法:
    python -m src.pretrained --mode zero_shot
    python -m src.pretrained --mode finetune --epochs 3
    python -m src.pretrained --mode eval          # 计算两种模型的 BPC
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import PROJECT_ROOT, read_clean_text, split_text
from .metrics import evaluate_generations
from .generate import reference_paragraphs

MODEL_DIR = PROJECT_ROOT / "models" / "gpt2"
CKPT_DIR = PROJECT_ROOT / "checkpoints"
RESULT_DIR = PROJECT_ROOT / "results"


# --------------------------------------------------------------------------- #
# 加载 GPT-2
# --------------------------------------------------------------------------- #
def load_gpt2(device: torch.device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR)).to(device)
    model.eval()
    return model, tok


# --------------------------------------------------------------------------- #
# LoRA: 从零实现
# --------------------------------------------------------------------------- #
class LoRAConv1D(nn.Module):
    """把 GPT-2 的 Conv1D 包装成 冻结原权重 + 低秩增量 的形式。

    Conv1D: y = x @ W + b,  W 形状为 [in, out]
    LoRA:  y = x @ W + (x @ A^T @ B^T) * scaling
    """

    def __init__(self, base: nn.Module, r: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        in_f, out_f = base.weight.shape
        self.A = nn.Parameter(torch.zeros(r, in_f, device=base.weight.device,
                                          dtype=base.weight.dtype))
        self.B = nn.Parameter(torch.zeros(out_f, r, device=base.weight.device,
                                          dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scaling = alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scaling


def apply_lora(model, r: int = 8, alpha: int = 16,
               targets: Tuple[str, ...] = ("c_attn", "c_proj", "c_fc")) -> List[str]:
    """给每个 Transformer block 中的目标 Conv1D 层挂上 LoRA, 返回被替换的层名。"""
    replaced = []
    for block in model.transformer.h:
        for parent_name, parent in [("attn", block.attn), ("mlp", block.mlp)]:
            for target in targets:
                child = getattr(parent, target, None)
                if child is not None and not isinstance(child, LoRAConv1D):
                    setattr(parent, target, LoRAConv1D(child, r, alpha))
                    replaced.append(f"{parent_name}.{target}")
    return replaced


def lora_state(model) -> Dict[str, torch.Tensor]:
    return {n: p.detach().cpu() for n, p in model.named_parameters() if ".A" in n or ".B" in n}


def load_lora(model, state: Dict[str, torch.Tensor]) -> None:
    own = dict(model.named_parameters())
    for n, p in state.items():
        own[n].data.copy_(p.to(own[n].device))


def lora_param_count(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# 数据: 按 token 分块
# --------------------------------------------------------------------------- #
def encode_corpus(tok, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return enc["input_ids"], enc["offset_mapping"]


def make_token_blocks(ids: List[int], block: int, offsets=None):
    """把 token 序列切成 block 长度的块; 若给 offsets, 同时返回每块的字符数。"""
    n = len(ids) // block
    blocks = [ids[i * block : (i + 1) * block] for i in range(n)]
    if offsets is None:
        return blocks, None
    char_lens = []
    for i in range(n):
        st = offsets[i * block + 1][0]   # 第 0 个 token 不作为预测目标
        en = offsets[(i + 1) * block - 1][1]
        char_lens.append(max(1, en - st))
    return blocks, char_lens


@torch.no_grad()
def evaluate_bpc(model, blocks: List[List[int]], char_lens: List[int],
                 device: torch.device, batch_size: int = 8) -> Dict[str, float]:
    """在给定 token 块上计算交叉熵与 bits-per-character。"""
    model.eval()
    total_nll, total_tokens, total_chars = 0.0, 0, 0
    for i in range(0, len(blocks), batch_size):
        chunk = blocks[i : i + batch_size]
        x = torch.tensor(chunk, dtype=torch.long, device=device)
        out = model(input_ids=x, labels=x)
        n_pred = len(chunk) * (x.size(1) - 1)
        total_nll += out.loss.item() * n_pred
        total_tokens += n_pred
        total_chars += sum(char_lens[i : i + batch_size])
    ce = total_nll / total_tokens
    return {"ce_nats_per_token": ce, "ppl_token": math.exp(ce),
            "bpc": total_nll / (total_chars * math.log(2.0)),
            "n_tokens": total_tokens, "n_chars": total_chars}


# --------------------------------------------------------------------------- #
# 生成
# --------------------------------------------------------------------------- #
@torch.no_grad()
def generate_gpt2(model, tok, prompt: str, max_new_tokens: int = 200,
                  temperature: float = 0.9, top_p: float = 0.95,
                  top_k: int = 0, repetition_penalty: float = 1.1,
                  num_return: int = 1, seed: int | None = None,
                  device: torch.device = torch.device("cuda")) -> List[str]:
    if seed is not None:
        torch.manual_seed(seed)
    enc = tok(prompt, return_tensors="pt").to(device)
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        num_return_sequences=num_return,
        pad_token_id=tok.eos_token_id,
    )
    return [tok.decode(o, skip_special_tokens=True) for o in out]


# --------------------------------------------------------------------------- #
# LoRA 微调
# --------------------------------------------------------------------------- #
def finetune(args) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load_gpt2(device)
    # 先冻结全部 124M 参数, 只训练 LoRA 适配器
    for p in model.parameters():
        p.requires_grad_(False)
    replaced = apply_lora(model, args.lora_r, args.lora_alpha, tuple(args.lora_targets.split(",")))
    n_lora = lora_param_count(model)
    model.config.use_cache = False
    print(f"LoRA 注入 {len(replaced)} 层, 可训练参数 {n_lora:,} "
          f"({n_lora / 124.4e6:.2%} of GPT-2)")

    cleaned = read_clean_text()
    train_text, val_text, test_text = split_text(cleaned)
    ids_tr = tok(train_text, add_special_tokens=False)["input_ids"]
    ids_va, off_va = encode_corpus(tok, val_text)
    ids_te, off_te = encode_corpus(tok, test_text)

    blocks, _ = make_token_blocks(ids_tr, args.block_size)
    val_blocks, val_char_lens = make_token_blocks(ids_va, args.block_size, off_va)
    test_blocks, test_char_lens = make_token_blocks(ids_te, args.block_size, off_te)
    print(f"train blocks={len(blocks)} val blocks={len(val_blocks)} test blocks={len(test_blocks)}")

    ds = TensorDataset(torch.tensor(blocks, dtype=torch.long))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_t = torch.tensor(val_blocks, dtype=torch.long, device=device)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    history = {"step": [], "train_loss": [], "epoch": [], "val_loss": [], "val_bpc": []}
    gstep = 0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running, nb = 0.0, 0
        for (x,) in dl:
            x = x.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                loss = model(input_ids=x, labels=x).loss / args.grad_accum
            scaler.scale(loss).backward()
            if (nb + 1) % args.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                gstep += 1
                history["step"].append(gstep)
                history["train_loss"].append(loss.item() * args.grad_accum)
                if gstep % 20 == 0:
                    print(f"  epoch {epoch} step {gstep} loss={loss.item() * args.grad_accum:.4f} "
                          f"{time.time() - t0:.0f}s", flush=True)
            running += loss.item() * args.grad_accum
            nb += 1

        v = evaluate_bpc(model, val_blocks[:64], val_char_lens[:64], device)
        history["epoch"].append(epoch)
        history["val_loss"].append(v["ce_nats_per_token"])
        history["val_bpc"].append(v["bpc"])
        print(f"[LoRA] epoch {epoch} train={running / max(nb,1):.4f} "
              f"val={v['ce_nats_per_token']:.4f} val_bpc={v['bpc']:.3f}", flush=True)

    test = evaluate_bpc(model, test_blocks, test_char_lens, device, args.batch_size)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"lora": lora_state(model), "r": args.lora_r, "alpha": args.lora_alpha,
                "targets": args.lora_targets, "block_size": args.block_size},
               CKPT_DIR / "gpt2_lora.pt")
    metrics = {
        "model": "gpt2-124M + LoRA",
        "lora_layers": len(replaced),
        "lora_params": n_lora,
        "total_params": sum(p.numel() for p in model.parameters()),
        "trainable_ratio": n_lora / sum(p.numel() for p in model.parameters()),
        "config": vars(args),
        "test": test,
        "history": history,
        "wall_time_sec": round(time.time() - t0, 1),
    }
    (RESULT_DIR / "metrics" / "gpt2_lora.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("test BPC:", json.dumps(test))
    plot_lora_curve(history)
    return metrics


def plot_lora_curve(history: Dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    ax1.plot(history["step"], history["train_loss"], color="#4C72B0", lw=1.0,
             label="LoRA train loss (per step)")
    ax1.set_xlabel("optimizer step")
    ax1.set_ylabel("cross-entropy (nats/token)")
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(history["epoch"], history["val_loss"], color="#C44E52", marker="o",
             label="val loss (per epoch)")
    ax2.set_ylabel("val cross-entropy")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8)
    ax1.set_title("GPT-2 + LoRA fine-tuning")
    fig.tight_layout()
    out = RESULT_DIR / "figures" / "gpt2_lora_loss.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 零样本 / 微调后生成 + BPC 评估
# --------------------------------------------------------------------------- #
def run_generation(args) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load_gpt2(device)

    if args.mode in ("lora", "eval_lora"):
        state = torch.load(CKPT_DIR / "gpt2_lora.pt", map_location=device, weights_only=False)
        apply_lora(model, state["r"], state["alpha"], tuple(state["targets"].split(",")))
        load_lora(model, state["lora"])
        model.eval()
        tag = "gpt2_lora"
    else:
        tag = "gpt2_zeroshot"

    refs = reference_paragraphs()
    primes = [p.strip() for p in args.primes.split("||")]
    results: Dict = {"model": tag, "settings": [], "samples": []}
    md = [f"# {tag} 生成样例\n", f"- temperature={args.temperature}, top_p={args.top_p}, "
          f"top_k={args.top_k}, rep_penalty={args.repetition_penalty}\n"]

    for prime in primes:
        md.append(f"\n## 提示词: `{prime}`\n")
        texts = generate_gpt2(model, tok, prime, args.length, args.temperature, args.top_p,
                              args.top_k, args.repetition_penalty, args.num, seed=1000, device=device)
        texts = [t[len(prime):].strip() if t.startswith(prime) else t for t in texts]
        for i, t in enumerate(texts):
            md.append(f"\n**[sample {i + 1}]**\n\n```text\n{prime} {t}\n```\n")
        m = evaluate_generations(texts, refs)
        results["samples"].append({"prime": prime, "texts": texts, "metrics": m})
        md.append(f"\n指标: {json.dumps(m, ensure_ascii=False)}\n")

    out_dir = RESULT_DIR / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{tag}_gen.md").write_text("".join(md), encoding="utf-8")
    (out_dir / f"{tag}_gen.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print(f"saved -> {out_dir / f'{tag}_gen.md'}")
    return results


def run_bpc_eval(args) -> Dict:
    """在测试集上计算 GFP-2(零样本) 与 GPT-2+LoRA 的 BPC。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cleaned = read_clean_text()
    _, _, test_text = split_text(cleaned)
    out: Dict = {}

    model, tok = load_gpt2(device)
    ids_te, off_te = encode_corpus(tok, test_text)
    blocks, char_lens = make_token_blocks(ids_te, args.block_size, off_te)
    out["gpt2_zeroshot"] = evaluate_bpc(model, blocks, char_lens, device, args.batch_size)
    print("zero-shot:", json.dumps(out["gpt2_zeroshot"]))

    state = torch.load(CKPT_DIR / "gpt2_lora.pt", map_location=device, weights_only=False)
    apply_lora(model, state["r"], state["alpha"], tuple(state["targets"].split(",")))
    load_lora(model, state["lora"])
    out["gpt2_lora"] = evaluate_bpc(model, blocks, char_lens, device, args.batch_size)
    print("lora:", json.dumps(out["gpt2_lora"]))

    (RESULT_DIR / "metrics" / "gpt2_bpc.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GPT-2 零样本生成 / LoRA 微调")
    p.add_argument("--mode", default="zero_shot",
                   choices=["zero_shot", "finetune", "lora", "eval", "eval_lora"])
    # LoRA 训练
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-targets", default="c_attn,c_proj,c_fc")
    p.add_argument("--block-size", type=int, default=512)
    # 生成
    p.add_argument("--primes", default="happy families are all alike; every unhappy family is unhappy in its own way.||"
                                     "All happy families are alike, but every unhappy family")
    p.add_argument("--length", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    p.add_argument("--num", type=int, default=3)
    return p.parse_args(argv)


if __name__ == "__main__":
    a = parse_args()
    if a.mode == "finetune":
        finetune(a)
    elif a.mode == "eval":
        run_bpc_eval(a)
    else:
        run_generation(a)
