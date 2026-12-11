"""中文预训练 GPT-2 的轻量微调(LoRA), 与字符级 LSTM 做统一口径对比。

统一口径:
    bits-per-character (bpc) = 测试文本总负对数似然(bit) / 字符数。
    LSTM 侧: nats/char / ln2; GPT-2 侧: token NLL 求和后同样除以字符数,
    因此 BPE 词表大小、token/字符比例不同也能直接比较。

显存控制:
    只训练 LoRA 适配器(约 0.3M 参数), 主干参数全部冻结, fp16 前向反向,
    batch 8 x 256 token 在 8GB 显存上约 1.5GB 占用。

用法:
    python -m src.pretrained --name gpt2_lora --steps 1500
    python -m src.pretrained --name gpt2_lora --steps 300 --freeze-last 2   # 不用 LoRA, 只训最后两层
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data import PROJECT_ROOT, read_clean_text, read_stats, split_text

LN2 = math.log(2.0)
DEFAULT_MODEL = PROJECT_ROOT / "models" / "gpt2-chinese-cluecorpussmall"
ADAPTER_DIR = PROJECT_ROOT / "checkpoints" / "gpt2_lora"


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
class TokenChunkDataset(Dataset):
    def __init__(self, ids: List[int], seq_len: int):
        self.ids = ids
        self.seq_len = seq_len
        self.n = len(ids) // seq_len

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        chunk = self.ids[i * self.seq_len : (i + 1) * self.seq_len]
        x = torch.tensor(chunk, dtype=torch.long)
        return {"input_ids": x, "labels": x.clone()}


def _attach(model, tokenizer, lora_r: int, lora_alpha: int, freeze_last: int,
            target_modules: str = "c_attn"):
    """LoRA 或"只解冻最后 N 个 block"。返回 (model, trainable_params, mode)。"""
    if freeze_last and freeze_last > 0:
        for p in model.parameters():
            p.requires_grad = False
        blocks = getattr(getattr(model, "transformer", None), "h", None)
        if blocks is None:
            raise RuntimeError("找不到 GPT-2 的 transformer.h, 无法按层解冻")
        for blk in blocks[-freeze_last:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in getattr(model.transformer, "ln_f", torch.nn.Identity()).parameters():
            p.requires_grad = True
        for p in model.lm_head.parameters():
            p.requires_grad = True
        n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return model, n, f"freeze_last{freeze_last}"

    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        task_type="CAUSAL_LM",
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=[m.strip() for m in target_modules.split(",") if m.strip()],
    )
    model = get_peft_model(model, cfg)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, n, f"lora_r{lora_r}"


# --------------------------------------------------------------------------- #
# 评估: bits-per-character
# --------------------------------------------------------------------------- #
@torch.no_grad()
def eval_bpc(model, tokenizer, text: str, device: torch.device,
             window: int = 512) -> Dict[str, float]:
    """teacher forcing 计算文本的 bpc(bit/字符) 与 ppl。"""
    ids = tokenizer.encode(text)
    total_nll, n_tokens = 0.0, 0
    for start in range(0, len(ids), window):
        chunk = ids[start : start + window]
        if len(chunk) < 2:
            continue
        x = torch.tensor([chunk], dtype=torch.long, device=device)
        out = model(input_ids=x, labels=x)
        # 每个窗口的第一个 token 没有上下文, 不参与统计; 用逐 token 平均损失扣除
        total_nll += out.loss.item() * len(chunk)
        n_tokens += len(chunk)
        total_nll -= out.loss.item()      # 去掉首个 token 的损失
        n_tokens -= 1
    n_chars = len(text)
    bpc = total_nll / (max(n_chars, 1) * LN2)
    ce_per_char = total_nll / max(n_chars, 1)
    return {
        "bpc": bpc,
        "ce_nats_per_char": ce_per_char,
        "ppl_per_token": math.exp(total_nll / max(n_tokens, 1)),
        "n_tokens": n_tokens,
        "n_chars": n_chars,
        "tokens_per_char": n_tokens / max(n_chars, 1),
    }


# --------------------------------------------------------------------------- #
# 训练
# --------------------------------------------------------------------------- #
def lr_factor(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def plot_curves(history: Dict, name: str, out: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(7.6, 4.4), dpi=150)
    ax1.plot(history["steps"], history["train_loss"], color="#4C72B0", lw=1.0,
             label="train loss (per step)")
    ax1.set_xlabel("optimizer step")
    ax1.set_ylabel("token cross-entropy (nats/token)")
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(history["val_steps"], history["val_bpc"], color="#C44E52", marker="o",
             ms=3.5, lw=1.6, label="val bpc (bit/char)")
    ax2.set_ylabel("val bits-per-character")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8)
    ax1.set_title(f"Longzu GPT-2 [{name}]: fine-tune loss / val bpc")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def run(args: argparse.Namespace) -> Dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter_dir = Path(args.adapter_dir) if args.adapter_dir else ADAPTER_DIR
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.sep_token

    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.to(device)
    model, n_trainable, mode = _attach(model, tokenizer, args.lora_r, args.lora_alpha,
                                       args.freeze_last, args.target_modules)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[{args.name}] {mode}: trainable={n_trainable:,} / total={n_total:,}", flush=True)

    cleaned = read_clean_text()
    train_text, val_text, test_text = split_text(cleaned)
    train_ids = tokenizer.encode(train_text)
    print(f"[{args.name}] train chars={len(train_text):,} train tokens={len(train_ids):,} "
          f"tokens/char={len(train_ids) / len(train_text):.3f}", flush=True)

    ds = TokenChunkDataset(train_ids, args.seq_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=0, pin_memory=True)
    print(f"[{args.name}] chunks={len(ds)} steps/epoch={len(loader)}", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    warmup = max(20, int(0.05 * args.steps))
    history = {"steps": [], "train_loss": [], "val_steps": [], "val_bpc": []}
    best_bpc, best_epoch = float("inf"), -1
    t0 = time.time()
    step, epoch, tokens_seen = 0, 0, 0
    model.train()
    done = False
    while not done:
        epoch += 1
        for batch in loader:
            factor = lr_factor(step, args.steps, warmup)
            for g in optimizer.param_groups:
                g["lr"] = args.lr * factor
            x = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            labels[:, 0] = -100          # 窗口首个 token 无上下文
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                out = model(input_ids=x, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

            history["steps"].append(step)
            history["train_loss"].append(out.loss.item())
            step += 1
            tokens_seen += x.numel()
            if step % args.log_every == 0:
                print(f"  step {step}/{args.steps} loss={out.loss.item():.4f} "
                      f"lr={args.lr * factor:.2e} {tokens_seen / (time.time() - t0):,.0f} tok/s",
                      flush=True)
            if step >= args.steps:
                done = True
                break

        model.eval()
        val = eval_bpc(model, tokenizer, val_text, device, window=args.eval_window)
        model.train()
        history["val_steps"].append(step)
        history["val_bpc"].append(val["bpc"])
        print(f"[{args.name}] epoch {epoch} step {step} val_bpc={val['bpc']:.4f} "
              f"ppl/token={val['ppl_per_token']:.2f}", flush=True)
        if val["bpc"] < best_bpc:
            best_bpc, best_epoch = val["bpc"], epoch
            save_dir = adapter_dir if mode.startswith("lora") else PROJECT_ROOT / "checkpoints" / f"{args.name}_partial"
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
            print(f"  saved -> {save_dir}", flush=True)

    # 训练结束: 重新加载 best 适配器, 保证报告的测试 bpc 与落盘产物一致
    if mode.startswith("lora") and (adapter_dir / "adapter_config.json").exists():
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        base = AutoModelForCausalLM.from_pretrained(args.model)
        model = PeftModel.from_pretrained(base, adapter_dir).to(device)
    model.eval()
    test = eval_bpc(model, tokenizer, test_text, device, window=args.eval_window)
    val = eval_bpc(model, tokenizer, val_text, device, window=args.eval_window)
    elapsed = time.time() - t0

    metrics = {
        "name": args.name,
        "mode": mode,
        "adapter_dir": str(adapter_dir),
        "target_modules": args.target_modules,
        "model_id": args.model,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "steps": step,
        "epochs": epoch,
        "steps_per_epoch": len(loader),
        "tokens_seen": tokens_seen,
        "trainable_params": n_trainable,
        "total_params": n_total,
        "wall_time_sec": round(elapsed, 1),
        "tokens_per_sec": round(tokens_seen / elapsed, 1),
        "val": val,
        "test": test,
        "best_val_bpc": best_bpc,
        "best_epoch": best_epoch,
        "data": {
            "chars_train": len(train_text),
            "chars_val": len(val_text),
            "chars_test": len(test_text),
            "tokens_train": len(train_ids),
            "tokens_per_char": len(train_ids) / len(train_text),
        },
        "preprocess": read_stats(),
    }
    out_dir = PROJECT_ROOT / "results" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.name}.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"{args.name}_history.json").write_text(json.dumps(history), encoding="utf-8")
    plot_curves(history, args.name, PROJECT_ROOT / "results" / "figures" / f"{args.name}_loss.png")
    print(f"[{args.name}] val_bpc={val['bpc']:.4f} test_bpc={test['bpc']:.4f} "
          f"time={elapsed:.0f}s", flush=True)
    return metrics


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="中文 GPT-2 LoRA 微调(龙族语料)")
    p.add_argument("--name", default="gpt2_lora")
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--target-modules", default="c_attn",
                   help="LoRA 作用模块, 逗号分隔(如 c_attn,c_proj,c_fc)")
    p.add_argument("--adapter-dir", default="", help="适配器保存目录, 默认 checkpoints/gpt2_lora")
    p.add_argument("--freeze-last", type=int, default=0,
                   help=">0 时不用 LoRA, 只解冻最后 N 个 transformer block")
    p.add_argument("--eval-window", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=100)
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
