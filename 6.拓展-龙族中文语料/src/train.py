"""训练字符级 LSTM 语言模型(龙族语料)。

用法:
    python -m src.train --name char_lstm
    python -m src.train --name smoke --max-steps 60 --log-every 20

产物:
    checkpoints/{name}_best.pt / {name}_last.pt
    results/figures/{name}_loss.png
    results/metrics/{name}.json / {name}_history.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import (
    PROJECT_ROOT,
    Tokenizer,
    build_char_tokenizer,
    build_datasets,
    read_clean_text,
    read_stats,
    split_text,
)
from .models import CharRNN, ModelConfig

LN2 = math.log(2.0)


@torch.no_grad()
def evaluate(model: CharRNN, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_nll, total_tokens, total_chars = 0.0, 0, 0
    for x, y, clen in loader:
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        total_nll += criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).item()
        total_tokens += y.numel()
        total_chars += int(clen.sum().item())
    ce = total_nll / total_tokens
    return {
        "ce_nats_per_token": ce,
        "ppl": math.exp(ce),
        "bpc": total_nll / (max(total_chars, 1) * LN2),
        "n_tokens": total_tokens,
        "n_chars": total_chars,
    }


def lr_factor(step: int, total_steps: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total_steps - warmup)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def plot_curves(history: Dict, name: str, fig_dir: Path) -> Path:
    fig, ax1 = plt.subplots(figsize=(7.6, 4.4), dpi=150)
    ax1.plot(history["train_steps"], history["train_loss"], color="#4C72B0", lw=0.8,
             alpha=0.65, label="train loss (per step)")
    ax1.plot(history["val_steps"], history["val_loss"], color="#C44E52", marker="o",
             ms=3.5, lw=1.6, label="val loss (per epoch)")
    ax1.set_xlabel("optimizer step")
    ax1.set_ylabel("cross-entropy (nats/char)")
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(history["val_steps"], history["val_ppl"], color="#55A868", ls="--",
             marker="s", ms=3.5, lw=1.2, label="val perplexity")
    ax2.set_ylabel("val perplexity")

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8)
    ax1.set_title(f"Longzu char-LSTM [{name}]: train / val loss")
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / f"{name}_loss.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def build_loaders(
    seq_len: int, batch_size: int, min_freq: int, seed: int
) -> Tuple[DataLoader, DataLoader, DataLoader, Tokenizer, Dict, Dict]:
    cleaned = read_clean_text()
    train_text, _, _ = split_text(cleaned)
    tokenizer = build_char_tokenizer(train_text, min_freq=min_freq)   # 词表只看训练集
    ds_tr, ds_va, ds_te, stats = build_datasets(cleaned, tokenizer, seq_len)

    g = torch.Generator().manual_seed(seed)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=True,
                       num_workers=0, pin_memory=True, generator=g)
    dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    dl_te = DataLoader(ds_te, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    return dl_tr, dl_va, dl_te, tokenizer, stats, read_stats()


def train(args: argparse.Namespace) -> Dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    dl_tr, dl_va, dl_te, tokenizer, stats, pre_stats = build_loaders(
        args.seq_len, args.batch_size, args.min_freq, args.seed
    )
    cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        embed_dim=args.embed_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        rnn_type=args.rnn,
    )
    model = CharRNN(cfg).to(device)
    print(f"[{args.name}] device={device} vocab={cfg.vocab_size} "
          f"params={model.num_parameters:,} train_chunks={len(dl_tr.dataset)} "
          f"val_chunks={len(dl_va.dataset)} device_speed...", flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    steps_per_epoch = max(1, len(dl_tr))
    warmup = max(20, int(0.03 * args.max_steps))

    history = {"train_steps": [], "train_loss": [], "val_steps": [],
               "val_loss": [], "val_ppl": [], "val_bpc": [], "lr": []}
    best_val = float("inf")
    best_epoch = -1
    global_step = 0
    tokens_seen = 0
    t0 = time.time()

    ckpt_dir = PROJECT_ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = PROJECT_ROOT / "results" / "figures"

    model.train()
    done, epoch = False, 0
    while not done:
        epoch += 1
        for x, y, _ in dl_tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            factor = lr_factor(global_step, args.max_steps, warmup)
            for group in optimizer.param_groups:
                group["lr"] = args.lr * factor

            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(x)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            optimizer.step()

            history["train_steps"].append(global_step)
            history["train_loss"].append(loss.item())
            history["lr"].append(args.lr * factor)
            global_step += 1
            tokens_seen += y.numel()

            if global_step % args.log_every == 0:
                speed = tokens_seen / (time.time() - t0)
                print(f"  step {global_step}/{args.max_steps} loss={loss.item():.4f} "
                      f"lr={args.lr * factor:.2e} {speed:,.0f} tok/s", flush=True)
            if global_step >= args.max_steps:
                done = True
                break

        val = evaluate(model, dl_va, device)
        history["val_steps"].append(global_step)
        history["val_loss"].append(val["ce_nats_per_token"])
        history["val_ppl"].append(val["ppl"])
        history["val_bpc"].append(val["bpc"])
        print(f"[{args.name}] epoch {epoch} step {global_step} "
              f"val_loss={val['ce_nats_per_token']:.4f} val_ppl={val['ppl']:.2f} "
              f"val_bpc={val['bpc']:.3f}", flush=True)

        if val["ce_nats_per_token"] < best_val:
            best_val = val["ce_nats_per_token"]
            best_epoch = epoch
            torch.save(_ckpt(model, cfg, tokenizer, args, val, epoch, global_step, history),
                       ckpt_dir / f"{args.name}_best.pt")
        model.train()

    test = evaluate(model, dl_te, device)
    train_eval = evaluate(model, dl_tr, device)
    torch.save(_ckpt(model, cfg, tokenizer, args, test, epoch, global_step, history),
               ckpt_dir / f"{args.name}_last.pt")

    elapsed = time.time() - t0
    metrics = {
        "name": args.name,
        "config": vars(args),
        "model": asdict(cfg),
        "data": stats,
        "preprocess": pre_stats,
        "train": train_eval,
        "val": {"ce_nats_per_token": history["val_loss"][-1],
                "ppl": history["val_ppl"][-1],
                "bpc": history["val_bpc"][-1]},
        "test": test,
        "best_val_ce": best_val,
        "best_epoch": best_epoch,
        "steps": global_step,
        "epochs": epoch,
        "steps_per_epoch": steps_per_epoch,
        "tokens_seen": tokens_seen,
        "chars_seen": tokens_seen,
        "epochs_equivalent": round(tokens_seen / max(1, stats["n_train_tokens"]), 2),
        "wall_time_sec": round(elapsed, 1),
        "params": model.num_parameters,
        "tokens_per_sec": round(tokens_seen / elapsed, 1),
    }
    out_dir = PROJECT_ROOT / "results" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.name}.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"{args.name}_history.json").write_text(
        json.dumps(history), encoding="utf-8")
    plot_curves(history, args.name, fig_dir)
    print(f"[{args.name}] test: " + json.dumps(test, ensure_ascii=False, indent=2))
    return metrics


def _ckpt(model, cfg, tokenizer, args, metrics, epoch, step, history) -> Dict:
    return {
        "model_config": asdict(cfg),
        "model_state": model.state_dict(),
        "tokenizer": tokenizer.to_json(),
        "seq_len": args.seq_len,
        "train_args": vars(args),
        "metrics": metrics,
        "epoch": epoch,
        "step": step,
    }


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="训练中文字符级 LSTM 语言模型(龙族)")
    p.add_argument("--name", required=True)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--max-steps", type=int, default=4000)
    p.add_argument("--embed-dim", type=int, default=256)
    p.add_argument("--hidden-size", type=int, default=640)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--rnn", default="lstm", choices=["lstm", "gru"])
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--clip", type=float, default=5.0)
    p.add_argument("--min-freq", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
