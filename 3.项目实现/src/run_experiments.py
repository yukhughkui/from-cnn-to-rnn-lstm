"""一键复现全部实验(按顺序执行, 已完成的实验会自动跳过)。

用法:
    python -m src.run_experiments            # 跑 LSTM 全部实验 + 生成样例
    python -m src.run_experiments --only e1  # 只跑某一组

实验矩阵 (序列长度/层数/容量/分词粒度 四组对比):
    E1 序列长度: seq64 / seq128 / seq256, 固定 tokens/step 与步数
    E2 模型结构: 1 层 / 2 层 / 3 层; 隐藏维度 256 / 512
    E3 分词粒度: char vs word
    E4 预训练模型: GPT-2 零样本 / GPT-2 + LoRA (调用 src.pretrained)

注: 所有 LSTM 实验使用相同随机种子与相同优化步数; 不同序列长度时
调整 batch size 使 batch*seq_len 恒定(16384), 这样每条实验看到的字符数一致,
对比才公平。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = PROJECT_ROOT / "results" / "logs"
MET = PROJECT_ROOT / "results" / "metrics"

COMMON = ["--max-steps", "3500", "--lr", "2e-3", "--seed", "42", "--log-every", "500"]

RUNS = [
    # (组别, 实验名, 额外参数)
    ("e1", "lstm_seq64", ["--seq-len", "64", "--batch-size", "256"]),
    ("e1", "lstm_char_base", ["--seq-len", "128", "--batch-size", "128"]),
    ("e1", "lstm_seq256", ["--seq-len", "256", "--batch-size", "64"]),
    ("e2", "lstm_l1", ["--seq-len", "128", "--batch-size", "128", "--num-layers", "1"]),
    ("e2", "lstm_l3", ["--seq-len", "128", "--batch-size", "128", "--num-layers", "3"]),
    ("e2", "lstm_h256", ["--seq-len", "128", "--batch-size", "128", "--hidden-size", "256"]),
    ("e3", "word_lstm", ["--tokenizer", "word", "--seq-len", "64", "--batch-size", "128",
                         "--min-freq", "3", "--max-steps", "1400"]),
    ("e3", "word_mf1", ["--tokenizer", "word", "--seq-len", "64", "--batch-size", "128",
                        "--min-freq", "1", "--max-steps", "1400"]),
]

GEN = {
    "lstm_char_base": ["--temps", "0.7,1.0", "--top-k", "0,20", "--length", "500"],
    "lstm_seq64": ["--temps", "0.8", "--top-k", "0", "--length", "500"],
    "lstm_seq256": ["--temps", "0.8", "--top-k", "0", "--length", "500"],
    "lstm_l1": ["--temps", "0.8", "--top-k", "0", "--length", "500"],
    "lstm_l3": ["--temps", "0.8", "--top-k", "0", "--length", "500"],
    "lstm_h256": ["--temps", "0.8", "--top-k", "0", "--length", "500"],
    "word_lstm": ["--temps", "0.8", "--top-k", "0", "--length", "120",
                  "--prime", "happy families"],
    "word_mf1": ["--temps", "0.8", "--top-k", "0", "--length", "120",
                 "--prime", "happy families"],
}


def run(cmd: list[str], log_name: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    print(">>", " ".join(cmd), flush=True)
    with (LOG_DIR / f"{log_name}.log").open("w", encoding="utf-8") as f:
        r = subprocess.run(cmd, cwd=PROJECT_ROOT, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise SystemExit(f"命令失败: {' '.join(cmd)} (日志: {log_name}.log)")


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", default="all", choices=["all", "e1", "e2", "e3", "gen"])
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)

    py = sys.executable
    for group, name, extra in RUNS:
        if a.only not in ("all", group):
            continue
        if (MET / f"{name}.json").exists() and not a.force:
            print(f"skip {name} (已存在结果)")
            continue
        run([py, "-m", "src.train", "--name", name] + COMMON + extra, f"train_{name}")

    if a.only in ("all", "gen"):
        for name, extra in GEN.items():
            if not (PROJECT_ROOT / "checkpoints" / f"{name}_best.pt").exists():
                print(f"skip gen {name} (缺少 checkpoint)")
                continue
            run([py, "-m", "src.generate", "--ckpt", f"checkpoints/{name}_best.pt",
                 "--name", name, "--num", "2"] + extra, f"gen_{name}")

    run([py, "-m", "src.aggregate"], "aggregate")


if __name__ == "__main__":
    main()
