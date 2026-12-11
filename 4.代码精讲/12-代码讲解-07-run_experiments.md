# 12 · 代码讲解 07：`src/run_experiments.py` 实验编排

> 文件：[`src/run_experiments.py`](../3.项目实现/src/run_experiments.py)
> 职责：把 8 个 LSTM 实验、生成样例、汇总脚本串成一条命令，已经跑过的自动跳过。
> 这一篇讲"实验矩阵"是怎么写成代码的，以及为什么每个实验要单开子进程。

---

## 一、实验清单 `RUNS`

```python
RUNS = [
    # (组别, 实验名, 额外参数)
    ("e1", "lstm_seq64",     ["--seq-len", "64",  "--batch-size", "256"]),
    ("e1", "lstm_char_base", ["--seq-len", "128", "--batch-size", "128"]),
    ("e1", "lstm_seq256",    ["--seq-len", "256", "--batch-size", "64"]),
    ("e2", "lstm_l1",        ["--seq-len", "128", "--batch-size", "128", "--num-layers", "1"]),
    ("e2", "lstm_l3",        ["--seq-len", "128", "--batch-size", "128", "--num-layers", "3"]),
    ("e2", "lstm_h256",      ["--seq-len", "128", "--batch-size", "128", "--hidden-size", "256"]),
    ("e3", "word_lstm",      ["--tokenizer", "word", "--seq-len", "64", "--batch-size", "128",
                              "--min-freq", "3", "--max-steps", "1400"]),
    ("e3", "word_mf1",       ["--tokenizer", "word", "--seq-len", "64", "--batch-size", "128",
                              "--min-freq", "1", "--max-steps", "1400"]),
]
```

| 组 | 实验名 | 变量 | 参数量 |
|---|---|---|---|
| e1 | `lstm_seq64` | seq 64 | 3,447,473 |
| e1 | `lstm_char_base` | seq 128（基准） | 3,447,473 |
| e1 | `lstm_seq256` | seq 256 | 3,447,473 |
| e2 | `lstm_l1` | 1 层 | 1,346,225 |
| e2 | `lstm_l3` | 3 层 | 5,548,721 |
| e2 | `lstm_h256` | hidden 256 | 940,465 |
| e3 | `word_lstm` | 词级，词表 6,040 | 7,287,704 |
| e3 | `word_mf1` | 词级，词表 12,462 | 11,404,206 |

> 说明：仓库里的这份脚本已经和 `results/metrics/` 的真实记录对齐——
> `word_lstm` 是 `min_freq=3`（词表 6,040），另外补上了原先手工跑的 `word_mf1`。
> 这样一条 `python -m src.run_experiments` 就能复现表里的全部 8 行，不会出现
> "脚本跑出来的词表和报告不一致"的问题。

### 1.1 公共参数 `COMMON`

```python
COMMON = ["--max-steps", "3500", "--lr", "2e-3", "--seed", "42", "--log-every", "500"]
```

所有 LSTM 实验共享：3500 步、2e-3 学习率、seed 42、每 500 步打日志。
`word_lstm` / `word_mf1` 在 `extra` 里把 `--max-steps` 覆盖成 1400（argparse 后出现的值生效）。

### 1.2 为什么 batch 随 seq_len 变

| seq_len | batch | `batch × seq_len` |
|---|---|---|
| 64 | 256 | 16,384 |
| 128 | 128 | 16,384 |
| 256 | 64 | 16,384 |

保持每步看到的 token 数恒定，3500 步看到的总字符数都是 **57,344,000**。
如果固定 batch 只改 seq_len，seq256 每步看到的字符就是 seq64 的 4 倍，
"谁的 BPC 低"就变成了"谁看的字符多"，对比不公平。

---

## 二、生成配置 `GEN`

```python
GEN = {
    "lstm_char_base": ["--temps", "0.7,1.0", "--top-k", "0,20", "--length", "500"],
    "lstm_seq64":  ["--temps", "0.8", "--top-k", "0", "--length", "500"],
    ...
    "word_lstm": ["--temps", "0.8", "--top-k", "0", "--length", "120",
                  "--prime", "happy families"],
    "word_mf1":  ["--temps", "0.8", "--top-k", "0", "--length", "120",
                  "--prime", "happy families"],
}
```

- 字符级模型生成长度 500 **字符**；
- 词级模型 120 **词**，因为一个词约等于 4~6 个字符，120 词已经接近 600 字符；
- 基准模型多跑一组 `T=0.7/top-k=20`，用于对比"保守采样"和"纯随机采样"。

---

## 三、主流程

```python
def main(argv=None):
    p.add_argument("--only", default="all", choices=["all", "e1", "e2", "e3", "gen"])
    p.add_argument("--force", action="store_true")
    ...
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
```

三个设计：

1. **幂等**：`metrics/{name}.json` 存在就跳过，断了可以接着跑；要重跑加 `--force`；
2. **分组**：`--only e1` 只跑序列长度三组，方便单独补实验；
3. **最后一定汇总**：不管跑了哪组，都会调 `aggregate.py`，保证 `summary.md` 与最新结果一致。

---

## 四、`run`：子进程 + 日志

```python
def run(cmd, log_name):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    print(">>", " ".join(cmd), flush=True)
    with (LOG_DIR / f"{log_name}.log").open("w", encoding="utf-8") as f:
        r = subprocess.run(cmd, cwd=PROJECT_ROOT, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise SystemExit(f"命令失败: {' '.join(cmd)} (日志: {log_name}.log)")
```

为什么用子进程而不是直接调 `train()`：

| 原因 | 说明 |
|---|---|
| 显存释放 | 进程退出，CUDA context 彻底销毁，不会残留 |
| 故障隔离 | 一个实验 OOM/报错，不影响前面的结果 |
| 日志清晰 | 每个实验一个 log，方便回看 |
| 与命令行一致 | 你手敲的命令和脚本跑的命令完全相同，便于排查 |

`cwd=PROJECT_ROOT` 保证 `python -m src.train` 能找到包。

---

## 五、一次完整的运行顺序

`python -m src.run_experiments` 会依次：

```
train_lstm_seq64.log
train_lstm_char_base.log
train_lstm_seq256.log
train_lstm_l1.log
train_lstm_l3.log
train_lstm_h256.log
train_word_lstm.log
train_word_mf1.log
gen_lstm_char_base.log
gen_lstm_seq64.log
gen_lstm_seq256.log
gen_lstm_l1.log
gen_lstm_l3.log
gen_lstm_h256.log
gen_word_lstm.log
gen_word_mf1.log
aggregate.log
```

在 RTX 4070 上总耗时约 25~30 分钟（8 个训练 + 8 组生成 + 汇总）。
单独跑基准：`python -m src.train --name lstm_char_base ...` 约 197 秒。

---

## 六、如何加一个新实验

以"dropout 0.5"为例：

1. 在 `RUNS` 加一行：

```python
("e2", "lstm_drop50", ["--seq-len", "128", "--batch-size", "128", "--dropout", "0.5"]),
```

2. 在 `GEN` 加一行（可选）：

```python
"lstm_drop50": ["--temps", "0.8", "--top-k", "0", "--length", "500"],
```

3. 在 `aggregate.py` 的 `RUN_LABELS` 加：

```python
"lstm_drop50": ("E2 正则化", "char, seq128, 2x512, dropout0.5"),
```

4. 重跑 `python -m src.run_experiments --only e2`（只会跑缺失的），再 `python -m src.aggregate`。

如果忘了第 3 步，`collect_lstm()` 会因为没有标签而跳过这个实验——这是有意的白名单机制，
防止临时冒烟实验污染正式表格。

---

## 七、和手工命令的对应关系

脚本里的：

```python
run([py, "-m", "src.train", "--name", "lstm_char_base"]
    + ["--max-steps", "3500", "--lr", "2e-3", "--seed", "42", "--log-every", "500"]
    + ["--seq-len", "128", "--batch-size", "128"])
```

等价于手敲：

```bash
python -m src.train --name lstm_char_base \
    --max-steps 3500 --lr 2e-3 --seed 42 --log-every 500 \
    --seq-len 128 --batch-size 128
```

答辩时如果被问"你的实验是怎么跑的"，可以直接打开这个文件，指给老师看参数来源。

---

## 八、常见坑

| 坑 | 现象 | 处理 |
|---|---|---|
| 已有 json 但想重跑 | 一直 skip | 加 `--force` |
| 只跑 `--only e1` | 汇总里缺 e2/e3 | 汇总只反映已有结果，属正常 |
| 子进程找不到模块 | `No module named src` | 必须在 `3.项目实现` 目录下执行 |
| 日志为空 | 进程启动就失败 | 看 `results/logs/*.log` 末尾 |
| Windows 路径 | `checkpoints/xxx.pt` 用 `/` 也能跑 | pathlib 会处理 |
| 换机器显存不足 | OOM | 降 `--batch-size`，或改 `COMMON` |

下一篇：[13-代码讲解-08-aggregate](13-代码讲解-08-aggregate.md)。
