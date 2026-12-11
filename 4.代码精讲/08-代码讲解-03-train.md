# 08 · 代码讲解 03：`src/train.py` 训练循环

> 文件：[`src/train.py`](../3.项目实现/src/train.py)
> 职责：建 DataLoader → 建模型 → 训练 → 每个 epoch 验证 → 存 best/last → 算测试指标 → 画曲线。
> 这是整个项目最"重"的文件，也是最能体现工程细节的地方。

---

## 一、函数地图

| 行 | 函数 | 作用 |
|---|---|---|
| 52 | `evaluate` | 在给定 loader 上算 CE / PPL / BPC |
| 80 | `lr_factor` | warmup + 余弦退火 |
| 90 | `plot_curves` | 训练/验证损失 + 验证 PPL 双轴图 |
| 125 | `build_loaders` | 清洗文本 → 词表 → Dataset → DataLoader |
| 151 | `train` | 主流程 |
| 278 | `_make_ckpt` | 组装 checkpoint |
| 291 | `parse_args` | 命令行参数 |

---

## 二、`evaluate`：为什么用 `reduction="sum"`

```python
criterion = nn.CrossEntropyLoss(reduction="sum")
total_nll, total_tokens, total_chars = 0.0, 0, 0
for x, y, clen in loader:
    logits, _ = model(x)
    total_nll += criterion(logits.reshape(-1, V), y.reshape(-1)).item()
    total_tokens += y.numel()
    total_chars += int(clen.sum().item())
ce = total_nll / total_tokens
```

如果直接对每个 batch 的 `loss` 取平均，再对 batch 平均，会忽略"最后一个 batch 可能更小"的问题。
用 `sum` 累加总负对数似然，最后除以总 token 数，才是正确的加权平均。

返回：

```python
{
    "ce_nats_per_token": ce,
    "ppl": math.exp(ce),
    "bpc": total_nll / (max(total_chars, 1) * math.log(2)),
    "n_tokens": total_tokens,
    "n_chars": total_chars
}
```

- `ppl` 只在同 token 粒度内可比；
- `bpc` 用**字符数**做分母，跨粒度可比。

### 2.1 `@torch.no_grad()`

评估不需要梯度，关掉后显存占用显著下降，速度也更快。
同时 `model.eval()` 会关闭 Dropout，保证验证结果可复现。

---

## 三、学习率调度：`lr_factor`

```python
def lr_factor(step, total_steps, warmup):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total_steps - warmup)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
```

曲线形状：

```
lr
 ▲
 │      ┌──────────────╮
 │    ╱                ╲
 │  ╱                    ╲
 │╱                       ╲
 └──────────────────────────► step
    warmup        余弦退火到 10%
```

- warmup：前 3% steps 从 0 线性升到 `lr`，避免一开始梯度方向乱；
- 余弦：从 `lr` 平滑降到 `0.1 × lr`，后期小步收敛；
- 最低不是 0，留 10% 让模型在最后还能微调。

### 3.1 为什么不用 `ReduceLROnPlateau`

Plateau 依赖验证指标，验证只在 epoch 末做，粒度太粗；
按 step 的余弦退火更平滑，也和"固定 step 预算"的设计匹配。

---

## 四、`build_loaders`：数据到 batch

```python
cleaned = read_clean_text()
train_text, _, _ = split_text(cleaned)
tokenizer = build_char_tokenizer(train_text)   # 或 word
ds_tr, ds_va, ds_te, stats = build_datasets(cleaned, tokenizer, seq_len)

dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True,
                   drop_last=True, num_workers=0, pin_memory=True, generator=g)
```

几个细节：

| 设置 | 值 | 原因 |
|---|---|---|
| `shuffle=True`（仅训练） | 打乱 chunk 顺序 | 防止模型记住"第几块" |
| `drop_last=True` | 丢掉最后一个不满 batch | LSTM 输入形状固定，避免 batch=1 的噪声 |
| `num_workers=0` | 不开子进程 | Windows 下子进程会重新 import torch，反而更慢 |
| `pin_memory=True` | 锁页内存 | 加速 CPU→GPU 拷贝 |
| `generator=g` | 固定 seed 的打乱顺序 | 复现 |

验证/测试 `shuffle=False`，保证每次评估顺序一致。

---

## 五、主循环 `train`

### 5.1 初始化

```python
torch.manual_seed(args.seed)
np.random.seed(args.seed)
device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
```

注意 device 的写法：如果用户指定 `cpu`，就用 CPU；否则只有 CUDA 可用时才用 `cuda`，
否则自动退回 CPU。这样在没显卡的机器上也不会崩。

```python
model = CharRNN(cfg).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
criterion = nn.CrossEntropyLoss()
warmup = max(20, int(0.03 * args.max_steps))
```

### 5.2 双层循环

```python
while not done:
    epoch += 1
    for x, y, _ in dl_tr:
        factor = lr_factor(global_step, args.max_steps, warmup)
        for group in optimizer.param_groups:
            group["lr"] = args.lr * factor

        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x)
        loss = criterion(logits.reshape(-1, V), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        optimizer.step()

        history["train_steps"].append(global_step)
        history["train_loss"].append(loss.item())
        global_step += 1
        tokens_seen += y.numel()

        if global_step >= args.max_steps:
            done = True
            break
```

要点：

- `zero_grad(set_to_none=True)`：把梯度置 None 而不是 0，省一次写内存；
- `reshape(-1, V)`：把 `[B, T, V]` 拉平成 `[B*T, V]`，才能和 `y.reshape(-1)` 做交叉熵；
- `clip_grad_norm_(5.0)`：LSTM 容易出现梯度尖峰，裁剪后再 `step`；
- `history` 记录**每个 step** 的 loss，用于画细粒度曲线；
- 到 `max_steps` 立刻停，不跑完当前 epoch。

### 5.3 epoch 末验证

```python
val = evaluate(model, dl_va, device)
history["val_steps"].append(global_step)
history["val_loss"].append(val["ce_nats_per_token"])
history["val_ppl"].append(val["ppl"])
history["val_bpc"].append(val["bpc"])

if val["ce_nats_per_token"] < best_val:
    best_val = val["ce_nats_per_token"]
    best_epoch = epoch
    torch.save(_make_ckpt(...), ckpt_dir / f"{args.name}_best.pt")
model.train()
```

- 只按**验证 CE** 选 best，不看测试集；
- `model.train()` 一定要在验证后调回来，否则 Dropout 一直关着，训练会退化。

### 5.4 训练结束

```python
test = evaluate(model, dl_te, device)
train_eval = evaluate(model, dl_tr, device)
torch.save(_make_ckpt(...), ckpt_dir / f"{args.name}_last.pt")
```

- 测试集只在这里用一次；
- `train_eval` 是"训练集上的最终损失"，用于判断是否过拟合（基准：train CE 1.1128 vs val 1.1622，差距很小）；
- `last.pt` 保存最后一个 step 的模型，`best.pt` 保存验证最好的模型，报告用 `best`。

---

## 六、`_make_ckpt`：为什么要把词表也存进去

```python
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
```

如果只存 `state_dict`，加载时你不知道：

- 词表多大、第 7 个 id 对应哪个字符；
- 模型是 2 层还是 3 层、hidden 多少；
- 训练时 seq_len 多少。

把配置和词表一起存，`generate.py::load_checkpoint` 才能一行恢复：

```python
cfg = ModelConfig(**ckpt["model_config"])
model = CharRNN(cfg)
model.load_state_dict(ckpt["model_state"])
tokenizer = Tokenizer.from_json(ckpt["tokenizer"])
```

---

## 七、指标落盘

```python
metrics = {
    "name": args.name,
    "config": vars(args),
    "model": asdict(cfg),
    "data": stats,
    "train": train_eval,
    "val": {...},
    "test": test,
    "best_val_ce": best_val,
    "best_epoch": best_epoch,
    "steps": global_step,
    "epochs": epoch,
    "tokens_seen": tokens_seen,
    "wall_time_sec": round(elapsed, 1),
    "params": model.num_parameters,
    "tokens_per_sec": round(tokens_seen / elapsed, 1),
}
```

写两个文件：

- `results/metrics/{name}.json`：人类/汇总脚本读的指标；
- `results/metrics/{name}_history.json`：逐 step/逐 epoch 的曲线数据。

`aggregate.py` 只读 `{name}.json`，`*_history.json` 用于画验证曲线。

---

## 八、命令行参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--name` | 必填 | 实验名，决定所有产物文件名 |
| `--tokenizer` | `char` | `char` / `word` |
| `--min-freq` | 3 | 词级词表最小词频 |
| `--seq-len` | 128 | 序列长度 |
| `--batch-size` | 128 | 批大小 |
| `--max-steps` | 3000 | 训练步数预算（脚本里统一用 3500） |
| `--embed-dim` | 128 | embedding 维度 |
| `--hidden-size` | 512 | LSTM 隐藏维度 |
| `--num-layers` | 2 | LSTM 层数 |
| `--dropout` | 0.25 | Dropout |
| `--rnn` | `lstm` | `lstm` / `gru` |
| `--lr` | 2e-3 | 初始学习率 |
| `--clip` | 5.0 | 梯度裁剪 |
| `--seed` | 42 | 随机种子 |
| `--keep-case` | False | 保留大小写 |
| `--device` | `cuda` | 设备 |

---

## 九、日志长什么样

`results/logs/lstm_char_base.log`：

```
[lstm_char_base] vocab=49 params=3,447,473 train_chunks=13684 val_chunks=760
[lstm_char_base] epoch 1 step 106 val_loss=2.5257 val_ppl=12.50 val_bpc=3.644
  step 250/3500 loss=2.0159 lr=1.99e-03 428,303 tok/s
...
  "ce_nats_per_token": 1.2097510488409744,
  "ppl": 3.352649902568296,
  "bpc": 1.7453018388730963,
  "n_tokens": 97280,
  "n_chars": 97280
```

- `train_chunks` 与 `val_chunks` 用来确认数据切分；
- `tok/s` 是吞吐，RTX 4070 上字符级约 30~43 万 token/s（随序列长度与缓存状态波动）；
- 每个 epoch 约 106 步，3500 步跑满 34 个 epoch。

---

## 十、常见坑

| 坑 | 现象 | 处理 |
|---|---|---|
| 验证后忘记 `model.train()` | 后续训练 loss 异常 | 验证后立刻切回 |
| `reduction="mean"` 再对 batch 平均 | PPL 有偏 | 用 `sum` 累加 |
| 按 epoch 控制预算 | 不同 seq_len 看到的字符数不同 | 按 step，固定 `batch×seq` |
| 用测试集选 best | 测试成绩虚高 | 只用 val |
| checkpoint 不存词表 | 生成时乱码 | `_make_ckpt` 存 tokenizer |
| `num_workers>0` 在 Windows | 启动慢/卡死 | 用 0 |

下一篇：[09-代码讲解-04-generate](09-代码讲解-04-generate.md)。
