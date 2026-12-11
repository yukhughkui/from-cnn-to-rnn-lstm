# 13 · 代码讲解 08：`src/aggregate.py` 汇总出表出图

> 文件：[`src/aggregate.py`](../3.项目实现/src/aggregate.py)
> 职责：读 `results/metrics/*.json` 与 `results/samples/*_gen.json`，生成
> `summary.md`、`summary.csv`、5 张对比图、`human_eval.md`。
> 这一篇讲"怎么让报告里的数字永远和实验结果一致"。

---

## 一、函数地图

| 行 | 函数 | 作用 |
|---|---|---|
| 46 | `load_json` | 读 json，失败返回 None |
| 53 | `collect_lstm` | 收集 8 个 LSTM 实验的指标 |
| 92 | `collect_gpt2` | 收集 GPT-2 LoRA 与 BPC |
| 97 | `collect_samples` | 收集生成样例 |
| 109 | `fig_val_curves` | 字符级验证损失曲线（横轴=已见 token 百万数） |
| 133 | `fig_loss_curve_single` | 单个实验的 train/val 双轴图 |
| 158 | `fig_bpc_bars` | 所有系统 BPC 柱状图 |
| 189 | `fig_seqlen` | E1 序列长度对比 |
| 215 | `fig_quality` | ROUGE-L / distinct-2 / rep5 对比 |
| 253 | `md_table` | 生成 Markdown 表 |
| 264 | `write_csv` | 生成 summary.csv |
| 280 | `human_eval_sheet` | 生成人工评分表 |
| 311 | `main` | 串起来 + 写 summary.md |

---

## 二、`collect_lstm`：白名单过滤

```python
for p in sorted(MET.glob("*.json")):
    if p.name.endswith("_history.json") or p.name.startswith("gpt2") or p.name == "summary.json":
        continue
    d = load_json(p)
    if not d or "test" not in d or "config" not in d:
        continue
    key = p.stem
    if key not in RUN_LABELS:
        continue
    group, label = RUN_LABELS[key]
    rows.append({...})
```

三层过滤：

1. 跳过 `_history.json`、`gpt2*`、`summary.json`；
2. 跳过没有 `test/config` 字段的 json（冒烟实验、半截文件）；
3. 只保留 `RUN_LABELS` 白名单里的实验。

`RUN_LABELS` 同时定义了表格的顺序和中文标签：

```python
RUN_LABELS = {
    "lstm_char_base": ("基准", "char, seq128, 2x512"),
    "lstm_seq64":     ("E1 序列长度", "char, seq64, 2x512"),
    ...
    "word_mf1":       ("E3 词表大小", "word, min_freq=1, 12.5k 词表"),
}
```

最后按 `order` 排序，保证表格顺序稳定，不受文件系统遍历顺序影响。

---

## 三、五张图

### 3.1 `fig_val_curves`：横轴换算成"已见 token"

```python
x = np.array(h["val_steps"]) * r["batch_size"] * r["seq_len"] / 1e6
ax.plot(x, h["val_loss"], ...)
```

不同 seq_len 的 `val_steps` 不能直接比，因为每步看的 token 数不同。
乘以 `batch_size × seq_len` 换成"已见 token 数"，所有曲线才在同一横轴上可比。

只画 `tokenizer == "char"` 的曲线，因为词级损失是 nats/word，和字符级不在一个量级。

### 3.2 `fig_bpc_bars`：所有系统一张图

```python
for r in rows:
    labels.append(r["label"]); vals.append(r["test_bpc"])
bpc = gpt2.get("bpc") or {}
if "gpt2_zeroshot" in bpc: ...
if "gpt2_lora" in bpc: ...
```

- 字符级蓝色、词级紫色、GPT-2 橙色/绿色；
- 每根柱子上标数值；
- 纵轴标题明确写 "lower is better"。

这是 PPT 里最核心的一张图：一眼看出 GPT-2+LoRA 最低。

### 3.3 `fig_seqlen`：E1 的两个子图

```python
axes[0].bar(xs, val_ce)      # 验证交叉熵
axes[1].bar(xs, test_ppl)    # 测试困惑度
```

只取 `lstm_seq64 / lstm_char_base / lstm_seq256` 三个，按 seq_len 排序。

### 3.4 `fig_quality`：只取 4 个代表系统

```python
keep = ["lstm_char_base", "word_lstm", "gpt2_zeroshot", "gpt2_lora"]
```

每个系统对多组采样设置取平均，画三组柱：ROUGE-L F、distinct-2、重复 5-gram。
4 个系统已经能说明"词汇重合 vs 多样性"的权衡，画 10 个反而看不清。

### 3.5 `fig_loss_curve_single`：单实验双轴图

左轴 train/val 交叉熵，右轴 val PPL。`train.py` 也画过一张，这里重画是为了统一风格。

---

## 四、表格与 CSV

```python
head = ("| 实验 | 配置 | 参数量 | 步数 | 训练CE | 验证CE | 测试PPL | 测试BPC | 耗时(s) |\n"
        "|---|---|---|---|---|---|---|---|---|\n")
```

- `md_table` 生成 `summary.md` 的第一张表；
- `write_csv` 生成 `results/metrics/summary.csv`，字段更全（含 tokenizer、seq_len、batch、layers、hidden、embed、epochs、tokens_seen 等），便于用 Excel 二次分析；
- CSV 用 `utf-8-sig`，Excel 打开不乱码。

CSV 里额外追加两行 GPT-2：

```python
for tag, key in (("gpt2_zeroshot", "gpt2_zeroshot"), ("gpt2_lora", "gpt2_lora")):
    w.writerow({"name": tag, "group": "E4 预训练模型", ...})
```

---

## 五、`human_eval_sheet`

```python
texts = [("LSTM (char, 2x512)", pick(base)),
         ("LSTM (word)", pick(samples.get("word_lstm", {}))),
         ("GPT-2 zero-shot", pick(samples.get("gpt2_zeroshot", {}))),
         ("GPT-2 + LoRA", pick(lora))]
```

取每个系统的第 1 条样例，截断 600 字符，生成：

```markdown
| 系统 | 生成文本 | 流畅 | 连贯 | 风格 |
|---|---|---|---|---|
| LSTM (char, 2x512) | happy families are all alike ... |  |  |  |
```

空白列留给人工打 1–5 分。这是"自动化指标之外"的定性材料，答辩时可以现场展示。

---

## 六、`summary.md` 的结构

```markdown
# 实验结果汇总

## 1. LSTM 实验总表
（md_table）

## 2. 预训练模型 (GPT-2 124M)
（零样本 / LoRA 两行）

## 3. 生成质量指标
（每个系统一行 ROUGE/distinct/rep）

## 4. 关键结论
（E1/E2/E3/E4 + 口径说明）

## 5. 图
（5 张 png 的相对链接）
```

### 6.1 结论是动态拼的

```python
def b(name):
    return f"{by[name]['test_bpc']:.3f}" if name in by else "-"

lines.append(f"- **序列长度 (E1)**: seq64 {b('lstm_seq64')} / seq128 {b('lstm_char_base')} / "
             f"seq256 {b('lstm_seq256')} (测试 BPC)...")
```

数字从 `rows` 里取，不是手写。这样重跑实验后 `summary.md` 自动更新，
不会出现"报告写 1.745、结果是 1.750"的不一致。

> 注意：结论里的定性描述（"收益很小""约 21%"）是人工写的，数字是动态的。
> 如果大幅改超参，定性句子需要人工复核。

---

## 七、字体与中文

```python
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
```

Windows 自带微软雅黑，图里的中文不会变方块。
换到 Linux/macOS 时，如果没有中文字体，需要改成 `Noto Sans CJK` 或安装字体，否则中文会显示为 `□□`。

---

## 八、运行

```bash
python -m src.aggregate
```

前置条件：

- `results/metrics/*.json` 至少有一个实验；
- 生成样例可选，没有就跳过质量图和人工评估表；
- `results/figures/` 会自动创建。

输出：

```
results/summary.md
results/metrics/summary.csv
results/figures/fig_lstm_val_curves.png
results/figures/fig_bpc_comparison.png
results/figures/fig_seqlen.png
results/figures/fig_generation_quality.png
results/figures/fig_lstm_char_base_loss.png
results/human_eval.md
```

---

## 九、常见坑

| 坑 | 现象 | 处理 |
|---|---|---|
| 新实验没加 `RUN_LABELS` | 汇总表里看不到 | 加白名单 |
| 文件名和 `name` 字段不一致 | 标签错位 | 代码以 `p.stem` 为准 |
| 缺 `gpt2_bpc.json` | BPC 图少了 GPT-2 | 先跑 `--mode eval` |
| 词级曲线混进字符级图 | 纵轴量级差 10 倍 | 代码已按 tokenizer 过滤 |
| 中文字体缺失 | 图里方块 | 安装/指定字体 |
| 用旧 json 汇总 | 数字和最新训练不符 | 删旧 json 或 `--force` 重跑 |

下一篇：[14-代码讲解-09-make_ppt](14-代码讲解-09-make_ppt.md)。
