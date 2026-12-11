# 14 · 代码讲解 09：`src/make_ppt.py` 生成汇报 PPT

> 文件：[`src/make_ppt.py`](../3.项目实现/src/make_ppt.py)
> 职责：用 `python-pptx` 从 `results/` 动态生成 10 页 16:9 汇报 PPT，数字不写死。
> 产物：[`results/PPT_文本生成实验汇报.pptx`](../3.项目实现/results/PPT_文本生成实验汇报.pptx)（246 KB，10 页）。

---

## 一、为什么用代码生成 PPT

手工做 PPT 的痛点：

- 实验重跑后数字变了，PPT 忘记改，答辩时对不上；
- 10 页里 5 页是表格/图，手动排版耗时；
- 换一组数据/换语料，整套要重做。

`make_ppt.py` 的做法：**所有数字从 `results/metrics/*.json` 读，所有图从 `results/figures/*.png` 插，
每页是一个函数**。重跑实验后执行一次 `python -m src.make_ppt`，PPT 自动更新。

---

## 二、页面结构（10 页）

| 页 | 函数 | 标题 | 内容 |
|---|---|---|---|
| 1 | `slide_title` | 封面 | 项目名、姓名/学号占位、日期 |
| 2 | `slide_data` | 01 数据与预处理 | 原始 1,985,223 → 正文 1,966,144 → 清洗 1,961,419 字符；7,430 段；词表 49 |
| 3 | `slide_model` | 02 模型设计 | CharRNN 3.44M vs GPT-2 124M + LoRA 1.18M |
| 4 | `slide_training` | 03 训练过程与损失曲线 | 3500 步 ≈ 34 epoch 的 loss/PPL 图 |
| 5 | `slide_table` | 04 实验总表 | LSTM 各实验 + GPT-2 两种用法的参数量/CE/PPL/BPC |
| 6 | `slide_e1e2` | 05 E1 序列长度 / E2 结构 | seqlen 图 + 层数/容量对比 |
| 7 | `slide_e3e4` | 06 E3 分词粒度 / E4 LSTM vs GPT-2 | BPC 柱状图 + 关键数字 |
| 8 | `slide_samples` | 07 生成样例对比 | LSTM / GPT-2 零样本 / LoRA 三段文本 + 点评 |
| 9 | `slide_eval` | 08 生成质量评估 | ROUGE/distinct/rep 图 + 指标表 |
| 10 | `slide_conclusion` | 09 结论与局限 | 四条结论 + 三条局限 |

> 第 5 页标题是"7 组 LSTM 实验"，表格也只列 7 行：基准 + E1 三组 + E2 三组 + E3 的 `word_lstm`。
> `word_mf1` 故意没放进 10 页 PPT，否则表格过挤；完整 8 行在
> [`results/summary.md`](../3.项目实现/results/summary.md) 和根 README 的总表里。
> 标题里的"7 组"是整套脚本中唯一没有动态化的数字，改表格行数时要手动同步。

---

## 三、数据读取

```python
def lstm_metrics():
    out = {}
    for p in MET.glob("*.json"):
        if p.name.endswith("_history.json") or p.name.startswith("gpt2") or p.name == "summary.json":
            continue
        d = load(p)
        if d and "test" in d and "config" in d:
            out[p.stem] = d
    return out
```

和 `aggregate.py` 类似，但这里**不用白名单**：PPT 只展示它需要的键，
多出来的实验不会自动出现，避免表格挤爆。

```python
stats = load(ROOT / "data" / "processed" / "preprocess_stats.json")
```

第 2 页的"原始/正文/清洗字符数"直接来自预处理统计，不是手写。

---

## 四、排版辅助函数

| 函数 | 作用 |
|---|---|
| `new_deck` | 13.333×7.5 英寸，16:9 |
| `blank` | 加一张空白版式 |
| `textbox` | 带字号/颜色/对齐的文本框 |
| `header` | 顶部色条 + 标题 + 副标题 |
| `bullets` | 项目符号列表 |
| `picture` | 按宽度等比插图 |
| `table` | 表格 + 表头底色 + 列宽 |
| `tag` | 小色块标签 |
| `arrow` | 流程箭头 |
| `fmt` | 数字格式化（None → "-"） |

这些函数把"坐标 + 字号 + 颜色"从业务代码里抽出来，改一页只需要调几个 `Inches()`。

### 4.1 配色

```python
DARK   = RGBColor(0x1F, 0x2A, 0x44)
ACCENT = RGBColor(0x2E, 0x6F, 0xB5)
GREY   = RGBColor(0x55, 0x5B, 0x6A)
LIGHT  = RGBColor(0xF2, 0xF5, 0xFA)
```

深蓝 + 浅灰蓝，和 matplotlib 图的 `#4C72B0` 接近，整体风格统一。

---

## 五、第 5 页：实验总表怎么取数

```python
rows = [["实验", "配置", "参数量", "步数", "验证CE", "测试PPL", "测试BPC"]]
order = ["lstm_char_base", "lstm_seq64", "lstm_seq256", "lstm_l1", "lstm_l3",
         "lstm_h256", "word_lstm", ...]
for name in order:
    d = mm.get(name)
    if not d: continue
    rows.append([...])
```

- `order` 决定行顺序，缺的实验自动跳过；
- 每行数字用 `f"{...:,}"` / `f"{...:.3f}"` 格式化；
- 表格加表头底色和隔行浅色，投影时更清楚。

---

## 六、第 8 页：样例怎么截断

```python
t = sample_text(key, idx)      # 从 samples/{name}_gen.json 取第 1 条，必要时补回 prime
t = t[:700]                    # 截断到 700 字符，防止文本框溢出
```

- 每列 4.1 英寸宽、9.5 号字，700 字符大约能填满 4.5 英寸高度；
- 三列分别是 LSTM、GPT-2 零样本、GPT-2+LoRA；
- 每列下面配一句人工点评（"局部通顺、有人名与对话，但有拼造词"），
  避免"只放文本不做分析"——这是评分标准里明确扣分的。

---

## 七、第 10 页：结论与局限

```python
base = mm.get("lstm_char_base", {})
lines = [
    f"字符级 LSTM 测试 PPL {base['test']['ppl']:.2f} / BPC {base['test']['bpc']:.3f}",
    f"词级 BPC {word['test']['bpc']:.3f}，比字符级降低约 21%",
    f"GPT-2+LoRA BPC {lora['test']['bpc']:.3f}，全表最低",
    "BPC 是唯一可跨分词粒度比较的口径",
]
```

数字动态，定性句子人工写。局限部分固定三条：

1. 单种子，结论是趋势性的；
2. ROUGE 只反映词汇重合，不等于质量；
3. LSTM 长文本会人物关系错乱，GPT-2 会事实漂移。

---

## 八、运行

```bash
python -m src.make_ppt
```

依赖 `python-pptx`。本机装在 base 环境（`D:\DeepStudy\Anaconda\python.exe`），
`torch_env` 里没有：

```bash
D:\DeepStudy\Anaconda\python.exe -m src.make_ppt
```

输出：

```
saved results/PPT_文本生成实验汇报.pptx slides = 10
```

PDF 版是用 PowerPoint/WPS 导出后放在 `results/` 的，方便没装 Office 的老师预览。

---

## 九、常见坑

| 坑 | 现象 | 处理 |
|---|---|---|
| 在 `torch_env` 里跑 | `No module named pptx` | 用 base 环境的 python |
| 缺 metrics json | 某页表格为空 | 先跑实验 + aggregate |
| 缺图片 | `picture` 报错 | 先跑 `aggregate.py` |
| 中文字体缺失 | 文字变方块 | 指定 `微软雅黑` 或系统有中文字体 |
| 文本太长 | 溢出文本框 | 截断到 700 字符 |
| 数字与报告不一致 | 答辩被质疑 | 重跑 `make_ppt.py`，不要手改 pptx |

---

## 十、这套做法的取舍

**优点**：

- 数字可追溯，改实验不用改 PPT；
- 版式统一，10 页 5 分钟能讲完；
- 代码即文档，答辩时可以打开源码解释每一页数字来源。

**缺点**：

- 排版能力有限，复杂动画/渐变做不了；
- 标题里的"7 组"与表格行数是人工维护的，增删实验时要同步；
- 依赖 `python-pptx` 的版本，换环境可能字体错位。

对一个课程项目来说，**"数字永远对得上"比"动画好看"重要**，所以选择代码生成。
