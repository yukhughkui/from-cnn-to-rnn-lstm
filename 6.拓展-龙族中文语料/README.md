# 6. 拓展：龙族中文语料

> 主线是英文《安娜·卡列尼娜》字符级 LSTM + GPT-2。这一章把同一套方法搬到中文：
> 从 EPUB 解析、清洗、中文字符级 LSTM、中文 GPT-2 + LoRA，一直做到本地网页续写器。
> 目的不是刷指标，而是验证"换语言/换语料后，这套工程还能不能跑通"。

---

## 一、这一章做了什么

| 步骤 | 文件 | 产物 |
|---|---|---|
| EPUB 解析 | `src/epub.py` | 126 个 section 的标题 + 段落块 |
| 正文清洗 | `src/clean.py` | 去掉封面/目录/版权页/水印/脚注/页码 |
| 预处理流水线 | `src/preprocess.py` | `data/raw/longzu_raw.txt`、`data/processed/longzu_clean.txt` |
| 中文字符级数据 | `src/data.py` | 词表 4,494、固定长度序列、90/5/5 切分 |
| 字符级 LSTM | `src/models.py`、`train.py` | 9,611,918 参数，测试 BPC 5.355 |
| 中文 GPT-2 + LoRA | `src/pretrained.py` | r=8 / r=16 两组适配器，最低 BPC 3.892 |
| 对照与出图 | `src/compare.py` | 并排样例、BPC 柱状图 |
| 本地网页 | `src/app.py`、`web/index.html` | 浏览器里输入开头、调温度、生成续写 |
| 双击启动/停止 | `launch.py`、`stop.py`、两个 `.bat` | 不敲命令也能用 |

---

## 二、数据

- 来源：江南《龙族》五册合订 EPUB（个人学习用，**不入库**）；
- 解析：`zipfile` 读 `META-INF/container.xml` → OPF → spine，按阅读顺序遍历 XHTML；
- 清洗后：

| 指标 | 数值 |
|---|---|
| sections | 126 |
| raw_chars | 1,867,854 |
| chars（清洗后） | 1,862,864 |
| cjk_chars | 1,586,328 |
| paragraphs | 26,599 |
| unique_chars | 4,529 |
| 丢弃文件 | 22（封面/目录/版权页） |

`.gitignore` 已排除 `data/raw/`、`data/processed/*.txt` 和 EPUB，只保留 `preprocess_stats.json`。

---

## 三、结果

| 模型 | 可训练参数 | 训练字符数 | 训练耗时 | 验证 BPC | 测试 BPC | 验证 PPL/token |
|---|---|---|---|---|---|---|
| char-LSTM（从零） | 9,611,918 | 61,440,000 | 422.3 s | 5.307 | 5.355 | 39.58 |
| GPT-2 Chinese + LoRA（r=8，c_attn） | 294,912 | 6,144,000 | 691.0 s | 4.077 | 4.072 | 18.51 |
| GPT-2 Chinese + LoRA（r=16，c_attn/c_proj/c_fc） | 2,359,296 | 6,144,000 | 657.4 s | 3.867 | **3.892** | 15.93 |

结论：

1. 中文 GPT-2 主干约 1.02 亿参数，LoRA 只训练 0.3M~2.4M，测试 BPC 从 5.355 降到 3.892，**降低约 27%**；
2. LSTM 参数更多、看了 10 倍字符，BPC 仍更差，说明**预训练先验 > 从零多训**；
3. 扩大 LoRA 的秩和作用模块（r8/单模块 → r16/三模块）能再降 0.18，但训练参数从 0.29M 涨到 2.36M；
4. 中文 BPC 绝对值远高于英文（3.9~5.4 vs 1.1~1.7），因为中文词表 4,494、字符熵更高，
   **不能跨语料比绝对值**，只能同语料内比较。

样例见 [`results/samples/comparison.md`](results/samples/comparison.md)，
BPC 图见 [`results/figures/bpc_compare.png`](results/figures/bpc_compare.png)。

---

## 四、快速开始

### 4.1 准备

```bash
cd 6.拓展-龙族中文语料

# 安装依赖（在主项目依赖之上）
pip install -r requirements.txt

# 放 EPUB（文件名要和 src/epub.py 的 DEFAULT_EPUB 对得上，或运行时 --epub）
# 放中文 GPT-2 权重到 models/gpt2-chinese-cluecorpussmall/
```

下载中文 GPT-2：

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('uer/gpt2-chinese-cluecorpussmall', local_dir='models/gpt2-chinese-cluecorpussmall')"
```

### 4.2 训练与对比

```bash
# 1) EPUB → 清洗文本 + 统计
python -m src.preprocess

# 2) 字符级 LSTM（5000 步，约 7 分钟）
python -m src.train --name char_lstm --max-steps 5000

# 3) 中文 GPT-2 + LoRA（r=16，三个投影模块，约 11 分钟）
python -m src.pretrained --name gpt2_lora_r16 --steps 3000 \
    --lora-r 16 --target-modules c_attn,c_proj,c_fc

# 4) 并排生成 + BPC 对照
python -m src.compare
```

### 4.3 本地网页

```bash
python -m src.app
```

或双击 `启动龙族续写.bat`。默认 `http://127.0.0.1:7860`，自动打开浏览器。
停止：`Ctrl+C` 或双击 `停止服务.bat`。

> `启动龙族续写.bat` / `停止服务.bat` 里写死了本机解释器
> `D:\DeepStudy\Anaconda\envs\torch_env\python.exe`，换机器要改（两个 bat 第 6 行）。

### 4.4 命令行生成

```bash
python -m src.generate \
    --ckpt checkpoints/char_lstm_best.pt \
    --name char_lstm \
    --prime "路明非推开宿舍的门" \
    --length 400 --temps 0.7,0.9 --top-k 0,50 --num 3
```

---

## 五、目录

```
6.拓展-龙族中文语料/
├─ README.md
├─ requirements.txt
├─ 启动龙族续写.bat / 停止服务.bat
├─ src/
│  ├─ epub.py            EPUB 解析（OPF spine + 块级抽取）
│  ├─ clean.py           三层清洗（文件/块/行内）
│  ├─ preprocess.py      流水线入口
│  ├─ data.py            中文字符级词表 + 序列 + 切分
│  ├─ models.py          CharRNN（与主线同构）
│  ├─ train.py           训练 + 验证 + checkpoint + 曲线
│  ├─ generate.py        采样 + 样例落盘
│  ├─ metrics.py         字符级 ROUGE/distinct/重复率
│  ├─ pretrained.py      中文 GPT-2 + LoRA（peft）
│  ├─ compare.py         LSTM vs GPT-2 并排 + BPC 图
│  ├─ app.py             Flask 应用
│  ├─ launch.py          双击启动入口
│  ├─ stop.py            双击停止入口
│  └─ web/index.html     前端
├─ data/processed/preprocess_stats.json
└─ results/
   ├─ figures/           损失曲线、BPC 对比
   ├─ samples/           生成样例（md/json）
   ├─ metrics/           每个实验的 json
   └─ logs/              训练/网页日志
```

---

## 六、未入库的内容

| 路径 | 大小 | 说明 |
|---|---|---|
| `龙族全套…epub` | 3.3 MB | 版权原因，不入库 |
| `data/raw/longzu_raw.txt` | 5.5 MB | `python -m src.preprocess` 生成 |
| `data/processed/longzu_clean.txt` | 5.5 MB | 同上 |
| `models/gpt2-chinese-cluecorpussmall/` | 约 420 MB | Hugging Face 下载 |
| `checkpoints/` | 约 40 MB + 适配器 | 训练生成 |

仓库只保留代码、统计 json、指标 json、图、样例与日志。

---

## 七、已知问题

1. `results/metrics/gpt2_lora*.json` 里的 `model_id` 是原机器的绝对路径
   `D:\DeepStudy\Project2\longzu\models\...`，只是历史记录，重跑会覆盖，不影响复现；
2. 中文 BERT 分词器 `decode` 会在字间插空格，`compare.py::despace_cjk` 已处理；
3. 网页是 Flask 开发服务器，只适合本机使用，不要暴露到公网；
4. `stop.py` 依赖 Windows 的 `tasklist/taskkill/netstat`，Linux/macOS 用 `pkill -f src.app`。

---

## 八、和主线的对应关系

| 主线（安娜） | 拓展（龙族） |
|---|---|
| Gutenberg 纯文本 | EPUB（需解析 XHTML） |
| 英文小写 + ASCII 标点 | 中文标点 + 零宽字符 + 水印 |
| 字符词表 49 | 字符词表 4,494 |
| 2×512，3.45M | 2×640，9.61M |
| GPT-2 英文 124M + 自写 LoRA | 中文 GPT-2 102M + peft LoRA |
| 命令行生成 | Flask 网页 + 双击启动 |
| BPC 1.745 vs 1.106 | BPC 5.355 vs 3.892 |

同一套"数据 → 模型 → 训练 → 评估 → 展示"的骨架，换语言后只需要换数据管道和分词，
模型与训练循环几乎不用改——这正是第 1 章"从 CNN 到 RNN"想说明的工程可迁移性。
