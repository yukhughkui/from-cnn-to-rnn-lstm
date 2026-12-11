# 18 · 龙族拓展：从 EPUB 到网页续写器

> 这一篇把第 6 章的代码串起来讲：一个中文 EPUB 怎么变成可训练的文本、怎么训练、
> 为什么 LoRA 比 LSTM 好、网页是怎么跑起来的。
> 快速命令见 [6.拓展-龙族中文语料/README](README.md)。

---

## 一、为什么选《龙族》

主线《安娜·卡列尼娜》是英文、公有领域、纯文本，处理相对简单。换中文会遇到四个新问题：

1. **格式**：中文电子书常见 EPUB，正文在 XHTML 里，不能直接 `read_text`；
2. **噪声**：封面、目录、版权页、出版社水印、脚注、页码混在正文里；
3. **分词**：中文没有空格，字符级最自然，但词表从 49 涨到 4,494；
4. **预训练模型**：英文 GPT-2 不认中文，要换 `uer/gpt2-chinese-cluecorpussmall`。

《龙族》体量约 186 万字符，人物名固定（路明非、诺诺、楚子航、恺撒），对话多，
很适合观察"模型有没有学到人名和对话格式"。

---

## 二、EPUB 解析：`src/epub.py`

### 2.1 为什么不用 ebooklib

- 只需要"按顺序读 XHTML + 抽段落"，`zipfile + lxml` 足够；
- 少一个依赖，行为完全可控；
- 出问题能直接看 zip 里的文件。

### 2.2 阅读顺序：OPF spine 而不是文件名

EPUB 的文件名可能是 `chapter1.xhtml`、`part_001.html`、`Text/section0003.xhtml`，
按文件名排序会乱。正确做法：

```
META-INF/container.xml
  └─ rootfile full-path → OEBPS/content.opf
       ├─ manifest: id → href
       └─ spine/itemref: idref 的顺序 = 阅读顺序
```

`_opf_path()` 找 OPF，`_spine_hrefs()` 按 spine 顺序返回 href 列表。
这一步决定了"第一章在第二章前面"。

### 2.3 块级抽取

```python
_BLOCK_TAGS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "pre"}
_DROP_TAGS = {"head", "style", "script", "img", "svg", "image"}
```

- 只取块级元素，避免把 `<span>` 里的碎片当段落；
- `_has_block_ancestor()` 跳过嵌套块（`<li><p>...</p></li>` 只取外层）；
- 相邻标题块合并成一行：`<h1>第一幕</h1><h2>卡塞尔之门</h2>` → `第一幕 卡塞尔之门`；
- 去掉零宽字符、`&nbsp;`、全角空格，合并连续空白。

输出：

```python
Section(href="Text/section0005.xhtml",
        title="第二章",
        blocks=[("h", "第二章 ..."), ("p", "路明非 ..."), ...])
```

### 2.4 统计

`python -m src.epub --info` 会打印每个文件的标题、块数、首行；
`--dump raw.txt` 导出未清洗文本。清洗前先跑一次 `--info`，能快速发现"目录页被当成正文"这类问题。

---

## 三、清洗：`src/clean.py`

三层过滤：

| 层级 | 规则 | 例子 |
|---|---|---|
| 文件级 | `<title>` 命中 `SKIP_FILE_TITLES`，或含"目录/版权/编目" | `Cover`、`丛书目录`、`版权页`、`目 录` |
| 块级 | 命中 `WATERMARK_PATTERNS` | `bookdna`、`浙江出版集团`、`ISBN：`、`成为作者`、`z-library` |
| 块级 | 孤立页码、纯脚注块 | `12`、`· 12 ·`、`[1] 注释...` |
| 行内 | 去 `[1]` 脚注标记、零宽字符、多余空白 | `路明非[1]说` → `路明非说` |

### 3.1 为什么不用宽泛关键词

正文里可能出现"微博""下载""出版""江南著"这些词（剧情/作者署名），
如果用 `if "微博" in text: drop`，会误删正文。
所以 `WATERMARK_PATTERNS` 只用能精确命中水印的短语：

```python
r"新浪微博\s*[：:]"      # 只匹配"新浪微博："这种水印格式
r"bookdna"               # 出版方网址
r"浙江出版集团"           # 出版社信息
r"isbn\s*[：:]"          # ISBN 行
r"^the end$"             # 单独的 The End
```

### 3.2 保留章节标题

`keep_headings=True`（默认）保留 `第一章`、`序幕`、`楔子` 这类标题段。
它们能帮模型学到"章节边界"，生成时更容易出现"第 X 章"的结构。
不想要时：

```bash
python -m src.preprocess --no-headings
```

### 3.3 连续重复段落去重

多卷合订本偶尔会把同一段复制两次，`clean_sections` 检查 `paragraphs[-1] == cleaned`，重复的跳过。

### 3.4 清洗结果

| 指标 | 数值 |
|---|---|
| sections | 126 |
| raw_chars | 1,867,854 |
| chars | 1,862,864 |
| cjk_chars | 1,586,328 |
| paragraphs | 26,599 |
| headings_kept | 93 |
| blocks_in / out | 26,615 / 26,599 |
| unique_chars | 4,529 |
| dropped_files | 22 |

丢弃的 22 个文件是 5 册各自的封面、目录、版权页（见 `preprocess_stats.json`）。

---

## 四、中文数据管道：`src/data.py`

与主线结构一致，差异：

| 点 | 安娜 | 龙族 |
|---|---|---|
| 分词 | 字符级（49） | 字符级（4,494） |
| 小写化 | 是 | 否（中文无大小写） |
| 标点 | 统一为 ASCII | 保留中文标点（携带语气） |
| `<unk>` | 有 | 有（`min_freq=1` 时几乎不触发） |
| 切分 | 90/5/5 按位置 | 同左 |

清洗后 1,862,864 字符 → 训练 1,676,578 / 验证 93,143 / 测试 93,143。
seq_len=128 时，训练 chunk 12,996、验证/测试各 722。

> 注意：字符级 `char_lens` 恒等于 `seq_len`，所以 LSTM 的 BPC = CE / ln2；
> GPT-2 侧用 tokenizer 的 `offset` 统计每块实际字符数，两边口径一致。

---

## 五、字符级 LSTM：`src/train.py`

超参（`results/metrics/char_lstm.json`）：

| 参数 | 值 |
|---|---|
| seq_len | 128 |
| batch_size | 96 |
| embed_dim | 256 |
| hidden_size | 640 |
| num_layers | 2 |
| dropout | 0.2 |
| lr | 2e-3 |
| max_steps | 5000 |
| min_freq | 1 |
| seed | 42 |

结果：

| 指标 | 值 |
|---|---|
| 参数量 | 9,611,918 |
| 训练 CE | 3.1636（BPC 4.564） |
| 验证 CE / PPL / BPC | 3.6784 / 39.58 / 5.307 |
| 测试 CE / PPL / BPC | 3.7118 / 40.93 / **5.355** |
| 训练耗时 | 422.3 s |
| 训练字符数 | 61,440,000 |
| best epoch | 38 |

### 5.1 为什么测试 BPC 比训练高这么多

- 训练 CE 3.16 vs 验证 3.68，差 0.52；
- 中文 4,494 类，字符级模型容量有限，长程依赖难学；
- 验证/测试是书的后 10%，人物和情节与前面不同，分布有偏移。

### 5.2 生成样例的问题

`results/samples/char_lstm_gen.md` 里能看到：

- 人名、对话格式基本正确（"路明非说""诺诺"）；
- 句子局部通顺，但长句会语义漂移、拼造词；
- 标点和换行能学到，但段落结构不稳定。

这说明模型学到了"局部统计 + 对话模板"，没学到"情节逻辑"。

---

## 六、中文 GPT-2 + LoRA：`src/pretrained.py`

### 6.1 模型与 LoRA

- 主干：`uer/gpt2-chinese-cluecorpussmall`，约 102M 参数；
- 使用 `peft` 官方实现：

```python
cfg = LoraConfig(task_type="CAUSAL_LM", r=lora_r, lora_alpha=lora_alpha,
                 lora_dropout=0.05, bias="none",
                 target_modules=["c_attn", "c_proj", "c_fc"])
model = get_peft_model(model, cfg)
```

- 训练：`seq_len=256`、batch 8、lr 5e-4、AdamW、warmup 5%、余弦退火、fp16、3000 步；
- 两个配置：

| 配置 | r | 目标模块 | 可训练参数 | 测试 BPC |
|---|---|---|---|---|
| `gpt2_lora` | 8 | `c_attn` | 294,912 | 4.072 |
| `gpt2_lora_r16` | 16 | `c_attn,c_proj,c_fc` | 2,359,296 | **3.892** |

### 6.2 `eval_bpc` 的口径

```python
ids = tokenizer.encode(text)
for start in range(0, len(ids), window):
    chunk = ids[start:start+window]
    out = model(input_ids=x, labels=x)
    total_nll += out.loss.item() * len(chunk)
    n_tokens += len(chunk)
    total_nll -= out.loss.item()      # 去掉窗口首个 token
    n_tokens -= 1
bpc = total_nll / (len(text) * ln2)
```

- 按 512 token 窗口切，窗口之间不重叠；
- 每个窗口第一个 token 没有前文，扣掉它的损失；
- 分母是**原始字符数** `len(text)`，不是 token 数；
- 中文 BPE 的 `tokens_per_char ≈ 0.968`，接近 1 字 1 token。

### 6.3 为什么用 `peft` 而不是自写

主线已经从零实现过 LoRA，讲清楚了形状和初始化；
龙族这边目标是"快速验证中文效果"，用官方实现更稳，也顺便对比两条路线。

### 6.4 结果对比

| 模型 | 可训练参数 | 训练字符 | 验证 BPC | 测试 BPC |
|---|---|---|---|---|
| char-LSTM | 9,611,918 | 61.44M | 5.307 | 5.355 |
| GPT-2 + LoRA r8 | 294,912 | 6.14M | 4.077 | 4.072 |
| GPT-2 + LoRA r16 | 2,359,296 | 6.14M | 3.867 | **3.892** |

三个观察：

1. LoRA 只训练 0.3M 参数、看 1/10 的字符，BPC 就降了 1.28；
2. 加大秩和作用模块还能再降 0.18，说明"适配容量"也有收益；
3. LSTM 参数多 30 倍，BPC 仍最差，说明**预训练语言先验比参数堆叠更有效**。

### 6.5 样例分析

`results/samples/comparison.md`（同一开头、temperature=0.8、top_k=50、200 字）：

- LSTM：能写出"路明非""诺诺""师兄"和对话，但句子经常缺主语、逻辑跳跃；
- GPT-2+LoRA：句子更连贯，会出现"路明非！你这样的人生就像是一场噩梦！"这种网络小说腔，
  但也会把人物关系写错（事实漂移）。

结论：BPC 衡量"像不像龙族"，不衡量"情节对不对"；要评后者只能人工读。

---

## 七、网页续写器：`src/app.py`

### 7.1 接口

| 方法 | 路径 | 作用 |
|---|---|---|
| GET | `/` | 返回 `web/index.html` |
| GET | `/api/info` | 模型信息（词表、参数量、验证/测试指标） |
| POST | `/api/generate` | `{prime, temperature, length, num, top_k}` → `{samples, elapsed_sec, settings}` |

### 7.2 模型只加载一次

```python
_state = {}

def get_state(ckpt_path=DEFAULT_CKPT):
    if "model" in _state:
        return _state
    model, tokenizer, meta = load_checkpoint(ckpt_path, DEFAULT_DEVICE)
    _state.update(model=model, tokenizer=tokenizer, info=info)
    return _state
```

Flask 多线程下，多个请求共享同一个模型；生成时用 `threading.Lock()` 串行化，避免 CUDA 并发问题。

### 7.3 参数校验

```python
temperature = min(1.5, max(0.1, float(body.get("temperature", 0.8))))
length = min(800, max(20, int(body.get("length", 300))))
num = min(6, max(1, int(body.get("num", 3))))
top_k = min(300, max(0, int(body.get("top_k", 50))))
```

防止用户传 `length=100000` 把服务卡死。

### 7.4 端口与 PID

```python
def _choose_port(host, preferred, auto):
    if _port_free(host, preferred):
        return preferred
    if not auto:
        raise SystemExit(...)
    for port in range(preferred + 1, preferred + 31):
        ...
```

- 默认 7860；被占用时 `--auto-port` 会向后找 7861~7890；
- 启动时写 `results/webapp.pid`（pid/port/url），`stop.py` 用它精确定位进程；
- `atexit` 注册清理，正常退出时删 PID 文件。

### 7.5 前端

`web/index.html` 是原生 HTML/CSS/JS：

- 左侧输入开头、温度、长度、条数、top-k；
- 右侧展示多条续写，带复制按钮；
- 顶部显示模型信息（来自 `/api/info`）；
- 没有构建步骤，改完刷新即可。

### 7.6 双击启动/停止

`启动龙族续写.bat`：

```bat
chcp 65001 >nul
set "PY=D:\DeepStudy\Anaconda\envs\torch_env\python.exe"
"%PY%" -m src.launch
```

`launch.py` 打印中文提示 → 自动加 `--auto-port` → 调 `app.main()`。

`停止服务.bat` → `stop.py`：

1. 读 `webapp.pid`，确认是 python 进程后 `taskkill`；
2. 兜底扫描 7860~7879 的 LISTENING 进程，只杀 python；
3. 删除 PID 文件。

---

## 八、常见坑

| 坑 | 现象 | 处理 |
|---|---|---|
| EPUB 文件名对不上 | `FileNotFoundError` | 改 `DEFAULT_EPUB` 或 `--epub` |
| 目录页进了训练集 | 生成出现"目录""版权" | 检查 `<title>` 是否在 `SKIP_FILE_TITLES` |
| 水印没删干净 | 生成出现 "bookdna" | 在 `WATERMARK_PATTERNS` 加规则 |
| 中文解码带空格 | "路 明 非" | `compare.py::despace_cjk` |
| 端口占用 | 启动失败 | `--auto-port` |
| 杀错进程 | 其他 python 被结束 | `stop.py` 只杀 PID 文件/端口上的 python |
| 中文 BPC 当英文比 | 误以为模型很差 | 只在同语料内比较 |
| bat 路径写死 | 换机器打不开 | 改两个 bat 第 6 行 |

---

## 九、这一章证明了什么

1. **数据管道可迁移**：英文纯文本 → 中文 EPUB，只换了 `epub.py/clean.py/data.py`，模型和训练循环几乎没改；
2. **预训练先验跨语言有效**：中文 GPT-2 只微调 0.3M 参数就显著优于 9.6M 的从零 LSTM；
3. **BPC 是跨语言工程指标**：虽然中英文绝对值不可比，但同语料内它能稳定区分模型好坏；
4. **演示层可以很轻**：Flask + 原生 HTML，不引入前端框架，双击就能用。

这也呼应了第 1 章的主题：**从 CNN 到 RNN，变的是"空间/时间"的建模方式，
不变的是"数据 → 模型 → 训练 → 评估 → 展示"的工程方法。**
