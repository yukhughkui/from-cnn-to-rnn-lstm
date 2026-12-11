# 11 · 代码讲解 06：`src/pretrained.py` GPT-2 与 LoRA

> 文件：[`src/pretrained.py`](../3.项目实现/src/pretrained.py)
> 职责：加载本地 GPT-2，做零样本提示词生成；从零实现 LoRA，冻结 124M 主干做轻量微调；
> 用 BPC 在同一尺度上和 LSTM 比较。
> 这是全项目最"接近现代大模型工程"的一篇。

---

## 一、函数地图

| 行 | 函数/类 | 作用 |
|---|---|---|
| 44 | `load_gpt2` | 从 `models/gpt2/` 本地加载 |
| 56 | `LoRAConv1D` | 包装 GPT-2 的 `Conv1D`，加低秩增量 |
| 80 | `apply_lora` | 给 12 个 block 的目标投影层挂 LoRA |
| 94 | `lora_state` / `load_lora` | 只存取 A/B 参数 |
| 111 | `encode_corpus` | BPE 编码 + 字符偏移 |
| 116 | `make_token_blocks` | 512 token 分块 + 每块字符数 |
| 131 | `evaluate_bpc` | 在 token 块上算 CE/PPL/BPC |
| 154 | `generate_gpt2` | 采样生成 |
| 179 | `finetune` | LoRA 微调主流程 |
| 296 | `run_generation` | 零样本/LoRA 生成样例 |
| 335 | `run_bpc_eval` | 测试集 BPC 评估 |

---

## 二、为什么 LoRA 要自己写

Hugging Face 的 `peft` 当然能用，但本项目主线选择**从零实现**，原因有三：

1. 作业要求"理解轻量微调"，调库容易变成调参；
2. GPT-2 的线性层不是 `nn.Linear`，而是 `Conv1D`，权重形状是 `[in, out]`，直接套 `peft` 的默认 target 会踩坑；
3. 自己写一遍，才能解释清楚"冻结主干 + 低秩增量"到底省了什么。

龙族拓展里则改用 `peft` 官方实现，两条路线都覆盖了。

---

## 三、`LoRAConv1D`：形状是关键

```python
class LoRAConv1D(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        in_f, out_f = base.weight.shape          # Conv1D: [in, out]
        self.A = nn.Parameter(torch.zeros(r, in_f, ...))
        self.B = nn.Parameter(torch.zeros(out_f, r, ...))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scaling = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scaling
```

### 3.1 数学

原层：`y = xW + b`，`W ∈ R^{in×out}`。

LoRA：`y = xW + (x A^T B^T) · scaling`，其中 `A ∈ R^{r×in}`、`B ∈ R^{out×r}`。

```
x: [B, T, in]
x @ A.T: [B, T, r]
@ B.T:   [B, T, out]
```

低秩瓶颈 `r=8` 把增量参数量压到 `r×(in+out)`，而不是 `in×out`。

### 3.2 为什么 B 初始化为 0，A 用 Kaiming

- `B=0` 时，增量项 `x A^T B^T = 0`，模型初始输出与原 GPT-2 完全一致，不会一上来就破坏预训练知识；
- `A` 用 Kaiming 保证初期有梯度可学（如果 A 也全 0，梯度会对称，学不动）。

> 这是 LoRA 论文的标准做法。代码里 `A` 用 `kaiming_uniform_`，`B` 保持 `zeros`。

### 3.3 `scaling = alpha / r`

`alpha=16, r=8` → `scaling=2`。放大增量，让学习率不用随 r 变。
这是 LoRA 的常见约定：`alpha` 固定，改变 `r` 时增量的有效幅度不变。

---

## 四、`apply_lora`：48 个投影层

```python
for block in model.transformer.h:
    for parent_name, parent in [("attn", block.attn), ("mlp", block.mlp)]:
        for target in targets:            # c_attn, c_proj, c_fc
            child = getattr(parent, target, None)
            if child is not None and not isinstance(child, LoRAConv1D):
                setattr(parent, target, LoRAConv1D(child, r, alpha))
                replaced.append(f"{parent_name}.{target}")
```

GPT-2 每个 block 有：

| 位置 | 层 | 是否命中 |
|---|---|---|
| `attn` | `c_attn`（QKV 合并投影） | ✅ |
| `attn` | `c_proj`（输出投影） | ✅ |
| `mlp` | `c_fc`（升维） | ✅ |
| `mlp` | `c_proj`（降维） | ✅ |

12 个 block × 4 = **48 个 `Conv1D`** 被替换，和 `results/metrics/gpt2_lora.json` 的 `lora_layers: 48` 一致。

可训练参数（GPT-2 small：`d_model=768`、`d_ff=3072`）：

```
attn.c_attn:  r × (768 + 2304)  = 8 × 3072 = 24,576
attn.c_proj:  r × (768 + 768)   = 8 × 1536 = 12,288
mlp.c_fc:     r × (768 + 3072)  = 8 × 3840 = 30,720
mlp.c_proj:   r × (3072 + 768)  = 8 × 3840 = 30,720
每 block: 24,576 + 12,288 + 30,720 + 30,720 = 98,304
12 个 block: 98,304 × 12 = 1,179,648
```

注意 `mlp.c_proj` 的输入是 3072、输出是 768，和 `attn.c_proj` 的 768→768 不同，
这是手算时最容易写错的一处。

> 记住量级即可：**1.18M / 125.6M ≈ 0.94%**。

---

## 五、数据：BPE 分块与字符数

### 5.1 `encode_corpus`

```python
enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
return enc["input_ids"], enc["offset_mapping"]
```

`offset_mapping[i] = (start, end)` 是第 i 个 token 在原始字符串中的字符区间。
有了它，才能把 token 损失换算成"每字符多少 bit"。

### 5.2 `make_token_blocks`

```python
n = len(ids) // block
blocks = [ids[i*block:(i+1)*block] for i in range(n)]
char_lens = []
for i in range(n):
    st = offsets[i*block + 1][0]    # 第 0 个 token 不作为预测目标
    en = offsets[(i+1)*block - 1][1]
    char_lens.append(max(1, en - st))
```

- 每块 512 个 token；
- 字符数从"第 2 个 token 的起点"到"最后一个 token 的终点"，因为第 1 个 token 没有前文，不参与预测；
- 基准切分后：train 841 块、val 46 块、test 45 块（`results/logs/gpt2_lora.log`）。

### 5.3 为什么不用 `char_lens = block × 4`

BPE 的 token/字符比不是常数：英文平均约 0.75 token/字符，代码、数字、标点会变。
必须用 `offset_mapping` 实际统计，否则 BPC 会有系统性偏差。

---

## 六、`evaluate_bpc`

```python
out = model(input_ids=x, labels=x)
n_pred = len(chunk) * (x.size(1) - 1)
total_nll += out.loss.item() * n_pred
total_tokens += n_pred
total_chars += sum(char_lens[i:i+batch_size])
ce = total_nll / total_tokens
return {"ce_nats_per_token": ce, "ppl_token": exp(ce),
        "bpc": total_nll / (total_chars * ln2), ...}
```

- `labels=x`：Hugging Face 内部会自动做 shift，`logits[:, :-1]` 对 `labels[:, 1:]`；
- `n_pred = B × (T-1)`：每块第一个 token 不预测；
- `out.loss` 是平均损失，乘 `n_pred` 还原成总 NLL；
- 最后除以字符数，得到 BPC。

---

## 七、`finetune`：8 个 epoch 的轻量微调

### 7.1 冻结 + 注入

```python
for p in model.parameters():
    p.requires_grad_(False)
replaced = apply_lora(model, args.lora_r, args.lora_alpha, ...)
n_lora = lora_param_count(model)
model.config.use_cache = False
```

- 先全冻结，再挂 LoRA，只有 A/B 的 `requires_grad=True`；
- `use_cache=False`：训练时不需要 KV cache，关掉省显存。

### 7.2 优化器与混合精度

```python
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.0)
scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
```

- 只把可训练参数交给优化器；
- `weight_decay=0`：LoRA 参数少，正则化收益不大；
- `GradScaler` + `autocast(float16)`：8GB 显存能跑 batch 8。

### 7.3 梯度累积

```python
loss = model(input_ids=x, labels=x).loss / args.grad_accum
scaler.scale(loss).backward()
if (nb + 1) % args.grad_accum == 0:
    scaler.unscale_(opt)
    clip_grad_norm_(params, 1.0)
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
```

`grad_accum=2` 等价于 batch 16，但显存只占 batch 8。
注意 loss 要除以累积步数，否则梯度会放大 2 倍。

### 7.4 验证

```python
v = evaluate_bpc(model, val_blocks[:64], val_char_lens[:64], device)
```

只取前 64 块验证，控制时间；验证 BPC 用于观察趋势，不做早停。
日志：

```
[LoRA] epoch 1 train=3.3816 val=3.1561 val_bpc=1.118
...
[LoRA] epoch 8 train=2.9373 val=3.0603 val_bpc=1.084
test BPC: {"ce_nats_per_token": 3.2014, "ppl_token": 24.5668, "bpc": 1.1055}
```

### 7.5 保存

```python
torch.save({"lora": lora_state(model), "r": 8, "alpha": 16,
            "targets": "c_attn,c_proj,c_fc", "block_size": 512},
           CKPT_DIR / "gpt2_lora.pt")
```

只存 A/B（约 4.7MB），不存 124M 主干。加载时先加载原 GPT-2，再 `apply_lora` + `load_lora`。

---

## 八、生成与 BPC 评估

### 8.1 `run_generation`

```python
if args.mode in ("lora", "eval_lora"):
    state = torch.load(CKPT_DIR / "gpt2_lora.pt", ...)
    apply_lora(model, state["r"], state["alpha"], tuple(state["targets"].split(",")))
    load_lora(model, state["lora"])
    tag = "gpt2_lora"
else:
    tag = "gpt2_zeroshot"
```

零样本直接采样；LoRA 先注入再加载 A/B。
生成后把 prime 从输出里去掉，避免重复：

```python
texts = [t[len(prime):].strip() if t.startswith(prime) else t for t in texts]
```

### 8.2 `run_bpc_eval`

```python
model, tok = load_gpt2(device)
out["gpt2_zeroshot"] = evaluate_bpc(model, blocks, char_lens, device)
state = torch.load(CKPT_DIR / "gpt2_lora.pt", ...)
apply_lora(...); load_lora(...)
out["gpt2_lora"] = evaluate_bpc(model, blocks, char_lens, device)
```

同一个模型实例，先测零样本，再注入 LoRA 测微调后。
测试块完全一致，BPC 的差异只来自 LoRA。

---

## 九、结果与解释

| 设置 | 可训练参数 | 测试 CE | 测试 PPL(token) | 测试 BPC |
|---|---|---|---|---|
| 零样本 | 0 | 3.4987 | 33.07 | 1.208 |
| + LoRA | 1,179,648 | 3.2014 | 24.57 | **1.106** |

- BPC 降低 `(1.208-1.106)/1.208 ≈ 8.4%`；
- PPL 降低 `(33.07-24.57)/33.07 ≈ 25.7%`；
- 只训练 0.94% 参数，就把一个通用英文模型拉到了 19 世纪小说语域。

### 9.1 定性对比

零样本：

```
happy families are all alike; every unhappy family is unhappy in its own way.
The gift of God to society grows as we go ... Pastor Stephen Matthews ... Jack Antonoff ...
```

LoRA：

```
happy families are all alike; every unhappy family is unhappy in its own way.
"but you're not justified by your character ..." says vronsky. ...
```

零样本会跑到现代美式议论（牧师、作家、社会），LoRA 后出现 `vronsky`、`kitty`、引号对话，
说明它学到了"人物 + 对话 + 19 世纪句法"，而不只是词频。

---

## 十、常见坑

| 坑 | 现象 | 处理 |
|---|---|---|
| 用 `nn.Linear` 的思路套 `Conv1D` | shape 不匹配 | 记住 `[in, out]` |
| B 不初始化为 0 | 初始输出就被破坏 | `zeros_` |
| 忘记 `requires_grad_(False)` | 显存爆、训的是全量 | 先冻结再挂 LoRA |
| `use_cache=True` 训练 | 显存缓慢增长 | 关掉 |
| 不除 `grad_accum` | 梯度放大、发散 | loss / accum |
| token BPC 当字符 BPC | 数值虚低 | 乘 `offset` 字符数 |
| 加载 LoRA 前没先加载主干 | key 不匹配 | 先 `load_gpt2` |

下一篇：[12-代码讲解-07-run_experiments](12-代码讲解-07-run_experiments.md)。
