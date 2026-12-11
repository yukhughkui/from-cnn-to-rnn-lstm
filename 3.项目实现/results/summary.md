# 实验结果汇总

## 1. LSTM 实验总表

| 实验 | 配置 | 参数量 | 步数 | 训练CE | 验证CE | 测试PPL | 测试BPC | 耗时(s) |
|---|---|---|---|---|---|---|---|---|
| lstm_char_base | char, seq128, 2x512 | 3,447,473 | 3500 | 1.1128 | 1.1622 | 3.35 | 1.745 | 197 |
| lstm_seq64 | char, seq64, 2x512 | 3,447,473 | 3500 | 1.1171 | 1.1764 | 3.40 | 1.765 | 218 |
| lstm_seq256 | char, seq256, 2x512 | 3,447,473 | 3500 | 1.0959 | 1.1456 | 3.30 | 1.722 | 519 |
| lstm_l1 | char, seq128, 1x512 | 1,346,225 | 3500 | 1.1011 | 1.1598 | 3.36 | 1.749 | 79 |
| lstm_l3 | char, seq128, 3x512 | 5,548,721 | 3500 | 1.1015 | 1.1526 | 3.33 | 1.735 | 212 |
| lstm_h256 | char, seq128, 2x256 | 940,465 | 3500 | 1.2941 | 1.3101 | 3.86 | 1.949 | 76 |
| word_lstm | word, seq64, 2x512 | 7,287,704 | 1400 | 3.8934 | 4.2349 | 82.46 | 1.370 | 128 |
| word_mf1 | word, min_freq=1, 12.5k 词表 | 11,404,206 | 1400 | 3.9079 | 4.6239 | 148.46 | 1.552 | 96 |

> 训练/验证/测试切分: 90% / 5% / 5% (按文本位置)。CE = 交叉熵(nats/token)；
> 字符级模型的 BPC = CE / ln2；词级与 GPT-2 的 BPC 按 token 覆盖的字符数换算。

## 2. 预训练模型 (GPT-2 124M)

| 设置 | 可训练参数 | 测试 CE (nats/token) | 测试 PPL(token级) | 测试 BPC |
|---|---|---|---|---|
| 零样本(仅提示词) | 0 | 3.4987 | 33.07 | 1.208 |
| + LoRA 微调 (48 个投影层, 1,179,648 参数) | 1,179,648 | 3.2014 | 24.57 | 1.106 |

## 3. 生成质量指标 (提示词相同, 各 2 条样本)

- **gpt2_lora**: ROUGE-1=0.264, ROUGE-2=0.024, ROUGE-L=0.134, distinct-2=0.985, 5-gram 重复率=0.000
- **gpt2_zeroshot**: ROUGE-1=0.194, ROUGE-2=0.019, ROUGE-L=0.094, distinct-2=0.991, 5-gram 重复率=0.000
- **lstm_char_base**: ROUGE-1=0.268, ROUGE-2=0.036, ROUGE-L=0.148, distinct-2=0.934, 5-gram 重复率=0.000
- **lstm_h256**: ROUGE-1=0.291, ROUGE-2=0.062, ROUGE-L=0.170, distinct-2=0.918, 5-gram 重复率=0.000
- **lstm_l1**: ROUGE-1=0.281, ROUGE-2=0.035, ROUGE-L=0.168, distinct-2=0.921, 5-gram 重复率=0.000
- **lstm_l3**: ROUGE-1=0.302, ROUGE-2=0.048, ROUGE-L=0.159, distinct-2=0.946, 5-gram 重复率=0.000
- **lstm_seq256**: ROUGE-1=0.291, ROUGE-2=0.053, ROUGE-L=0.154, distinct-2=0.934, 5-gram 重复率=0.000
- **lstm_seq64**: ROUGE-1=0.284, ROUGE-2=0.047, ROUGE-L=0.157, distinct-2=0.946, 5-gram 重复率=0.000
- **word_lstm**: ROUGE-1=0.271, ROUGE-2=0.058, ROUGE-L=0.150, distinct-2=0.928, 5-gram 重复率=0.000
- **word_mf1**: ROUGE-1=0.296, ROUGE-2=0.052, ROUGE-L=0.181, distinct-2=0.893, 5-gram 重复率=0.005

## 4. 关键结论

- **序列长度 (E1)**: seq64 1.765 / seq128 1.745 / seq256 1.722 (测试 BPC)。序列越长结果略好, 但 seq256 单步耗时约为 seq64 的 2.4 倍(相同 tokens/step), 性价比需权衡。
- **层数与容量 (E2)**: 1 层 1.749 / 2 层 1.745 / 3 层 1.735 / hidden256 1.949。深度收益很小(2→3 层 <1%), 但容量不足(hidden 256)会让 BPC 明显恶化到 1.949, 说明瓶颈在容量而非层数。
- **分词粒度 (E3)**: 字符级 1.745 vs 词级 1.370, 词级 BPC 降低约 21%, 生成本地句法也更自然; 但词表从 49 涨到 6.0k, 参数从 3.4M 涨到 7.3M, 且无法生成词表外的新词。词表继续扩大到 12.5k (1.552) 反而变差, 因为训练段未见词在测试段全变 OOV。
- **LSTM vs GPT-2 (E4)**: GPT-2 零样本 BPC 1.208, LoRA(仅 0.94% 参数可训练) 后 1.106, 均显著优于字符级 LSTM 的 1.745; 但零样本提示词容易跑题, LoRA 后明显贴合小说语域。
- **口径说明**: 字符级 PPL≈3.3、词级 PPL≈82、GPT-2 PPL≈24 的 token 粒度不同, 不能直接横比; 统一用 BPC(每字符比特数) 才能横向比较。

## 5. 图

![fig_lstm_val_curves.png](figures/fig_lstm_val_curves.png)

![fig_bpc_comparison.png](figures/fig_bpc_comparison.png)

![fig_seqlen.png](figures/fig_seqlen.png)

![fig_generation_quality.png](figures/fig_generation_quality.png)

![fig_lstm_char_base_loss.png](figures/fig_lstm_char_base_loss.png)

