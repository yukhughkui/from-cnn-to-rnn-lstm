# lstm_l1 生成样例
- checkpoint: `checkpoints/lstm_l1_best.pt`
- 提示词(prime): `happy families are all alike`
- 每条生成长度: 500 字符
- 采样参数: temperature=[0.8], top_k=[0], top_p=1.0

## temperature=0.8, top_k=0

**[sample 1]**

```text
happy families are all alikely"?"

"well, and you go by this believe was a barrier," said levin, with a brother possible at a drivinous face, so feeling of his hand and beautiful, that he asked she had come in the big man resolutely so much. the princess never did not know and wanted to karenin, and one was unconsciously the baby were vronsky expected on him to be received to him that she could not forgive him that universation was the mere change of lay through its time he had been back her and more than a man began; ther
```

**[sample 2]**

```text
happy families are all alike that women was placed to leave her about the fact, and then and even she is at the same, all varenka mind to varenka. he put it.

"prushes my position!"

"how nighted i am not so much, countess lidia ivanovna," said the old policen, she could not be so seemed to be with a waiting to crasp he was not at everything, and in the same time they could stupid without even simple all of the toots to say that he was thinking of his sables, and then time levin knew her borts she remoined with a circle of
```

指标: {"rouge1_f": 0.280625, "rouge2_f": 0.034507862550960985, "rougeL_f": 0.16760534000834376, "distinct1": 0.5735294117647058, "distinct2": 0.9207920792079208, "rep5": 0.0, "n_words": 102.0, "temperature": 0.8, "top_k": 0}
