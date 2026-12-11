# word_lstm 生成样例
- checkpoint: `checkpoints/word_lstm_best.pt`
- 提示词(prime): `happy families`
- 每条生成长度: 120 词
- 采样参数: temperature=[0.8], top_k=[0], top_p=1.0

## temperature=0.8, top_k=0

**[sample 1]**

```text
happy families to a ' interesting and unalterable other - - especially as it had been here , and he had been carried with the country . " in petersburg , you know , i will learn that their life , divorce will be poor or good - hearted ; i've done to the cross with a vicious life , " said levin , laughing , and began to read the same hand . " well , what is i could have come for ? if he will understand you repeat that it's no one clerk . . . i shall live ourselves . " " oh , oh , tell you know , " " he looked with , " answered
```

**[sample 2]**

```text
happy families , and the whole picture that the stooping and rooms , he could not utter the happy detail of the service , would not adopt what he would have been a great deal between them . that to the money ? ' levin were not so ; it could be very glad to be done . but if he had been the same - - eight pounds , and that he had never spoken to him what he had to him now . and the mare in mistakes , and after a visitor , but that she had so delighted , and now she should have been at , and her mother had not been more frowning . the second
```

指标: {"rouge1_f": 0.27090428506074316, "rouge2_f": 0.057982364543450515, "rougeL_f": 0.14982383351443906, "distinct1": 0.5482233502538071, "distinct2": 0.9282051282051282, "rep5": 0.0, "n_words": 98.5, "temperature": 0.8, "top_k": 0}
