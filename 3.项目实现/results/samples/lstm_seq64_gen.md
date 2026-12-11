# lstm_seq64 生成样例
- checkpoint: `checkpoints/lstm_seq64_best.pt`
- 提示词(prime): `happy families are all alike`
- 每条生成长度: 500 字符
- 采样参数: temperature=[0.8], top_k=[0], top_p=1.0

## temperature=0.8, top_k=0

**[sample 1]**

```text
happy families are all alike a fresh promise and the best is before that money showed, but with which was here," said levin, addressing him on the subject.

"i have greated it one to be heard sishing for in life! look many least, then you will be the harm in them. he was all going out of all my daughter."

"understand what do you were very glad his little love, but would smile to say to go with his face.

at the selution, levin found him to levin, and he was to be manyed his face.

"but i was definite that that sharp; then
```

**[sample 2]**

```text
happy families are all alike him. we want to make his long great beauty, and all that he doesn't believe it was that i don't less my day, and anxious of it!..... understand you don't external were any one."

"yes, i've not been with the first one of this land; i am not going beside you going abways, to all the boy of his arm in a seemed to her, princess said to him; kitty, stopping the handsome shriel in the time to see the conditions.

"what do you don't want to perfect to think it.

the teacher, opening the crop, it's al
```

指标: {"rouge1_f": 0.2840465927750411, "rouge2_f": 0.047295658501091443, "rougeL_f": 0.15694273399014777, "distinct1": 0.5603864734299517, "distinct2": 0.9463414634146341, "rep5": 0.0, "n_words": 103.5, "temperature": 0.8, "top_k": 0}
