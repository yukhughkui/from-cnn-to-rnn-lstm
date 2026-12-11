# lstm_l3 生成样例
- checkpoint: `checkpoints/lstm_l3_best.pt`
- 提示词(prime): `happy families are all alike`
- 每条生成长度: 500 字符
- 采样参数: temperature=[0.8], top_k=[0], top_p=1.0

## temperature=0.8, top_k=0

**[sample 1]**

```text
happy families are all alike to?"

"well, a grateful by this is going away by her."

"i should say about so?"

"possibly are adrition. he's coming to bring up; have you been carried about any sister of my words, all the nervess of amborma with him here renement!" he said, and he made up karenin's eyes sort of this indiffered and made from so medition with love, but when the morning he saw twated him.

"yes," he said.

"what a man care for the child, what warms it is too which means to say with a minute, and the bear can be
```

**[sample 2]**

```text
happy families are all alike his wife, what had followed the share of the fact that they were forgetting at her sincerely. and sweet a new and discovered important desire, and in put on his eyes did not show her to him with his wife, and he was to told her.

now any said to herself in the world party was going to a character in a seet with her, princess said to him; kitty did not have put everything looked vronsky, smiling at his brother with the sensique of the portrait to the long feelings, which should have made its hea
```

指标: {"rouge1_f": 0.30198019801980197, "rouge2_f": 0.04848484848484848, "rougeL_f": 0.15934065934065933, "distinct1": 0.5735294117647058, "distinct2": 0.9455445544554455, "rep5": 0.0, "n_words": 102.0, "temperature": 0.8, "top_k": 0}
