# lstm_seq256 生成样例
- checkpoint: `checkpoints/lstm_seq256_best.pt`
- 提示词(prime): `happy families are all alike`
- 每条生成长度: 500 字符
- 采样参数: temperature=[0.8], top_k=[0], top_p=1.0

## temperature=0.8, top_k=0

**[sample 1]**

```text
happy families are all alike by the hert. a grateful by this believe was an influence, and with which she had paped to learn a right of his commission, most the baby reached him with his hand.

she did not like to be disnarpedly, and seemed to him her vronsky, showing him again to his speaking of the other fully of life. he felt that fasticularly had so colved on the shade of the passes.

"what was the most day as lutter, what a tried for the child, what was this that once was dissatisfied, and immediately that she had bee
```

**[sample 2]**

```text
happy families are all alike himself to take an end of clutch, but a perfect all they had been started as though there was a flifted and taking son at the face. suddenly always departed his eyes.

"an official grance hand he was closed in the last time is an importance..."

"besides, that's behips; you always thought you are i begin to be something to be as he was taken by the still more well not responded!" the countess lidia morely as much for the conversation in her indifference. they she saw his love of the room was th
```

指标: {"rouge1_f": 0.29087426080679646, "rouge2_f": 0.05298245614035088, "rougeL_f": 0.15418726373945918, "distinct1": 0.585, "distinct2": 0.9343434343434344, "rep5": 0.0, "n_words": 100.0, "temperature": 0.8, "top_k": 0}
