# lstm_char_base 生成样例
- checkpoint: `checkpoints/lstm_char_base_best.pt`
- 提示词(prime): `happy families are all alike`
- 每条生成长度: 500 字符
- 采样参数: temperature=[0.7, 1.0], top_k=[0, 20], top_p=1.0

## temperature=0.7, top_k=0

**[sample 1]**

```text
happy families are all alike this brother and the better and beginning to drive towards the position with her papers of his arms that he was succeeding more that he was beautively to be heard sister he was like a long man resolutely so much so white devroned them he could not help proved at the day work. and with his soul, darya alexandrovna seemed to her, which had only smiled at the same way without his arm of self-continually to the prince was important right, that she was made a bank he had flung them at him was catchi
```

**[sample 2]**

```text
happy families are all alike him. we was at her for something, but seeing the labor of the steps were in a board to look that she had an every day, and this.

"pruncess gave you spend him not at the world."

"yes, i've not been wonderful feeling of it.

"i have no work the belessing perfectly he tray that it is our character in a seemed to her, princess said to him; kitty. i'll be so always out in the little time to see that you have seemed to have been beginning to be in place and see me that she was something a circle of
```

指标: {"rouge1_f": 0.30928550457736137, "rouge2_f": 0.04815369941408911, "rougeL_f": 0.18087917367283213, "distinct1": 0.5528846153846154, "distinct2": 0.912621359223301, "rep5": 0.0, "n_words": 104.0, "temperature": 0.7, "top_k": 0}

## temperature=0.7, top_k=20

**[sample 1]**

```text
happy families are all alike this brother and the better and beginning to drive towards the position with her papers of his arms that he was succeeding more that he was beautively to be heard sister he was like a long man resolutely so much so white devroned them he could not help proved at the day work. and with his soul, darya alexandrovna seemed to her, which had only smiled at the same way without his arm of self-continually to the prince was important right, that she was made a bank he had flung them at him was catchi
```

**[sample 2]**

```text
happy families are all alike him. we was at her for something, but seeing the labor of the steps were in a board to look that she had an every day, and this.

"pruncess gave you spend him not at the world."

"yes, i've not been wonderful feeling of it.

"i have no work the belessing perfectly he tray that it is our character in a seemed to her, princess said to him; kitty. i'll be so always out in the little time to see that you have seemed to have been beginning to be in place and see me that she was something a circle of
```

指标: {"rouge1_f": 0.30928550457736137, "rouge2_f": 0.04815369941408911, "rougeL_f": 0.18087917367283213, "distinct1": 0.5528846153846154, "distinct2": 0.912621359223301, "rep5": 0.0, "n_words": 104.0, "temperature": 0.7, "top_k": 20}

## temperature=1.0, top_k=0

**[sample 1]**

```text
happy families are all alike my?"

"here you always came anyone it by a did not make a bofor?"

"well, i should possibly are myself of his tone to be brought hom, because a communication?" she is it up, the life of it's nor exasperated more. it had said something hes eyes and her poslity and moments one was unconsequence that it was not there with personable times red his, too life, position on his face.

at the selution, levin found him to keep, it was not in finishtteech; and it was a chikan affection at that bear catchi
```

**[sample 2]**

```text
happy families are all alike him. we was at her foot place. it not a patter salk is night."

"is getting at the same, all varenka mind not all disnout; this. i prusses my poor, as you're an evening away what was there must be too; but i can't lnee to sipple. now a word good when you've going what the way that i can't like. one beginnid to show, princess said to him; kitty. i'll be recollece you, brieldily avermated strength as does you will go how with yourself."

"he's find an long future at is exopeon, it's crop, it's no
```

指标: {"rouge1_f": 0.22658517952635598, "rouge2_f": 0.02333333333333333, "rougeL_f": 0.11590795951103491, "distinct1": 0.6417910447761194, "distinct2": 0.9547738693467337, "rep5": 0.0, "n_words": 100.5, "temperature": 1.0, "top_k": 0}

## temperature=1.0, top_k=20

**[sample 1]**

```text
happy families are all alike my?"

"here you always came anyone it by a did not make a bofor?"

"well, i should possibly are myself of his tone to be brought hom, because a communication?" she is it up, the life of it's nor exasperated more. it had said something hes eyes and her poslity and moments one was unconsequence that it was not there with personable times red his, too life, position on his face.

at the selution, levin found him to keep, it was not in finishtteech; and it was a chikan affection at that bear catchi
```

**[sample 2]**

```text
happy families are all alike him. we was at her foot place. it not a patter salk is night."

"is getting at the same, all varenka mind not all disnout; this. i prusses my poor, as you're an evening away what was there must be too; but i can't lnee to sipple. now a word good when you've going what the way that i can't like. one beginnid to show, princess said to him; kitty. i'll be recollece you, brieldily avermated strength as does you will go how with yourself."

"he's find an long future at is exopeon, it's crop, it's no
```

指标: {"rouge1_f": 0.22658517952635598, "rouge2_f": 0.02333333333333333, "rougeL_f": 0.11590795951103491, "distinct1": 0.6417910447761194, "distinct2": 0.9547738693467337, "rep5": 0.0, "n_words": 100.5, "temperature": 1.0, "top_k": 20}
