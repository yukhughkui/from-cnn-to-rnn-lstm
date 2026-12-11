# word_lstm 生成样例
- checkpoint: `checkpoints/word_lstm_best.pt`
- 提示词(prime): `happy families`
- 每条生成长度: 120 词
- 采样参数: temperature=[0.8], top_k=[0], top_p=1.0

## temperature=0.8, top_k=0

**[sample 1]**

```text
happy families of <unk> ' s <unk> , our recollection of every cow , and would have occur in the laborer . if my words is to blame ? " he was speaking , and she liked his interest in his hands . " never don ' t take it , and i ' m suffering , i don ' t want to see you after you . i can ' t trouble it ? " he said , saying something , and he felt that she was afraid of rid of the <unk> , from the beginning of the expression of the expression of the money of the new life was an young man than he had distinguished , and ,
```

**[sample 2]**

```text
happy families of the same year . he was subtly just in her heart of sergey ivanovitch , having did not remember what , she could not overlook his sister and happy than ever . only he drew to her husband , but he like the same month ; he knew that he was entered the drawing <unk> , and the english friend was always . " i ' ve not to be at the truth . we are the best <unk> - - in our children . i ' m oppressed in a <unk> , or you don ' t do the <unk> and <unk> ? " " yes , but for the forest is a system of our feeling .
```

指标: {"rouge1_f": 0.2955397301349325, "rouge2_f": 0.052348149363074734, "rougeL_f": 0.18106125508674237, "distinct1": 0.5314009661835749, "distinct2": 0.8926829268292683, "rep5": 0.0050000000000000044, "n_words": 103.5, "temperature": 0.8, "top_k": 0}
