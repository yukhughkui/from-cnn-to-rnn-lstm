# lstm_h256 生成样例
- checkpoint: `checkpoints/lstm_h256_best.pt`
- 提示词(prime): `happy families are all alike`
- 每条生成长度: 500 字符
- 采样参数: temperature=[0.8], top_k=[0], top_p=1.0

## temperature=0.8, top_k=0

**[sample 1]**

```text
happy families are all alikely"?"

"well, a grate, you real of the busine, but she was before the labored he would not let have felt man anything excollection; have great a completely, and all is it of thinking, all the nerpecation, so more. it's the harm in them, he was a gave the more karenin's deconerity. why detliss in darya."

vrovsky bosed first means betone redering to him to position on his food.

avexting little tone of the cold to levin, stepan arkadyevitch, streme among a band he had flung to a some conversation
```

**[sample 2]**

```text
happy families are all alike himself face to levin had caunt she began to get levin cinction west before, the same must live, she mind not all as not pounding appusitions, and in put as he had been away of his granching land and clotess for a later of the position was a too when he was grawer he tray was ditation. she was an i beginning his silence to the same official-tay so from the parted and his looked vronsky of the more faxe levin began that he was had been perfecial little scarm bested with one demording of intenden
```

指标: {"rouge1_f": 0.2912087912087912, "rouge2_f": 0.06226053639846743, "rougeL_f": 0.1697191697191697, "distinct1": 0.6071428571428571, "distinct2": 0.9175257731958762, "rep5": 0.0, "n_words": 98.0, "temperature": 0.8, "top_k": 0}
