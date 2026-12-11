"""从零实现的字符/词级循环神经网络语言模型。

结构 (与作业要求一致):
    Embedding -> N x 循环层(LSTM/GRU, N >= 2) -> Dropout -> 全连接输出层

说明:
    * 输入不再是 one-hot 向量, 而是通过 nn.Embedding 学习到的稠密向量;
    * 手动堆叠多层 LSTM(而不是依赖 nn.LSTM 的 num_layers),
      这样每一层之间可以插入 dropout, 层数也完全由配置决定;
    * 输出为词表大小的 logits, 与错一位的标签做交叉熵。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn


@dataclass
class ModelConfig:
    vocab_size: int
    embed_dim: int = 128
    hidden_size: int = 512
    num_layers: int = 2
    dropout: float = 0.25
    rnn_type: str = "lstm"       # "lstm" | "gru"
    tie_weights: bool = False    # 是否让输入/输出共用矩阵(词级模型可减少参数)


class CharRNN(nn.Module):
    """字符级(或词级)循环语言模型: Embedding + 多层 LSTM/GRU + FC。"""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.embed_dim)
        self.drop = nn.Dropout(cfg.dropout)

        rnn_cls = nn.LSTM if cfg.rnn_type == "lstm" else nn.GRU
        self.rnn_layers = nn.ModuleList()
        for i in range(cfg.num_layers):
            in_dim = cfg.embed_dim if i == 0 else cfg.hidden_size
            self.rnn_layers.append(
                rnn_cls(in_dim, cfg.hidden_size, num_layers=1, batch_first=True)
            )

        self.fc = nn.Linear(cfg.hidden_size, cfg.vocab_size)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.uniform_(self.embed.weight, -0.1, 0.1)
        for layer in self.rnn_layers:
            for name, param in layer.named_parameters():
                if "weight_ih" in name:
                    nn.init.xavier_uniform_(param)
                elif "weight_hh" in name:
                    nn.init.orthogonal_(param)
                elif "bias" in name:
                    nn.init.zeros_(param)
                    # 遗忘门偏置置 1, 缓解梯度消失(常见技巧)
                    n = param.size(0)
                    param.data[n // 4 : n // 2].fill_(1.0)
        nn.init.zeros_(self.fc.bias)
        nn.init.uniform_(self.fc.weight, -0.1, 0.1)

    def forward(
        self, x: torch.Tensor, hidden: Optional[list] = None
    ) -> Tuple[torch.Tensor, list]:
        """x: (B, T) 的 token id; 返回 (B*T, vocab) logits 和新的隐状态。"""
        emb = self.drop(self.embed(x))
        states = []
        for i, layer in enumerate(self.rnn_layers):
            h0 = None if hidden is None else hidden[i]
            emb, h = layer(emb, h0)
            if i < len(self.rnn_layers) - 1:     # 层间 dropout
                emb = self.drop(emb)
            states.append(h)
        logits = self.fc(self.drop(emb))
        return logits, states

    def init_hidden(self, batch_size: int, device: torch.device) -> list:
        """每层独立的零初始化隐状态(返回列表, 每项是 LSTM 的 (h, c) 或 GRU 的 h)。"""
        shape = (1, batch_size, self.cfg.hidden_size)
        out = []
        for _ in range(self.cfg.num_layers):
            if self.cfg.rnn_type == "lstm":
                out.append((torch.zeros(*shape, device=device), torch.zeros(*shape, device=device)))
            else:
                out.append(torch.zeros(*shape, device=device))
        return out

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
