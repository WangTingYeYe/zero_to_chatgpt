import math

import torch
from torch import nn
from torch.nn import functional as F

from gpt.model_config import ModelConfig


class Attention(nn.Module):
    # 声明给类型检查器看：mask 是张量而不是子模块，这样才能用切片索引。
    mask: torch.Tensor

    def __init__(self, args: ModelConfig) -> None:
        super().__init__()

        self.n_heads = args.n_heads
        # 每个头的维度，等于模型维度除以头的总数。
        self.head_dim = args.dim // args.n_heads

        # 定义权重矩阵。
        self.wq = nn.Linear(args.dim, args.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(args.dim, args.n_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(args.dim, args.n_heads * self.head_dim, bias=False)


        # 残差输出流
        self.wo = nn.Linear(args.n_heads * self.head_dim, args.dim, bias=False)

        # 定义dropout。
        self.attn_dropout = nn.Dropout(args.dropout)
        self.resid_dropout = nn.Dropout(args.dropout)
        # 保存dropout概率。
        self.dropout = args.dropout

        # 创建一个上三角矩阵，用于遮蔽未来信息。
        mask: torch.Tensor = torch.full(
            (1, 1, args.max_seq_len, args.max_seq_len), float("-inf")
        )
        mask = torch.triu(mask, diagonal=1)
        # 注册为模型的缓冲区，它的作用是告诉 PyTorch：这个 Tensor 属于模型的状态，但不是需要训练的参数。
        # [1,1,max_seq_len,max_seq_len] 的一个上三角这招
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor):
        # 批次
        # 序列长度
        # 嵌入维度
        B, T, _ = x.size()

        # [B,T,C]
        q, k, v = self.wq(x), self.wk(x), self.wv(x)

        # [B,T,n_heads,head_dim] 按头数拆分向量维度
        q: torch.Tensor = q.view(B, T, self.n_heads, self.head_dim)
        k: torch.Tensor = k.view(B, T, self.n_heads, self.head_dim)
        v: torch.Tensor = v.view(B, T, self.n_heads, self.head_dim)

        # 需要调整维度,因为 矩乘 只会发生在后两位维度上
        # [B,n_heads,T,head_dim]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # 注意力分数计算
        scores = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(self.head_dim)
        assert hasattr(self, "mask")
        scores = scores + self.mask[:, :, :T, :T]
        scores = F.softmax(scores.float(), dim=-1).type_as(q)

        # dropout
        scores = self.attn_dropout(scores)

        # 根据 注意力分数融合v
        output = torch.matmul(scores, v)

        # 恢复时间维度(序列长度)并合并头。
        # [B,n_heads,T,head_dim] ==> [B,T,C]
        output = output.transpose(1, 2).contiguous().view(B, T, -1)

        # 最终得到一层attention 的输出
        output = self.wo(output)
        output = self.resid_dropout(output)
        return output


def main() -> None:
    torch.manual_seed(0)
    config = ModelConfig()
    attention = Attention(config).eval()

    x = torch.randn(2, 8, config.dim)
    with torch.no_grad():
        out = attention(x)
    print(f"输入 {tuple(x.shape)} -> 输出 {tuple(out.shape)}")

    # 改动最后一个 token，前面的输出应该完全不变（因果掩码生效）
    changed = x.clone()
    changed[:, -1] += 100.0
    with torch.no_grad():
        out_changed = attention(changed)
    same = torch.equal(out[:, :-1], out_changed[:, :-1])
    print(f"因果掩码: {'通过' if same else '失败'}")


if __name__ == "__main__":
    main()