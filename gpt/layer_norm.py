import torch
from torch import nn


class LayerNorm(nn.Module):
    """GPT 的输入通常是 [B, T, C]，分别表示批大小、序列长度、隐藏维度。

    每个 token 独立做一次 LayerNorm，用这个 token 的全部隐藏特征计算均值和方差。
    不依赖同批的其他样本，也不读取序列中其他位置（尤其是未来 token）。
    """

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        if dim <= 0:
            raise ValueError("dim 必须为正数")
        self.dim = dim
        self.eps = eps # 防止方差为0时分母为0
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 0 or x.shape[-1] != self.dim:
            raise ValueError(f"输入的最后一维必须是 {self.dim}")

        # dim=-1 指隐藏维度 C；保留末维使均值、方差为 [B, T, 1]，可广播到 [B, T, C]。
        centered = x - x.mean(dim=-1, keepdim=True)
        variance = centered.square().mean(dim=-1, keepdim=True)
        # rsqrt 是平方根的倒数；eps 防止方差为 0 时除零。
        normalized = centered * torch.rsqrt(variance + self.eps)

        # 每个隐藏维度有自己的缩放和偏置，同一组参数由所有样本和 token 共享。
        return normalized * self.weight + self.bias
