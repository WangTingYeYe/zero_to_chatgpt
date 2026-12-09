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


def main() -> None:
    torch.manual_seed(0)
    dim = 128
    norm = LayerNorm(dim)

    x = torch.randn(2, 4, dim) * 5 + 3  # 故意让均值、方差不标准
    out = norm(x)
    print(f"输入 {tuple(x.shape)} -> 输出 {tuple(out.shape)}")

    # 归一化后每个 token 的均值约为 0，方差约为 1（权重初始化为 1，偏置为 0）
    mean = out.mean(dim=-1).abs().max()
    var = out.var(dim=-1, unbiased=False).mean()
    print(f"每个 token 均值绝对值最大 {mean:.2e}，方差 {var:.4f}")

    # 同一个 token 的结果不受其他样本、其他位置影响
    changed = x.clone()
    changed[0, 1:] *= 100
    changed[1] = torch.randn(dim) * 100
    same = torch.allclose(out[0, 0], norm(changed)[0, 0], atol=1e-6)
    print(f"token 之间互不影响: {'通过' if same else '失败'}")

    # 缩放和偏置是学出来的：改 weight/bias 应该改变输出
    with torch.no_grad():
        norm.weight.fill_(2.0)
        norm.bias.fill_(1.0)
    scaled = torch.allclose(norm(x), out * 2 + 1, atol=1e-6)
    print(f"weight/bias 生效: {'通过' if scaled else '失败'}")


if __name__ == "__main__":
    main()
