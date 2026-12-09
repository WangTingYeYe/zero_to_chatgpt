import torch
from torch import nn

from gpt.model_config import ModelConfig


class PositionEmbedding(nn.Module):
    """GPT-2 风格的可学习绝对位置向量。

    位置的编号是 0, 1, ..., max_seq_len - 1，每个编号对应一个 dim 维向量，
    这些向量和其他权重一样随机初始化、一起训练。它只在模型入口加一次：

        x = token_embedding(tokens) + position_embedding(x)

    不要在每个 Attention 层里重复加，否则同一个位置会被叠加多次。
    """

    def __init__(self, max_seq_len: int, dim: int):
        super().__init__()
        if max_seq_len <= 0 or dim <= 0:
            raise ValueError("max_seq_len 和 dim 必须为正数")
        self.max_seq_len = max_seq_len
        self.dim = dim
        # 查表：输入是位置编号，输出是 [被查位置数, dim] 的向量。
        self.embedding = nn.Embedding(max_seq_len, dim)

    def forward(self, x: torch.Tensor, past_length: int = 0) -> torch.Tensor:
        """x 的形状是 [B, T, C]，返回同形状的张量。

        past_length 是已经生成、不在 x 里的 token 数。自回归生成时每步只喂最新的
        token，靠它保证位置编号接着往后数，而不是每次都从 0 开始。
        """
        if x.ndim != 3 or x.shape[-1] != self.dim:
            raise ValueError(f"输入形状必须是 [B, T, {self.dim}]，实际是 {tuple(x.shape)}")

        length = x.shape[1]
        if length + past_length > self.max_seq_len:
            raise ValueError(
                f"位置编号超出范围：{length + past_length} > {self.max_seq_len}"
            )

        # [T]
        positions = torch.arange(
            past_length, past_length + length, device=x.device, dtype=torch.long
        )
        # [T, C] 广播到 [B, T, C]，批次里每个样本加的是同一组位置向量。
        return x + self.embedding(positions)

def main() -> None:
    torch.manual_seed(0)
    config = ModelConfig()
    pos = PositionEmbedding(config.max_seq_len, config.dim)

    x = torch.randn(2, 8, config.dim)
    out = pos(x)
    print(f"输入 {tuple(x.shape)} -> 输出 {tuple(out.shape)}")

    # 位置向量只和位置有关，同一位置上不同样本加的东西应该一样
    added = out - x
    same = torch.allclose(added[0], added[1], atol=1e-6)  # 浮点加减有舍入误差
    print(f"批次内共享位置向量: {'通过' if same else '失败'}")

    # 生成时接着编号：单独喂第 6 个 token，位置应该和整段一起算时一致
    alone = pos(x[:, 6:], past_length=6)
    together = torch.allclose(alone, out[:, 6:], atol=1e-6)
    print(f"past_length 接续编号: {'通过' if together else '失败'}")


if __name__ == "__main__":
    main()

