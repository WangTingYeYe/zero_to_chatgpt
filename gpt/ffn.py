import torch
from torch import nn
from torch.nn import functional as F

from gpt.model_config import ModelConfig


class MLP(nn.Module):
    def __init__(
        self, dim: int, hidden_dim: int | None, multiple_of: int = 64, dropout: float = 0.0
    ):
        super().__init__()
        # 如果没有指定隐藏层的维度，我们将其设置为输入维度的4倍
        # 然后将其减少到2/3，最后确保它是multiple_of的倍数
        if hidden_dim is None:
            hidden_dim = 4 * dim
            hidden_dim = int(2 * hidden_dim / 3)
            hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
        # 定义第一层线性变换，从输入维度到隐藏维度
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        # 定义第二层线性变换，从隐藏维度到输入维度
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        # 定义dropout层，用于防止过拟合
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 最基础的MPL网络结构
        
        ## self.w1  [B,T,dim] ==> [B,T,hidden_dim]
        ## F.gelu   [B,T,hidden_dim] ==> [B,T,hidden_dim]
        ## self.w2  [B,T,hidden_dim] ==> [B,T,dim]
        return self.dropout(self.w2(F.gelu(self.w1(x))))


def main() -> None:
    torch.manual_seed(0)
    config = ModelConfig()
    ffn = MLP(config.dim, config.hidden_dim, dropout=config.dropout).eval()

    x = torch.randn(2, 4, config.dim)
    out = ffn(x)
    print(f"输入 {tuple(x.shape)} -> 输出 {tuple(out.shape)}")
    print(f"中间层宽度 {config.dim} -> {config.hidden_dim} -> {config.dim}")

    # 前馈层是逐 token 计算的，改后面的 token 不影响前面的
    changed = x.clone()
    changed[:, 1:] *= 100
    same = torch.allclose(out[:, 0], ffn(changed)[:, 0], atol=1e-6)
    print(f"token 之间互不影响: {'通过' if same else '失败'}")


if __name__ == "__main__":
    main()
