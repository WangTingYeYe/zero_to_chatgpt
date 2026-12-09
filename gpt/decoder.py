import torch
from torch import nn

from gpt.attention import Attention
from gpt.ffn import MLP
from gpt.layer_norm import LayerNorm
from gpt.model_config import ModelConfig


class DecoderLayer(nn.Module):
    def __init__(self, layer_id: int, args: ModelConfig):
        super().__init__()
        # 定义多头注意力的头数
        self.n_heads = args.n_heads
        # 定义输入维度
        self.dim = args.dim
        # 定义每个头的维度，等于输入维度除以头数
        self.head_dim = args.dim // args.n_heads
        # 自定的layer_id
        self.layer_id = layer_id

        ## 注意力层
        self.attention = Attention(args)
        ## 归一化层
        self.attention_norm = LayerNorm(args.dim, args.norm_eps)
        ## 前馈网络
        self.ffn = MLP(
            dim=args.dim,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
        )
        self.ffn_norm = LayerNorm(args.dim, args.norm_eps)

    def forward(self, x):
        # 这里的 + 就是残差连接 
        h = x + self.attention(self.attention_norm(x))
        output = h + self.ffn(self.ffn_norm(h))
        return output


def main() -> None:
    torch.manual_seed(0)
    config = ModelConfig()
    layer = DecoderLayer(0, config).eval()

    x = torch.randn(2, 8, config.dim)
    with torch.no_grad():
        out = layer(x)
    print(f"输入 {tuple(x.shape)} -> 输出 {tuple(out.shape)}")

    # 残差是加在输入上的，输出不应该把输入“抹掉”
    print(f"输出与输入的差距: {(out - x).abs().mean():.3f}")

    # 整层必须保持因果性：改最后一个 token，前面 token 的输出不变
    changed = x.clone()
    changed[:, -1] += 100.0
    with torch.no_grad():
        out_changed = layer(changed)
    same = torch.allclose(out[:, :-1], out_changed[:, :-1], atol=1e-6)
    print(f"因果掩码: {'通过' if same else '失败'}")


if __name__ == "__main__":
    main()
