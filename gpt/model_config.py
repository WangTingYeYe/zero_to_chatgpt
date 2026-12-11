from transformers import PretrainedConfig


class ModelConfig(PretrainedConfig):
    """小型 GPT 的配置，默认规模参考 minGPT 的 gpt-micro。"""

    model_type = "zero_to_chatgpt"

    def __init__(
        self,
        dim: int = 256, # 模型维度
        n_layers: int = 8, # Transformer的层数
        n_heads: int = 8, # 注意力的头数
        vocab_size: int = 8192, # 词表大小
        hidden_dim: int | None = None,
        norm_eps: float = 1e-5, # 归一化层的 eps
        max_seq_len: int = 256, # 最大序列长度
        dropout: float = 0.0, # dropout 概率
        **kwargs,
    ):
        super().__init__(**kwargs)
        if dim <= 0 or n_heads <= 0 or dim % n_heads != 0:
            raise ValueError("dim 和 n_heads 必须为正数，且 dim 必须能被 n_heads 整除")

        self.dim = dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.vocab_size = vocab_size
        self.hidden_dim = 4 * dim if hidden_dim is None else hidden_dim
        self.norm_eps = norm_eps
        self.max_seq_len = max_seq_len
        self.dropout = dropout