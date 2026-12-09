import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from gpt.decoder import DecoderLayer
from gpt.layer_norm import LayerNorm
from gpt.model_config import ModelConfig
from gpt.position_embedding import PositionEmbedding


class GPT(PreTrainedModel):
    """
    核心就是 embading => 堆叠多个Decoder => 输出 logits，每个Token的概率
    """

    def __init__(self, args: ModelConfig | None = None):
        args = args or ModelConfig()
        super().__init__(args)
        # 初始化模型参数
        self.args = args
        # 词汇表大小
        self.vocab_size = args.vocab_size
        # 层数
        self.n_layers = args.n_layers

        # 词嵌入层
        self.tok_embeddings = nn.Embedding(args.vocab_size, args.dim)
        # Dropout层
        self.dropout = nn.Dropout(args.dropout)

        # 位置编码
        self.pos = PositionEmbedding(args.max_seq_len, args.dim)
        # 堆叠多层decoder
        self.layers = nn.ModuleList()
        for layer_id in range(args.n_layers):
            self.layers.append(DecoderLayer(layer_id, args))

        # 归一化层
        self.norm = LayerNorm(args.dim, eps=args.norm_eps)
        # 输出层
        self.output = nn.Linear(args.dim, args.vocab_size, bias=False)

        # 将词嵌入层的权重与输出层的权重共享
        self.tok_embeddings.weight = self.output.weight

        # 初始化所有权重
        self.apply(self._init_weights)
        # GPT-2 的残差缩放：写回残差流的投影（注意力的 wo、FFN 的 w2）
        # 用更小的标准差，避免层数变多时残差累加后数值变大。
        residual_std = 0.02 / math.sqrt(2 * args.n_layers)
        for name, param in self.named_parameters():
            if name.endswith(("wo.weight", "w2.weight")):
                torch.nn.init.normal_(param, mean=0.0, std=residual_std)
        # 初始化最后一次前向传播的损失属性
        self.last_loss = None

    def _init_weights(self, module):
        # 初始化权重的函数
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, tokens: torch.Tensor, targets: torch.Tensor | None = None, **kwargs
    ):

        if "input_ids" in kwargs:
            tokens = kwargs["input_ids"]
        if "labels" in kwargs:
            targets = kwargs["labels"]

        # 通过词嵌入层和Dropout层
        h = self.tok_embeddings(tokens)
        # 添加位置编码
        h = self.pos(h)
        h = self.dropout(h)

        # 通过Decoder层
        for layer in self.layers:
            h = layer(h)
        h = self.norm(h)

        # 区分是训练还是推理
        if targets is not None:
            # 如果给定了目标，计算损失
            logits = self.output(h)
            self.last_loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=0,
                reduction="none",
            )
        else:
            # 推理时的小优化：只对最后一个位置的输出进行前向传播
            logits = self.output(h[:, [-1], :])
            self.last_loss = None
        # 设置输出；loss 存在 self.last_loss 上，方便训练循环取用
        return CausalLMOutputWithPast(logits=logits)

    @torch.inference_mode()
    def generate(
        self, idx, stop_id=None, max_new_tokens=256, temperature=1.0, top_k=None
    ):
        """
        给定输入序列 idx（形状为 (bz,seq_len) 的长整型张量），通过多次生成新 token 来完成序列。
        在 model.eval() 模式下运行。效率较低的采样版本，没有使用键k/v cache。
        """
        index = idx.shape[1]
        for _ in range(max_new_tokens):
            # 如果序列上下文过长，截断它到最大长度
            idx_cond = (
                idx
                if idx.size(1) <= self.args.max_seq_len
                else idx[:, -self.args.max_seq_len :]
            )

            # 前向传播获取序列中最后一个位置的 logits
            logits = self(idx_cond).logits
            logits = logits[:, -1, :]

            if temperature == 0.0:
                # 选择最有可能的索引
                _, idx_next = torch.topk(logits, k=1, dim=-1)
            else:
                # 缩放 logits 并应用 softmax
                # 当 temperature 高则会将lgits尽量拉平，top k中的各个Token的概率分布会均匀，也就是说更随机
                # 当 temperature 低 lgits之间的差距将会变大，top k中的各个Token的概率分布陡峭，也就是原来logits大的更概率将会变得更大。就越保守
                logits = logits / temperature
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float('Inf')
                probs = F.softmax(logits, dim=-1)
                # 根据概率随机选择token 
                idx_next = torch.multinomial(probs, num_samples=1)

            # 停止符号
            if stop_id is not None and idx.size(0) == 1 and idx_next.item() == stop_id:
                break

            # 将采样的索引添加到序列中并继续
            idx = torch.cat((idx, idx_next), dim=1)

        return idx[:, index:]  # 只返回生成的token


def main() -> None:
    torch.manual_seed(0)
    config = ModelConfig()
    model = GPT(config).eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"参数量 {n_params / 1e6:.2f}M，层数 {config.n_layers}，词表 {config.vocab_size}")
    # 权重共享：输出层和词嵌入是同一个张量
    tied = model.output.weight is model.tok_embeddings.weight
    print(f"词嵌入与输出层共享权重: {'通过' if tied else '失败'}")

    tokens = torch.randint(0, config.vocab_size, (2, 8))

    # 推理：只算最后一个位置的 logits
    with torch.no_grad():
        out = model(tokens)
    print(f"推理 logits {tuple(out.logits.shape)}（期望 [2, 1, {config.vocab_size}]）")

    # 训练：给了 targets 就要算全序列 logits 和 loss
    with torch.no_grad():
        out = model(tokens, targets=tokens)
    print(f"训练 logits {tuple(out.logits.shape)}（期望 [2, 8, {config.vocab_size}]）")
    loss = model.last_loss
    assert loss is not None
    print(f"loss 形状 {tuple(loss.shape)}，均值 {loss.mean():.3f}")

    # 生成：贪心解码
    prompt = torch.randint(0, config.vocab_size, (1, 4))
    greedy = model.generate(prompt, max_new_tokens=5, temperature=0.0)
    sampled = model.generate(prompt, max_new_tokens=5, temperature=0.8, top_k=10)
    print(f"贪心生成 {tuple(greedy.shape)}，采样生成 {tuple(sampled.shape)}（期望 [1, 5]）")


if __name__ == "__main__":
    main()
