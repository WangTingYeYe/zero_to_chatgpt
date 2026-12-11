"""加载预训练/微调好的权重，做文本生成。

用法：
    uv run --locked python -m gpt.model_sample                       # 用默认 prompt
    uv run --locked python -m gpt.model_sample --prompt "中国的首都是" --max-new-tokens 64
    uv run --locked python -m gpt.model_sample --interactive          # 连续输入
"""

import argparse
import time
from pathlib import Path

import torch

from gpt.gpt import GPT
from gpt.model_config import ModelConfig

# checkpoint 里存的是完整的 config 字典，这里只取构造模型需要的字段
CONFIG_KEYS = {"dim", "n_layers", "n_heads", "vocab_size", "hidden_dim", "norm_eps", "max_seq_len", "dropout"}
DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def pick_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TextGenerator:
    def __init__(
        self,
        checkpoint: str | Path = "checkpoints/pretrain_last.pt",
        tokenizer_path: str | Path = "tokenizer",
        seed: int = 42,
        device: str | None = None,
        dtype: str = "float32",
    ):
        from transformers import AutoTokenizer

        self.device = pick_device(device)
        self.dtype = DTYPES[dtype]
        torch.manual_seed(seed)

        state = torch.load(checkpoint, map_location=self.device)
        config = ModelConfig(
            **{k: v for k, v in state["config"].items() if k in CONFIG_KEYS}
        )
        self.model = GPT(config).to(self.device).to(self.dtype)  # pyright: ignore[reportArgumentType]
        self.model.load_state_dict(state["model"])
        self.model.eval()

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self.stop_ids = {
            token_id
            for token_id in (self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|im_end|>"))
            if token_id is not None
        }
        self.step = state.get("step", -1)

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int | None = 20,
    ) -> tuple[str, float]:
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        start = time.time()
        out = self.model.generate(
            ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )
        # generate 内部遇到 stop_id 才提前结束，这里手动在第一个结束符处截断
        tokens = out[0].tolist()
        for index, token_id in enumerate(tokens):
            if token_id in self.stop_ids:
                tokens = tokens[: index + 1]
                break
        return self.tokenizer.decode(tokens), time.time() - start

    def chat(self, prompt: str, max_new_tokens: int, temperature: float, top_k: int | None) -> None:
        text, cost = self.generate(prompt, max_new_tokens, temperature, top_k)
        print(f"[{len(text)} 字符 / {cost * 1000:.0f} ms] \n 回复: {text}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/pretrain_last.pt"))
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer"))
    parser.add_argument("--prompt", type=str, default="人工智能")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dtype", type=str, default="float32", choices=sorted(DTYPES))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--interactive", action="store_true", help="循环读入 prompt")
    args = parser.parse_args()

    generator = TextGenerator(args.checkpoint, args.tokenizer, args.seed, args.device, args.dtype)
    print(f"加载 {args.checkpoint}（第 {generator.step} 步），设备 {generator.device}，dtype {args.dtype}")

    if not args.interactive:
        generator.chat(args.prompt, args.max_new_tokens, args.temperature, args.top_k)
        return

    print("输入 prompt 回车生成，空行退出")
    while prompt := input("> ").strip():
        generator.chat(prompt, args.max_new_tokens, args.temperature, args.top_k)


if __name__ == "__main__":
    main()