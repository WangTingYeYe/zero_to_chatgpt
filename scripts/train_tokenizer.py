"""用 tokenizers 库训练一个 byte-level BPE tokenizer（GPT-2 同款算法）。

参考 Happy-LLM 5.2 节的做法：BPE + NFKC 规范化 + ByteLevel 预分词，
训练结果保存成 HuggingFace 格式，后续用 PreTrainedTokenizerFast 加载。

用法：
    uv run --locked python -m scripts.train_tokenizer
"""

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

# ChatML 风格的角色标记，SFT 阶段用它区分用户和助手
SPECIAL_TOKENS = ["<pad>", "<|endoftext|>", "<|im_start|>", "<|im_end|>"]


def train(corpus: Path, save_dir: Path, vocab_size: int) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(unk_token=None))
    # 不做 NFKC 规范化：GPT-2 也不做，保证 decode(encode(x)) == x
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    # train_from_iterator 按行喂，避免一次性把整个语料读进内存
    with corpus.open(encoding="utf-8") as handle:
        tokenizer.train_from_iterator(handle, trainer=trainer)

    save_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(save_dir / "tokenizer.json"))

    # 让 AutoTokenizer / PreTrainedTokenizerFast 能直接 from_pretrained 这个目录
    config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "pad_token": "<pad>",
        "eos_token": "<|endoftext|>",
        "bos_token": "<|im_start|>",
        "additional_special_tokens": ["<|im_start|>", "<|im_end|>"],
        "unk_token": None,
        "add_bos_token": False,
        "add_eos_token": False,
        "model_max_length": 256,
        "clean_up_tokenization_spaces": False,
    }
    (save_dir / "tokenizer_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (save_dir / "special_tokens_map.json").write_text(
        json.dumps(
            {
                "pad_token": "<pad>",
                "eos_token": "<|endoftext|>",
                "additional_special_tokens": ["<|im_start|>", "<|im_end|>"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return tokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.txt"))
    parser.add_argument("--out", type=Path, default=Path("tokenizer"))
    parser.add_argument("--vocab-size", type=int, default=4096)
    args = parser.parse_args()

    tokenizer = train(args.corpus, args.out, args.vocab_size)
    print(f"词表大小 {tokenizer.get_vocab_size()}")
    for token in SPECIAL_TOKENS:
        print(f"  {token} -> id {tokenizer.token_to_id(token)}")

    samples = [
        "你好，世界！这是一个测试。",
        "The quick brown fox jumps over the lazy dog.",
        "GPT-2 用 byte-level BPE，所以任何字符都能编码 😀",
    ]
    for sample in samples:
        ids = tokenizer.encode(sample).ids
        restored = tokenizer.decode(ids)
        print(f"{len(sample):3d} 字符 -> {len(ids):3d} token，还原{'一致' if restored == sample else '不一致'}：{sample[:18]}")

    text = args.corpus.read_text(encoding="utf-8")[:200_000]
    ratio = len(text) / len(tokenizer.encode(text).ids)
    print(f"压缩比约 {ratio:.2f} 字符/token")


if __name__ == "__main__":
    main()