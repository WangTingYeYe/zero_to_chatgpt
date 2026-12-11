"""把 BelleGroup 的中文对话数据转成 SFT 训练用的样本。

数据集：BelleGroup/train_3.5M_CN（350 万条，GPL-3.0），单文件 JSONL，约 4.85GB。
这里用 HTTP Range 只取文件开头一段，凑够样本数就停，不会整包下载。

每行样例：
    {"conversations": [{"from": "human", "value": "..."},
                       {"from": "assistant", "value": "..."}, ...]}

输出 data/sft.jsonl，每行 {"prompt": ..., "response": ...}：
prompt 是到助手开始回答为止的 ChatML 文本，response 是助手这一轮的回答。
训练时只在 response 上算 loss，prompt 部分要 mask 掉。
"""

import argparse
import json
import urllib.request
from pathlib import Path

from transformers import AutoTokenizer

from gpt.model_config import ModelConfig

URL = (
    "https://huggingface.co/datasets/BelleGroup/train_3.5M_CN/resolve/main/"
    "train_3.5M_CN.json"
)

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
ROLE_NAMES = {"human": "user", "assistant": "assistant"}


def build_turn(role: str, content: str) -> str:
    return f"{IM_START}{role}\n{content.strip()}{IM_END}\n"


def to_samples(conversations: list[dict], max_chars: int) -> list[dict]:
    """多轮对话拆成多条 (prompt, response) 样本，每条只学助手的一轮回答。"""
    samples: list[dict] = []
    prefix = ""
    for index, turn in enumerate(conversations):
        role = ROLE_NAMES.get(turn.get("from", ""))
        content = turn.get("value", "")
        if role is None or not content.strip():
            return samples  # 角色不认识就把这条样本丢掉
        text = build_turn(role, content)
        fits = len(prefix) + len(text) <= max_chars
        if role == "assistant" and prefix and fits:
            samples.append({"prompt": prefix, "response": text})
        prefix += text
        if index == len(conversations) - 1 and role == "assistant":
            break
    return samples


def stream_samples(target: int, prefix_bytes: int, max_chars: int) -> list[dict]:
    request = urllib.request.Request(URL, headers={"Range": f"bytes=0-{prefix_bytes - 1}"})
    samples: list[dict] = []
    with urllib.request.urlopen(request, timeout=120) as response:
        if response.status != 206:
            raise RuntimeError(f"服务端没有按 Range 返回（HTTP {response.status}）")
        for raw_line in response:
            if len(samples) >= target:
                break
            try:
                obj = json.loads(raw_line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue  # 截断的最后一行会解析失败，跳过
            samples.extend(to_samples(obj.get("conversations", []), max_chars))
    return samples[:target]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=20000)
    parser.add_argument("--prefix-mb", type=int, default=300, help="取文件开头多少 MB")
    parser.add_argument("--max-chars", type=int, default=1024, help="单条样本最长字符数")
    parser.add_argument("--out", type=Path, default=Path("data/sft.jsonl"))
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer"))
    parser.add_argument("--max-seq-len", type=int, default=ModelConfig().max_seq_len)
    args = parser.parse_args()

    samples = stream_samples(args.samples, args.prefix_mb * 1024 * 1024, args.max_chars)

    # 超出上下文长度的样本直接丢掉，训练时就不用再处理截断
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    before = len(samples)
    samples = [
        sample
        for sample in samples
        if len(tokenizer(sample["prompt"] + sample["response"])["input_ids"]) <= args.max_seq_len
    ]
    dropped = before - len(samples)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")

    total = sum(len(s["prompt"]) + len(s["response"]) for s in samples)
    print(f"{len(samples):,} 条样本，{total:,} 字符 -> {args.out}")
    print(f"按 {args.max_seq_len} 上下文过滤掉 {dropped:,} 条过长的样本")
    print(f"样例 prompt: {samples[0]['prompt'][:60]!r}")
    print(f"样例 response: {samples[0]['response'][:60]!r}")


if __name__ == "__main__":
    main()