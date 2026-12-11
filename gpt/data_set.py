import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

EOS_FALLBACK = 1  # <|endoftext|>


class PreTrainDataset(Dataset):
    """预训练数据集：把整份语料拼成一条 token 流，按窗口切片，没有 padding。

    第一次使用时会编码整份语料并缓存成 .bin，之后直接按 memmap 随机访问：

        [x0 x1 x2 ... xN]  --窗口 max_length+1-->  X = 前 max_length 个，Y = 后 max_length 个

    文档之间用 <|endoftext|> 隔开，模型才知道一篇文档在哪里结束。
    """

    def __init__(self, data_path, tokenizer, max_length: int = 256, cache_dir="data/cache"):
        if max_length < 2:
            raise ValueError("max_length 至少为 2")
        self.data_path = Path(data_path)
        self.max_length = max_length
        eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else EOS_FALLBACK

        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        bin_path = cache_dir / f"{self.data_path.stem}_{max_length}.bin"
        meta_path = bin_path.with_suffix(".json")

        meta = {
            "source": str(self.data_path),
            "source_size": self.data_path.stat().st_size,
            "eos_id": eos_id,
        }
        if bin_path.exists() and meta_path.exists() and json.loads(meta_path.read_text()) == meta:
            self.tokens = np.memmap(bin_path, dtype=np.uint16, mode="r")
            return  # 命中缓存，不再编码

        # 编码：一篇文档一条样本，末尾追一个 eos，然后整体拼接
        ids: list[int] = []
        with self.data_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                text = json.loads(line)["text"]
                ids.extend(tokenizer(text, add_special_tokens=False)["input_ids"])
                ids.append(eos_id)

        array = np.asarray(ids, dtype=np.uint16)
        array.tofile(bin_path)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False))
        self.tokens = np.memmap(bin_path, dtype=np.uint16, mode="r")

    def __len__(self) -> int:
        # 每个窗口需要 max_length+1 个 token（最后一个当标签）
        return (len(self.tokens) - 1) // self.max_length

    def __getitem__(self, index: int):
        start = index * self.max_length
        chunk = self.tokens[start : start + self.max_length + 1]
        x = torch.from_numpy(chunk[:-1].astype(np.int64))
        y = torch.from_numpy(chunk[1:].astype(np.int64))
        return x, y


class SFTDataset(Dataset):
    pass


def main() -> None:
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    from gpt.model_config import ModelConfig

    config = ModelConfig()
    tokenizer = AutoTokenizer.from_pretrained("tokenizer")
    dataset = PreTrainDataset("data/corpus.jsonl", tokenizer, max_length=config.max_seq_len)

    total = len(dataset.tokens)
    print(f"语料 token 总数 {total:,}，窗口数 {len(dataset):,}，每个窗口 {config.max_seq_len} token")
    print(f"尾部 {total - len(dataset) * config.max_seq_len} 个 token 凑不满一个窗口，直接丢掉")

    x, y = dataset[0]
    print(f"X {tuple(x.shape)} {x.dtype} | Y {tuple(y.shape)} {y.dtype}")
    print(f"标签右移一位: {'通过' if torch.equal(y[:-1], x[1:]) else '失败'}")
    print(f"窗口首尾 id: X[0]={x[0].item()} X[-1]={x[-1].item()} Y[-1]={y[-1].item()}")

    # 跨窗口是否连续：前一个窗口最后一位应该和后一个窗口第一位接上
    x_next, _ = dataset[1]
    print(f"窗口连续: {'通过' if y[-1].item() == x_next[0].item() else '失败'}")

    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    batch_x, batch_y = next(iter(loader))
    print(f"一个 batch: X {tuple(batch_x.shape)} Y {tuple(batch_y.shape)}")


if __name__ == "__main__":
    main()