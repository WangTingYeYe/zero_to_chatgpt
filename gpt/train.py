"""预训练循环：在拼好的 token 流上做因果语言建模。

参考 Happy-LLM 5.3.4：warmup + 余弦退火的 lr、梯度累积、梯度裁剪、定期存 checkpoint。
我们的数据集没有 padding（整份语料拼成一条流滑窗），所以不需要 loss_mask。

用法：
    uv run --locked python -m gpt.train --max-steps 20          # 冒烟测试
    uv run --locked python -m gpt.train --epochs 3              # 正式预训练
"""

import argparse
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from gpt.data_set import PreTrainDataset
from gpt.gpt import GPT
from gpt.model_config import ModelConfig

AMP_DTYPES = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}


def make_autocast(device: torch.device, precision: str):
    """MPS/CUDA 上用混合精度前向；CPU 或 fp32 时退化成空上下文。"""
    dtype = AMP_DTYPES[precision]
    if dtype is None or device.type == "cpu":
        return nullcontext()
    return torch.autocast(device.type, dtype=dtype)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_lr(step: int, total_steps: int, warmup_steps: int, learning_rate: float) -> float:
    """前 warmup_steps 步线性升温，之后余弦退火到 1/10 的初始学习率。"""
    min_lr = learning_rate / 10
    if step < warmup_steps:
        return learning_rate * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr
    ratio = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (learning_rate - min_lr)


def build_optimizer(model: GPT, learning_rate: float, weight_decay: float) -> torch.optim.Optimizer:
    """矩阵权重做 weight decay，bias / LayerNorm / embedding 不做（GPT 的常规做法）。"""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2 and "embedding" not in name:
            decay.append(param)
        else:
            no_decay.append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=learning_rate,
        betas=(0.9, 0.95),
    )


def save_checkpoint(path: Path, model: GPT, optimizer, epoch: int, step: int, config: ModelConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "step": step,
            "config": config.to_dict(),
        },
        path,
    )


def train(args: argparse.Namespace) -> None:
    device = torch.device(args.device) if args.device else pick_device()
    torch.manual_seed(args.seed)

    config = ModelConfig()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    dataset = PreTrainDataset(args.data_path, tokenizer, max_length=config.max_seq_len)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    # transformers 的 PreTrainedModel.to 没有类型标注，Pyright 会误报，这里显式忽略
    model = GPT(config).to(device)  # pyright: ignore[reportArgumentType]
    autocast = make_autocast(device, args.precision)
    optimizer = build_optimizer(model, args.learning_rate, args.weight_decay)
    n_params = sum(p.numel() for p in model.parameters())

    steps_per_epoch = min(len(loader), args.max_steps) if args.max_steps else len(loader)
    total_steps = steps_per_epoch * args.epochs
    print(f"设备 {device} | {args.precision} | 参数 {n_params / 1e6:.2f}M | 窗口 {len(dataset):,} | "
          f"每 epoch {steps_per_epoch:,} 步，共 {total_steps:,} 步")

    start_step = 0
    if args.resume and Path(args.resume).exists():
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = state["step"]
        print(f"从 {args.resume} 恢复，已训练 {start_step} 步")

    tokens_per_step = args.batch_size * config.max_seq_len * args.accumulation_steps
    for epoch in range(args.epochs):
        model.train()
        epoch_start = time.time()
        running_loss = 0.0
        for step, (x, y) in enumerate(loader):
            if args.max_steps and step >= args.max_steps:
                break
            x, y = x.to(device), y.to(device)

            lr = get_lr(start_step, total_steps, args.warmup_steps, args.learning_rate)
            for group in optimizer.param_groups:
                group["lr"] = lr

            with autocast:
                logits = model(x, targets=y).logits
            # 交叉熵放到 autocast 外面、用 fp32 算，数值更稳
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1))
            loss = loss / args.accumulation_steps

            loss.backward()
            running_loss += loss.item() * args.accumulation_steps

            if (step + 1) % args.accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            start_step += 1
            if step % args.log_interval == 0:
                used = time.time() - epoch_start
                print(
                    f"epoch {epoch + 1}/{args.epochs} step {step}/{steps_per_epoch} "
                    f"loss {running_loss / (step + 1):.4f} lr {lr:.2e} "
                    f"{tokens_per_step * (step + 1) / used:,.0f} tok/s"
                )

            if args.save_interval and start_step % args.save_interval == 0:
                path = Path(args.out_dir) / f"pretrain_{start_step}.pt"
                save_checkpoint(path, model, optimizer, epoch, start_step, config)
                print(f"已保存 {path}")

    if args.out_dir:
        path = Path(args.out_dir) / "pretrain_last.pt"
        save_checkpoint(path, model, optimizer, args.epochs, start_step, config)
        print(f"训练结束，保存 {path}")

    # 训练后看一眼生成效果（随机初始化时应该是乱码，训练后会逐渐成句）
    model.eval()
    prompt = tokenizer("人工智能", return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        out = model.generate(prompt, max_new_tokens=32, temperature=0.8, top_k=20)
    print(f"生成样例: {tokenizer.decode(out[0].tolist())!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=Path, default=Path("data/corpus.jsonl"))
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", type=str, default=None, help="默认自动选 cuda/mps/cpu")
    parser.add_argument("--precision", type=str, default="fp32", choices=sorted(AMP_DTYPES))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--save-interval", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=0, help="只跑几步，用于冒烟测试")
    parser.add_argument("--resume", type=str, default="")
    args = parser.parse_args()

    if args.max_steps:
        args.epochs = 1
    train(args)


if __name__ == "__main__":
    main()