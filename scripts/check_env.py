import platform

import torch
from torch import nn


def check_training_step(device: str) -> None:
    model = nn.Linear(3, 2, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    inputs = torch.tensor([[1.0, 0.0, -1.0], [0.0, 1.0, 1.0]], device=device)
    targets = torch.tensor([0, 1], device=device)

    before = model.weight.detach().clone()
    loss = nn.functional.cross_entropy(model(inputs), targets)
    if not torch.isfinite(loss).item():
        raise RuntimeError(f"{device}: loss is not finite")
    loss.backward()
    optimizer.step()
    if not torch.isfinite(model.weight).all().item() or torch.equal(before, model.weight):
        raise RuntimeError(f"{device}: expected a finite parameter update")
    print(f"{device}: forward, backward, optimizer step OK (loss={loss.item():.4f})")


def main() -> None:
    print(f"Python {platform.python_version()} | PyTorch {torch.__version__}")
    torch.manual_seed(0)
    check_training_step("cpu")
    if torch.backends.mps.is_available():
        check_training_step("mps")
    else:
        print("mps: unavailable (skipped)")


if __name__ == "__main__":
    main()
