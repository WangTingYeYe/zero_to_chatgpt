# Zero to ChatGPT

从随机初始化开始，手写一个小型、GPT 风格的 decoder-only Transformer。目标是压小模型和数据规模，而不是跳过训练环节：分词 → 预训练 → SFT → 奖励模型 → RLHF。

当前只搭好 Python 环境。用 PyTorch 提供张量运算和自动求导，配上 NumPy；安装 Transformers 是为了使用配置类，GPT 网络仍然手写。不引入 TRL，也不下载数据集和模型权重。

## 本地环境

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 后，在项目根目录运行：

```sh
uv sync --locked
uv run --locked python scripts/check_env.py
```

`.python-version` 指定 Python 版本，`uv.lock` 锁定依赖。`uv sync` 创建项目内的 `.venv`，不需要手动激活。

检查脚本总会在 CPU 上跑一个小批次的前向、反向和 AdamW 参数更新。如果 Apple Silicon 的 MPS 后端可用，也会在 MPS 上跑同样的检查；不可用时跳过，不影响 CPU 环境。

## 参考

- [minGPT](https://github.com/karpathy/mingpt)：GPT 网络结构的主要参考。
- [Happy-LLM 第五章](https://github.com/datawhalechina/happy-llm/blob/main/docs/chapter5/第五章%20动手搭建大模型.md)：参考训练流程，不沿用其 LLaMA 架构。
- [MiniMind](https://github.com/jingyaogong/minimind)：参考如何小规模跑通训练链路。
