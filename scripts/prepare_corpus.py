"""流式取 seq-monkey 中文通用语料的一小段，写成 tokenizer 训练用的纯文本。

数据集：出门问问 mobvoi/seq-monkey-data（ModelScope 镜像 ddzhu123/seq-monkey），
许可证 Apache-2.0。完整语料解压后约 33GB，这里只用 HTTP Range 取文件开头的一小段，
配合 bz2 流式解压，凑够字数就停。

用法：uv run --locked python -m scripts.prepare_corpus
"""

import argparse
import bz2
import json
import urllib.request
from pathlib import Path

BASE = "https://modelscope.cn/api/v1/datasets/ddzhu123/seq-monkey/repo"
FILE = "mobvoi_seq_monkey_general_open_corpus.jsonl.tar.bz2"
URL = f"{BASE}?Revision=master&FilePath={FILE}"

TAR_HEADER_BYTES = 512  # tar 头部，之后紧接 jsonl 内容


def stream_text(char_budget: int, prefix_bytes: int) -> tuple[list[str], bool]:
    """从文件开头取 prefix_bytes 字节，边解压边切行，凑够 char_budget 个字符就停。"""
    request = urllib.request.Request(URL, headers={"Range": f"bytes=0-{prefix_bytes - 1}"})
    decompressor = bz2.BZ2Decompressor()
    buffer = bytearray()
    chunks: list[str] = []
    total = 0
    skipped_header = False

    with urllib.request.urlopen(request, timeout=120) as response:
        # 服务端不支持 Range 时会返回 200 并开始传整个 11GB 文件，这里直接拦掉
        if response.status != 206:
            raise RuntimeError(
                f"服务端没有按 Range 返回（HTTP {response.status}），拒绝下载整个文件"
            )
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            if decompressor.eof:  # 压缩流已经结束，后面的字节不再属于我们
                break
            buffer += decompressor.decompress(chunk)

            if not skipped_header:
                if len(buffer) < TAR_HEADER_BYTES:
                    continue
                if b".jsonl" not in buffer[:TAR_HEADER_BYTES]:
                    raise RuntimeError("开头不是预期的 tar 头，文件结构可能变了")
                del buffer[:TAR_HEADER_BYTES]
                skipped_header = True

            # 只处理完整的行；末尾不完整的字节留到下一轮
            while (newline := buffer.find(b"\n")) != -1:
                line = bytes(buffer[:newline])
                del buffer[: newline + 1]
                if not line.strip():
                    continue
                text = json.loads(line)["text"].strip()
                if not text:
                    continue
                chunks.append(text)
                total += len(text)
                if total >= char_budget:
                    return chunks, True

    return chunks, False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chars", type=int, default=36_000_000, help="目标字符数（约 100MB UTF-8）")
    parser.add_argument("--prefix-mb", type=int, default=500, help="从压缩文件开头取多少 MB（压缩后）")
    parser.add_argument("--out", type=Path, default=Path("data/corpus.jsonl"))
    args = parser.parse_args()

    chunks, enough = stream_text(args.chars, args.prefix_mb * 1024 * 1024)
    text = "\n".join(chunks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # 一行一篇文档，保留文档边界（正文里的换行会被 JSON 转义，不会被当成行分隔）
    with args.out.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps({"text": chunk}, ensure_ascii=False) + "\n")
    print(f"{len(chunks):,} 条文档，{len(text):,} 字符 -> {args.out}")
    if not enough:
        print(
            f"注意：前缀 {args.prefix_mb}MB 里只凑到 {len(text):,} 字符，"
            f"没达到目标 {args.chars:,}；调大 --prefix-mb 可继续取"
        )


if __name__ == "__main__":
    main()