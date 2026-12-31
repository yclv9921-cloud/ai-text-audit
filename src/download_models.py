"""Download the open-source detector and watermark models from the HF mirror.

The standard huggingface_hub HEAD requests were unstable here, so this script
uses plain HTTP range requests with resume support.
"""

from __future__ import annotations

import time
from pathlib import Path

import requests

BASE = "https://huggingface.co"

MODELS = {
    "hellosimple": {
        "repo": "Hello-SimpleAI/chatgpt-detector-roberta-chinese",
        "files": [
            "config.json",
            "pytorch_model.bin",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.txt",
        ],
    },
    "mokawa": {
        "repo": "mokawa3018/cmj-chinese-aigc-text-detector",
        "files": [
            "config.json",
            "pytorch_model.bin",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.txt",
            "LICENSE",
            "README.md",
        ],
    },
    "gpt2_chinese": {
        "repo": "uer/gpt2-chinese-cluecorpussmall",
        "files": [
            "config.json",
            "pytorch_model.bin",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.txt",
        ],
    },
}


def get_total_size(url: str, max_attempts: int = 15) -> int:
    for attempt in range(max_attempts):
        try:
            with requests.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=60) as r:
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"probe HTTP {r.status_code}")
                content_range = r.headers.get("Content-Range")
                if content_range and "/" in content_range:
                    return int(content_range.split("/")[-1])
                length = r.headers.get("Content-Length")
                if length:
                    return int(length)
        except Exception as exc:
            print(f"[probe retry {attempt + 1}] {type(exc).__name__} {str(exc)[:100]}")
            time.sleep(2)
    raise RuntimeError(f"cannot determine size for {url}")


def download_file(url: str, dest: Path, chunk_size: int = 8 * 1024 * 1024) -> None:
    """Download in small Range chunks, appending until the full size is reached."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = get_total_size(url)
    if dest.exists() and dest.stat().st_size > total:
        dest.unlink()
    print(f"[size] {dest.name}: {total / 1024 / 1024:.1f} MB")
    while not dest.exists() or dest.stat().st_size < total:
        start = dest.stat().st_size if dest.exists() else 0
        end = min(start + chunk_size - 1, total - 1)
        headers = {"Range": f"bytes={start}-{end}"}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=120) as r:
                if r.status_code != 206:
                    raise RuntimeError(f"expected 206, got {r.status_code}")
                data = r.content
                if not data:
                    raise RuntimeError("empty chunk")
                with dest.open("ab") as f:
                    f.write(data)
            size = dest.stat().st_size
            print(f"\r[progress] {dest.name}: {size / 1024 / 1024:.1f}/{total / 1024 / 1024:.1f} MB", end="")
        except Exception as exc:
            print(f"\n[retry] {dest.name}: {type(exc).__name__} {str(exc)[:100]}")
            time.sleep(2)
    print(f"\n[done] {dest} ({dest.stat().st_size / 1024 / 1024:.1f} MB)")


def main() -> None:
    root = Path("models")
    for name, info in MODELS.items():
        repo = info["repo"]
        for filename in info["files"]:
            url = f"{BASE}/{repo}/resolve/main/{filename}"
            dest = root / name / filename
            print(f"[download] {url} -> {dest}")
            download_file(url, dest)
            print(f"[done] {dest} ({dest.stat().st_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
