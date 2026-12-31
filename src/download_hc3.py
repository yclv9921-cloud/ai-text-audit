"""Download HC3-Chinese open_qa.jsonl with resumable range requests."""

from __future__ import annotations

import time
from pathlib import Path

import requests

URL = "https://huggingface.co/datasets/Hello-SimpleAI/HC3-Chinese/resolve/main/open_qa.jsonl"
TOTAL = 6529129
OUT = Path("data/raw/hc3_open_qa.jsonl")


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists() and OUT.stat().st_size > TOTAL:
        OUT.unlink()
    while not OUT.exists() or OUT.stat().st_size < TOTAL:
        start = OUT.stat().st_size if OUT.exists() else 0
        end = min(start + 1024 * 1024 - 1, TOTAL - 1)
        try:
            r = requests.get(URL, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
            if r.status_code != 206:
                raise RuntimeError(f"HTTP {r.status_code}")
            with OUT.open("ab") as f:
                f.write(r.content)
            print(f"{OUT}: {OUT.stat().st_size}/{TOTAL} bytes")
        except Exception as exc:
            print(f"[retry] {type(exc).__name__}: {str(exc)[:120]}")
            time.sleep(3)
    print(f"done: {OUT}")


if __name__ == "__main__":
    main()
