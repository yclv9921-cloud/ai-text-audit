"""A research-only "de-AI style" rewriting assistant.

This tool is intended for controlled course experiments and defensive
evaluation only. It is not a service for evading academic-integrity review.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import ollama

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache" / "tool"


def rewrite(text: str, mode: str, model: str) -> str:
    prompt_file = (
        ROOT / "prompts" / ("rewrite_deai.txt" if mode == "deai" else "rewrite_paraphrase.txt")
    )
    system_prompt = prompt_file.read_text(encoding="utf-8").strip()
    key = hashlib.sha256(
        f"{model}|{system_prompt}|{text}|0.7|44".encode("utf-8")
    ).hexdigest()
    cache_path = CACHE / f"{key}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))["text"]
    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
        options={"temperature": 0.7, "seed": 44, "num_ctx": 4096, "num_predict": 700},
    )
    result = response["message"]["content"].strip()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"text": result}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default=None)
    parser.add_argument("--file", type=Path, default=None)
    parser.add_argument("--mode", choices=["paraphrase", "deai"], default="deai")
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    print("仅供课程研究和防御性评估使用；请遵守学术诚信与数据使用规范。")
    if args.file:
        text = args.file.read_text(encoding="utf-8")
    elif args.text:
        text = args.text
    else:
        raise SystemExit("请提供 --text 或 --file")

    result = rewrite(text, args.mode, args.model)
    if args.out:
        args.out.write_text(result, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(result)


if __name__ == "__main__":
    main()
