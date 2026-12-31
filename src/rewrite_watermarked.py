"""Rewrite watermarked GPT-2 text with Qwen in 'de-AI' style."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import ollama

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "generated" / "watermark_generation.jsonl"
OUT = ROOT / "data" / "generated" / "watermark_rewritten.jsonl"
CACHE = ROOT / "data" / "cache" / "qwen"


def main() -> None:
    prompt = (ROOT / "prompts" / "rewrite_deai.txt").read_text(encoding="utf-8").strip()
    rows = [
        json.loads(line)
        for line in INPUT.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    results = []
    for index, row in enumerate(rows, start=1):
        text = row["watermarked_text"]
        key = hashlib.sha256(
            f"qwen2.5:7b|{prompt}|{text}|0.7|44".encode("utf-8")
        ).hexdigest()
        cache_path = CACHE / f"{key}.json"
        if cache_path.exists():
            rewritten = json.loads(cache_path.read_text(encoding="utf-8"))["text"]
        else:
            response = ollama.chat(
                model="qwen2.5:7b",
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": text},
                ],
                options={
                    "temperature": 0.7,
                    "seed": 44,
                    "num_ctx": 4096,
                    "num_predict": 700,
                },
            )
            rewritten = response["message"]["content"].strip()
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps({"text": rewritten}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        results.append(
            {
                "id": row["id"],
                "watermarked_text": text,
                "rewritten_text": rewritten,
                "question": row["question"],
            }
        )
        print(f"[rewrite] {index}/{len(rows)} {row['id']} {len(rewritten)} chars")

    with OUT.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[rewrite] wrote {OUT} ({len(results)} records)")


if __name__ == "__main__":
    main()
