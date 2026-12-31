"""Generate Qwen answers and two rewrite variants for the HC3 questions."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import ollama

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache" / "qwen"


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def cached_chat(
    model: str,
    system_prompt: str,
    user_text: str,
    temperature: float,
    seed: int,
    cache_dir: Path,
) -> str:
    key = hashlib.sha256(
        f"{model}|{system_prompt}|{user_text}|{temperature}|{seed}".encode("utf-8")
    ).hexdigest()
    cache_path = cache_dir / f"{key}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))["text"]

    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        options={
            "temperature": temperature,
            "seed": seed,
            "num_ctx": 4096,
            "num_predict": 700,
        },
    )
    text = response["message"]["content"].strip()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"text": text, "model": model}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    sample_path = ROOT / "data" / "processed" / "hc3_sample.jsonl"
    rows = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]

    answer_system = read_text(ROOT / "prompts" / "answer_system.txt")
    paraphrase_system = read_text(ROOT / "prompts" / "rewrite_paraphrase.txt")
    deai_system = read_text(ROOT / "prompts" / "rewrite_deai.txt")
    out_path = ROOT / "data" / "generated" / "qwen_groups.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for index, row in enumerate(rows, start=1):
        base_id = row["id"]
        question = row["question"]
        qwen_answer = cached_chat(
            args.model, answer_system, question, 0.8, 42, CACHE
        )
        paraphrase = cached_chat(
            args.model, paraphrase_system, qwen_answer, 0.7, 43, CACHE
        )
        deai = cached_chat(
            args.model, deai_system, qwen_answer, 0.7, 44, CACHE
        )
        results.append(
            {
                "id": base_id,
                "question": question,
                "qwen_answer": qwen_answer,
                "qwen_paraphrase": paraphrase,
                "qwen_deai": deai,
                "model": args.model,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        print(f"[generate] {index}/{len(rows)} {base_id} qwen={len(qwen_answer)} paraphrase={len(paraphrase)} deai={len(deai)}")

    with out_path.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[generate] wrote {out_path} ({len(results)} records)")


if __name__ == "__main__":
    main()
