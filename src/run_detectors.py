"""Run open-source Chinese AI-text detectors on the controlled groups."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "processed" / "detector_texts.jsonl"
OUT = ROOT / "data" / "predictions" / "detector_scores.jsonl"

MODEL_DIRS = {
    "hellosimple": ROOT / "models" / "hellosimple",
    "mokawa": ROOT / "models" / "mokawa",
}


def ai_label_index(model) -> int:
    for idx, label in model.config.id2label.items():
        low = str(label).lower()
        if any(word in low for word in ("chatgpt", "machine", "generated", "fake", "aigc")) or low == "ai":
            return int(idx)
    return 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

    rows = [
        json.loads(line)
        for line in INPUT.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        rows = rows[: args.limit]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    all_scores = []

    for method, local_dir in MODEL_DIRS.items():
        if not local_dir.exists():
            raise SystemExit(f"missing model dir: {local_dir}; run src/download_models.py first")
        print(f"[detector] loading {method}: {local_dir}")
        tokenizer = AutoTokenizer.from_pretrained(str(local_dir))
        model = AutoModelForSequenceClassification.from_pretrained(str(local_dir))
        model.eval()
        ai_idx = ai_label_index(model)
        print(f"[detector] labels={model.config.id2label}, ai_idx={ai_idx}")

        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            texts = [row["text"] for row in batch]
            inputs = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)
                ai_probs = probs[:, ai_idx].cpu().tolist()
            for row, prob in zip(batch, ai_probs):
                all_scores.append(
                    {
                        "id": row["id"],
                        "base_id": row["base_id"],
                        "group": row["group"],
                        "method": method,
                        "model_id": str(local_dir),
                        "ai_probability": float(prob),
                    }
                )
            print(f"[detector] {method} {min(start + args.batch_size, len(rows))}/{len(rows)}")

    with OUT.open("w", encoding="utf-8") as f:
        for row in all_scores:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[detector] wrote {OUT} ({len(all_scores)} scores)")


if __name__ == "__main__":
    main()
