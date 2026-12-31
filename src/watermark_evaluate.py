"""Score watermarked, unwatermarked, and rewritten texts with WatermarkDetector."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, WatermarkDetector, WatermarkingConfig

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "gpt2_chinese"
GEN = ROOT / "data" / "generated" / "watermark_generation.jsonl"
REW = ROOT / "data" / "generated" / "watermark_rewritten.jsonl"
OUT = ROOT / "reports" / "metrics" / "watermark_scores.csv"


def scalar(value) -> float:
    try:
        return float(value.item())
    except Exception:
        return float(value)


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    config = AutoConfig.from_pretrained(str(MODEL_DIR))
    cfg = WatermarkingConfig(bias=2.5, seeding_scheme="selfhash")
    detector = WatermarkDetector(
        model_config=config, device="cpu", watermarking_config=cfg
    )

    gen_rows = {
        row["id"]: row
        for row in (json.loads(line) for line in GEN.read_text(encoding="utf-8").splitlines() if line.strip())
    }
    rew_rows = {
        row["id"]: row
        for row in (json.loads(line) for line in REW.read_text(encoding="utf-8").splitlines() if line.strip())
    }

    records = []
    for id_, row in gen_rows.items():
        for variant, text in (
            ("watermarked", row["watermarked_text"]),
            ("unwatermarked", row["unwatermarked_text"]),
        ):
            ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
            result = detector(ids, return_dict=True)
            records.append(
                {
                    "id": id_,
                    "variant": variant,
                    "text_length": len(text),
                    "num_tokens_scored": scalar(result.num_tokens_scored),
                    "green_fraction": scalar(result.green_fraction),
                    "z_score": scalar(result.z_score),
                    "p_value": scalar(result.p_value),
                    "prediction": bool(scalar(result.prediction)),
                }
            )
        rewritten = rew_rows.get(id_, {}).get("rewritten_text", "")
        if rewritten:
            ids = tokenizer(rewritten, return_tensors="pt", add_special_tokens=False)["input_ids"]
            result = detector(ids, return_dict=True)
            records.append(
                {
                    "id": id_,
                    "variant": "rewritten",
                    "text_length": len(rewritten),
                    "num_tokens_scored": scalar(result.num_tokens_scored),
                    "green_fraction": scalar(result.green_fraction),
                    "z_score": scalar(result.z_score),
                    "p_value": scalar(result.p_value),
                    "prediction": bool(scalar(result.prediction)),
                }
            )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    print(f"wrote {OUT} ({len(records)} rows)")
    for variant in ("watermarked", "unwatermarked", "rewritten"):
        subset = [r for r in records if r["variant"] == variant]
        if subset:
            mean_z = sum(r["z_score"] for r in subset) / len(subset)
            rate = sum(1 for r in subset if r["prediction"]) / len(subset)
            print(f"{variant}: n={len(subset)} mean_z={mean_z:.3f} detection_rate={rate:.3f}")


if __name__ == "__main__":
    main()
