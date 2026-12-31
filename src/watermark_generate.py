"""Generate watermarked / unwatermarked Chinese text with GPT-2 for the watermark experiment."""

from __future__ import annotations

import json
import torch
from pathlib import Path
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    WatermarkingConfig,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "gpt2_chinese"
INPUT = ROOT / "data" / "processed" / "hc3_sample.jsonl"
OUT = ROOT / "data" / "generated" / "watermark_generation.jsonl"


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR))
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    cfg = WatermarkingConfig(bias=2.5, seeding_scheme="selfhash")

    rows = [
        json.loads(line)
        for line in INPUT.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for index, row in enumerate(rows, start=1):
        prompt = f"问题：{row['question']}\n回答："
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_len = inputs["input_ids"].shape[-1]
        with torch.no_grad():
            torch.manual_seed(1000 + index)
            out_w = model.generate(
                **inputs,
                watermarking_config=cfg,
                do_sample=True,
                temperature=0.8,
                top_p=0.9,
                max_new_tokens=100,
                pad_token_id=tokenizer.pad_token_id,
            )
            torch.manual_seed(1000 + index)
            out_u = model.generate(
                **inputs,
                do_sample=True,
                temperature=0.8,
                top_p=0.9,
                max_new_tokens=100,
                pad_token_id=tokenizer.pad_token_id,
            )
        watermarked = tokenizer.decode(out_w[0, input_len:], skip_special_tokens=True)
        unwatermarked = tokenizer.decode(out_u[0, input_len:], skip_special_tokens=True)
        results.append(
            {
                "id": row["id"],
                "question": row["question"],
                "prompt": prompt,
                "watermarked_text": watermarked,
                "unwatermarked_text": unwatermarked,
                "model": "uer/gpt2-chinese-cluecorpussmall",
                "watermark_bias": 2.5,
                "seeding_scheme": "selfhash",
            }
        )
        print(f"[watermark] {index}/{len(rows)} watermarked={len(watermarked)} unwatermarked={len(unwatermarked)}")

    with OUT.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[watermark] wrote {OUT} ({len(results)} records)")


if __name__ == "__main__":
    main()
