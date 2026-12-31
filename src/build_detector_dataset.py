"""Combine HC3 human/ChatGPT texts with Qwen original/paraphrase/de-AI groups."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HC3 = ROOT / "data" / "processed" / "hc3_sample.jsonl"
QWEN = ROOT / "data" / "generated" / "qwen_groups.jsonl"
OUT = ROOT / "data" / "processed" / "detector_texts.jsonl"


def main() -> None:
    hc3_rows = {
        row["id"]: row
        for row in (json.loads(line) for line in HC3.read_text(encoding="utf-8").splitlines() if line.strip())
    }
    qwen_rows = {
        row["id"]: row
        for row in (json.loads(line) for line in QWEN.read_text(encoding="utf-8").splitlines() if line.strip())
    }

    records = []
    for base_id, hc3 in hc3_rows.items():
        qwen = qwen_rows.get(base_id)
        records.extend(
            [
                {
                    "id": f"{base_id}_human",
                    "base_id": base_id,
                    "group": "human",
                    "text": hc3["human_answer"],
                },
                {
                    "id": f"{base_id}_chatgpt",
                    "base_id": base_id,
                    "group": "chatgpt",
                    "text": hc3["chatgpt_answer"],
                },
            ]
        )
        if qwen:
            records.extend(
                [
                    {
                        "id": f"{base_id}_qwen",
                        "base_id": base_id,
                        "group": "qwen",
                        "text": qwen["qwen_answer"],
                    },
                    {
                        "id": f"{base_id}_paraphrase",
                        "base_id": base_id,
                        "group": "qwen_paraphrase",
                        "text": qwen["qwen_paraphrase"],
                    },
                    {
                        "id": f"{base_id}_deai",
                        "base_id": base_id,
                        "group": "qwen_deai",
                        "text": qwen["qwen_deai"],
                    },
                ]
            )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {OUT} ({len(records)} records)")


if __name__ == "__main__":
    main()
