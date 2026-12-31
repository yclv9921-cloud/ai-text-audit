"""Build a small human / ChatGPT / Qwen sample from HC3-Chinese open_qa."""

from __future__ import annotations

import json
import random
from pathlib import Path

RAW = Path("data/raw/hc3_open_qa.jsonl")
OUT = Path("data/processed/hc3_sample.jsonl")


def main() -> None:
    rows = []
    with RAW.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            question = str(item.get("question") or "").strip()
            human = " ".join(str(x) for x in (item.get("human_answers") or [])).strip()
            chatgpt = " ".join(str(x) for x in (item.get("chatgpt_answers") or [])).strip()
            if len(question) < 5:
                continue
            if not (80 <= len(human) <= 900):
                continue
            if not (100 <= len(chatgpt) <= 900):
                continue
            rows.append(
                {
                    "question": question,
                    "human_answer": human,
                    "chatgpt_answer": chatgpt,
                }
            )

    rng = random.Random(42)
    rng.shuffle(rows)
    selected = rows[:20]
    for i, row in enumerate(selected, start=1):
        row["id"] = f"hc3_{i:03d}"
        row["source"] = "Hello-SimpleAI/HC3-Chinese open_qa (CC-BY-SA-4.0)"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"selected {len(selected)} / {len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
