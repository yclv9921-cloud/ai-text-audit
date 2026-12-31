"""Optional extension: threshold sensitivity and cross-detector agreement."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "data" / "predictions" / "detector_scores.jsonl"
OUT = ROOT / "reports" / "metrics"


def main() -> None:
    df = pd.DataFrame(
        [
            json.loads(line)
            for line in SCORES.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    )

    threshold_rows = []
    for threshold in (0.3, 0.5, 0.7):
        for method, part in df.groupby("method"):
            for group in ("human", "chatgpt", "qwen", "qwen_paraphrase", "qwen_deai"):
                sub = part[part["group"] == group]
                threshold_rows.append(
                    {
                        "threshold": threshold,
                        "method": method,
                        "group": group,
                        "detection_rate": round(float((sub["ai_probability"] >= threshold).mean()), 4),
                    }
                )
    pd.DataFrame(threshold_rows).to_csv(
        OUT / "threshold_sensitivity.csv", index=False, encoding="utf-8-sig"
    )

    # Cross-detector agreement at the default 0.5 threshold.
    pivot = (
        df.assign(pred=df["ai_probability"] >= 0.5)
        .pivot_table(index=["id", "group"], columns="method", values="pred", aggfunc="first")
        .reset_index()
    )
    agreement_rows = []
    for group, part in pivot.groupby("group"):
        agree = (part["hellosimple"] == part["mokawa"]).mean()
        agreement_rows.append(
            {
                "group": group,
                "n": len(part),
                "agreement_rate": round(float(agree), 4),
                "both_ai": int(((part["hellosimple"]) & (part["mokawa"])).sum()),
                "both_human": int(((~part["hellosimple"]) & (~part["mokawa"])).sum()),
            }
        )
    pd.DataFrame(agreement_rows).to_csv(
        OUT / "detector_agreement.csv", index=False, encoding="utf-8-sig"
    )
    print("wrote extension metrics")


if __name__ == "__main__":
    main()
