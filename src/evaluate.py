"""Evaluate detector performance and rewrite evasion effects."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "data" / "predictions" / "detector_scores.jsonl"
TEXTS = ROOT / "data" / "processed" / "detector_texts.jsonl"
OUT_DIR = ROOT / "reports" / "metrics"

AI_GROUPS = {"chatgpt", "qwen", "qwen_paraphrase", "qwen_deai"}
QWEN_GROUPS = {"qwen", "qwen_paraphrase", "qwen_deai"}


def jaccard_3grams(a: str, b: str) -> float:
    def grams(text: str) -> set[str]:
        return {text[i : i + 3] for i in range(max(len(text) - 2, 0))}

    ga, gb = grams(a), grams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scores = [
        json.loads(line)
        for line in SCORES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    texts = {
        row["id"]: row
        for row in (json.loads(line) for line in TEXTS.read_text(encoding="utf-8").splitlines() if line.strip())
    }
    df = pd.DataFrame(scores)
    df["pred_ai"] = df["ai_probability"] >= 0.5

    # Group-level detection rates
    group_rows = []
    for (method, group), part in df.groupby(["method", "group"]):
        group_rows.append(
            {
                "method": method,
                "group": group,
                "n": len(part),
                "mean_ai_probability": round(float(part["ai_probability"].mean()), 4),
                "median_ai_probability": round(float(part["ai_probability"].median()), 4),
                "detection_rate": round(float(part["pred_ai"].mean()), 4),
            }
        )
    pd.DataFrame(group_rows).to_csv(
        OUT_DIR / "group_detection_rates.csv", index=False, encoding="utf-8-sig"
    )

    # Binary classification: human vs AI subsets
    metric_rows = []
    for method, part in df.groupby("method"):
        for scope, positives in (
            ("human_vs_all_ai", AI_GROUPS),
            ("human_vs_qwen_family", QWEN_GROUPS),
            ("human_vs_chatgpt", {"chatgpt"}),
        ):
            subset = part[part["group"].isin({"human"} | positives)]
            y_true = (subset["group"] != "human").astype(int)
            y_pred = subset["pred_ai"].astype(int)
            y_prob = subset["ai_probability"]
            metric_rows.append(
                {
                    "method": method,
                    "scope": scope,
                    "n": len(subset),
                    "accuracy": round(accuracy_score(y_true, y_pred), 4),
                    "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
                    "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
                    "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
                    "auc": round(roc_auc_score(y_true, y_prob), 4),
                }
            )
    pd.DataFrame(metric_rows).to_csv(
        OUT_DIR / "detector_metrics.csv", index=False, encoding="utf-8-sig"
    )

    # Evasion comparison for Qwen family
    evasion_rows = []
    for method, part in df[df["group"].isin(QWEN_GROUPS)].groupby("method"):
        rates = {}
        for group in ("qwen", "qwen_paraphrase", "qwen_deai"):
            sub = part[part["group"] == group]
            rates[group] = float(sub["pred_ai"].mean()) if len(sub) else 0.0
        base = rates["qwen"]
        for group in ("qwen_paraphrase", "qwen_deai"):
            reduction = base - rates[group]
            relative = reduction / base if base else 0.0
            evasion_rows.append(
                {
                    "method": method,
                    "original_detection_rate": round(base, 4),
                    "rewritten_group": group,
                    "rewritten_detection_rate": round(rates[group], 4),
                    "absolute_reduction": round(reduction, 4),
                    "relative_reduction": round(relative, 4),
                }
            )
    pd.DataFrame(evasion_rows).to_csv(
        OUT_DIR / "evasion_rates.csv", index=False, encoding="utf-8-sig"
    )

    # Rewrite similarity (does the rewrite keep the content?)
    qwen_rows = {
        row["id"]: row
        for row in (
            json.loads(line)
            for line in (ROOT / "data" / "generated" / "qwen_groups.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    sim_rows = []
    for row in qwen_rows.values():
        for group, key in (("qwen_paraphrase", "qwen_paraphrase"), ("qwen_deai", "qwen_deai")):
            sim_rows.append(
                {
                    "id": row["id"],
                    "group": group,
                    "jaccard_3gram": round(jaccard_3grams(row["qwen_answer"], row[key]), 4),
                    "original_length": len(row["qwen_answer"]),
                    "rewritten_length": len(row[key]),
                }
            )
    pd.DataFrame(sim_rows).to_csv(
        OUT_DIR / "rewrite_similarity.csv", index=False, encoding="utf-8-sig"
    )

    print(f"wrote metrics to {OUT_DIR}")
    print(pd.DataFrame(metric_rows).to_string(index=False))
    print(pd.DataFrame(evasion_rows).to_string(index=False))


if __name__ == "__main__":
    main()
