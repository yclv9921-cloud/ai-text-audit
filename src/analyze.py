"""Generate figures and a summary for the AI-text audit experiment."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
METRICS = ROOT / "reports" / "metrics"
SCORES = ROOT / "data" / "predictions" / "detector_scores.jsonl"


def setup_plotting():
    available = {f.name for f in font_manager.fontManager.ttflist}
    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans SC",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "PingFang SC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    sns.set_style("whitegrid")
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


GROUP_LABELS = {
    "human": "人类样本",
    "chatgpt": "ChatGPT样本",
    "qwen": "Qwen原始",
    "qwen_paraphrase": "Qwen同义改写",
    "qwen_deai": "Qwen去AI味",
}
GROUP_ORDER = ["human", "chatgpt", "qwen", "qwen_paraphrase", "qwen_deai"]
METHOD_LABELS = {"hellosimple": "Hello-SimpleAI", "mokawa": "Mokawa-AIGC"}


def fig1_detection_rates(group_rates: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(GROUP_ORDER))
    width = 0.36
    for i, method in enumerate(sorted(group_rates["method"].unique())):
        sub = group_rates[group_rates["method"] == method].set_index("group").reindex(GROUP_ORDER)
        ax.bar(
            x + (i - 0.5) * width,
            sub["detection_rate"],
            width,
            label=METHOD_LABELS.get(method, method),
        )
    ax.set_xticks(x)
    ax.set_xticklabels([GROUP_LABELS[g] for g in GROUP_ORDER], rotation=15)
    ax.set_ylabel("被判为 AI 的比例")
    ax.set_ylim(0, 1.05)
    ax.set_title("不同检测器在各文本组上的 AI 检出率")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "fig1_detection_rates.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig2_score_distribution(scores: pd.DataFrame) -> None:
    methods = sorted(scores["method"].unique())
    fig, axes = plt.subplots(1, len(methods), figsize=(6 * len(methods), 4.5), sharey=True)
    if len(methods) == 1:
        axes = [axes]
    for ax, method in zip(axes, methods):
        sub = scores[(scores["method"] == method) & (scores["group"].isin(["human", "qwen", "qwen_paraphrase", "qwen_deai"]))]
        sns.boxplot(
            data=sub,
            x="group",
            y="ai_probability",
            order=["human", "qwen", "qwen_paraphrase", "qwen_deai"],
            ax=ax,
            palette="Set2",
        )
        ax.set_xticklabels(["人类", "Qwen原始", "同义改写", "去AI味"], rotation=15)
        ax.set_xlabel("")
        ax.set_ylabel("AI 概率" if ax is axes[0] else "")
        ax.set_title(METHOD_LABELS.get(method, method))
    fig.suptitle("样本 AI 概率分布", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_score_distributions.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig3_evasion(evasion: pd.DataFrame) -> None:
    groups = ["qwen", "qwen_paraphrase", "qwen_deai"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(groups))
    width = 0.36
    for i, method in enumerate(sorted(evasion["method"].unique())):
        sub = evasion[evasion["method"] == method].iloc[0]
        values = [sub["original_detection_rate"], 0, 0]
        # The table stores reduction rows; reconstruct from group rates separately.
        # This function is patched by caller data through a global-like attribute.
        pass
    # Better source: group rates are stored in the same directory; read them here.
    group_rates = pd.read_csv(METRICS / "group_detection_rates.csv", encoding="utf-8-sig")
    for i, method in enumerate(sorted(group_rates["method"].unique())):
        sub = group_rates[group_rates["method"] == method].set_index("group")
        values = [sub.loc[g, "detection_rate"] if g in sub.index else 0 for g in groups]
        ax.bar(x + (i - 0.5) * width, values, width, label=METHOD_LABELS.get(method, method))
    ax.set_xticks(x)
    ax.set_xticklabels(["Qwen原始", "同义改写", "去AI味"], rotation=15)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("被判为 AI 的比例")
    ax.set_title("去 AI 味改写对检测结果的影响")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "fig3_evasion_rates.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig4_watermark() -> None:
    path = METRICS / "watermark_scores.csv"
    if not path.exists():
        return
    df = pd.read_csv(path, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.boxplot(data=df, x="variant", y="z_score", order=["watermarked", "unwatermarked", "rewritten"], ax=ax, palette="Set3")
    ax.axhline(3.0, color="red", linestyle="--", linewidth=1, label="z=3 阈值")
    ax.set_xticklabels(["加水印", "未加水印", "Qwen去AI味改写"], rotation=10)
    ax.set_ylabel("水印检测 z-score")
    ax.set_title("水印检测在改写前后的变化")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "fig4_watermark_zscore.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig5_workflow() -> None:
    fig, ax = plt.subplots(figsize=(13, 7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    boxes = [
        (3, 72, 18, 16, "触发\n可疑作业 / 异常信号"),
        (28, 72, 22, 16, "多源证据采集\n文本检测器、水印检测\n版本历史、元数据"),
        (57, 72, 20, 16, "材料与过程证据\n引用核查、口头答辩\n现场写作、其他模态"),
        (82, 72, 15, 16, "交叉验证\n多检测器一致性\n人工阅读"),
        (28, 38, 22, 14, "学生说明与申诉\n解释写作过程\n补充草稿 / 材料"),
        (57, 38, 20, 14, "分级研判\n低 / 中 / 高风险"),
        (82, 38, 15, 14, "处置与记录\n教育提醒 / 面谈\n学术诚信流程"),
    ]
    for x, y, w, h, text in boxes:
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5", linewidth=1.2, facecolor="#EAF2F8", edgecolor="#2E86C1")
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10)
    arrows = [
        ((21, 80), (28, 80)),
        ((50, 80), (57, 80)),
        ((77, 80), (82, 80)),
        ((89.5, 72), (89.5, 52)),
        ((77, 45), (82, 45)),
        ((57, 45), (50, 45)),
        ((39, 52), (39, 72)),
    ]
    for (x1, y1), (x2, y2) in arrows:
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->", mutation_scale=15, linewidth=1.2, color="#555555"))
    ax.text(50, 20, "原则：检测结果只作为线索，不能单独作为作弊认定依据；保留申诉与人工复核。", ha="center", fontsize=11, color="#A93226")
    ax.set_title("教师端多模态 / 多源证据研判流程", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_teacher_workflow.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_plotting()
    FIG.mkdir(parents=True, exist_ok=True)
    group_rates = pd.read_csv(METRICS / "group_detection_rates.csv", encoding="utf-8-sig")
    scores = pd.DataFrame(
        [
            json.loads(line)
            for line in SCORES.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    )
    evasion = pd.read_csv(METRICS / "evasion_rates.csv", encoding="utf-8-sig")
    fig1_detection_rates(group_rates)
    fig2_score_distribution(scores)
    fig3_evasion(evasion)
    fig4_watermark()
    fig5_workflow()

    metrics = pd.read_csv(METRICS / "detector_metrics.csv", encoding="utf-8-sig")
    lines = ["# 自动统计摘要", ""]
    lines.append("## 检测器指标（human vs AI）")
    lines.append(metrics.to_markdown(index=False))
    lines.append("")
    lines.append("## 各组检出率")
    lines.append(group_rates.to_markdown(index=False))
    if (METRICS / "evasion_rates.csv").exists():
        lines.append("")
        lines.append("## 规避效果")
        lines.append(evasion.to_markdown(index=False))
    (METRICS / "analysis_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("figures and summary written")


if __name__ == "__main__":
    main()
