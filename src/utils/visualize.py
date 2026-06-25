# AI-GENERATED
# Model  : Claude Sonnet 4.6
# Date   : 2026-06-24
# Prompt : Extract plotting helpers from experiments/2026-06-20_gliner-w-arabert/1-evaluation.ipynb into src/utils/visualize.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PALETTE = {
    "primary"   : "#2E86AB",
    "secondary" : "#A23B72",
    "tertiary"  : "#F18F01",
    "neutral"   : "#6C757D",
    "success"   : "#3BB273",
    "warning"   : "#E84855",
    "bg"        : "#F8F9FA",
    "text"      : "#212529",
}


def plot_precision_recall_vs_threshold(thresholds, precisions, recalls, ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))
    else:
        fig = ax.figure

    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])

    ax.plot(thresholds, precisions, marker="o", color=PALETTE["primary"], label="Precision")
    ax.plot(thresholds, recalls, marker="o", color=PALETTE["secondary"], label="Recall")

    ax.set_xlabel("Threshold", color=PALETTE["text"])
    ax.set_ylabel("Score", color=PALETTE["text"])
    ax.set_title("Precision / Recall vs Threshold", color=PALETTE["text"])
    ax.tick_params(colors=PALETTE["text"])
    ax.grid(True, color=PALETTE["neutral"], alpha=0.3)

    legend = ax.legend()
    for text in legend.get_texts():
        text.set_color(PALETTE["text"])

    plt.tight_layout()
    return fig, ax


def plot_class_confusion(class_confusion, ax=None):
    all_labels = sorted(
        set(class_confusion.keys()) | {k for v in class_confusion.values() for k in v}
    )
    conf_df = pd.DataFrame(
        [[class_confusion[t].get(p, 0) for p in all_labels] for t in all_labels],
        index=all_labels,
        columns=all_labels,
    )

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))
    else:
        fig = ax.figure

    im = ax.imshow(conf_df.values, cmap="Reds")
    ax.set_xticks(range(len(all_labels)))
    ax.set_yticks(range(len(all_labels)))
    ax.set_xticklabels(all_labels, rotation=90)
    ax.set_yticklabels(all_labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Class Confusion (true vs predicted)")

    vmax = conf_df.values.max()
    for i in range(len(all_labels)):
        for j in range(len(all_labels)):
            val = conf_df.values[i, j]
            if val:
                ax.text(
                    j, i, val, ha="center", va="center",
                    color="white" if val > vmax / 2 else "black",
                )

    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    return fig, ax


def plot_span_confusion(span_confusion):
    span_issues = [pair for group in span_confusion for pair in group]
    rows = []
    for item in span_issues:
        t, p = item["true"], item["pred"]
        rows.append({
            "class": t[2],
            "start_delta": t[0] - p[0],
            "end_delta": t[1] - p[1],
        })
    span_df = pd.DataFrame(rows)

    def issue_type(row):
        if row["start_delta"] != 0 and row["end_delta"] != 0:
            return "both_issue"
        if row["start_delta"] != 0:
            return "start_issue"
        return "end_issue"

    span_df["issue_type"] = span_df.apply(issue_type, axis=1)

    fig1, ax1 = plt.subplots(figsize=(8, 5))
    sns.countplot(data=span_df, x="class", hue="issue_type", ax=ax1)
    ax1.set_xlabel("Class")
    ax1.set_ylabel("Count")
    ax1.set_title("Span Issue Frequency per Class")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    start_pivot = span_df.groupby(["class", "start_delta"]).size().unstack(fill_value=0)
    end_pivot = span_df.groupby(["class", "end_delta"]).size().unstack(fill_value=0)

    fig2, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.heatmap(start_pivot, annot=True, fmt="d", cmap="Reds", ax=axes[0])
    axes[0].set_title("Start Delta Heatmap (Entity vs Delta)")
    axes[0].set_xlabel("Start Delta")
    axes[0].set_ylabel("Class")

    sns.heatmap(end_pivot, annot=True, fmt="d", cmap="Reds", ax=axes[1])
    axes[1].set_title("End Delta Heatmap (Entity vs Delta)")
    axes[1].set_xlabel("End Delta")
    axes[1].set_ylabel("Class")

    plt.tight_layout()
    return fig1, fig2, span_df