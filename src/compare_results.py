"""
Collect every results/<run>/metrics.json into one comparison table and chart.

Outputs:
    results/model_comparison.csv
    results/model_comparison.md
    results/figures/model_comparison.png
    results/figures/per_class_f1.png

Usage:  python src/compare_results.py     (after baseline.py and train.py)
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIGURES, LABELS, RESULTS

DISPLAY_NAMES = {
    "majority_class": "Majority class",
    "tfidf_logreg": "TF-IDF + LogReg",
    "xlmr_base": "XLM-R base (class-weighted)",
    "afroxlmr_base": "AfroXLMR base (class-weighted)",
    "xlmr_base_noweights": "XLM-R base (plain loss)",
    "afroxlmr_base_noweights": "AfroXLMR base (plain loss)",
}
ORDER = list(DISPLAY_NAMES)


def main():
    rows = []
    for path in sorted(RESULTS.glob("*/metrics.json")):
        m = json.loads(path.read_text())
        run = path.parent.name
        rows.append({"run": run, "model": DISPLAY_NAMES.get(run, run),
                     **{k: m[k] for k in ("accuracy", "f1_weighted", "f1_macro", *[f"f1_{l}" for l in LABELS])}})
    if not rows:
        raise SystemExit("No results found. Run baseline.py / train.py first.")
    df = pd.DataFrame(rows)
    df["order"] = df["run"].map(lambda r: ORDER.index(r) if r in ORDER else len(ORDER))
    df = df.sort_values("order").drop(columns="order").reset_index(drop=True)

    df.to_csv(RESULTS / "model_comparison.csv", index=False)
    (RESULTS / "model_comparison.md").write_text(df.drop(columns="run").to_markdown(index=False, floatfmt=".4f"))
    print(df.drop(columns="run").to_string(index=False, float_format="%.4f"))

    # Overall metrics chart
    metrics = [("accuracy", "Accuracy"), ("f1_weighted", "Weighted F1"), ("f1_macro", "Macro F1")]
    x = np.arange(len(metrics))
    width = 0.8 / len(df)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, row in df.iterrows():
        bars = ax.bar(x + (i - (len(df) - 1) / 2) * width, [row[k] for k, _ in metrics], width, label=row["model"])
        ax.bar_label(bars, fmt="%.2f", fontsize=7)
    ax.set_xticks(x, [n for _, n in metrics])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score on test set")
    ax.set_title("Model comparison - Kiswahili sentiment (AfriSenti test set)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "model_comparison.png", dpi=150)
    plt.close(fig)

    # Per-class F1 chart
    x = np.arange(len(LABELS))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, row in df.iterrows():
        bars = ax.bar(x + (i - (len(df) - 1) / 2) * width, [row[f"f1_{l}"] for l in LABELS], width, label=row["model"])
        ax.bar_label(bars, fmt="%.2f", fontsize=7)
    ax.set_xticks(x, LABELS)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 on test set")
    ax.set_title("Per-class F1")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "per_class_f1.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved comparison table and charts to {RESULTS}")


if __name__ == "__main__":
    main()
