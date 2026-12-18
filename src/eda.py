"""
Exploratory data analysis of the processed dataset.
Produces figures for the concept paper and presentation in results/figures/.

Usage:  python src/eda.py      (run after preprocess.py)
"""
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import DATA_PROCESSED, FIGURES, LABELS

COLORS = {"negative": "#d1495b", "neutral": "#8d99ae", "positive": "#2e8b57"}

# Small list of very frequent Swahili function words, removed only for the word-frequency chart
SW_STOPWORDS = set("""
na ya wa kwa ni la za cha vya katika kuwa hii huu hiyo hilo hizo yake wake zake lake kama sana
au lakini pia bado tu hata hivyo ili kwenye kuna yetu wetu sisi wao yeye mimi wewe nini nani
ndio ndiyo hapa pale huo hao hawa haya hayo kila sio si siyo ila kwamba baada kabla mpaka hadi
the to of and in is a for on
""".split())


def main() -> None:
    splits = {s: pd.read_csv(DATA_PROCESSED / f"{s}.csv") for s in ("train", "dev", "test")}

    # 1. Label distribution per split
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.25
    for i, label in enumerate(LABELS):
        counts = [int((df["label"] == label).sum()) for df in splits.values()]
        xs = [x + (i - 1) * width for x in range(len(splits))]
        bars = ax.bar(xs, counts, width, label=label, color=COLORS[label])
        ax.bar_label(bars, fontsize=8)
    ax.set_xticks(range(len(splits)), [s.capitalize() for s in splits])
    ax.set_ylabel("Number of tweets")
    ax.set_title("Label distribution by split (AfriSenti - Swahili)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "label_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Tweet length distribution
    train = splits["train"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for label in LABELS:
        ax.hist(train.loc[train["label"] == label, "n_words"], bins=20, alpha=0.6, label=label, color=COLORS[label])
    ax.set_xlabel("Words per tweet")
    ax.set_ylabel("Count")
    ax.set_title("Tweet length in the training set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "tweet_length.png", dpi=150)
    plt.close(fig)

    # 3. Most frequent content words per class
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    for ax, label in zip(axes, LABELS):
        words = Counter(
            w for t in train.loc[train["label"] == label, "text_lower"]
            for w in t.split() if w not in SW_STOPWORDS and len(w) > 2 and not w.isdigit()
        ).most_common(12)
        ax.barh([w for w, _ in words][::-1], [c for _, c in words][::-1], color=COLORS[label])
        ax.set_title(label)
    fig.suptitle("Most frequent words per sentiment class (train)")
    fig.tight_layout()
    fig.savefig(FIGURES / "top_words_per_class.png", dpi=150)
    plt.close(fig)

    stats = pd.DataFrame({
        s: {"tweets": len(df), **df["label"].value_counts().reindex(LABELS).to_dict(),
            "mean_words": round(df["n_words"].mean(), 1), "max_words": int(df["n_words"].max())}
        for s, df in splits.items()
    })
    stats.to_csv(FIGURES.parent / "dataset_statistics.csv")
    print(stats)
    print(f"\nFigures saved to {FIGURES}")


if __name__ == "__main__":
    main()
