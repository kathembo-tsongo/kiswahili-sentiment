"""
Data preparation for Kiswahili tweet sentiment analysis (AfriSenti - Swahili).

Steps
-----
1. Load the original AfriSenti Swahili train/dev/test TSV files (data/raw/).
2. Clean each tweet:
   - remove URLs and leftover user mentions
   - remove HTML-entity residue left by the original scraping ("gtgt", "amp", "lt")
   - shorten character elongations ("kweupeeeeee" -> "kweupee")
   - normalise whitespace
3. Drop empty rows and exact duplicates inside each split.
4. Remove leakage: rows in train that also appear in dev or test are dropped from train.
5. Map text labels to integer ids.
6. Save processed CSVs to data/processed/ and a JSON summary of what changed.

Two text columns are saved:
   text       - cleaned, original casing (used by the transformer models)
   text_lower - cleaned + lowercased     (used by the TF-IDF baseline)

Usage:  python src/preprocess.py
"""
import json
import re

import pandas as pd

from config import DATA_PROCESSED, DATA_RAW, LABEL2ID

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HTML_RESIDUE_RE = re.compile(r"\b(?:gtgt|gt|lt|amp)\b", flags=re.IGNORECASE)
ELONGATION_RE = re.compile(r"([A-Za-z])\1{2,}")  # 3+ repeats of one letter (digits untouched)
SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = str(text)
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HTML_RESIDUE_RE.sub(" ", text)
    text = ELONGATION_RE.sub(r"\1\1", text)
    text = SPACE_RE.sub(" ", text).strip()
    return text


def load_split(name: str) -> pd.DataFrame:
    # quoting=3 (QUOTE_NONE): tweets can contain quote characters
    return pd.read_csv(DATA_RAW / f"{name}.tsv", sep="\t", quoting=3)


def main() -> None:
    summary = {}
    splits = {}
    for name in ("train", "dev", "test"):
        df = load_split(name)
        n_raw = len(df)
        df = df.rename(columns={"tweet": "original_text"})
        df["text"] = df["original_text"].map(clean_text)
        df = df[df["text"].str.len() > 0]
        df = df[df["label"].isin(LABEL2ID)]
        n_before_dedup = len(df)
        df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
        summary[name] = {
            "raw_rows": n_raw,
            "empty_or_bad_label_removed": n_raw - n_before_dedup,
            "duplicates_removed": n_before_dedup - len(df),
        }
        splits[name] = df

    # Leakage check: no training tweet may appear in dev or test
    held_out = set(splits["dev"]["text"]) | set(splits["test"]["text"])
    leak_mask = splits["train"]["text"].isin(held_out)
    summary["train"]["leaked_rows_removed"] = int(leak_mask.sum())
    splits["train"] = splits["train"][~leak_mask].reset_index(drop=True)

    for name, df in splits.items():
        df["text_lower"] = df["text"].str.lower()
        df["label_id"] = df["label"].map(LABEL2ID)
        df["n_words"] = df["text"].str.split().str.len()
        out = df[["original_text", "text", "text_lower", "label", "label_id", "n_words"]]
        out.to_csv(DATA_PROCESSED / f"{name}.csv", index=False)
        summary[name]["final_rows"] = len(df)
        summary[name]["label_counts"] = df["label"].value_counts().to_dict()
        summary[name]["mean_words"] = round(float(df["n_words"].mean()), 2)

    with open(DATA_PROCESSED / "preprocessing_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"\nSaved processed files to {DATA_PROCESSED}")


if __name__ == "__main__":
    main()
