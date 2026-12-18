"""
Classical baselines to compare the fine-tuned transformer against.

1. Majority class   - always predicts the most frequent training label ("neutral")
2. TF-IDF + Logistic Regression - word (1-2 gram) + character (2-5 gram) TF-IDF features,
   class-balanced weights; the regularisation strength C is tuned on the dev set.

Usage:  python src/baseline.py      (runs on CPU in under a minute)
"""
import json

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from config import DATA_PROCESSED, FIGURES, MODELS, RESULTS, SEED
from metrics import save_evaluation


def main() -> None:
    train = pd.read_csv(DATA_PROCESSED / "train.csv")
    dev = pd.read_csv(DATA_PROCESSED / "dev.csv")
    test = pd.read_csv(DATA_PROCESSED / "test.csv")

    # ---- 1. Majority-class baseline ----
    majority = int(train["label_id"].mode()[0])
    save_evaluation("majority_class", test["label_id"], np.full(len(test), majority),
                    RESULTS / "majority_class", FIGURES)

    # ---- 2. TF-IDF + Logistic Regression ----
    word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    X_train = hstack([word_vec.fit_transform(train["text_lower"]), char_vec.fit_transform(train["text_lower"])]).tocsr()
    X_dev = hstack([word_vec.transform(dev["text_lower"]), char_vec.transform(dev["text_lower"])]).tocsr()
    X_test = hstack([word_vec.transform(test["text_lower"]), char_vec.transform(test["text_lower"])]).tocsr()

    search = {}
    for C in (0.1, 0.3, 1, 3, 10, 30):
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=SEED)
        clf.fit(X_train, train["label_id"])
        search[C] = f1_score(dev["label_id"], clf.predict(X_dev), average="macro")
    best_C = max(search, key=search.get)
    print("Dev macro-F1 by C:", {k: round(v, 4) for k, v in search.items()}, "-> best C =", best_C)

    clf = LogisticRegression(C=best_C, class_weight="balanced", max_iter=3000, random_state=SEED)
    clf.fit(X_train, train["label_id"])
    dev_f1 = f1_score(dev["label_id"], clf.predict(X_dev), average="macro")
    y_pred = clf.predict(X_test)

    out_dir = RESULTS / "tfidf_logreg"
    save_evaluation("tfidf_logreg", test["label_id"], y_pred, out_dir, FIGURES,
                    extra={"best_C": best_C, "dev_f1_macro": round(float(dev_f1), 4)})
    with open(out_dir / "c_search.json", "w") as f:
        json.dump({str(k): round(v, 4) for k, v in search.items()}, f, indent=2)
    pd.DataFrame({"text": test["text"], "label": test["label"], "pred_id": y_pred}).to_csv(
        out_dir / "test_predictions.csv", index=False)

    joblib.dump({"word_vec": word_vec, "char_vec": char_vec, "clf": clf}, MODELS / "tfidf_logreg.joblib")
    print(f"Saved baseline model to {MODELS / 'tfidf_logreg.joblib'}")


if __name__ == "__main__":
    main()
