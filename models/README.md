# Trained models

| File / folder | What it is |
|---|---|
| `tfidf_logreg.joblib` | TF-IDF + Logistic Regression baseline (small, kept in the repo) |
| `afroxlmr_base_noweights/` | Final fine-tuned AfroXLMR-base model (plain loss), created by `python src/train.py --run_name afroxlmr_base_noweights --no_class_weights`. About 1.1 GB, so it is **not** stored on GitHub. |

**Download the fine-tuned model:** https://huggingface.co/kathembo-tsongo/afroxlmr-swahili-sentiment

Load it directly from the Hub:

```python
from transformers import pipeline
clf = pipeline("text-classification", model="kathembo-tsongo/afroxlmr-swahili-sentiment")
clf("Asante sana kwa huduma nzuri")
```
