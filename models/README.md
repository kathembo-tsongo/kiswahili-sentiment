# Trained models

| File / folder | What it is |
|---|---|
| `tfidf_logreg.joblib` | TF-IDF + Logistic Regression baseline (small, kept in the repo) |
| `afroxlmr_base/` | Fine-tuned AfroXLMR-base model, created by `python src/train.py`. About 1.1 GB, so it is **not** stored on GitHub. |

**Download the fine-tuned model:** https://huggingface.co/<your-hf-username>/afroxlmr-swahili-sentiment

Load it directly from the Hub:

```python
from transformers import pipeline
clf = pipeline("text-classification", model="<your-hf-username>/afroxlmr-swahili-sentiment")
clf("Asante sana kwa huduma nzuri")
```
