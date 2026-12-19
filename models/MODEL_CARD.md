---
language:
- sw
license: cc-by-4.0
library_name: transformers
pipeline_tag: text-classification
base_model: Davlan/afro-xlmr-base
tags:
- sentiment-analysis
- swahili
- kiswahili
- afrisenti
- african-languages
metrics:
- f1
- accuracy
model-index:
- name: afroxlmr-swahili-sentiment
  results:
  - task:
      type: text-classification
      name: Sentiment analysis
    dataset:
      name: AfriSenti (Swahili)
      type: afrisenti
      split: test
    metrics:
    - type: f1
      name: Weighted F1
      value: 0.6117
    - type: f1
      name: Macro F1
      value: 0.5655
    - type: accuracy
      value: 0.6163
---

# Hisia: Kiswahili sentiment classifier (AfroXLMR-base)

Classifies Kiswahili social-media text as **negative**, **neutral** or **positive**.
It is [AfroXLMR-base](https://huggingface.co/Davlan/afro-xlmr-base) fine-tuned on the Swahili subset of
[AfriSenti](https://github.com/afrisenti-semeval/afrisent-semeval-2023) (SemEval-2023 Task 12).

Built for the NLP Mini Project 2026 at Strathmore University by Kathembo Tsongo Dieudonne.
Code: [github.com/kathembo-tsongo/kiswahili-sentiment](https://github.com/kathembo-tsongo/kiswahili-sentiment)

## How to use

```python
from transformers import pipeline

clf = pipeline("text-classification", model="kathembo-tsongo/afroxlmr-swahili-sentiment")
clf(["Asante sana kwa huduma nzuri", "Umeme umekatika tena leo, hii ni aibu kubwa"])
```

For best results, clean the text the same way as during training (remove URLs and mentions); see
`src/preprocess.py` in the repository.

## Training data

AfriSenti Swahili tweets (CC BY 4.0), official splits, after removing duplicates and train/test overlap:
1,797 train, 453 dev, 748 test tweets. Labels are imbalanced: about 59% neutral, 30% positive, 11% negative.

## Training procedure

Full fine-tuning with a 3-class classification head and plain cross-entropy loss. AdamW, learning rate 2e-5,
10% linear warm-up, batch size 16, fp16, maximum 6 epochs with early stopping (patience 2) on dev macro-F1,
seed 42. Best epoch: 5. Trained on a Google Colab T4 GPU in about 12 minutes.

## Evaluation (AfriSenti Swahili test set, 748 tweets)

| Model | Accuracy | Weighted F1 | Macro F1 | F1 negative | F1 neutral | F1 positive |
|---|---|---|---|---|---|---|
| Majority class | 0.594 | 0.442 | 0.248 | 0.000 | 0.745 | 0.000 |
| TF-IDF + Logistic Regression | 0.575 | 0.568 | 0.475 | 0.295 | 0.673 | 0.458 |
| XLM-R base, class-weighted loss | 0.541 | 0.549 | 0.519 | 0.469 | 0.589 | 0.497 |
| AfroXLMR base, class-weighted loss | 0.519 | 0.522 | 0.511 | 0.486 | 0.532 | 0.517 |
| XLM-R base, plain loss | 0.592 | 0.442 | 0.248 | 0.000 | 0.745 | 0.000 |
| **This model** (AfroXLMR base, plain loss) | **0.616** | **0.612** | **0.566** | **0.534** | 0.702 | 0.461 |

## Limitations

- Trained on tweets; performance on SMS, long documents or Sheng-heavy Kenyan text has not been measured.
- Neutral news about negative events (crime, accidents, hardship) is often predicted as negative.
- Sarcasm and mixed sentiment remain hard.
- Results come from a single training run (one seed) on a small dataset; expect variation of a few points.

## Citation

- Alabi et al. (2022). Adapting Pre-trained Language Models to African Languages via Multilingual Adaptive Fine-Tuning. COLING 2022.
- Muhammad et al. (2023). AfriSenti: A Twitter Sentiment Analysis Benchmark for African Languages. EMNLP 2023.
