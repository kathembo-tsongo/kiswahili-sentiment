# Hisia: Kiswahili Sentiment Analysis with a Fine-tuned AfroXLMR

**NLP Mini Project 2026 - Strathmore University**

Hisia (Kiswahili for "feelings") classifies Kiswahili social-media text as **negative**, **neutral** or
**positive**. It fine-tunes the African-language model **AfroXLMR-base** on the **AfriSenti Swahili**
tweet dataset, and compares it with a general multilingual model (XLM-R base) and classical baselines.

**Practical use:** organisations that serve Swahili-speaking customers (utilities, banks, telcos, county
governments, MSMEs) can monitor Kiswahili feedback automatically and prioritise complaints, instead of
relying on English-only sentiment tools.

| | |
|---|---|
| Language | Kiswahili (Swahili) |
| Task | 3-class sentiment classification of tweets |
| Dataset | AfriSenti - Swahili (3,011 labelled tweets, CC BY 4.0) |
| Base model | [`Davlan/afro-xlmr-base`](https://huggingface.co/Davlan/afro-xlmr-base) |
| Fine-tuned model | `https://huggingface.co/<your-hf-username>/afroxlmr-swahili-sentiment` |
| Metrics | Weighted F1 (official AfriSenti metric), macro F1, accuracy, per-class F1 |

---

## Project structure

```
kiswahili-sentiment/
├── app.py                         # Gradio demo app (single message + batch feedback analysis)
├── requirements.txt               # Python dependencies
├── data/
│   ├── raw/                       # Original AfriSenti Swahili train/dev/test .tsv files + source notes
│   └── processed/                 # Cleaned CSVs + preprocessing_summary.json
├── notebooks/
│   └── Kiswahili_Sentiment_AfroXLMR_Colab.ipynb   # Runs the full pipeline on Google Colab
├── src/
│   ├── config.py                  # Paths, labels, default base model, seed
│   ├── preprocess.py              # Data cleaning and preparation
│   ├── eda.py                     # Dataset statistics and figures
│   ├── baseline.py                # Majority-class and TF-IDF + Logistic Regression baselines
│   ├── train.py                   # Transformer fine-tuning (AfroXLMR / XLM-R)
│   ├── metrics.py                 # Shared metrics, reports, confusion matrices
│   ├── compare_results.py         # Comparison table and charts across all models
│   └── predict.py                 # Load the saved model and classify new text
├── models/                        # Saved models (transformer weights are on the Hugging Face Hub)
└── results/
    ├── <run_name>/                # metrics.json, classification_report.txt, predictions, errors
    ├── model_comparison.csv/.md   # All models side by side
    └── figures/                   # All plots used in the paper and slides
```

## Installation

Python 3.10+ is required. A GPU is strongly recommended for fine-tuning (free Google Colab T4 works).

```bash
git clone https://github.com/<your-username>/kiswahili-sentiment.git
cd kiswahili-sentiment
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to run

Run the scripts in order from the project root:

```bash
python src/preprocess.py           # 1. clean data      -> data/processed/
python src/eda.py                  # 2. dataset figures -> results/figures/
python src/baseline.py             # 3. baselines       -> results/majority_class, results/tfidf_logreg
python src/train.py                # 4. fine-tune AfroXLMR -> models/afroxlmr_base, results/afroxlmr_base
python src/train.py --model_name xlm-roberta-base --run_name xlmr_base   # 5. comparison model
python src/compare_results.py      # 6. comparison table and charts
python src/predict.py --text "Huduma ya benki hii ni mbaya sana"         # 7. inference
python app.py                      # 8. demo app (add --share for a public link)
```

**Easiest option:** open `notebooks/Kiswahili_Sentiment_AfroXLMR_Colab.ipynb` in Google Colab,
select a T4 GPU and run all cells.

### Useful training options

| Flag | Default | Meaning |
|---|---|---|
| `--model_name` | `Davlan/afro-xlmr-base` | Any Hugging Face model id or local path |
| `--run_name` | `afroxlmr_base` | Folder name for the model and results |
| `--epochs` | 6 | Maximum epochs (early stopping, patience 2) |
| `--lr` | 2e-5 | Learning rate |
| `--batch_size` | 16 | Training batch size |
| `--max_length` | 128 | Maximum tokens per tweet |
| `--no_class_weights` | off | Train with plain cross-entropy (ablation) |
| `--push_to_hub --hub_model_id <id>` | off | Upload the fine-tuned model to Hugging Face |

## Method summary

1. **Data preparation:** remove URLs, mentions and HTML residue (`gtgt`, `amp`); shorten character
   elongations (`kweupeeeee` -> `kweupee`); normalise whitespace; drop 8 duplicate training tweets and
   5 training tweets that also appear in dev/test (leakage).
2. **Baselines:** majority class; TF-IDF (word 1-2 grams + character 2-5 grams) with class-balanced
   Logistic Regression, C tuned on the dev set.
3. **Fine-tuning:** AfroXLMR-base with a 3-class classification head, class-weighted cross-entropy
   (negative tweets are only ~11% of the data), AdamW, lr 2e-5, linear warm-up (10%), up to 6 epochs,
   best epoch chosen by dev macro-F1.
4. **Evaluation:** on the held-out AfriSenti test set (748 tweets), never used for training or model selection.

## Results (test set, 748 tweets)

| Model | Accuracy | Weighted F1 | Macro F1 | F1 neg | F1 neu | F1 pos |
|---|---|---|---|---|---|---|
| Majority class | 0.5936 | 0.4422 | 0.2483 | 0.0000 | 0.7450 | 0.0000 |
| TF-IDF + LogReg | 0.5749 | 0.5679 | 0.4751 | 0.2946 | 0.6725 | 0.4581 |
| XLM-R base (fine-tuned) | *run `train.py`* | | | | | |
| AfroXLMR base (fine-tuned) | *run `train.py`* | | | | | |

The full table is regenerated in `results/model_comparison.md` by `src/compare_results.py`.

## Using the fine-tuned model

```python
from transformers import pipeline
clf = pipeline("text-classification", model="models/afroxlmr_base")   # or the Hugging Face Hub id
clf(["Asante sana kwa huduma nzuri", "Umeme umekatika tena leo"])
```

## Data source and citation

AfriSenti (SemEval-2023 Task 12), Swahili subset, CC BY 4.0:
https://github.com/afrisenti-semeval/afrisent-semeval-2023

- Muhammad, S. H., et al. (2023). *AfriSenti: A Twitter Sentiment Analysis Benchmark for African Languages.* EMNLP 2023.
- Muhammad, S. H., et al. (2023). *SemEval-2023 Task 12: Sentiment Analysis for African Languages (AfriSenti-SemEval).* SemEval 2023.
- Alabi, J. O., Adelani, D. I., Mosbach, M., & Klakow, D. (2022). *Adapting Pre-trained Language Models to African Languages via Multilingual Adaptive Fine-Tuning.* COLING 2022.

## Team

- Kathembo Tsongo Dieudonne - MSIT, Strathmore University
- *(add group members)*
