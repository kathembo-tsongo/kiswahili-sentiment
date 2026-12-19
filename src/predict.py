"""
Load the saved fine-tuned model and classify new Kiswahili text.

Usage:
    python src/predict.py --text "Huduma ya benki hii ni mbaya sana"
    python src/predict.py --model_dir models/afroxlmr_base_noweights --file my_tweets.txt
    python src/predict.py --model_dir kathembo-tsongo/afroxlmr-swahili-sentiment --text "Asante sana"

By default the best local model (models/afroxlmr_base_noweights) is used, or the Hugging Face Hub copy if
it has not been trained locally.
"""
import argparse

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import BEST_RUN, HF_MODEL_ID, MODELS
from preprocess import clean_text


def default_model() -> str:
    """Use the locally trained best model if present, otherwise download it from the Hugging Face Hub."""
    local = MODELS / BEST_RUN
    return str(local) if (local / "config.json").exists() else HF_MODEL_ID


class SentimentClassifier:
    def __init__(self, model_dir: str | None = None):
        model_dir = model_dir or default_model()
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.id2label = self.model.config.id2label

    @torch.no_grad()
    def predict(self, texts: list[str]) -> list[dict]:
        cleaned = [clean_text(t) for t in texts]
        enc = self.tokenizer(cleaned, truncation=True, max_length=128, padding=True, return_tensors="pt").to(self.device)
        probs = torch.softmax(self.model(**enc).logits, dim=-1).cpu()
        results = []
        for text, p in zip(texts, probs):
            scores = {self.id2label[i]: round(float(v), 4) for i, v in enumerate(p)}
            results.append({"text": text, "label": max(scores, key=scores.get), "scores": scores})
        return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default=None, help="Local folder or Hugging Face model id")
    ap.add_argument("--text", nargs="*", help="One or more texts to classify")
    ap.add_argument("--file", help="Text file with one message per line")
    args = ap.parse_args()

    texts = list(args.text or [])
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            texts += [line.strip() for line in f if line.strip()]
    if not texts:
        texts = ["Asante sana kwa huduma nzuri", "Umeme umekatika tena leo, hii ni aibu kubwa",
                 "Mkutano utafanyika kesho saa tatu asubuhi"]

    clf = SentimentClassifier(args.model_dir)
    for r in clf.predict(texts):
        print(f"[{r['label']:>8}] {r['text']}   {r['scores']}")


if __name__ == "__main__":
    main()
