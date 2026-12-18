"""
Load the saved fine-tuned model and classify new Kiswahili text.

Usage:
    python src/predict.py --text "Huduma ya benki hii ni mbaya sana"
    python src/predict.py --model_dir models/afroxlmr_base --file my_tweets.txt
    python src/predict.py --model_dir <hf-username>/afroxlmr-swahili-sentiment --text "Asante sana"
"""
import argparse

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import MODELS
from preprocess import clean_text


class SentimentClassifier:
    def __init__(self, model_dir: str = str(MODELS / "afroxlmr_base")):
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
    ap.add_argument("--model_dir", default=str(MODELS / "afroxlmr_base"))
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
