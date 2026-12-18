"""
Fine-tune a pre-trained transformer for 3-class Kiswahili tweet sentiment.

Default base model: Davlan/afro-xlmr-base (AfroXLMR). Run the same script with
--model_name xlm-roberta-base to get the "general multilingual model" comparison.

Key choices
-----------
- Class-weighted cross-entropy loss, because "negative" is only ~11% of training tweets.
- Model selection on the dev set by macro-F1 with early stopping (patience 2 epochs).
- Final, untouched evaluation on the test set.

Usage (GPU recommended, e.g. Google Colab T4, ~5-8 minutes per model):
    python src/train.py
    python src/train.py --model_name xlm-roberta-base --run_name xlmr_base
    python src/train.py --push_to_hub --hub_model_id <your-hf-username>/afroxlmr-swahili-sentiment
"""
import argparse
import json
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from config import DATA_PROCESSED, DEFAULT_MODEL, FIGURES, ID2LABEL, LABEL2ID, LABELS, MODELS, RESULTS, SEED
from metrics import compute_metrics, save_evaluation


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default=DEFAULT_MODEL, help="Hugging Face model id or local path")
    p.add_argument("--run_name", default="afroxlmr_base", help="Name used for result/model folders")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--no_class_weights", action="store_true", help="Use plain (unweighted) cross-entropy")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--push_to_hub", action="store_true")
    p.add_argument("--hub_model_id", default=None)
    return p.parse_args()


class TweetDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.enc = tokenizer(list(texts), truncation=True, max_length=max_length)
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


class WeightedTrainer(Trainer):
    """Trainer that applies class weights in the cross-entropy loss."""

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        weight = self.class_weights.to(outputs.logits.device) if self.class_weights is not None else None
        loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=weight)
        return (loss, outputs) if return_outputs else loss


def hf_metrics(eval_pred):
    logits, labels = eval_pred
    return compute_metrics(labels, np.argmax(logits, axis=-1))


def plot_training_curves(log_history, run_name):
    train = [(h["epoch"], h["loss"]) for h in log_history if "loss" in h and "eval_loss" not in h]
    evals = [h for h in log_history if "eval_loss" in h]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    if train:
        ax1.plot(*zip(*train), label="train loss", alpha=0.7)
    ax1.plot([h["epoch"] for h in evals], [h["eval_loss"] for h in evals], "o-", label="dev loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.set_title("Loss")
    for key, name in (("eval_f1_macro", "dev macro-F1"), ("eval_f1_weighted", "dev weighted-F1"), ("eval_accuracy", "dev accuracy")):
        ax2.plot([h["epoch"] for h in evals], [h[key] for h in evals], "o-", label=name)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0, 1)
    ax2.legend()
    ax2.set_title("Dev-set metrics")
    fig.suptitle(f"Training curves - {run_name}")
    fig.tight_layout()
    fig.savefig(FIGURES / f"training_curves_{run_name}.png", dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    set_seed(args.seed)

    train = pd.read_csv(DATA_PROCESSED / "train.csv")
    dev = pd.read_csv(DATA_PROCESSED / "dev.csv")
    test = pd.read_csv(DATA_PROCESSED / "test.csv")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )

    train_ds = TweetDataset(train["text"], train["label_id"], tokenizer, args.max_length)
    dev_ds = TweetDataset(dev["text"], dev["label_id"], tokenizer, args.max_length)
    test_ds = TweetDataset(test["text"], test["label_id"], tokenizer, args.max_length)

    class_weights = None
    if not args.no_class_weights:
        w = compute_class_weight("balanced", classes=np.arange(len(LABELS)), y=train["label_id"])
        class_weights = torch.tensor(w, dtype=torch.float)
        print("Class weights:", dict(zip(LABELS, np.round(w, 3))))

    ckpt_dir = MODELS / f"checkpoints_{args.run_name}"
    steps_per_epoch = int(np.ceil(len(train_ds) / args.batch_size))
    warmup_steps = int(args.warmup_ratio * steps_per_epoch * args.epochs)
    training_args = TrainingArguments(
        output_dir=str(ckpt_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64,
        weight_decay=args.weight_decay,
        warmup_steps=warmup_steps,  # computed from warmup_ratio (works on transformers 4.x and 5.x)
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=20,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=1,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=args.seed,
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        processing_class=tokenizer,
        compute_metrics=hf_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        class_weights=class_weights,
    )
    train_output = trainer.train()

    # ---- Evaluation ----
    dev_metrics = trainer.evaluate(dev_ds)
    pred = trainer.predict(test_ds)
    y_pred = np.argmax(pred.predictions, axis=-1)
    out_dir = RESULTS / args.run_name
    metrics = save_evaluation(
        args.run_name, test["label_id"], y_pred, out_dir, FIGURES,
        extra={
            "base_model": args.model_name,
            "dev_f1_macro": round(float(dev_metrics["eval_f1_macro"]), 4),
            "best_epoch": next((h["epoch"] for h in trainer.state.log_history
                                if h.get("eval_f1_macro") == trainer.state.best_metric), None),
            "train_runtime_sec": round(train_output.metrics["train_runtime"], 1),
            "hyperparameters": {k: v for k, v in vars(args).items() if k not in ("push_to_hub", "hub_model_id")},
        },
    )
    probs = torch.softmax(torch.tensor(pred.predictions), dim=-1).numpy()
    preds_df = pd.DataFrame({"text": test["text"], "label": test["label"],
                             "pred": [ID2LABEL[i] for i in y_pred], "confidence": probs.max(axis=1).round(4)})
    preds_df.to_csv(out_dir / "test_predictions.csv", index=False)
    preds_df[preds_df["label"] != preds_df["pred"]].to_csv(out_dir / "errors.csv", index=False)
    with open(out_dir / "log_history.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    plot_training_curves(trainer.state.log_history, args.run_name)

    # ---- Save the fine-tuned model (best checkpoint) ----
    final_dir = MODELS / args.run_name
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    print(f"\nSaved fine-tuned model to {final_dir}")
    print(json.dumps({k: v for k, v in metrics.items() if k != "hyperparameters"}, indent=2))

    if args.push_to_hub:
        if not args.hub_model_id:
            raise SystemExit("--hub_model_id is required with --push_to_hub")
        model.push_to_hub(args.hub_model_id)
        tokenizer.push_to_hub(args.hub_model_id)
        print(f"Pushed to https://huggingface.co/{args.hub_model_id}")


if __name__ == "__main__":
    main()
