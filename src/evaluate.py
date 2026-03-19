"""
Evaluation utilities — compute_metrics for the Trainer + standalone
evaluation script that prints a full classification report and plots
a confusion matrix.

Usage (standalone):
    python src/evaluate.py --model_dir models/checkpoint-best
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import pipeline

from data.preprocess import load_raw


LABEL_NAMES = ["yes", "no", "maybe"]


# ── Used by HuggingFace Trainer ────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="macro"),
    }


# ── Standalone evaluation ──────────────────────────────────────────────────
def evaluate_checkpoint(model_dir: str, split: str = "test"):
    print(f"Loading model from {model_dir}...")
    classifier = pipeline(
        "text-classification",
        model=model_dir,
        tokenizer=model_dir,
        device=-1,          # CPU; set to 0 for GPU
    )

    records = load_raw(split)
    questions = [r["question"] for r in records]
    contexts  = [r["context"][:400] for r in records]   # truncate for pipeline
    true_labels = [r["label"] for r in records]

    print(f"Running inference on {len(records)} {split} examples...")
    inputs = [f"{q} [SEP] {c}" for q, c in zip(questions, contexts)]
    outputs = classifier(inputs, truncation=True, max_length=512)
    pred_labels = [int(o["label"].split("_")[-1]) for o in outputs]

    print("\n── Classification Report ──────────────────────────────")
    print(classification_report(true_labels, pred_labels, target_names=LABEL_NAMES))

    # Confusion matrix plot
    cm = confusion_matrix(true_labels, pred_labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {split} split")
    plt.tight_layout()

    out_path = Path(model_dir) / "confusion_matrix.png"
    fig.savefig(out_path, dpi=150)
    print(f"Confusion matrix saved → {out_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_checkpoint(args.model_dir, args.split)
