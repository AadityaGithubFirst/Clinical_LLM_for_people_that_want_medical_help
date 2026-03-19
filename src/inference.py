"""
Run inference with the fine-tuned model on a custom clinical question.

Usage:
    python src/inference.py \
        --question "Does metformin reduce HbA1c in type 2 diabetics?" \
        --context "A 60-year-old patient with T2DM was prescribed metformin 500mg twice daily..."

    # Interactive mode (no args):
    python src/inference.py
"""

import argparse
import textwrap

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


DEFAULT_MODEL = "models/checkpoint-best"
LABEL_MAP = {0: "yes", 1: "no", 2: "maybe"}


def load_model(model_dir: str):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    return model, tokenizer


def predict(question: str, context: str, model, tokenizer, max_length: int = 512):
    inputs = tokenizer(
        question,
        context,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).squeeze().tolist()

    ranked = sorted(
        [(LABEL_MAP[i], round(p * 100, 1)) for i, p in enumerate(probs)],
        key=lambda x: x[1], reverse=True,
    )
    return ranked[0][0], ranked  # best label + full distribution


def pretty_print(question, context, label, distribution):
    print("\n" + "═" * 60)
    print(f"  Question : {textwrap.shorten(question, 55)}")
    print(f"  Context  : {textwrap.shorten(context, 55)}")
    print("─" * 60)
    print(f"  Answer   : {label.upper()}")
    print("  Confidence distribution:")
    for lbl, pct in distribution:
        bar = "█" * int(pct / 5)
        print(f"    {lbl:<6} {bar:<20} {pct}%")
    print("═" * 60 + "\n")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--question", type=str, default=None)
    parser.add_argument("--context", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    model, tokenizer = load_model(args.model_dir)

    if args.question and args.context:
        label, dist = predict(args.question, args.context, model, tokenizer)
        pretty_print(args.question, args.context, label, dist)
    else:
        # Interactive mode
        print("Clinical Notes QA — Interactive Mode  (Ctrl+C to quit)\n")
        while True:
            question = input("Question: ").strip()
            context  = input("Context : ").strip()
            if not question or not context:
                print("Please enter both a question and context.\n")
                continue
            label, dist = predict(question, context, model, tokenizer)
            pretty_print(question, context, label, dist)


if __name__ == "__main__":
    main()
