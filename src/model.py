"""
Model definition — wraps a HuggingFace sequence classification model
with a simple factory function and optional checkpoint loading.
"""

from pathlib import Path

from transformers import AutoModelForSequenceClassification, AutoTokenizer


LABEL2ID = {"yes": 0, "no": 1, "maybe": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def load_model(
    model_name: str,
    num_labels: int = 3,
    checkpoint_dir: str | None = None,
):
    """
    Load a sequence classification model.

    Args:
        model_name:      HuggingFace model hub ID (used when no checkpoint).
        num_labels:      Number of output classes.
        checkpoint_dir:  Path to a saved checkpoint; overrides model_name if set.

    Returns:
        model, tokenizer
    """
    source = checkpoint_dir if checkpoint_dir else model_name

    model = AutoModelForSequenceClassification.from_pretrained(
        source,
        num_labels=num_labels,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(source)
    return model, tokenizer


def save_model(model, tokenizer, output_dir: str) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model saved → {output_dir}")
