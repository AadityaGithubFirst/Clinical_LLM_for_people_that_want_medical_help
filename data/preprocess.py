"""
Tokenize raw PubMedQA splits and build HuggingFace Dataset objects
ready for the Trainer.
"""

import json
from pathlib import Path
from typing import Optional

from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer


RAW_DIR = Path(__file__).parent / "raw"


def load_raw(split: str) -> list[dict]:
    path = RAW_DIR / f"{split}.json"
    if not path.exists():
        raise FileNotFoundError(f"Run data/download.py first — {path} not found.")
    with open(path) as f:
        return json.load(f)


def build_dataset_dict(splits: list[str] = ["train", "validation", "test"]) -> DatasetDict:
    return DatasetDict({
        split: Dataset.from_list(load_raw(split))
        for split in splits
    })


def tokenize(
    dataset_dict: DatasetDict,
    model_name: str,
    max_length: int = 512,
) -> DatasetDict:
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def _tokenize(batch):
        return tokenizer(
            batch["question"],
            batch["context"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    return dataset_dict.map(
        _tokenize,
        batched=True,
        remove_columns=["question", "context", "label_str", "pubmed_id"],
    ).rename_column("label", "labels")


def get_tokenized_datasets(
    model_name: str,
    max_length: int = 512,
) -> DatasetDict:
    raw = build_dataset_dict()
    return tokenize(raw, model_name, max_length)
