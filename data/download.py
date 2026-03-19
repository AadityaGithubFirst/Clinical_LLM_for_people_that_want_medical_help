"""
Download and cache the PubMedQA dataset from HuggingFace Hub.
Saves splits to data/raw/ as JSON for reproducibility.
"""

import json
import os
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm


LABEL_MAP = {"yes": 0, "no": 1, "maybe": 2}
RAW_DIR = Path(__file__).parent / "raw"


def download_pubmedqa(split: str = "train") -> list[dict]:
    """Load PubMedQA labeled split and flatten to list of records."""
    dataset = load_dataset("bigbio/pubmed_qa", "pubmed_qa_labeled_fold0_source", trust_remote_code=True)
    records = []
    for item in tqdm(dataset[split], desc=f"Processing {split}"):
        context = " ".join(item["context"]["contexts"])
        records.append({
            "question": item["question"],
            "context": context,
            "label": LABEL_MAP[item["final_decision"]],
            "label_str": item["final_decision"],
            "pubmed_id": item["pubid"],
        })
    return records


def save_split(records: list[dict], split: str) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / f"{split}.json"
    with open(out_path, "w") as f:
        json.dump(records, f, indent=2)
    print(f"Saved {len(records)} records → {out_path}")


def main():
    for split in ["train", "validation", "test"]:
        records = download_pubmedqa(split)
        save_split(records, split)
    print("\nAll splits downloaded successfully.")


if __name__ == "__main__":
    main()
