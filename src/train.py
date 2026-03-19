"""
Fine-tuning entry point.

Usage:
    python src/train.py --config config.yaml
    python src/train.py --config config.yaml --wandb  # enable W&B logging
"""

import argparse
import os
from pathlib import Path

import numpy as np
import yaml
from transformers import (
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from data.preprocess import get_tokenized_datasets
from src.evaluate import compute_metrics
from src.model import load_model, save_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--wandb", action="store_true", help="Enable W&B logging")
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    args = parse_args()
    cfg = load_config(args.config)

    if not args.wandb:
        os.environ["WANDB_DISABLED"] = "true"

    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    paths = cfg["paths"]

    # ── Data ──────────────────────────────────────────────────────────────
    print("Loading & tokenizing dataset...")
    datasets = get_tokenized_datasets(
        model_name=model_cfg["base_model"],
        max_length=model_cfg["max_length"],
    )

    # ── Model ─────────────────────────────────────────────────────────────
    print(f"Loading model: {model_cfg['base_model']}")
    model, tokenizer = load_model(
        model_name=model_cfg["base_model"],
        num_labels=model_cfg["num_labels"],
    )

    # ── Training args ─────────────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=paths["model_dir"],
        num_train_epochs=train_cfg["epochs"],
        per_device_train_batch_size=train_cfg["batch_size"],
        per_device_eval_batch_size=train_cfg["batch_size"],
        learning_rate=train_cfg["learning_rate"],
        warmup_ratio=train_cfg["warmup_ratio"],
        weight_decay=train_cfg["weight_decay"],
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        seed=train_cfg["seed"],
        logging_dir=paths["log_dir"],
        logging_steps=50,
        report_to="wandb" if args.wandb else "none",
    )

    # ── Trainer ───────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(
            early_stopping_patience=train_cfg["early_stopping_patience"]
        )],
    )

    print("Starting training...")
    trainer.train()

    # ── Save best checkpoint ───────────────────────────────────────────────
    best_dir = str(Path(paths["model_dir"]) / "checkpoint-best")
    save_model(model, tokenizer, best_dir)
    print(f"\nTraining complete. Best model saved to {best_dir}")


if __name__ == "__main__":
    main()
