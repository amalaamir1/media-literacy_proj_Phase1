"""Fine-tune a multilingual encoder for FIGNEWS bias, using frozen splits.

Train mode uses only train/validation. Test mode is a separate explicit command.
Run with `python train_contextual_candidate.py --help`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


LABELS = [
    "biased against palestine",
    "biased against israel",
    "biased against both palestine and israel",
    "biased against others",
    "unbiased",
]
ISRAEL = "biased against israel"
DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class TextRows(Dataset):
    def __init__(self, frame: pd.DataFrame, tokenizer, column: str, max_length: int):
        self.frame = frame.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.column = column
        self.max_length = max_length

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        encoded = self.tokenizer(
            str(row[self.column]),
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        result = {key: value.squeeze(0) for key, value in encoded.items()}
        result["labels"] = torch.tensor(LABELS.index(row["consensus_label"]), dtype=torch.long)
        return result


def load_rows(path: Path, split: str, column: str) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    needed = {"post_key", "post_uid", "subtask", "consensus_status", "consensus_label", "split", "source_language", "evidence_tier", column}
    missing = needed - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    frame = frame.loc[
        frame["subtask"].eq("bias")
        & frame["consensus_status"].eq("accepted")
        & frame["evidence_tier"].isin(["bronze_single", "silver_consensus", "gold_iaa"])
        & frame["split"].eq(split)
    ].copy()
    if frame.empty or frame[column].isna().any() or frame[column].astype(str).str.strip().eq("").any():
        raise ValueError(f"Empty split or missing {column} text: {split}")
    if not frame["consensus_label"].isin(LABELS).all() or not frame["post_key"].is_unique:
        raise ValueError(f"Invalid labels or duplicate post keys: {split}")
    return frame.sort_values("post_key").reset_index(drop=True)


def evaluate(model, loader, frame: pd.DataFrame, device: torch.device):
    model.eval()
    truth, predicted, scores = [], [], []
    with torch.inference_mode():
        for batch in loader:
            labels = batch.pop("labels")
            logits = model(**{key: value.to(device) for key, value in batch.items()}).logits
            truth.extend(labels.tolist())
            predicted.extend(logits.argmax(dim=1).cpu().tolist())
            scores.extend(torch.softmax(logits, dim=1).cpu().tolist())
    true_labels = [LABELS[x] for x in truth]
    pred_labels = [LABELS[x] for x in predicted]
    report = classification_report(true_labels, pred_labels, labels=LABELS, output_dict=True, zero_division=0)
    summary = {
        "rows": len(frame),
        "accuracy": accuracy_score(true_labels, pred_labels),
        "macro_f1": f1_score(true_labels, pred_labels, labels=LABELS, average="macro", zero_division=0),
        "israel_precision": report[ISRAEL]["precision"],
        "israel_recall": report[ISRAEL]["recall"],
        "israel_f1": report[ISRAEL]["f1-score"],
        "israel_true_positive": sum(t == ISRAEL and p == ISRAEL for t, p in zip(true_labels, pred_labels)),
        "israel_false_positive": sum(t != ISRAEL and p == ISRAEL for t, p in zip(true_labels, pred_labels)),
        "report": report,
    }
    predictions = frame[["post_key", "post_uid", "source_language"]].copy()
    predictions["true_label"] = true_labels
    predictions["predicted_label"] = pred_labels
    for i, label in enumerate(LABELS):
        predictions[f"p_{label.replace(' ', '_')}"] = [row[i] for row in scores]
    return summary, predictions


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--text-representation", choices=["english_translation", "original"], default="english_translation")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--class-weight-power", type=float, default=0.5)
    parser.add_argument("--max-class-weight", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Tiny train/validation pipeline check; scores are meaningless")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 8:
        raise ValueError("epochs/batch size must be positive; max length must be at least 8")
    if not 0 <= args.class_weight_power <= 1 or args.max_class_weight < 1:
        raise ValueError("Invalid class weight settings")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    column = "english_mt" if args.text_representation == "english_translation" else "text"
    output = args.output_dir
    if args.evaluate_test:
        if args.smoke:
            raise ValueError("Smoke mode cannot evaluate test")
        metadata = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
        if metadata["input_sha256"] != hashlib.sha256(args.input.read_bytes()).hexdigest():
            raise ValueError("Input file differs from the training run")
        if metadata["text_representation"] != args.text_representation or metadata["smoke"]:
            raise ValueError("Representation mismatch or smoke checkpoint")
        tokenizer = AutoTokenizer.from_pretrained(output / "best_model")
        model = AutoModelForSequenceClassification.from_pretrained(output / "best_model").to(device)
        frame = load_rows(args.input, "test", column)
        loader = DataLoader(TextRows(frame, tokenizer, column, metadata["max_length"]), batch_size=args.batch_size)
        metrics, predictions = evaluate(model, loader, frame, device)
        (output / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        predictions.to_csv(output / "test_predictions.csv", index=False)
        print(json.dumps({key: value for key, value in metrics.items() if key != "report"}), flush=True)
        return

    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    train = load_rows(args.input, "train", column)
    validation = load_rows(args.input, "validation", column)
    if set(train.post_key) & set(validation.post_key) or set(train.post_uid) & set(validation.post_uid):
        raise ValueError("Train/validation post overlap")
    if args.smoke:
        train = train.groupby("consensus_label", group_keys=False).head(2).reset_index(drop=True)
        validation = validation.groupby("consensus_label", group_keys=False).head(2).reset_index(drop=True)
    config = {
        "model": args.model,
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "text_representation": args.text_representation,
        "max_length": args.max_length,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "class_weight_power": args.class_weight_power,
        "max_class_weight": args.max_class_weight,
        "seed": args.seed,
        "device": str(device),
        "smoke": args.smoke,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "labels": LABELS,
    }
    (output / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(config), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(LABELS)).to(device)
    model.config.id2label = dict(enumerate(LABELS))
    model.config.label2id = {label: index for index, label in enumerate(LABELS)}
    train_loader = DataLoader(TextRows(train, tokenizer, column, args.max_length), batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(TextRows(validation, tokenizer, column, args.max_length), batch_size=args.batch_size)
    counts = train.consensus_label.value_counts()
    weights = np.array([(len(train) / (len(LABELS) * counts[label])) ** args.class_weight_power for label in LABELS])
    weights = np.minimum(weights / weights.min(), args.max_class_weight)
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            labels = batch.pop("labels").to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(**{key: value.to(device) for key, value in batch.items()}).logits
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        metrics, predictions = evaluate(model, valid_loader, validation, device)
        metrics["epoch"] = epoch
        metrics["train_loss"] = float(np.mean(losses))
        history.append(metrics)
        (output / "validation_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(json.dumps({key: value for key, value in metrics.items() if key != "report"}), flush=True)
        if metrics["macro_f1"] > best:
            best = metrics["macro_f1"]
            model.save_pretrained(output / "best_model")
            tokenizer.save_pretrained(output / "best_model")
            predictions.to_csv(output / "validation_predictions.csv", index=False)
            (output / "validation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
