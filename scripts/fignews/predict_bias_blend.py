"""Predict FIGNEWS bias with the validation-selected TF-IDF/MiniLM blend.

This command never reads reference labels or calculates test metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


LABELS = (
    "biased against palestine",
    "biased against israel",
    "biased against both palestine and israel",
    "biased against others",
    "unbiased",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_input(path: Path, split: str | None, accepted_only: bool = False) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        frame = pd.read_csv(path, dtype={"post_key": str})
    else:
        raise ValueError("Input must be .parquet or .csv")
    if "subtask" in frame:
        frame = frame.loc[frame["subtask"].eq("bias")]
    if split is not None:
        if "split" not in frame:
            raise ValueError("--split requires a split column")
        frame = frame.loc[frame["split"].eq(split)]
    elif "split" in frame and frame["split"].eq("test").any():
        raise ValueError("Input contains held-out test rows; select a split explicitly")
    if accepted_only:
        required_review = {"consensus_status", "evidence_tier", "consensus_label"}
        if not required_review.issubset(frame.columns):
            raise ValueError("--accepted-only requires consensus columns")
        frame = frame.loc[
            frame["consensus_status"].eq("accepted")
            & frame["evidence_tier"].isin(("bronze_single", "silver_consensus", "gold_iaa"))
            & frame["consensus_label"].isin(LABELS)
        ]
    missing = {"post_key", "english_mt"} - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame.empty or frame.post_key.isna().any() or not frame.post_key.is_unique:
        raise ValueError("Input must have unique, non-null post keys")
    if frame.english_mt.isna().any() or frame.english_mt.astype(str).str.strip().eq("").any():
        raise ValueError("Input contains missing English translations")
    return frame.sort_values("post_key").reset_index(drop=True)


def validate_runs(baseline_dir: Path, contextual_dir: Path) -> dict:
    baseline = json.loads((baseline_dir / "run_config.json").read_text(encoding="utf-8"))
    contextual = json.loads((contextual_dir / "run_config.json").read_text(encoding="utf-8"))
    for name, config in (("baseline", baseline), ("contextual", contextual)):
        if config.get("text_representation") != "english_translation":
            raise ValueError(f"{name} was not trained on english_translation")
        if set(config.get("labels", [])) != set(LABELS):
            raise ValueError(f"{name} has incompatible class labels")
    if baseline.get("task") != "bias" or contextual.get("smoke"):
        raise ValueError("Expected a bias baseline and a full contextual run")
    if baseline.get("input_sha256") != contextual.get("input_sha256"):
        raise ValueError("Model artifacts were trained from different FIGNEWS inputs")
    if not (contextual_dir / "best_model").is_dir():
        raise ValueError("Contextual best_model checkpoint is missing")
    return {"baseline": baseline, "contextual": contextual}


def baseline_probabilities(model, texts: pd.Series) -> np.ndarray:
    classes = [str(label) for label in model.classes_]
    if set(classes) != set(LABELS) or len(classes) != len(LABELS):
        raise ValueError(f"Baseline model class mismatch: {classes}")
    probabilities = np.asarray(model.predict_proba(texts), dtype=float)
    return probabilities[:, [classes.index(label) for label in LABELS]]


def contextual_probabilities(
    model_dir: Path, texts: pd.Series, max_length: int, batch_size: int
) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    class_ids = {str(label): int(index) for index, label in model.config.id2label.items()}
    if set(class_ids) != set(LABELS) or len(class_ids) != len(LABELS):
        raise ValueError(f"Contextual model class mismatch: {class_ids}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts.iloc[start : start + batch_size].tolist(),
                max_length=max_length,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )
            logits = model(**{key: value.to(device) for key, value in batch.items()}).logits
            chunks.append(torch.softmax(logits, dim=1).cpu().numpy())
    probabilities = np.concatenate(chunks)
    return probabilities[:, [class_ids[label] for label in LABELS]]


def blend_probabilities(
    baseline: np.ndarray, contextual: np.ndarray, contextual_weight: float
) -> np.ndarray:
    if not 0.0 <= contextual_weight <= 1.0:
        raise ValueError("Contextual weight must be between 0 and 1")
    if baseline.shape != contextual.shape or baseline.ndim != 2 or baseline.shape[1] != len(LABELS):
        raise ValueError("Model probability matrices have incompatible shapes")
    if not np.isfinite(baseline).all() or not np.isfinite(contextual).all():
        raise ValueError("Model probabilities contain non-finite values")
    if not np.allclose(baseline.sum(axis=1), 1, atol=1e-4):
        raise ValueError("Baseline probabilities do not sum to one")
    if not np.allclose(contextual.sum(axis=1), 1, atol=1e-4):
        raise ValueError("Contextual probabilities do not sum to one")
    return (1.0 - contextual_weight) * baseline + contextual_weight * contextual


def predict_frame(
    frame: pd.DataFrame,
    baseline_model,
    contextual_dir: Path,
    *,
    contextual_weight: float,
    max_length: int,
    batch_size: int,
) -> pd.DataFrame:
    texts = frame["english_mt"].astype(str).str.strip()
    baseline = baseline_probabilities(baseline_model, texts)
    contextual = contextual_probabilities(
        contextual_dir / "best_model", texts, max_length, batch_size
    )
    blended = blend_probabilities(baseline, contextual, contextual_weight)
    indices = blended.argmax(axis=1)
    columns = [name for name in ("post_key", "post_uid", "source_language", "split") if name in frame]
    result = frame[columns].copy()
    result["predicted_label"] = np.asarray(LABELS)[indices]
    result["predicted_probability"] = blended[np.arange(len(frame)), indices]
    for index, label in enumerate(LABELS):
        result[f"probability__{label.replace(' ', '_')}"] = blended[:, index]
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--contextual-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"))
    parser.add_argument("--accepted-only", action="store_true")
    parser.add_argument("--contextual-weight", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    if not 0.0 <= args.contextual_weight <= 1.0:
        raise ValueError("Contextual weight must be between 0 and 1")
    metadata_path = args.output.with_suffix(".json")
    if not args.overwrite and (args.output.exists() or metadata_path.exists()):
        raise FileExistsError(f"Output or metadata already exists: {args.output}")
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Input and output must be different files")
    configs = validate_runs(args.baseline_dir, args.contextual_dir)
    frame = load_input(args.input, args.split, args.accepted_only)
    repo_src = Path(__file__).resolve().parents[2] / "src"
    if str(repo_src) not in sys.path:
        sys.path.insert(0, str(repo_src))
    baseline_model = joblib.load(args.baseline_dir / "model.joblib")
    result = predict_frame(
        frame,
        baseline_model,
        args.contextual_dir,
        contextual_weight=args.contextual_weight,
        max_length=int(configs["contextual"]["max_length"]),
        batch_size=args.batch_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    metadata = {
        "input": str(args.input),
        "input_sha256": sha256(args.input),
        "split": args.split,
        "accepted_only": args.accepted_only,
        "rows": len(result),
        "labels": LABELS,
        "baseline_dir": str(args.baseline_dir),
        "contextual_dir": str(args.contextual_dir),
        "baseline_weight": 1.0 - args.contextual_weight,
        "contextual_weight": args.contextual_weight,
        "training_input_sha256": configs["contextual"]["input_sha256"],
        "text_representation": "english_translation",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "rows": len(result), "metadata": str(metadata_path)}))


if __name__ == "__main__":
    main()
