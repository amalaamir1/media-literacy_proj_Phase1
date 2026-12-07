"""Export blind FIGNEWS validation inputs and evaluate a structured stance verifier.

The verifier must be run without reference labels. Evaluation uses the frozen
validation split only; this script never trains a model or reads test labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

if __package__:
    from .prepare_stance_review import LABELS, load_bias_rows
else:
    from prepare_stance_review import LABELS, load_bias_rows


ISRAEL = "biased against israel"
TARGET_LABEL = {
    "israel": ISRAEL,
    "palestine": "biased against palestine",
    "both": "biased against both palestine and israel",
    "others": "biased against others",
}
VOICES = {"publisher", "attributed", "neutral", "mixed", "unclear"}
TARGETS = set(TARGET_LABEL) | {"none", "unclear"}
STRENGTHS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)


def validation_rows(input_path: Path, manifest_path: Path) -> pd.DataFrame:
    rows = load_bias_rows(input_path, manifest_path)
    rows = rows.loc[rows.split.eq("validation")].sort_values("post_key").reset_index(drop=True)
    if rows.empty:
        raise ValueError("No accepted validation rows")
    return rows


def export_inputs(rows: pd.DataFrame, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows[["post_key", "source_language", "text", "english_mt"]].to_csv(
        output, index=False, encoding="utf-8-sig"
    )
    print(json.dumps({"output": str(output), "rows": len(rows), "contains_reference_labels": False}))


def load_predictions(path: Path, rows: pd.DataFrame) -> pd.DataFrame:
    pred = pd.read_csv(path, dtype={"post_key": str})
    columns = [f"probability__{label.replace(' ', '_')}" for label in LABELS]
    missing = {"post_key", "predicted_label"}.union(columns) - set(pred.columns)
    if missing:
        raise ValueError(f"Blend predictions lack columns: {sorted(missing)}")
    if pred.post_key.isna().any() or not pred.post_key.is_unique:
        raise ValueError("Blend predictions need unique non-null post keys")
    if set(pred.post_key) != set(rows.post_key):
        raise ValueError("Blend predictions must cover all and only accepted validation rows")
    pred = rows[["post_key", "consensus_label", "text", "english_mt"]].merge(
        pred[["post_key", "predicted_label", *columns]], on="post_key", validate="one_to_one"
    )
    scores = pred[columns].to_numpy(dtype=float)
    if not np.isfinite(scores).all() or (scores < 0).any() or not np.allclose(scores.sum(axis=1), 1, atol=1e-3):
        raise ValueError("Invalid blend probability matrix")
    expected = np.asarray(LABELS)[scores.argmax(axis=1)]
    if not pred.predicted_label.eq(expected).all():
        raise ValueError("Blend predicted_label differs from supplied probabilities")
    return pred


def load_verifier(path: Path, pred: pd.DataFrame) -> pd.DataFrame:
    verifier = pd.read_csv(path, dtype={"post_key": str}).fillna("")
    forbidden = {"consensus_label", "true_label", "predicted_label", "split", "bias_target"}
    if forbidden & set(verifier.columns):
        raise ValueError("Verifier output must not contain reference or blend labels")
    needed = {"post_key", "voice", "target", "evidence_span", "confidence"}
    if not needed.issubset(verifier.columns):
        raise ValueError(f"Verifier output lacks columns: {sorted(needed - set(verifier.columns))}")
    if verifier.post_key.isna().any() or not verifier.post_key.is_unique:
        raise ValueError("Verifier requires unique non-null post keys")
    if set(verifier.post_key) != set(pred.post_key):
        raise ValueError("Verifier must cover all and only accepted validation rows")
    verifier = pred[["post_key", "text", "english_mt"]].merge(
        verifier[list(needed)], on="post_key", validate="one_to_one"
    )
    verifier["voice"] = verifier.voice.astype(str).str.strip().str.lower()
    verifier["target"] = verifier.target.astype(str).str.strip().str.lower()
    verifier["confidence"] = pd.to_numeric(verifier.confidence, errors="raise")
    if not verifier.voice.isin(VOICES).all() or not verifier.target.isin(TARGETS).all():
        raise ValueError("Verifier contains an unknown voice or target")
    if not verifier.confidence.between(0, 1).all():
        raise ValueError("Verifier confidence must be between zero and one")
    for row in verifier.itertuples(index=False):
        if row.voice == "publisher":
            span = str(row.evidence_span).strip()
            if row.target not in TARGET_LABEL or not span:
                raise ValueError(f"Publisher stance needs a target and evidence span: {row.post_key}")
            if span.casefold() not in str(row.text).casefold() and span.casefold() not in str(row.english_mt).casefold():
                raise ValueError(f"Evidence span is absent from post text: {row.post_key}")
        elif row.voice in {"neutral", "attributed"}:
            if row.target != "none" or str(row.evidence_span).strip():
                raise ValueError(f"Neutral/attributed post needs target=none and no evidence span: {row.post_key}")
    return verifier.drop(columns=["text", "english_mt"])


def adjust(scores: np.ndarray, verifier: pd.DataFrame, strength: float, min_confidence: float) -> np.ndarray:
    adjusted = np.log(np.clip(scores, 1e-12, 1)).copy()
    label_index = {label: i for i, label in enumerate(LABELS)}
    for i, row in enumerate(verifier.itertuples(index=False)):
        if row.confidence < min_confidence:
            continue
        if row.voice == "publisher":
            adjusted[i, label_index[TARGET_LABEL[row.target]]] += strength * row.confidence
        elif row.voice in {"attributed", "neutral"}:
            adjusted[i, label_index["unbiased"]] += strength * row.confidence
    adjusted -= adjusted.max(axis=1, keepdims=True)
    adjusted = np.exp(adjusted)
    return adjusted / adjusted.sum(axis=1, keepdims=True)


def metrics(truth: np.ndarray, predicted: np.ndarray) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=list(LABELS), zero_division=0
    )
    index = LABELS.index(ISRAEL)
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=list(LABELS), average="macro", zero_division=0)),
        "israel_precision": float(precision[index]),
        "israel_recall": float(recall[index]),
        "israel_f1": float(f1[index]),
        "israel_support": int(support[index]),
        "israel_false_positive": int(((truth != ISRAEL) & (predicted == ISRAEL)).sum()),
        "israel_false_negative": int(((truth == ISRAEL) & (predicted != ISRAEL)).sum()),
    }


def evaluate(pred: pd.DataFrame, verifier: pd.DataFrame, min_confidence: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    joined = pred.merge(verifier, on="post_key", validate="one_to_one")
    truth = joined.consensus_label.to_numpy()
    columns = [f"probability__{label.replace(' ', '_')}" for label in LABELS]
    base = joined[columns].to_numpy(dtype=float)
    baseline_pred = np.asarray(LABELS)[base.argmax(axis=1)]
    records = []
    for strength in STRENGTHS:
        adjusted = adjust(base, joined[["post_key", "voice", "target", "evidence_span", "confidence"]], strength, min_confidence)
        choice = np.asarray(LABELS)[adjusted.argmax(axis=1)]
        records.append({"strength": strength, "changed_predictions": int((choice != baseline_pred).sum()), **metrics(truth, choice)})
    comparison = pd.DataFrame(records)
    winner = comparison.sort_values(["macro_f1", "israel_f1", "accuracy", "strength"], ascending=[False, False, False, True]).iloc[0]
    best = adjust(base, joined[["post_key", "voice", "target", "evidence_span", "confidence"]], float(winner.strength), min_confidence)
    output = joined[["post_key", "consensus_label", "predicted_label", "voice", "target", "evidence_span", "confidence"]].copy()
    output["verifier_adjusted_label"] = np.asarray(LABELS)[best.argmax(axis=1)]
    for i, label in enumerate(LABELS):
        output[f"adjusted_probability__{label.replace(' ', '_')}"] = best[:, i]
    return comparison, output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    export = sub.add_parser("export")
    export.add_argument("--output", type=Path, required=True)
    evaluate_parser = sub.add_parser("evaluate")
    evaluate_parser.add_argument("--predictions", type=Path, required=True)
    evaluate_parser.add_argument("--verifier", type=Path, required=True)
    evaluate_parser.add_argument("--output-dir", type=Path, required=True)
    evaluate_parser.add_argument("--min-confidence", type=float, default=0.8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = validation_rows(args.input, args.manifest)
    if args.action == "export":
        export_inputs(rows, args.output)
        return
    if not 0 <= args.min_confidence <= 1:
        raise ValueError("--min-confidence must be between zero and one")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {args.output_dir}")
    pred = load_predictions(args.predictions, rows)
    verifier = load_verifier(args.verifier, pred)
    comparison, output = evaluate(pred, verifier, args.min_confidence)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(args.output_dir / "stance_verifier_comparison.csv", index=False)
    output.to_csv(args.output_dir / "stance_verifier_predictions.csv", index=False)
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
