"""Build split-safe FIGNEWS bias review queues for an evidence-aware detector.

This script samples accepted TRAIN posts for new stance/attribution annotations.
Optional validation error exports are kept in a separate review file. Nothing
from validation or test is promoted into training, and no labels are changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


LABELS = (
    "biased against palestine",
    "biased against israel",
    "biased against both palestine and israel",
    "biased against others",
    "unbiased",
)
REVIEW_COLUMNS = (
    "review_voice",  # publisher | attributed | neutral | mixed | unclear
    "review_evidence_span",  # exact words in the original or translated post, if any
    "review_target",  # israel | palestine | both | others | none | unclear
    "review_bias_label",  # one of LABELS | unclear
    "review_translation_ok",  # yes | no | unsure
    "review_notes",
    "reviewer_id",
)
REPORTING_CUE = re.compile(
    r"\b(?:said|says|according to|reported|reports|quoted|claims?|"
    r"alleged|alleges|announced|stated|told|urged|called for)\b",
    re.IGNORECASE,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_bias_rows(input_path: Path, manifest_path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(input_path)
    needed = {
        "post_key", "post_uid", "subtask", "consensus_status",
        "consensus_label", "evidence_tier", "source_language", "text",
        "english_mt", "top_share", "text_sha256",
    }
    missing = needed - set(frame.columns)
    if missing:
        raise ValueError(f"Modeling table lacks columns: {sorted(missing)}")
    frame = frame.loc[frame.subtask.eq("bias")].copy()
    if frame.post_key.isna().any() or not frame.post_key.is_unique:
        raise ValueError("Bias rows require unique non-null post keys")

    manifest = pd.read_parquet(manifest_path)
    needed_manifest = {"post_key", "post_uid", "split", "bias_target"}
    missing_manifest = needed_manifest - set(manifest.columns)
    if missing_manifest:
        raise ValueError(f"Manifest lacks columns: {sorted(missing_manifest)}")
    if manifest.post_key.isna().any() or not manifest.post_key.is_unique:
        raise ValueError("Manifest requires unique non-null post keys")
    original_split = frame.set_index("post_key")["split"] if "split" in frame.columns else None
    if original_split is not None:
        frame = frame.drop(columns="split")
    frame = frame.merge(
        manifest[["post_key", "post_uid", "split", "bias_target"]],
        on="post_key", how="inner", validate="one_to_one", suffixes=("", "_manifest"),
    )
    if len(frame) != len(manifest):
        raise ValueError("Modeling table and frozen manifest do not contain the same posts")
    if not frame.post_uid.eq(frame.post_uid_manifest).all():
        raise ValueError("Post UID differs between modeling table and manifest")
    if original_split is not None and not frame.split.eq(frame.post_key.map(original_split)).all():
        raise ValueError("Existing split column differs from frozen manifest")
    accepted = frame.consensus_status.eq("accepted")
    if not frame.loc[accepted, "consensus_label"].eq(frame.loc[accepted, "bias_target"]).all():
        raise ValueError("Accepted consensus labels differ from frozen manifest")
    frame = frame.loc[
        accepted
        & frame.evidence_tier.isin(("bronze_single", "silver_consensus", "gold_iaa"))
        & frame.consensus_label.isin(LABELS)
    ].copy()
    if frame.empty:
        raise ValueError("No accepted bias rows")
    return frame


def sample_group(group: pd.DataFrame, count: int, seed: int) -> pd.DataFrame:
    """Balance reporting-cue and other examples, without treating cue as a label."""
    if len(group) <= count:
        return group.copy()
    cue = group.english_mt.fillna("").astype(str).str.contains(REPORTING_CUE)
    rng = np.random.default_rng(seed)
    positions = []
    for mask, quota in ((cue, count // 2), (~cue, count - count // 2)):
        available = np.flatnonzero(mask.to_numpy())
        take = min(len(available), quota)
        if take:
            positions.extend(rng.choice(available, size=take, replace=False).tolist())
    if len(positions) < count:
        remaining = np.setdiff1d(np.arange(len(group)), positions)
        positions.extend(rng.choice(remaining, size=count - len(positions), replace=False).tolist())
    return group.iloc[positions].copy()


def add_review_columns(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for name in REVIEW_COLUMNS:
        result[name] = ""
    return result


def train_queue(rows: pd.DataFrame, per_language_label: int, seed: int) -> pd.DataFrame:
    train = rows.loc[rows.split.eq("train")].copy()
    if train.empty:
        raise ValueError("Frozen manifest has no accepted training rows")
    pieces = []
    for index, ((language, label), group) in enumerate(
        train.groupby(["source_language", "consensus_label"], sort=True)
    ):
        pieces.append(sample_group(group, per_language_label, seed + index))
    selected = pd.concat(pieces, ignore_index=True).sort_values("post_key")
    if not selected.post_key.is_unique or not selected.split.eq("train").all():
        raise AssertionError("Training queue crossed a split or duplicated a post")
    selected["reporting_cue_for_sampling"] = selected.english_mt.fillna("").astype(str).str.contains(REPORTING_CUE)
    columns = [
        "post_key", "post_uid", "split", "source_language", "consensus_label",
        "evidence_tier", "top_share", "text_sha256", "text", "english_mt",
        "reporting_cue_for_sampling",
    ]
    return add_review_columns(selected[columns].reset_index(drop=True))


def validation_queue(rows: pd.DataFrame, error_files: list[Path]) -> pd.DataFrame:
    if not error_files:
        return pd.DataFrame()
    errors = pd.concat((pd.read_csv(path, dtype={"post_key": str}) for path in error_files), ignore_index=True)
    required = {"post_key", "true_label", "predicted_label"}
    if not required.issubset(errors.columns):
        raise ValueError(f"Error exports need columns: {sorted(required)}")
    if errors.post_key.isna().any() or not errors.post_key.is_unique:
        raise ValueError("Error exports contain missing or duplicate post keys")
    base_cols = [
        "post_key", "post_uid", "split", "source_language", "consensus_label",
        "evidence_tier", "top_share", "text_sha256", "text", "english_mt",
    ]
    audit = errors.drop(columns=[c for c in base_cols if c != "post_key" and c in errors.columns]).merge(
        rows[base_cols], on="post_key", how="left", validate="one_to_one"
    )
    if audit.split.isna().any() or not audit.split.eq("validation").all():
        raise ValueError("Error export contains unknown or non-validation posts")
    if not audit.true_label.eq(audit.consensus_label).all():
        raise ValueError("Error export true labels do not match accepted consensus")
    if audit.true_label.eq(audit.predicted_label).any():
        raise ValueError("Error export contains correctly predicted rows")
    if audit.post_key.isin(rows.loc[rows.split.eq("train"), "post_key"]).any():
        raise AssertionError("Validation queue overlaps training")
    return add_review_columns(audit.sort_values("post_key").reset_index(drop=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="FIGNEWS modeling table, with or without splits")
    parser.add_argument("--manifest", type=Path, required=True, help="Frozen split_manifest.parquet")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-errors", type=Path, action="append", default=[])
    parser.add_argument("--per-language-label", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.per_language_label < 1:
        raise ValueError("--per-language-label must be positive")
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output}")
    rows = load_bias_rows(args.input, args.manifest)
    train = train_queue(rows, args.per_language_label, args.seed)
    validation = validation_queue(rows, args.validation_errors)
    output.mkdir(parents=True, exist_ok=True)
    train_path = output / "train_stance_review.csv"
    train.to_csv(train_path, index=False, encoding="utf-8-sig")
    metadata = {
        "schema_version": 1,
        "input_sha256": sha256(args.input),
        "manifest_sha256": sha256(args.manifest),
        "validation_error_sources": [{"path": str(p), "sha256": sha256(p)} for p in args.validation_errors],
        "seed": args.seed,
        "per_language_label": args.per_language_label,
        "train_review_rows": len(train),
        "train_by_label": train.consensus_label.value_counts().to_dict(),
        "train_by_language": train.source_language.value_counts().to_dict(),
        "validation_review_rows": len(validation),
        "validation_is_separate_from_training": True,
    }
    if not validation.empty:
        validation.to_csv(output / "validation_error_review.csv", index=False, encoding="utf-8-sig")
    (output / "review_manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
