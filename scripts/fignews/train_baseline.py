"""Command-line entry point for FIGNEWS baseline experiments."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from modeling.fignews.baseline import (
    TASK_LABEL_ORDER,
    BaselineConfig,
    run_baseline_experiment,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    ROOT
    / "data"
    / "processed"
    / "fignews"
    / "modeling_table_with_splits.parquet"
)
DEFAULT_OUTPUT = ROOT / "artifacts" / "models" / "fignews"
TEXT_CHOICES = (
    "original",
    "english_translation",
    "arabic_translation",
    "original_plus_english",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train leakage-safe FIGNEWS TF-IDF baselines."
    )
    parser.add_argument(
        "--task",
        choices=("bias", "propaganda", "both"),
        required=True,
    )
    parser.add_argument(
        "--text-representation",
        choices=TEXT_CHOICES,
        default="original",
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-features", type=int, default=50_000)
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument(
        "--class-weight-power",
        type=float,
        default=1.0,
        help="0 disables balancing; 1 reproduces balanced weights; 0.5 is intermediate.",
    )
    parser.add_argument(
        "--class-weight-multiplier",
        action="append",
        default=[],
        metavar="LABEL=MULTIPLIER",
        help="Scale one class weight; may be repeated. The multiplier must be positive.",
    )
    parser.add_argument(
        "--min-class-probability",
        action="append",
        default=[],
        metavar="LABEL=PROBABILITY",
        help=(
            "Require this probability before predicting a label. May be repeated. "
            "If no label qualifies, the highest probability wins."
        ),
    )
    parser.add_argument(
        "--eligible-evidence-tiers",
        nargs="+",
        choices=("bronze_single", "silver_consensus", "gold_iaa"),
        default=["bronze_single", "silver_consensus", "gold_iaa"],
    )
    parser.add_argument(
        "--calibration-method",
        choices=("none", "sigmoid", "isotonic"),
        default="none",
        help=(
            "Probability calibration fitted by cross-validation on training "
            "data only. The default preserves the reference baseline."
        ),
    )
    parser.add_argument("--calibration-cv", type=int, default=5)
    parser.add_argument("--calibration-bins", type=int, default=10)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing artifacts in an existing task output directory.",
    )
    return parser.parse_args()


def parse_thresholds(values: list[str]) -> tuple[tuple[str, float], ...]:
    thresholds: dict[str, float] = {}
    known_labels = set().union(*map(set, TASK_LABEL_ORDER.values()))
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected LABEL=PROBABILITY: {value}")
        raw_label, raw_probability = value.rsplit("=", 1)
        label = raw_label.strip().lower()
        if label not in known_labels:
            raise ValueError(f"Unknown label in threshold: {raw_label}")
        if label in thresholds:
            raise ValueError(f"Duplicate threshold label: {label}")
        try:
            probability = float(raw_probability)
        except ValueError as exc:
            raise ValueError(f"Invalid probability for {label}: {raw_probability}") from exc
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"Probability for {label} must be between 0 and 1")
        thresholds[label] = probability
    return tuple(thresholds.items())


def parse_multipliers(values: list[str]) -> tuple[tuple[str, float], ...]:
    multipliers: dict[str, float] = {}
    known_labels = set().union(*map(set, TASK_LABEL_ORDER.values()))
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected LABEL=MULTIPLIER: {value}")
        raw_label, raw_multiplier = value.rsplit("=", 1)
        label = raw_label.strip().lower()
        if label not in known_labels:
            raise ValueError(f"Unknown label in multiplier: {raw_label}")
        if label in multipliers:
            raise ValueError(f"Duplicate multiplier label: {label}")
        try:
            multiplier = float(raw_multiplier)
        except ValueError as exc:
            raise ValueError(f"Invalid multiplier for {label}: {raw_multiplier}") from exc
        if not 0.0 < multiplier < float("inf"):
            raise ValueError(f"Multiplier for {label} must be positive and finite")
        multipliers[label] = multiplier
    return tuple(multipliers.items())


def main() -> None:
    args = parse_args()
    tasks = ("bias", "propaganda") if args.task == "both" else (args.task,)
    thresholds = parse_thresholds(args.min_class_probability)
    multipliers = parse_multipliers(args.class_weight_multiplier)

    for task in tasks:
        config = BaselineConfig(
            task=task,
            text_representation=args.text_representation,
            random_seed=args.seed,
            max_features=args.max_features,
            min_df=args.min_df,
            class_weight_power=args.class_weight_power,
            class_weight_multipliers=tuple(
                (label, multiplier)
                for label, multiplier in multipliers
                if label in TASK_LABEL_ORDER[task]
            ),
            min_class_probabilities=tuple(
                (label, probability)
                for label, probability in thresholds
                if label in TASK_LABEL_ORDER[task]
            ),
            eligible_evidence_tiers=tuple(args.eligible_evidence_tiers),
            calibration_method=args.calibration_method,
            calibration_cv=args.calibration_cv,
            calibration_bins=args.calibration_bins,
        )
        result = run_baseline_experiment(
            input_path=args.input,
            output_root=args.output_root,
            config=config,
            overwrite=args.overwrite,
        )
        printable = asdict(result)
        printable["output_dir"] = str(result.output_dir.resolve())
        print(json.dumps(printable, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
