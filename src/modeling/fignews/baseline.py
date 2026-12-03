"""Leakage-safe TF-IDF and logistic-regression baselines for FIGNEWS."""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Protocol

import joblib
import numpy as np
import pandas as pd
import sklearn
from data.fignews.constants import BIAS_LABELS, PROPAGANDA_LABELS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline


TaskName = Literal["bias", "propaganda"]
TextRepresentation = Literal[
    "original",
    "english_translation",
    "arabic_translation",
    "original_plus_english",
]
CalibrationMethod = Literal["none", "sigmoid", "isotonic"]


class ProbabilityModel(Protocol):
    """Minimal estimator interface used by prediction artifact generation."""

    classes_: np.ndarray

    def predict(self, values: pd.Series) -> np.ndarray: ...

    def predict_proba(self, values: pd.Series) -> np.ndarray: ...

REQUIRED_COLUMNS = frozenset(
    {
        "post_key",
        "post_uid",
        "subtask",
        "consensus_status",
        "consensus_label",
        "source_language",
        "type",
        "split",
        "text",
        "evidence_tier",
    }
)
EXPECTED_SPLITS = frozenset({"train", "validation", "test"})
TASK_LABEL_ORDER = {
    "bias": list(BIAS_LABELS[:5]),
    "propaganda": list(PROPAGANDA_LABELS[:2]),
}
DEFAULT_ELIGIBLE_EVIDENCE_TIERS = (
    "bronze_single",
    "silver_consensus",
    "gold_iaa",
)
KNOWN_EVIDENCE_TIERS = frozenset(DEFAULT_ELIGIBLE_EVIDENCE_TIERS)


class BaselineDataError(ValueError):
    """Raised when the modeling table violates the baseline data contract."""


@dataclass(frozen=True)
class BaselineConfig:
    """Configuration that fully describes one reproducible baseline run."""

    task: TaskName
    text_representation: TextRepresentation = "original"
    random_seed: int = 42
    max_features: int = 50_000
    min_df: int = 2
    max_iter: int = 2_000
    c_values: tuple[float, ...] = (0.5, 1.0, 2.0)
    ngram_ranges: tuple[tuple[int, int], ...] = ((1, 1), (1, 2))
    eligible_evidence_tiers: tuple[str, ...] = DEFAULT_ELIGIBLE_EVIDENCE_TIERS
    class_weight_power: float = 1.0
    class_weight_multipliers: tuple[tuple[str, float], ...] = ()
    min_class_probabilities: tuple[tuple[str, float], ...] = ()
    calibration_method: CalibrationMethod = "none"
    calibration_cv: int = 5
    calibration_bins: int = 10


@dataclass(frozen=True)
class BaselineRunResult:
    """Paths and headline scores produced by a completed experiment."""

    task: str
    text_representation: str
    selected_c: float
    selected_ngram_range: tuple[int, int]
    calibration_method: str
    validation_macro_f1: float
    test_macro_f1: float
    output_dir: Path


def _clean_text(series: pd.Series) -> pd.Series:
    result = series.fillna("").astype(str).str.strip()
    return result.mask(result.str.lower().isin({"nan", "none", "null"}), "")


def _build_model_text(
    frame: pd.DataFrame,
    representation: TextRepresentation,
) -> pd.Series:
    if representation == "original":
        return _clean_text(frame["text"])

    if representation == "english_translation":
        if "english_mt" not in frame.columns:
            raise BaselineDataError(
                "english_translation requires the english_mt column"
            )
        return _clean_text(frame["english_mt"])

    if representation == "arabic_translation":
        if "arabic_mt" not in frame.columns:
            raise BaselineDataError(
                "arabic_translation requires the arabic_mt column"
            )
        return _clean_text(frame["arabic_mt"])

    if representation == "original_plus_english":
        if "english_mt" not in frame.columns:
            raise BaselineDataError(
                "original_plus_english requires the english_mt column"
            )
        original = _clean_text(frame["text"])
        english = _clean_text(frame["english_mt"])
        combined = original.copy()
        both_present = original.ne("") & english.ne("")
        combined.loc[both_present] = (
            original.loc[both_present] + " [SEP] " + english.loc[both_present]
        )
        combined.loc[original.eq("")] = english.loc[original.eq("")]
        return combined

    raise BaselineDataError(f"Unsupported text representation: {representation}")


def prepare_task_frame(
    modeling_table: pd.DataFrame,
    config: BaselineConfig,
) -> pd.DataFrame:
    """Filter one task to accepted labels and construct its model input text."""

    missing = sorted(REQUIRED_COLUMNS - set(modeling_table.columns))
    if missing:
        raise BaselineDataError(f"Modeling table is missing columns: {missing}")

    if config.task not in TASK_LABEL_ORDER:
        raise BaselineDataError(f"Unsupported task: {config.task}")

    eligible_evidence_tiers = {
        str(value).strip().lower() for value in config.eligible_evidence_tiers
    }
    if not eligible_evidence_tiers:
        raise BaselineDataError("eligible_evidence_tiers cannot be empty")
    unknown_policy_tiers = sorted(eligible_evidence_tiers - KNOWN_EVIDENCE_TIERS)
    if unknown_policy_tiers:
        raise BaselineDataError(
            f"Unknown eligible evidence tiers: {unknown_policy_tiers}"
        )

    frame = modeling_table.loc[
        modeling_table["subtask"].astype(str).str.lower().eq(config.task)
        & modeling_table["consensus_status"]
        .astype(str)
        .str.lower()
        .eq("accepted")
    ].copy()
    frame["evidence_tier"] = (
        frame["evidence_tier"].astype(str).str.strip().str.lower()
    )
    unexpected_data_tiers = sorted(set(frame["evidence_tier"]) - KNOWN_EVIDENCE_TIERS)
    if unexpected_data_tiers:
        raise BaselineDataError(
            f"Accepted rows contain unexpected evidence tiers: {unexpected_data_tiers}"
        )

    frame["consensus_label"] = (
        frame["consensus_label"].fillna("").astype(str).str.strip().str.lower()
    )
    missing_labels = frame["consensus_label"].eq("")
    if missing_labels.any():
        examples = frame.loc[missing_labels, "post_key"].head(5).tolist()
        raise BaselineDataError(
            f"Accepted rows are missing consensus labels. Examples: {examples}"
        )

    expected_labels = set(TASK_LABEL_ORDER[config.task])
    unexpected_labels = sorted(set(frame["consensus_label"]) - expected_labels)
    if unexpected_labels:
        raise BaselineDataError(
            f"Unexpected {config.task} labels: {unexpected_labels}"
        )

    frame = frame.loc[
        frame["evidence_tier"].isin(eligible_evidence_tiers)
    ].copy()
    frame["split"] = frame["split"].astype(str).str.strip().str.lower()
    frame["type"] = frame["type"].astype(str).str.strip().str.upper()
    frame["model_text"] = _build_model_text(frame, config.text_representation)
    missing_text = frame["model_text"].eq("")
    if missing_text.any():
        examples = frame.loc[missing_text, "post_key"].head(5).tolist()
        raise BaselineDataError(
            f"Eligible rows are missing model text. Examples: {examples}"
        )

    if frame.empty:
        raise BaselineDataError(
            f"No accepted {config.task} rows contain usable model text"
        )

    unexpected_splits = sorted(set(frame["split"]) - EXPECTED_SPLITS)
    if unexpected_splits:
        raise BaselineDataError(f"Unexpected split values: {unexpected_splits}")

    missing_splits = sorted(EXPECTED_SPLITS - set(frame["split"]))
    if missing_splits:
        raise BaselineDataError(
            f"Accepted {config.task} rows are missing splits: {missing_splits}"
        )

    invalid_partition = (
        frame["split"].isin({"train", "validation"}) & frame["type"].ne("MAIN")
    ) | (frame["split"].eq("test") & frame["type"].ne("IAA"))
    if invalid_partition.any():
        examples = frame.loc[
            invalid_partition,
            ["post_key", "split", "type"],
        ].head(5).to_dict(orient="records")
        raise BaselineDataError(
            "Split/partition contract violated: train and validation must be MAIN, "
            f"and test must be IAA. Examples: {examples}"
        )

    duplicated = frame["post_key"].duplicated(keep=False)
    if duplicated.any():
        examples = frame.loc[duplicated, "post_key"].head(5).tolist()
        raise BaselineDataError(
            "A task must contain at most one row per post_key. "
            f"Examples: {examples}"
        )
    duplicated_uids = frame["post_uid"].duplicated(keep=False)
    if duplicated_uids.any():
        examples = frame.loc[duplicated_uids, "post_uid"].head(5).tolist()
        raise BaselineDataError(
            "A task must contain at most one row per post_uid. "
            f"Examples: {examples}"
        )

    split_sets = {
        split: set(frame.loc[frame["split"].eq(split), "post_uid"])
        for split in EXPECTED_SPLITS
    }
    if (
        split_sets["train"] & split_sets["validation"]
        or split_sets["train"] & split_sets["test"]
        or split_sets["validation"] & split_sets["test"]
    ):
        raise BaselineDataError("post_uid overlap detected between dataset splits")

    train_labels = set(frame.loc[frame["split"].eq("train"), "consensus_label"])
    if len(train_labels) < 2:
        raise BaselineDataError(
            f"Training data needs at least two labels; found {sorted(train_labels)}"
        )

    return frame.sort_values(["split", "post_key"]).reset_index(drop=True)


def _make_pipeline(
    config: BaselineConfig,
    *,
    c_value: float,
    ngram_range: tuple[int, int],
    class_weight: str | dict[str, float] | None,
) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=ngram_range,
                    min_df=config.min_df,
                    max_features=config.max_features,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=c_value,
                    class_weight=class_weight,
                    max_iter=config.max_iter,
                    random_state=config.random_seed,
                    solver="lbfgs",
                ),
            ),
        ]
    )


def _class_weight_for_train(
    train: pd.DataFrame,
    power: float,
    multipliers: tuple[tuple[str, float], ...] = (),
) -> str | dict[str, float] | None:
    if not np.isfinite(power) or not 0.0 <= power <= 1.0:
        raise BaselineDataError("class_weight_power must be between 0 and 1")
    if power == 0.0 and not multipliers:
        return None
    if power == 1.0 and not multipliers:
        return "balanced"
    counts = train["consensus_label"].value_counts()
    standard = len(train) / (len(counts) * counts)
    weights = {str(label): float(weight**power) for label, weight in standard.items()}
    seen: set[str] = set()
    for label, multiplier in multipliers:
        if label not in weights:
            raise BaselineDataError(f"Unknown class weight label: {label}")
        if label in seen:
            raise BaselineDataError(f"Duplicate class weight label: {label}")
        if not np.isfinite(multiplier) or multiplier <= 0:
            raise BaselineDataError(f"Class weight multiplier for {label} must be positive")
        weights[label] *= multiplier
        seen.add(label)
    return weights


def _checked_thresholds(config: BaselineConfig) -> dict[str, float]:
    allowed = set(TASK_LABEL_ORDER[config.task])
    thresholds: dict[str, float] = {}
    for label, probability in config.min_class_probabilities:
        if label not in allowed:
            raise BaselineDataError(f"Unknown {config.task} threshold label: {label}")
        if label in thresholds:
            raise BaselineDataError(f"Duplicate threshold label: {label}")
        if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise BaselineDataError(f"Threshold for {label} must be between 0 and 1")
        thresholds[label] = probability
    return thresholds


def _choose_labels(
    classes: np.ndarray,
    probabilities: np.ndarray,
    thresholds: dict[str, float],
) -> np.ndarray:
    if not thresholds:
        return classes[probabilities.argmax(axis=1)]
    eligible = probabilities.copy()
    for index, label in enumerate(classes):
        minimum = thresholds.get(str(label), 0.0)
        eligible[probabilities[:, index] < minimum, index] = -np.inf
    no_eligible = ~np.isfinite(eligible).any(axis=1)
    eligible[no_eligible] = probabilities[no_eligible]
    return classes[eligible.argmax(axis=1)]


@dataclass
class ThresholdedModel:
    """Keep the saved model's predictions aligned with its decision policy."""

    estimator: ProbabilityModel
    thresholds: dict[str, float]

    @property
    def classes_(self) -> np.ndarray:
        return self.estimator.classes_

    def predict_proba(self, values: pd.Series) -> np.ndarray:
        return self.estimator.predict_proba(values)

    def predict(self, values: pd.Series) -> np.ndarray:
        return _choose_labels(self.classes_, self.predict_proba(values), self.thresholds)


def _probability_column(label: str) -> str:
    safe_label = str(label).replace(" ", "_").replace("/", "_")
    return f"probability__{safe_label}"


def _prediction_table(
    model: ProbabilityModel,
    frame: pd.DataFrame,
    config: BaselineConfig,
) -> pd.DataFrame:
    predictions = model.predict(frame["model_text"])
    probabilities = model.predict_proba(frame["model_text"])
    classes = model.classes_

    result = frame[
        [
            "post_key",
            "post_uid",
            "subtask",
            "source_language",
            "type",
            "split",
            "consensus_label",
            "evidence_tier",
        ]
    ].copy()
    result = result.rename(columns={"consensus_label": "true_label"})
    result["predicted_label"] = predictions
    result["text_representation"] = config.text_representation
    result["max_class_probability"] = probabilities.max(axis=1)
    selected_indices = np.asarray([list(classes).index(label) for label in predictions])
    result["predicted_class_probability"] = probabilities[
        np.arange(len(predictions)), selected_indices
    ]

    probability_columns: set[str] = set()
    for index, label in enumerate(classes):
        column = _probability_column(str(label))
        if column in probability_columns:
            raise BaselineDataError(
                f"Probability column collision for class label {label!r}"
            )
        probability_columns.add(column)
        result[column] = probabilities[:, index]

    return result


def _expected_calibration_error(
    predictions: pd.DataFrame,
    *,
    bins: int,
) -> float:
    if bins < 2:
        raise BaselineDataError("calibration_bins must be at least 2")

    confidence = predictions["predicted_class_probability"].to_numpy(dtype=float)
    correct = (
        predictions["true_label"].to_numpy()
        == predictions["predicted_label"].to_numpy()
    ).astype(float)
    bin_ids = np.minimum((confidence * bins).astype(int), bins - 1)
    ece = 0.0
    for bin_id in range(bins):
        mask = bin_ids == bin_id
        if not mask.any():
            continue
        ece += float(mask.mean()) * abs(
            float(correct[mask].mean()) - float(confidence[mask].mean())
        )
    return float(ece)


def _metric_summary(
    predictions: pd.DataFrame,
    label_order: list[str],
    *,
    calibration_bins: int,
) -> dict[str, object]:
    true = predictions["true_label"]
    predicted = predictions["predicted_label"]
    observed_labels = [label for label in label_order if (true == label).any()]
    probability_matrix = np.column_stack(
        [
            predictions.get(
                _probability_column(label),
                pd.Series(0.0, index=predictions.index),
            ).to_numpy(dtype=float)
            for label in label_order
        ]
    )
    target_matrix = np.column_stack(
        [(true == label).to_numpy(dtype=float) for label in label_order]
    )

    return {
        "rows": int(len(predictions)),
        "macro_f1": float(
            f1_score(
                true,
                predicted,
                labels=label_order,
                average="macro",
                zero_division=0,
            )
        ),
        "observed_support_macro_f1": float(
            f1_score(
                true,
                predicted,
                labels=observed_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "accuracy": float((true == predicted).mean()),
        "multiclass_brier_score": float(
            np.mean(np.sum((probability_matrix - target_matrix) ** 2, axis=1))
        ),
        "log_loss": float(
            -np.mean(
                np.sum(
                    target_matrix
                    * np.log(np.clip(probability_matrix, 1e-15, 1.0)),
                    axis=1,
                )
            )
        ),
        "expected_calibration_error": _expected_calibration_error(
            predictions,
            bins=calibration_bins,
        ),
        "label_support": {
            label: int((true == label).sum()) for label in label_order
        },
    }


def _evaluate(
    predictions: pd.DataFrame,
    label_order: list[str],
    *,
    calibration_bins: int,
) -> tuple[dict[str, object], pd.DataFrame]:
    true = predictions["true_label"]
    predicted = predictions["predicted_label"]
    report = classification_report(
        true,
        predicted,
        labels=label_order,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(true, predicted, labels=label_order)
    matrix_frame = pd.DataFrame(
        matrix,
        index=[f"true__{label}" for label in label_order],
        columns=[f"predicted__{label}" for label in label_order],
    )

    metrics: dict[str, object] = {
        **_metric_summary(
            predictions,
            label_order,
            calibration_bins=calibration_bins,
        ),
        "metric_label_order": label_order,
        "classification_report": report,
        "rows_by_language": {
            str(key): int(value)
            for key, value in predictions["source_language"].value_counts().items()
        },
        "metrics_by_language": {
            str(language): _metric_summary(
                language_frame,
                label_order,
                calibration_bins=calibration_bins,
            )
            for language, language_frame in predictions.groupby(
                "source_language",
                sort=True,
            )
        },
    }
    return metrics, matrix_frame


def _write_language_metrics_csv(path: Path, metrics: dict[str, object]) -> None:
    rows: list[dict[str, object]] = []
    by_language = metrics["metrics_by_language"]
    if not isinstance(by_language, dict):
        raise TypeError("metrics_by_language must be a dictionary")
    for language, values in by_language.items():
        if not isinstance(values, dict):
            raise TypeError("Per-language metrics must be dictionaries")
        row = {
            "source_language": language,
            **{key: value for key, value in values.items() if key != "label_support"},
            **{
                f"support__{label}": count
                for label, count in values["label_support"].items()
            },
        }
        rows.append(row)
    pd.DataFrame(rows).sort_values("source_language").to_csv(path, index=False)


def _fit_final_model(
    *,
    config: BaselineConfig,
    selected_c: float,
    selected_ngram: tuple[int, int],
    train: pd.DataFrame,
    selected_model: Pipeline,
    class_weight: str | dict[str, float] | None,
) -> ProbabilityModel:
    if config.calibration_method == "none":
        return selected_model
    if config.calibration_method not in {"sigmoid", "isotonic"}:
        raise BaselineDataError(
            f"Unsupported calibration method: {config.calibration_method}"
        )
    if config.calibration_cv < 2:
        raise BaselineDataError("calibration_cv must be at least 2")

    class_counts = train["consensus_label"].value_counts()
    too_small = class_counts.loc[class_counts.lt(config.calibration_cv)]
    if not too_small.empty:
        raise BaselineDataError(
            "Calibration cross-validation has too few training examples for "
            f"{config.calibration_cv} folds: {too_small.to_dict()}"
        )

    base_model = _make_pipeline(
        config,
        c_value=selected_c,
        ngram_range=selected_ngram,
        class_weight=class_weight,
    )
    calibrated = CalibratedClassifierCV(
        estimator=base_model,
        method=config.calibration_method,
        cv=StratifiedKFold(
            n_splits=config.calibration_cv,
            shuffle=True,
            random_state=config.random_seed,
        ),
    )
    calibrated.fit(train["model_text"], train["consensus_label"])
    return calibrated


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def run_baseline_experiment(
    *,
    input_path: str | Path,
    output_root: str | Path,
    config: BaselineConfig,
    overwrite: bool = False,
) -> BaselineRunResult:
    """Select on validation, evaluate once on IAA test, and save all artifacts."""

    input_path = Path(input_path)
    output_dir = Path(output_root) / config.task / config.text_representation
    if not input_path.exists():
        raise FileNotFoundError(f"Modeling table not found: {input_path}")
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. "
            "Choose another output root or explicitly allow overwrite."
        )

    table = pd.read_parquet(input_path)
    frame = prepare_task_frame(table, config)
    train = frame.loc[frame["split"].eq("train")].copy()
    validation = frame.loc[frame["split"].eq("validation")].copy()
    test = frame.loc[frame["split"].eq("test")].copy()
    label_order = TASK_LABEL_ORDER[config.task]
    class_weight = _class_weight_for_train(
        train, config.class_weight_power, config.class_weight_multipliers
    )
    thresholds = _checked_thresholds(config)

    selection_rows: list[dict[str, object]] = []
    best_model: Pipeline | None = None
    best_score = -1.0
    best_key: tuple[float, tuple[int, int]] | None = None

    for ngram_range in config.ngram_ranges:
        for c_value in config.c_values:
            model = _make_pipeline(
                config,
                c_value=c_value,
                ngram_range=ngram_range,
                class_weight=class_weight,
            )
            model.fit(train["model_text"], train["consensus_label"])
            validation_predicted = (
                _choose_labels(
                    model.classes_,
                    model.predict_proba(validation["model_text"]),
                    thresholds,
                )
                if thresholds
                else model.predict(validation["model_text"])
            )
            score = float(
                f1_score(
                    validation["consensus_label"],
                    validation_predicted,
                    labels=label_order,
                    average="macro",
                    zero_division=0,
                )
            )
            selection_rows.append(
                {
                    "c": c_value,
                    "ngram_min": ngram_range[0],
                    "ngram_max": ngram_range[1],
                    "validation_macro_f1": score,
                    "validation_accuracy": float(
                        (validation["consensus_label"] == validation_predicted).mean()
                    ),
                }
            )
            candidate_key = (c_value, ngram_range)
            if score > best_score or (
                score == best_score and (best_key is None or candidate_key < best_key)
            ):
                best_score = score
                best_model = model
                best_key = candidate_key

    if best_model is None or best_key is None:
        raise RuntimeError("Model selection produced no candidate model")

    selected_c, selected_ngram = best_key
    final_model = _fit_final_model(
        config=config,
        selected_c=selected_c,
        selected_ngram=selected_ngram,
        train=train,
        selected_model=best_model,
        class_weight=class_weight,
    )
    if thresholds:
        final_model = ThresholdedModel(final_model, thresholds)

    validation_predictions = _prediction_table(final_model, validation, config)
    validation_metrics, validation_matrix = _evaluate(
        validation_predictions,
        label_order,
        calibration_bins=config.calibration_bins,
    )

    # Test data is touched only after validation has selected the final candidate.
    test_predictions = _prediction_table(final_model, test, config)
    test_metrics, test_matrix = _evaluate(
        test_predictions,
        label_order,
        calibration_bins=config.calibration_bins,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, output_dir / "model.joblib")
    pd.DataFrame(selection_rows).sort_values(
        ["validation_macro_f1", "ngram_max", "c"],
        ascending=[False, True, True],
    ).to_csv(output_dir / "selection_results.csv", index=False)
    validation_predictions.to_csv(
        output_dir / "validation_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    test_predictions.to_csv(
        output_dir / "test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    validation_matrix.to_csv(output_dir / "validation_confusion_matrix.csv")
    test_matrix.to_csv(output_dir / "test_confusion_matrix.csv")
    _write_json(output_dir / "validation_metrics.json", validation_metrics)
    _write_json(output_dir / "test_metrics.json", test_metrics)
    _write_language_metrics_csv(
        output_dir / "validation_metrics_by_language.csv",
        validation_metrics,
    )
    _write_language_metrics_csv(
        output_dir / "test_metrics_by_language.csv",
        test_metrics,
    )

    run_config = {
        **asdict(config),
        "ngram_ranges": [list(value) for value in config.ngram_ranges],
        "selected_c": selected_c,
        "selected_ngram_range": list(selected_ngram),
        "effective_class_weight": class_weight,
        "decision_rule": (
            "highest eligible class probability; fall back to argmax if none qualify"
            if thresholds
            else "highest class probability"
        ),
        "input_path": str(input_path.resolve()),
        "input_sha256": _sha256(input_path),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "rows_by_split": {
            str(key): int(value)
            for key, value in frame["split"].value_counts().items()
        },
        "labels": label_order,
        "training_rule": "accepted consensus labels; train split only",
        "selection_rule": "highest validation macro F1; deterministic tie-break",
        "test_rule": "IAA test evaluated once after model selection",
        "calibration_rule": (
            "uncalibrated probabilities"
            if config.calibration_method == "none"
            else "calibrator fitted by stratified cross-validation on train only"
        ),
    }
    _write_json(output_dir / "run_config.json", run_config)

    return BaselineRunResult(
        task=config.task,
        text_representation=config.text_representation,
        selected_c=selected_c,
        selected_ngram_range=selected_ngram,
        calibration_method=config.calibration_method,
        validation_macro_f1=float(validation_metrics["macro_f1"]),
        test_macro_f1=float(test_metrics["macro_f1"]),
        output_dir=output_dir,
    )
