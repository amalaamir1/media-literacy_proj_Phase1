from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from modeling.fignews.baseline import (
    BaselineConfig,
    BaselineDataError,
    _choose_labels,
    _class_weight_for_train,
    prepare_task_frame,
    run_baseline_experiment,
)
from scripts.fignews.train_baseline import parse_multipliers, parse_thresholds


def sample_table() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    assignments = [
        ("train", "unbiased", "not propaganda"),
        ("train", "biased against israel", "propaganda"),
        ("train", "unbiased", "not propaganda"),
        ("train", "biased against israel", "propaganda"),
        ("validation", "unbiased", "not propaganda"),
        ("validation", "biased against israel", "propaganda"),
        ("test", "unbiased", "not propaganda"),
        ("test", "biased against israel", "propaganda"),
    ]

    for index, (split, bias_label, propaganda_label) in enumerate(assignments):
        for task, label in (
            ("bias", bias_label),
            ("propaganda", propaganda_label),
        ):
            rows.append(
                {
                    "post_key": f"post-{index}",
                    "post_uid": f"English::{index}",
                    "subtask": task,
                    "consensus_status": "accepted",
                    "consensus_label": label,
                    "source_language": "Arabic" if index % 2 else "English",
                    "type": "IAA" if split == "test" else "MAIN",
                    "split": split,
                    "evidence_tier": (
                        "gold_iaa" if split == "test" else "silver_consensus"
                    ),
                    "text": f"original example {index}",
                    "english_mt": f"english example {index}",
                    "arabic_mt": f"arabic example {index}",
                }
            )

    rows.append(
        {
            "post_key": "excluded",
            "post_uid": "English::excluded",
            "subtask": "bias",
            "consensus_status": "tie",
            "consensus_label": None,
            "source_language": "English",
            "type": "MAIN",
            "split": "train",
            "evidence_tier": "uncertain",
            "text": "do not train on this",
            "english_mt": "do not train on this",
            "arabic_mt": "do not train on this",
        }
    )
    return pd.DataFrame(rows)


def test_prepare_filters_task_and_accepted_labels() -> None:
    result = prepare_task_frame(sample_table(), BaselineConfig(task="bias"))

    assert len(result) == 8
    assert set(result["subtask"]) == {"bias"}
    assert set(result["consensus_status"]) == {"accepted"}
    assert "excluded" not in set(result["post_key"])


def test_english_representation_uses_translation() -> None:
    config = BaselineConfig(task="propaganda", text_representation="english_translation")
    result = prepare_task_frame(sample_table(), config)

    assert result["model_text"].str.startswith("english example").all()


def test_missing_required_column_is_rejected() -> None:
    frame = sample_table().drop(columns="split")

    with pytest.raises(BaselineDataError, match="split"):
        prepare_task_frame(frame, BaselineConfig(task="bias"))


def test_missing_partition_is_rejected() -> None:
    frame = sample_table().loc[lambda value: value["split"].ne("test")]

    with pytest.raises(BaselineDataError, match="missing splits"):
        prepare_task_frame(frame, BaselineConfig(task="bias"))


def test_end_to_end_run_saves_reproducible_artifacts(tmp_path) -> None:
    input_path = tmp_path / "modeling_table_with_splits.parquet"
    sample_table().to_parquet(input_path, index=False)
    config = BaselineConfig(
        task="propaganda",
        min_df=1,
        c_values=(1.0,),
        ngram_ranges=((1, 1),),
    )

    result = run_baseline_experiment(
        input_path=input_path,
        output_root=tmp_path / "artifacts",
        config=config,
    )

    assert result.task == "propaganda"
    assert (result.output_dir / "model.joblib").exists()
    assert (result.output_dir / "run_config.json").exists()
    assert (result.output_dir / "validation_metrics.json").exists()
    assert (result.output_dir / "test_metrics.json").exists()
    assert (result.output_dir / "test_predictions.csv").exists()
    assert (result.output_dir / "test_metrics_by_language.csv").exists()

    predictions = pd.read_csv(result.output_dir / "test_predictions.csv")
    assert "model_text" not in predictions.columns
    assert "max_class_probability" in predictions.columns
    metrics = json.loads(
        (result.output_dir / "test_metrics.json").read_text(encoding="utf-8")
    )
    assert set(metrics["metrics_by_language"]) == {"Arabic", "English"}
    assert "expected_calibration_error" in metrics
    assert "multiclass_brier_score" in metrics


def test_split_partition_contract_is_enforced() -> None:
    frame = sample_table()
    frame.loc[
        frame["split"].eq("test") & frame["subtask"].eq("bias"),
        "type",
    ] = "MAIN"

    with pytest.raises(BaselineDataError, match="Split/partition contract"):
        prepare_task_frame(frame, BaselineConfig(task="bias"))


def test_evidence_tier_policy_is_explicit() -> None:
    frame = sample_table()
    frame.loc[
        frame["split"].eq("train")
        & frame["subtask"].eq("propaganda")
        & frame["consensus_label"].eq("propaganda"),
        "evidence_tier",
    ] = "bronze_single"
    config = BaselineConfig(
        task="propaganda",
        eligible_evidence_tiers=("silver_consensus", "gold_iaa"),
    )

    with pytest.raises(BaselineDataError, match="at least two labels"):
        prepare_task_frame(frame, config)


def test_sigmoid_calibration_is_fitted_on_training_data(tmp_path) -> None:
    input_path = tmp_path / "modeling_table_with_splits.parquet"
    sample_table().to_parquet(input_path, index=False)
    config = BaselineConfig(
        task="propaganda",
        min_df=1,
        c_values=(1.0,),
        ngram_ranges=((1, 1),),
        calibration_method="sigmoid",
        calibration_cv=2,
    )

    result = run_baseline_experiment(
        input_path=input_path,
        output_root=tmp_path / "artifacts",
        config=config,
    )

    run_config = json.loads(
        (result.output_dir / "run_config.json").read_text(encoding="utf-8")
    )
    assert result.calibration_method == "sigmoid"
    assert run_config["calibration_method"] == "sigmoid"
    assert "train only" in run_config["calibration_rule"]


def test_class_weight_power_and_threshold_decision() -> None:
    train = pd.DataFrame({"consensus_label": ["unbiased"] * 8 + ["biased"] * 2})
    assert _class_weight_for_train(train, 0.0) is None
    assert _class_weight_for_train(train, 1.0) == "balanced"
    weights = _class_weight_for_train(train, 0.5)
    assert isinstance(weights, dict)
    assert weights["biased"] > weights["unbiased"]
    adjusted = _class_weight_for_train(train, 0.5, (("biased", 0.5),))
    assert isinstance(adjusted, dict)
    assert adjusted["biased"] == weights["biased"] * 0.5
    with pytest.raises(BaselineDataError, match="between 0 and 1"):
        _class_weight_for_train(train, 1.1)

    classes = np.array(["biased", "unbiased"])
    probabilities = np.array([[0.6, 0.4], [0.8, 0.2]])
    assert _choose_labels(classes, probabilities, {"biased": 0.7}).tolist() == [
        "unbiased",
        "biased",
    ]
    assert _choose_labels(
        classes, probabilities, {"biased": 0.9, "unbiased": 0.9}
    ).tolist() == ["biased", "biased"]


def test_threshold_cli_parser_rejects_bad_labels() -> None:
    assert parse_thresholds(["biased against israel=0.4"]) == (
        ("biased against israel", 0.4),
    )
    with pytest.raises(ValueError, match="Unknown label"):
        parse_thresholds(["other=0.4"])
    assert parse_multipliers(["biased against israel=0.75"]) == (
        ("biased against israel", 0.75),
    )
    with pytest.raises(ValueError, match="positive and finite"):
        parse_multipliers(["biased against israel=0"])


def test_saved_model_applies_configured_threshold(tmp_path) -> None:
    input_path = tmp_path / "modeling_table_with_splits.parquet"
    sample_table().to_parquet(input_path, index=False)
    config = BaselineConfig(
        task="propaganda",
        min_df=1,
        c_values=(1.0,),
        ngram_ranges=((1, 1),),
        class_weight_power=0.5,
        class_weight_multipliers=(("propaganda", 0.75),),
        min_class_probabilities=(("propaganda", 1.0),),
    )
    result = run_baseline_experiment(
        input_path=input_path,
        output_root=tmp_path / "artifacts",
        config=config,
    )
    run_config = json.loads((result.output_dir / "run_config.json").read_text())
    assert run_config["class_weight_power"] == 0.5
    assert run_config["class_weight_multipliers"] == [["propaganda", 0.75]]
    assert run_config["effective_class_weight"] is not None
    assert run_config["min_class_probabilities"] == [["propaganda", 1.0]]
    selection = pd.read_csv(result.output_dir / "selection_results.csv")
    assert "validation_accuracy" in selection.columns

    test = prepare_task_frame(sample_table(), config).loc[lambda x: x.split.eq("test")]
    saved_model = joblib.load(result.output_dir / "model.joblib")
    predictions = pd.read_csv(result.output_dir / "test_predictions.csv")
    assert saved_model.predict(test.model_text).tolist() == predictions.predicted_label.tolist()
    assert "predicted_class_probability" in predictions.columns
    assert set(predictions.predicted_label).issubset({"propaganda", "not propaganda"})
