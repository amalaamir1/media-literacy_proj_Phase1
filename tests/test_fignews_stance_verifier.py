"""Split and evidence checks for the FIGNEWS stance experiment."""

import numpy as np
import pandas as pd
import pytest
import json

from scripts.fignews.evaluate_stance_verifier import LABELS, adjust, load_verifier
from scripts.fignews.prepare_stance_review import load_bias_rows, train_queue, validation_queue
from scripts.fignews.parse_stance_responses import parse_responses


def fixture_rows(tmp_path):
    keys = ["B01::English::1::MAIN", "B01::English::2::MAIN", "B01::English::3::IAA"]
    table = pd.DataFrame({
        "post_key": keys,
        "post_uid": ["English::1", "English::2", "English::3"],
        "subtask": ["bias"] * 3,
        "consensus_status": ["accepted"] * 3,
        "consensus_label": ["unbiased", "biased against israel", "unbiased"],
        "evidence_tier": ["silver_consensus"] * 3,
        "source_language": ["English"] * 3,
        "text": ["The minister said it happened.", "Israel's cruel attack", "A report"],
        "english_mt": ["The minister said it happened.", "Israel's cruel attack", "A report"],
        "top_share": [1.0] * 3,
        "text_sha256": ["a", "b", "c"],
    })
    manifest = pd.DataFrame({
        "post_key": keys,
        "post_uid": ["English::1", "English::2", "English::3"],
        "split": ["train", "validation", "test"],
        "bias_target": ["unbiased", "biased against israel", "unbiased"],
    })
    table_path, manifest_path = tmp_path / "table.parquet", tmp_path / "manifest.parquet"
    table.to_parquet(table_path, index=False)
    manifest.to_parquet(manifest_path, index=False)
    return table_path, manifest_path, keys


def test_review_queues_keep_frozen_splits_separate(tmp_path):
    table_path, manifest_path, keys = fixture_rows(tmp_path)
    rows = load_bias_rows(table_path, manifest_path)
    train = train_queue(rows, per_language_label=10, seed=42)
    assert train.post_key.tolist() == [keys[0]]
    errors = pd.DataFrame({
        "post_key": [keys[1]],
        "true_label": ["biased against israel"],
        "predicted_label": ["unbiased"],
    })
    error_path = tmp_path / "errors.csv"
    errors.to_csv(error_path, index=False)
    validation = validation_queue(rows, [error_path])
    assert validation.post_key.tolist() == [keys[1]]
    assert not validation.post_key.isin(train.post_key).any()


def test_existing_split_must_match_manifest(tmp_path):
    table_path, manifest_path, _ = fixture_rows(tmp_path)
    table = pd.read_parquet(table_path)
    table["split"] = ["validation", "train", "test"]
    table.to_parquet(table_path, index=False)
    with pytest.raises(ValueError, match="Existing split"):
        load_bias_rows(table_path, manifest_path)


def test_verifier_requires_exact_publisher_evidence_and_can_change_decision(tmp_path):
    pred = pd.DataFrame({
        "post_key": ["a", "b"],
        "text": ["Israel's cruel attack", "The minister said it happened."],
        "english_mt": ["Israel's cruel attack", "The minister said it happened."],
    })
    verifier = pd.DataFrame({
        "post_key": ["a", "b"],
        "voice": ["publisher", "attributed"],
        "target": ["israel", "none"],
        "evidence_span": ["cruel attack", ""],
        "confidence": [0.9, 0.9],
    })
    verifier_path = tmp_path / "verifier.csv"
    verifier.to_csv(verifier_path, index=False)
    checked = load_verifier(verifier_path, pred)
    base = np.array([[0.1, 0.4, 0.0, 0.0, 0.5], [0.0, 0.6, 0.0, 0.0, 0.4]])
    adjusted = adjust(base, checked, strength=2.0, min_confidence=0.8)
    assert list(np.asarray(LABELS)[adjusted.argmax(axis=1)]) == ["biased against israel", "unbiased"]
    verifier.loc[0, "evidence_span"] = "made-up evidence"
    verifier.to_csv(verifier_path, index=False)
    with pytest.raises(ValueError, match="absent from post text"):
        load_verifier(verifier_path, pred)


def test_neutral_reporting_has_no_target_or_evidence(tmp_path):
    pred = pd.DataFrame({
        "post_key": ["a"],
        "text": ["The ministers met on Tuesday."],
        "english_mt": ["The ministers met on Tuesday."],
    })
    verifier = pd.DataFrame({
        "post_key": ["a"], "voice": ["neutral"], "target": ["none"],
        "evidence_span": [""], "confidence": [0.9],
    })
    path = tmp_path / "verifier.csv"
    verifier.to_csv(path, index=False)
    checked = load_verifier(path, pred)
    base = np.array([[0.0, 0.6, 0.0, 0.0, 0.4]])
    adjusted = adjust(base, checked, strength=2.0, min_confidence=0.8)
    assert LABELS[adjusted.argmax(axis=1)[0]] == "unbiased"
    verifier.loc[0, "evidence_span"] = "The ministers"
    verifier.to_csv(path, index=False)
    with pytest.raises(ValueError, match="needs target=none and no evidence"):
        load_verifier(path, pred)


def test_raw_response_parser_rejects_malformed_json_and_invalid_voice():
    blind = pd.DataFrame({
        "post_key": ["a"], "text": ["The ministers met."],
        "english_mt": ["The ministers met."],
    })
    valid = {"post_key": "a", "voice": "neutral", "target": "none", "evidence_span": "", "confidence": 0.9}
    raw = pd.DataFrame({"post_key": ["a"], "response": [json.dumps(valid)]})
    assert parse_responses(raw, blind).voice.tolist() == ["neutral"]
    valid["voice"] = "publisher"
    raw.loc[0, "response"] = json.dumps(valid)
    with pytest.raises(ValueError, match="publisher needs named target"):
        parse_responses(raw, blind)
    raw.loc[0, "response"] = '{"broken":'
    with pytest.raises(ValueError, match="invalid responses"):
        parse_responses(raw, blind)
