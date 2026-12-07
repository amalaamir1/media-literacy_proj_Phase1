"""Parse and validate raw ai_query responses before FIGNEWS verifier evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

if __package__:
    from .evaluate_stance_verifier import TARGET_LABEL, TARGETS, VOICES
else:
    from evaluate_stance_verifier import TARGET_LABEL, TARGETS, VOICES


FIELDS = ("post_key", "voice", "target", "evidence_span", "confidence")


def parse_responses(raw: pd.DataFrame, blind: pd.DataFrame) -> pd.DataFrame:
    if not {"post_key", "response"}.issubset(raw.columns):
        raise ValueError("Raw file must have post_key,response columns")
    if not {"post_key", "text", "english_mt"}.issubset(blind.columns):
        raise ValueError("Blind file must have post_key,text,english_mt columns")
    if raw.post_key.isna().any() or not raw.post_key.is_unique:
        raise ValueError("Raw file needs unique non-null post keys")
    if blind.post_key.isna().any() or not blind.post_key.is_unique:
        raise ValueError("Blind file needs unique non-null post keys")
    if not set(raw.post_key).issubset(set(blind.post_key)):
        raise ValueError("Raw response keys must be in blind inputs")
    sources = blind.set_index("post_key")
    parsed, errors = [], []
    for row in raw.itertuples(index=False):
        try:
            obj = json.loads(row.response)
            if not isinstance(obj, dict) or not set(FIELDS).issubset(obj):
                raise ValueError("missing JSON fields")
            if obj["post_key"] != row.post_key:
                raise ValueError("response post_key mismatch")
            voice, target = obj["voice"], obj["target"]
            span = obj["evidence_span"]
            confidence = obj["confidence"]
            if voice not in VOICES or target not in TARGETS:
                raise ValueError("invalid voice or target")
            if not isinstance(span, str) or isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
                raise ValueError("invalid evidence span or confidence")
            if voice == "publisher":
                if target not in TARGET_LABEL or not span.strip():
                    raise ValueError("publisher needs named target and evidence")
                source = sources.loc[row.post_key]
                if span.casefold() not in str(source.text).casefold() and span.casefold() not in str(source.english_mt).casefold():
                    raise ValueError("publisher evidence is absent from post")
            if voice in {"neutral", "attributed"} and (target != "none" or span.strip()):
                raise ValueError("neutral/attributed needs target=none and empty evidence")
            parsed.append({key: obj[key] for key in FIELDS})
        except (json.JSONDecodeError, ValueError, TypeError, KeyError) as exc:
            errors.append(f"{row.post_key}: {exc}")
    if errors:
        raise ValueError(f"{len(errors)} invalid responses:\n" + "\n".join(errors[:30]))
    return pd.DataFrame(parsed, columns=FIELDS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="CSV with post_key,response")
    parser.add_argument("--blind-inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-count", type=int)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    raw = pd.read_csv(args.raw, dtype={"post_key": str})
    blind = pd.read_csv(args.blind_inputs, dtype={"post_key": str})
    if args.expected_count is not None and len(raw) != args.expected_count:
        raise ValueError(f"Expected {args.expected_count} rows, got {len(raw)}")
    parsed = parse_responses(raw, blind)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    parsed.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(json.dumps({"output": str(args.output), "valid_rows": len(parsed)}))


if __name__ == "__main__":
    main()
