# FIGNEWS evidence-aware bias experiment

## Objective

Separate a post's own framing from a reported event or an attributed claim before changing the five-class FIGNEWS bias prediction. This is an experiment, not an automatic correction to the dataset labels.

Two FIGNEWS annotation teams explicitly distinguish factual reporting and attributed quotes from a post's own loaded language, while noting that framing may still affect bias. Their guidelines differ in edge cases, so a quote is not automatically unbiased.

- [GroningenAnnotatesGaza, FIGNEWS 2024](https://aclanthology.org/2024.arabicnlp-1.68/)
- [NLPColab, FIGNEWS 2024](https://aclanthology.org/2024.arabicnlp-1.61/)

## Annotation fields

For each post, record:

| Field | Allowed values | Meaning |
| --- | --- | --- |
| `review_voice` | `publisher`, `attributed`, `neutral`, `mixed`, `unclear` | Whose evaluative framing is present? |
| `review_evidence_span` | Exact words from original or translated post | Words that support the publisher's stance; blank if none |
| `review_target` | `israel`, `palestine`, `both`, `others`, `none`, `unclear` | Target of the publisher's framing |
| `review_bias_label` | FIGNEWS label or `unclear` | Human review decision under the agreed rubric |
| `review_translation_ok` | `yes`, `no`, `unsure` | Whether English translation preserves the original meaning |
| `review_notes`, `reviewer_id` | Free text | Disagreements and provenance |

Treat casualty counts, legal proceedings, protests, and attributed allegations as content to inspect, not as automatic evidence for either bias label. If the publisher adds its own loaded description, capture the exact words. Mark plain factual reporting `neutral`; mark a reported evaluative claim with no publisher endorsement `attributed`. If the post both reports and editorializes, mark `mixed`. Preserve the original consensus label even when a reviewer disagrees.

## Split-safe preparation

`prepare_stance_review.py` uses a frozen `split_manifest.parquet` and the modeling table. It verifies post IDs and accepted labels before generating:

- `train_stance_review.csv`: stratified training posts for human annotation; includes both posts with reporting-language cues and posts without them. These cues only control sampling.
- `validation_error_review.csv`: optional separate audit of exported validation mistakes. Never merge these rows into training while evaluating on the same validation split.
- `review_manifest.json`: SHA-256 provenance and selection counts.

Run with the project's Python environment:

```bash
python scripts/fignews/prepare_stance_review.py \
  --input /Volumes/media_literacy/fignews/pipeline_files/modeling_table_with_splits.parquet \
  --manifest /Volumes/media_literacy/fignews/pipeline_files/split_manifest.parquet \
  --output-dir /Volumes/media_literacy/fignews/pipeline_files/stance_review/run_01
```

The locally produced queue has 295 training posts: 75 each for Israel, Palestine, and unbiased, 64 against others, and all 6 available training examples against both. The optional error queue contains the 25 supplied Israel misses and 69 supplied false positives.

## Blind verifier experiment

Export all accepted validation inputs **without labels or blend predictions**:

```bash
python scripts/fignews/evaluate_stance_verifier.py \
  --input /Volumes/media_literacy/fignews/pipeline_files/modeling_table_with_splits.parquet \
  --manifest /Volumes/media_literacy/fignews/pipeline_files/split_manifest.parquet \
  export --output /Volumes/media_literacy/fignews/pipeline_files/stance_review/validation_blind_inputs.csv
```

The verifier, whether a human reviewer or an instruction model, must produce one row per post with exactly these columns:

```csv
post_key,voice,target,evidence_span,confidence
```

Definitions:

- `publisher`: the post itself asserts evaluative framing. `target` must be one of `israel`, `palestine`, `both`, or `others`, and `evidence_span` must be an exact excerpt from the post.
- `neutral`: straightforward event reporting without clear evaluative framing. Set `target=none` and leave `evidence_span` blank.
- `attributed`: an evaluative claim is only reported or quoted, with no clear publisher endorsement. Set `target=none` and leave `evidence_span` blank.
- `mixed`: both attribution and publisher framing, but they cannot be cleanly separated. The current fusion experiment leaves the blend prediction unchanged.
- `unclear`: insufficient evidence. The current fusion experiment leaves the blend prediction unchanged.
- `confidence`: number from 0 to 1 representing confidence in the voice and target decision, not confidence that the claim is factually true.

Do not show consensus labels or blend predictions to the verifier. Require an exact publisher evidence span so its decision can be audited.
The [prototype verifier prompt](fignews_verifier_prompt.md) states these rules for an instruction model.
Before running the full batch, save a small `ai_query` pilot as a CSV with
`post_key,response` columns and validate it:

```bash
python scripts/fignews/parse_stance_responses.py \
  --raw /Volumes/media_literacy/fignews/pipeline_files/stance_review/run_01/pilot_raw.csv \
  --blind-inputs /Volumes/media_literacy/fignews/pipeline_files/stance_review/run_01/validation_blind_inputs.csv \
  --output /Volumes/media_literacy/fignews/pipeline_files/stance_review/run_01/pilot_verifier.csv \
  --expected-count 5
```

The parser rejects invalid JSON, unsupported voice/target pairs, and publisher
evidence not present in the post. For the full run, pass `--expected-count 1558`
and save to `validation_verifier.csv`.

Once the verifier has processed **all** accepted validation rows and the full blend `validation_predictions.csv` is available, evaluate a grid of bounded log-probability adjustments:

```bash
python scripts/fignews/evaluate_stance_verifier.py \
  --input /Volumes/media_literacy/fignews/pipeline_files/modeling_table_with_splits.parquet \
  --manifest /Volumes/media_literacy/fignews/pipeline_files/split_manifest.parquet \
  evaluate \
  --predictions /Volumes/media_literacy/fignews/pipeline_files/blend_runs/run_01/validation_predictions.csv \
  --verifier /Volumes/media_literacy/fignews/pipeline_files/stance_review/validation_verifier.csv \
  --output-dir /Volumes/media_literacy/fignews/pipeline_files/stance_review/verifier_eval_01
```

At confidence at least 0.8, the experiment adds a tunable log-score to the verifier's supported class: the identified target for `publisher`, or `unbiased` for `attributed` or `neutral`. It then normalizes probabilities and compares strengths 0, 0.5, 1, 1.5, 2, and 3 on the full validation set. Strength 0 is the existing blend. Report accuracy, macro F1, Israel precision/recall/F1, false positives, false negatives, and changed predictions. If no strength improves the chosen metric, keep the original blend.

This is a diagnostic prototype. It does not replace supervised training or prove that the verifier understands framing. Human review of a balanced sample and an untouched test evaluation are required before adopting a revised detector. Validation posts cannot be used to train the verifier while this validation score is being reported.
