# Media Literacy Project — Phase 1

This repository implements the FIGNEWS portion of Phase 1: validated source
loading, annotation consensus, post-level train/validation/test splits, and
multilingual TF-IDF plus logistic-regression baselines for bias and propaganda.

The classifier outputs are specialist signals. They do not establish factual
truth, author intent, or a universal propaganda verdict.

## Repository layout

```text
data/raw/fignews/       Original FIGNEWS release files
data/processed/fignews/ Generated modeling and split tables (ignored)
artifacts/              Generated profiles, models, metrics, and exports (ignored)
src/data/fignews/       FIGNEWS schemas, loading, consensus, and splitting
src/modeling/fignews/   Baseline training and evaluation
scripts/fignews/        Parameterized command-line entry points
tests/                  Unit and data-contract tests
```

## Setup

Python 3.11–3.13 is supported. Create and activate a virtual environment, then
install the project and development dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`pyproject.toml` is the dependency source of truth. `requirements.txt` installs
the project in editable mode with its test dependencies, so no manual
`PYTHONPATH` setting is required.

## Validate the code

```powershell
python -m pytest
```

## Run the FIGNEWS baseline pipeline

Run commands from the repository root.

### 1. Build the modeling table

```powershell
python -m scripts.fignews.build_processed
```

Defaults:

- input votes: `data/raw/fignews/FIGNEWS-2024-ALL-CLEAN-FLAT.tsv`
- MAIN text: `data/raw/fignews/FIGNEWS-2024-TEXT-MAIN.tsv`
- IAA text: `data/raw/fignews/FIGNEWS-2024-TEXT-IAA.tsv`
- output: `data/processed/fignews/modeling_table.parquet`
- profile: `artifacts/profiles/fignews_modeling_table_profile.json`
- consensus: minimum agreement `0.60`, minimum votes `1`

Every path and consensus setting can be overridden:

```powershell
python -m scripts.fignews.build_processed `
  --flat-votes <flat-vote-file> `
  --main-text <main-text-file> `
  --iaa-text <iaa-text-file> `
  --output <modeling-table.parquet> `
  --profile <profile.json> `
  --min-agreement 0.60 `
  --min-votes 1
```

The profile records source paths, source SHA-256 values, schema version, and
the consensus policy. Existing outputs are protected unless `--overwrite` is
explicitly supplied.

### 2. Create post-level splits

```powershell
python -m scripts.fignews.create_splits
```

MAIN posts are deterministically divided into train and validation. IAA posts
are reserved for test. Both task rows for a post always receive the same split.
The split profile records the input hash and a content-stable manifest hash.
The allocation hash uses `seed` and `post_uid`; changing the legacy `post_key`
does not change split membership. This is a new split policy, so the historical
reference metrics below do not describe runs produced by this policy.

Paths and split settings are configurable through `--input`, `--output-dir`,
`--profile`, `--validation-fraction`, `--seed`, and `--min-stratum-size`.
Existing split outputs are protected unless `--overwrite` is supplied.

### 3. Train both baselines

```powershell
python -m scripts.fignews.train_baseline --task both
```

The default policy trains on accepted `bronze_single`, `silver_consensus`, and
`gold_iaa` rows. This reproduces the established baseline. To exclude
single-vote labels in a new policy run:

```powershell
python -m scripts.fignews.train_baseline `
  --task both `
  --eligible-evidence-tiers silver_consensus gold_iaa `
  --output-root <new-output-directory>
```

Existing task output directories are not overwritten unless `--overwrite` is
explicitly supplied. Prefer a new output root for policy experiments.

Class weighting and per-label decision thresholds can be varied in separate
validation experiments. The defaults (`--class-weight-power 1` and no
thresholds) preserve the reference decision policy. A power of `0` disables
balancing; `0.5` gives intermediate weights. A per-label multiplier changes
one class weight after applying that power. For example:

```powershell
python -m scripts.fignews.train_baseline `
  --task bias `
  --text-representation english_translation `
  --class-weight-power 0.5 `
  --class-weight-multiplier "biased against israel=0.75" `
  --min-class-probability "biased against israel=0.4" `
  --output-root <new-output-directory>
```

Repeat `--min-class-probability` for other labels. A label below its threshold
is replaced by the highest-probability eligible label; if none qualify, the
original highest-probability label wins. No new output tag is introduced.
Candidate selection applies the same decision policy to validation rows.
`selection_results.csv` records validation macro F1 and accuracy; the saved
model applies the thresholds when loaded. Keep a separate output directory for
each setting and select using validation metrics, not IAA test scores.

To run the reference and consensus-only policies side by side:

```powershell
python -m scripts.fignews.compare_training_policies
```

The comparison uses sigmoid calibration by default, writes each policy to a
separate artifact directory, and saves `policy_comparison.csv` with row counts,
validation/test scores, calibration diagnostics, and deltas from the reference
policy. Use `--calibration-method none` to compare the original uncalibrated
models instead.

### 4. Evaluate languages and probability quality

Every baseline run now writes `validation_metrics_by_language.csv` and
`test_metrics_by_language.csv`. These include per-language taxonomy macro F1,
observed-support macro F1, accuracy, label support, multiclass Brier score, log
loss, and expected calibration error. Aggregate JSON metrics contain the same
probability diagnostics.

Calibration is opt-in for ordinary baseline runs and never uses validation or
test labels. It is fitted by stratified cross-validation within the training
split:

```powershell
python -m scripts.fignews.train_baseline `
  --task both `
  --calibration-method sigmoid `
  --output-root <new-output-directory>
```

Keep `--calibration-method none` when exact reproduction of the original
baseline is required. Prefer sigmoid over isotonic for the current dataset
unless a separate validation experiment demonstrates that isotonic calibration
is more reliable.

## Historical reference results (legacy `post_key` split policy)

| Task | Validation macro F1 | IAA-test macro F1 |
|---|---:|---:|
| Bias, five classes | 0.433 | 0.362 |
| Propaganda, binary | 0.661 | 0.679 |

Bias test results require caution: two taxonomy classes have zero accepted IAA
examples. Evaluation artifacts therefore include both taxonomy-wide macro F1
and observed-support macro F1. Saved maximum class probabilities are
uncalibrated and must not be presented as user confidence.

## Evidence-aware bias experiment

The [stance verifier experiment](docs/fignews_stance_verifier.md) prepares
split-safe review queues and evaluates whether a structured attribution and
evidence pass improves the existing five-class blend. It does not change the
FIGNEWS consensus labels or the frozen split manifest.

## Data contracts

- The FIGNEWS 2024 release headers are checked exactly.
- Source identity fields must be non-empty and cannot contain the reserved
  `::` separator.
- `post_uid` is `source_language::id` and must map one-to-one to the legacy
  `post_key` throughout this release.
- Partitions are limited to MAIN and IAA; source languages are limited to the
  five languages in this release.
- Long annotation labels must belong to the corresponding task taxonomy.
- Vote and source metadata must agree before they are joined.
- Export-only annotation columns from source-text files are not included in the
  modeling table.
- Split manifests must match the modeling-table post keys exactly.
- Train/validation rows must come from MAIN and test rows from IAA.

`post_uid` is the operational post identifier for consensus grouping, source
joining, split allocation, and split attachment. Regenerate the modeling table,
split manifest, and baseline artifacts together before comparing local and
Databricks runs. Existing generated split artifacts use the historical policy.

`post_key` remains the compatibility identifier
`batch::source_language::id::type`. It is retained so existing splits,
predictions, and artifacts remain linkable. New outputs also carry the simpler
`post_uid` (`source_language::id`). In Databricks, a deterministic GUID can be
added alongside `post_uid` using the dataset release, language, and source ID;
the GUID should not replace these lineage fields.

## Optional Unicode-safe Excel copies

Excel exports are for human inspection only; the pipeline always reads the
original TSV files.

```powershell
python -m scripts.fignews.convert_tsv_to_xlsx
```

Use `--raw-dir`, `--output-dir`, and `--files` to override locations or select
files. Existing exports are protected unless `--overwrite` is supplied.
