# Code and reproducibility

This repository contains the code used to prepare the released tables, evaluate
the four open NLI checkpoints, compute the reported statistics, and regenerate
the manuscript figures. The separate mechanistic-interpretability experiments
developed outside this paper are intentionally not included in this release.

## Environment

The deterministic data-processing and figure pipeline was checked with Python
3.12. Install its dependencies with:

```bash
python -m pip install -r analysis/requirements.txt
```

Model inference additionally requires PyTorch and Transformers:

```bash
python -m pip install -r analysis/requirements-models.txt
```

## End-to-end deterministic reproduction

The released prediction CSVs make it possible to reproduce the paper without
downloading or rerunning the four large checkpoints:

```bash
python analysis/reproduce_release.py
```

This runs the following steps in order:

| Script | Purpose |
|---|---|
| `prepare_annotations.py` | Converts the ten native-speaker workbooks into the 10,000-row long table. |
| `analyze_human_annotations.py` | Regenerates dual-reference agreement, drift, transition, phenomenon, and pairwise-human tables. |
| `aggregate_model_results.py` | Recomputes accuracy, macro-F1, class counts, and reports from item-level model predictions. |
| `audit_deberta_source_alignment.py` | Quantifies the English-supervised DeBERTa checkpoint's alignment with the two English references. |
| `manuscript_tables.py` | Produces the compact agreement/Kappa/MCC, variability, phenomenon, global, and model-human manuscript tables. |
| `regenerate_figures.py` | Recreates the seven current paper figures from released tables and predictions. |
| `preliminary_arabic_diagnostic.py` | Recreates the preliminary 5,000-pair Arabic LingNLI appendix diagnostic from its released confusion counts. |
| `validate_release.py` | Checks item counts, IDs, labels, workbooks, processed data, and prediction sets. |

Generated manuscript tables are written to `data/manuscript_tables/`; figures
are written to `figures/`.

## Rerunning model inference

The original model-running code is preserved in
[`notebooks/model_evaluation_original.ipynb`](notebooks/model_evaluation_original.ipynb).
It is the supplied Colab notebook used for the four experiments; its source cells
are unchanged, while execution outputs and counts were cleared for a smaller,
safer repository artifact. The notebook uses `/content/HumanA` and
`/content/Reports` paths.

The four evaluated checkpoints are declared explicitly in
`analysis/evaluate_nli_models.py`, including the model-specific logit order. To
validate the input workbooks without downloading a model:

```bash
python analysis/evaluate_nli_models.py --model all --dry-run
```

To rerun one checkpoint:

```bash
python analysis/evaluate_nli_models.py --model mdeberta --batch-size 32
```

Valid model keys are `mdeberta`, `xlmr`, `minilm`, and `deberta`. Use
`--model all` to run all four. Device selection is automatic, or can be set with
`--device cpu`, `--device mps`, or `--device cuda`.

The inference stage writes one prediction file per language plus a combined
10,000-row file. Run `aggregate_model_results.py` afterward to regenerate the
evaluation summaries.

## Reference conditions and exclusions

- `gold` means the original English benchmark label.
- `en_annot` means the independent native-English annotation.
- `NonSense` is not treated as a fourth NLI class.
- English is excluded from target-language drift estimates and reported
  separately as a monolingual comparison.
- Counts and metrics are computed only where both compared labels are valid
  Entailment/Neutral/Contradiction values, unless a table explicitly reports
  exclusions.

## Preliminary diagnostic

The Arabic LingNLI examples used for the preliminary appendix diagnostic are
third-party data and are not redistributed here. The aggregate 3-by-3 confusion
counts are retained in `preliminary_arabic_diagnostic.py`, which verifies the
reported 5,000-item denominator, 58.14% exact agreement, and 57.63 macro-F1.

## AI assistance

See [`AI_ASSISTANCE.md`](AI_ASSISTANCE.md) for the paper's technical-assistance
disclosure and verification responsibilities.
