# NLI10

NLI10 is a multilingual natural-language-inference dataset for studying whether an English NLI relation is preserved after machine translation. It contains 1,000 aligned premise–hypothesis pairs in English and nine translated languages, with an independent native-speaker judgment for every language version.

The central design distinguishes three things that are often conflated:

1. disagreement with the original dataset label;
2. disagreement already present in an independent English reannotation; and
3. a relation change that appears only in a translated version.

## Dataset at a glance

- **1,000 English source items** drawn from MultiNLI, ANLI, WANLI, NLI-FEVER, and LingNLI.
- **10 language versions**: English plus Arabic, Mandarin, German, Spanish, Portuguese, Thai, Turkish, Urdu, and Cantonese.
- **10,000 human judgments**: one native-speaker annotation per language-item pair.
- **Four sampling strata**: conditionality (300), intensionality (300), modality (300), and comparatives/quantifier scope (100).
- **Two English references**: the original dataset label and an independent native-English annotation.
- **Open-model evaluations**: prediction-level outputs for mDeBERTa-v3-base, XLM-R-large-XNLI, MiniLMv2-L12, and an English-supervised DeBERTa-v3-large baseline.

ChatGPT and Gemini annotations are intentionally **not included** because they are not part of this study.

## Labels

Numeric model annotations use:

| Value | NLI relation |
|---:|---|
| `0` | Entailment |
| `1` | Neutral |
| `2` | Contradiction |

The human workbooks use the text values `Entailment`, `Neutral`, `Contradiction`, and `NonSense`. `NonSense` marks a pair that the annotator found incoherent or uninterpretable; it is not a fourth NLI relation and is excluded from three-class agreement calculations.

## Repository layout

```text
NLI10/
├── data/
│   ├── source/                 # English source items and original labels
│   ├── human/                  # Ten native-speaker annotation workbooks
│   ├── processed/              # Analysis-ready long data and reference summaries
│   ├── audit_tables/           # Detailed human agreement/drift tables
│   └── model_predictions/      # Open-model predictions and evaluation summaries
├── analysis/
│   ├── prepare_annotations.py  # Builds the 10,000-row human table
│   ├── analyze_human_annotations.py # Dual-reference human analysis
│   ├── evaluate_nli_models.py  # Runs the four NLI checkpoints
│   ├── aggregate_model_results.py # Summarizes model predictions
│   ├── manuscript_tables.py    # Recreates reported numeric tables
│   ├── regenerate_figures.py   # Recreates the released paper figures
│   ├── preliminary_arabic_diagnostic.py # Appendix diagnostic figure
│   └── reproduce_release.py    # Deterministic end-to-end entry point
├── notebooks/
│   └── model_evaluation_original.ipynb # Original four-model Colab workflow
├── figures/                    # Current study figures
├── CODE_REPRODUCIBILITY.md
├── AI_ASSISTANCE.md
├── DATA_CARD.md
├── CITATION.cff
└── THIRD_PARTY_NOTICE.md
```

## Languages and file codes

| Code | Language | Role |
|---|---|---|
| `EN` | English | Source-language control |
| `AR` | Arabic | Translation |
| `CN` | Mandarin Chinese | Translation |
| `DE` | German | Translation |
| `ES` | Spanish | Translation |
| `PT` | Portuguese | Translation |
| `TH` | Thai | Translation |
| `TR` | Turkish | Translation |
| `UR` | Urdu | Translation |
| `ZH` | Cantonese | Translation |

`CN` and `ZH` are legacy project codes and are retained so that filenames and analysis outputs remain aligned.

## Important files

- `data/source/clean_base.csv`: one row per English source item.
- `data/human/annotations_*.xlsx`: translated/source text and native-speaker judgment for each language.
- `data/processed/annotations_long.csv`: all human annotations in one 10,000-row analysis table.
- `data/audit_tables/prepared_gold.csv`: translated judgments compared with original dataset labels.
- `data/audit_tables/prepared_en_annot.csv`: translated judgments compared with the native-English annotation.
- `data/model_predictions/*/all_languages_with_predictions.csv`: item-level open-model outputs.

## Quick start

```python
import pandas as pd

items = pd.read_csv("data/source/clean_base.csv")
annotations = pd.read_csv("data/processed/annotations_long.csv")

valid = annotations[annotations["usable"]]
agreement = (
    valid.groupby("language")["match"]
    .mean()
    .sort_values(ascending=False)
)
print(agreement)
```

Install the packages used by the figure script and regenerate the figures with:

```bash
python -m pip install -r analysis/requirements.txt
python analysis/regenerate_figures.py
```

To reproduce the full deterministic processing, statistical-summary, and figure
pipeline from the released human annotations and model predictions, run:

```bash
python analysis/reproduce_release.py
```

The code inventory, model-inference commands, exclusions, and output mapping are
documented in [`CODE_REPRODUCIBILITY.md`](CODE_REPRODUCIBILITY.md).

The original Colab notebook used for the four model runs is archived at
[`notebooks/model_evaluation_original.ipynb`](notebooks/model_evaluation_original.ipynb),
with cell outputs cleared but source code unchanged. The portable
`analysis/evaluate_nli_models.py` script implements the same workflow against the
repository directory structure.

## Interpreting the English-supervised baseline

The DeBERTa checkpoint is [`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli). It was fine-tuned on MultiNLI, FEVER-NLI, ANLI, LingNLI, and WANLI, which are also the five source resources represented in NLI10. It is therefore a source-dataset-matched zero-shot transfer baseline, not an independent control for the effect of multilingual training.

On the 987 items with valid native-English annotations, the model agrees with the original dataset label in **92.2%** of cases and with the native-English annotation in **64.8%**. Among the 365 cases where the two English references disagree, it follows the original label in **314 cases (86.0%)**, the native-English label in **44 (12.1%)**, and the third label in **7 (1.9%)**. This is strong source-label alignment, but it does not by itself establish exact-example memorization. Source-split provenance is required to determine whether any evaluation items appeared in the checkpoint's training split.

Reproduce this audit with:

```bash
python analysis/audit_deberta_source_alignment.py
```

## Recommended use

Use the native-English annotation as the semantic source control when asking whether a translated pair changed relation. Report comparisons against both English references when possible. Do not treat `NonSense` as an NLI class, and always report the valid-item denominator alongside percentages.

## Citation and release status

Citation metadata is provided in `CITATION.cff`. This repository is initially private. Before making it public, confirm collaborator approval and the redistribution terms of every upstream source dataset; see `THIRD_PARTY_NOTICE.md`.

## AI assistance

AI assistants provided limited technical help with LaTeX table/figure formatting
and with programming and debugging code for data processing. The authors reviewed
and verified the resulting code, analyses, and manuscript changes. Full details
are provided in [`AI_ASSISTANCE.md`](AI_ASSISTANCE.md).
