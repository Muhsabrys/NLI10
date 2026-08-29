"""Run the four released NLI checkpoints on all ten human-annotation files.

This is the GPU-intensive stage.  The deterministic downstream summaries and
figures can be regenerated from the released prediction CSVs without rerunning
the models.

Examples:

    python analysis/evaluate_nli_models.py --model mdeberta
    python analysis/evaluate_nli_models.py --model all --batch-size 32
    python analysis/evaluate_nli_models.py --model all --dry-run
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, LANGUAGE_CODES, NLI_LABELS, normalize_label, require_columns


@dataclass(frozen=True)
class ModelSpec:
    display_name: str
    checkpoint: str
    output_directory: str
    logit_labels: tuple[str, str, str]


MODELS = {
    "mdeberta": ModelSpec(
        "mDeBERTa-v3-base",
        "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
        "HumanA_mDeBERTa_predictions",
        ("entailment", "neutral", "contradiction"),
    ),
    "xlmr": ModelSpec(
        "XLM-R-large-XNLI",
        "joeddav/xlm-roberta-large-xnli",
        "HumanA_XLMR_large_XNLI_predictions",
        ("contradiction", "neutral", "entailment"),
    ),
    "minilm": ModelSpec(
        "MiniLMv2-L12",
        "MoritzLaurer/multilingual-MiniLMv2-L12-mnli-xnli",
        "HumanA_MiniLMv2_L12_predictions",
        ("entailment", "neutral", "contradiction"),
    ),
    "deberta": ModelSpec(
        "DeBERTa-v3-large (EN-supervised)",
        "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
        "HumanA_DeBERTa_v3_large_predictions",
        ("entailment", "neutral", "contradiction"),
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[*MODELS, "all"], default="all")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--device", default=None, help="Examples: cpu, mps, cuda, cuda:0")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs without loading models")
    return parser.parse_args()


def load_language(language: str) -> pd.DataFrame:
    path = DATA / "human" / f"annotations_{language}.xlsx"
    frame = pd.read_excel(path, sheet_name="Annotations", dtype={"id": str})
    require_columns(frame, {"id", "premise", "hypothesis", "relation"}, path)
    frame["human_label"] = frame["relation"].map(normalize_label)
    frame["language"] = language
    return frame


def choose_device(requested: str | None) -> str:
    import torch

    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def evaluate(spec: ModelSpec, args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = choose_device(args.device)
    print(f"Loading {spec.checkpoint} on {device}")
    tokenizer = AutoTokenizer.from_pretrained(spec.checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(spec.checkpoint)
    model.to(device)
    model.eval()
    output_directory = DATA / "model_predictions" / spec.output_directory
    output_directory.mkdir(parents=True, exist_ok=True)

    canonical_indices = [spec.logit_labels.index(label) for label in NLI_LABELS]
    all_languages: list[pd.DataFrame] = []
    for language in LANGUAGE_CODES:
        frame = load_language(language)
        probability_batches: list[np.ndarray] = []
        for start in range(0, len(frame), args.batch_size):
            batch = frame.iloc[start : start + args.batch_size]
            encoded = tokenizer(
                batch["premise"].fillna("").tolist(),
                batch["hypothesis"].fillna("").tolist(),
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            with torch.inference_mode():
                logits = model(**encoded).logits
                probabilities = torch.softmax(logits, dim=-1).detach().cpu().float().numpy()
            probability_batches.append(probabilities[:, canonical_indices])

        probabilities = np.concatenate(probability_batches)
        predicted_indices = probabilities.argmax(axis=1)
        predicted_labels = np.asarray(NLI_LABELS, dtype=object)[predicted_indices]
        valid_human = frame["human_label"].isin(NLI_LABELS)
        result = pd.DataFrame(
            {
                "id": frame["id"],
                "language": language,
                "premise": frame["premise"],
                "hypothesis": frame["hypothesis"],
                "human_relation_raw": frame["relation"],
                "human_label": frame["human_label"].where(valid_human),
                "predicted_label": predicted_labels,
                "model_matches_human": np.where(
                    valid_human,
                    predicted_labels == frame["human_label"].to_numpy(),
                    np.nan,
                ),
                "model_confidence": probabilities.max(axis=1),
                "entailment_prob": probabilities[:, 0],
                "neutral_prob": probabilities[:, 1],
                "contradiction_prob": probabilities[:, 2],
                "source_file": f"annotations_{language}.xlsx",
            }
        )
        result.to_csv(output_directory / f"annotations_{language}_with_predictions.csv", index=False)
        all_languages.append(result)
        print(f"{spec.display_name}: completed {language} ({len(result):,} rows)")

    pd.concat(all_languages, ignore_index=True).to_csv(
        output_directory / "all_languages_with_predictions.csv", index=False
    )


def main() -> None:
    args = parse_args()
    selected = list(MODELS) if args.model == "all" else [args.model]
    if args.dry_run:
        counts = {language: len(load_language(language)) for language in LANGUAGE_CODES}
        print(f"Inputs valid for models: {', '.join(selected)}")
        print(f"Rows by language: {counts}")
        return
    for key in selected:
        evaluate(MODELS[key], args)


if __name__ == "__main__":
    main()
