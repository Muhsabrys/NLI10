"""Audit DeBERTa agreement with the two English reference conditions."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "source" / "clean_base.csv"
PREDICTIONS = (
    ROOT
    / "data"
    / "model_predictions"
    / "HumanA_DeBERTa_v3_large_predictions"
    / "annotations_EN_with_predictions.csv"
)
OUTPUT = (
    ROOT
    / "data"
    / "model_predictions"
    / "HumanA_DeBERTa_v3_large_predictions"
    / "source_label_alignment_audit.csv"
)
VALID_LABELS = {"entailment", "neutral", "contradiction"}


def normalized(series: pd.Series) -> pd.Series:
    return series.astype("string").str.lower().str.strip()


def row(scope: str, measure: str, mask: pd.Series, denominator: int) -> dict[str, object]:
    count = int(mask.sum())
    return {
        "scope": scope,
        "measure": measure,
        "count": count,
        "total": denominator,
        "rate": count / denominator,
    }


def main() -> None:
    source = pd.read_csv(SOURCE).rename(columns={"pair_id": "id", "label_en": "original_label"})
    predictions = pd.read_csv(PREDICTIONS)
    data = predictions.merge(
        source[["id", "original_label"]], on="id", how="left", validate="one_to_one"
    )

    for column in ("original_label", "human_label", "predicted_label"):
        data[column] = normalized(data[column])

    original_valid = data[
        data["original_label"].isin(VALID_LABELS)
        & data["predicted_label"].isin(VALID_LABELS)
    ].copy()
    human_valid = original_valid[original_valid["human_label"].isin(VALID_LABELS)].copy()
    disagreements = human_valid[
        human_valid["original_label"] != human_valid["human_label"]
    ].copy()

    rows = [
        row(
            "all_source_items",
            "model_matches_original",
            original_valid["predicted_label"] == original_valid["original_label"],
            len(original_valid),
        ),
        row(
            "valid_native_english_items",
            "model_matches_original",
            human_valid["predicted_label"] == human_valid["original_label"],
            len(human_valid),
        ),
        row(
            "valid_native_english_items",
            "model_matches_native_english",
            human_valid["predicted_label"] == human_valid["human_label"],
            len(human_valid),
        ),
        row(
            "valid_native_english_items",
            "original_matches_native_english",
            human_valid["original_label"] == human_valid["human_label"],
            len(human_valid),
        ),
        row(
            "original_native_english_disagreements",
            "model_follows_original",
            disagreements["predicted_label"] == disagreements["original_label"],
            len(disagreements),
        ),
        row(
            "original_native_english_disagreements",
            "model_follows_native_english",
            disagreements["predicted_label"] == disagreements["human_label"],
            len(disagreements),
        ),
        row(
            "original_native_english_disagreements",
            "model_predicts_third_label",
            (disagreements["predicted_label"] != disagreements["original_label"])
            & (disagreements["predicted_label"] != disagreements["human_label"]),
            len(disagreements),
        ),
    ]

    output = pd.DataFrame(rows)
    output.to_csv(OUTPUT, index=False)
    print(output.to_string(index=False, formatters={"rate": "{:.4f}".format}))
    print(f"\nWrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
