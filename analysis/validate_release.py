"""Validate the core NLI10 release files and print a compact summary."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
NLI_LABELS = {"entailment", "neutral", "contradiction"}
HUMAN_LABELS = {"Entailment", "Neutral", "Contradiction", "NonSense"}
LANGUAGES = {"AR", "CN", "DE", "EN", "ES", "PT", "TH", "TR", "UR", "ZH"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    base = pd.read_csv(DATA / "source" / "clean_base.csv", dtype={"pair_id": str})
    require(len(base) == 1_000, "clean_base.csv must contain 1,000 rows")
    require(base["pair_id"].nunique() == 1_000, "source pair IDs must be unique")
    require(set(base["label_en"].dropna()) == NLI_LABELS, "unexpected source label")
    expected_sources = {"ANLI": 292, "MNLI": 202, "WANLI": 175, "FEVER": 173, "LING": 158}
    require(
        base["source_dataset"].value_counts().to_dict() == expected_sources,
        "unexpected source-dataset counts",
    )
    require(
        base["assigned_phenomenon"].value_counts().sort_values().tolist()
        == [100, 300, 300, 300],
        "unexpected phenomenon-stratum counts",
    )

    source_ids = set(base["pair_id"])
    human_files = sorted((DATA / "human").glob("annotations_*.xlsx"))
    require(len(human_files) == 10, "expected ten human annotation workbooks")
    human_counts: dict[str, int] = {}
    for path in human_files:
        language = path.stem.removeprefix("annotations_")
        require(language in LANGUAGES, f"unexpected language workbook: {language}")
        frame = pd.read_excel(path, dtype={"id": str})
        require(len(frame) == 1_000, f"{path.name} must contain 1,000 rows")
        require(frame["id"].nunique() == 1_000, f"duplicate IDs in {path.name}")
        require(set(frame["id"]) == source_ids, f"ID mismatch in {path.name}")
        require(set(frame["relation"].dropna()) <= HUMAN_LABELS, f"invalid label in {path.name}")
        human_counts[language] = int((frame["relation"] != "NonSense").sum())

    long = pd.read_csv(DATA / "processed" / "annotations_long.csv", dtype={"pair_id": str})
    require(len(long) == 10_000, "annotations_long.csv must contain 10,000 rows")
    require(long[["pair_id", "language"]].drop_duplicates().shape[0] == 10_000,
            "duplicate item-language rows in annotations_long.csv")
    require(long["usable"].astype(bool).sum() == 9_628, "expected 9,628 usable judgments")
    require(long["is_nonsense"].astype(bool).sum() == 372, "expected 372 NonSense judgments")
    require(set(long["language"].str.upper()) == LANGUAGES, "unexpected long-table language")

    model_roots = sorted(
        path for path in (DATA / "model_predictions").iterdir()
        if path.is_dir() and path.name.endswith("_predictions")
    )
    require(len(model_roots) == 4, "expected four open-model prediction directories")
    for path in model_roots:
        predictions = pd.read_csv(path / "all_languages_with_predictions.csv")
        require(len(predictions) == 10_000, f"unexpected prediction count in {path.name}")
        require(predictions["human_label"].notna().sum() == 9_628,
                f"unexpected valid-human count in {path.name}")
        require(set(predictions["human_label"].dropna()) <= NLI_LABELS,
                f"unexpected human label in {path.name}")
        require(set(predictions["predicted_label"].dropna()) <= NLI_LABELS,
                f"unexpected predicted label in {path.name}")

    print("NLI10 validation passed")
    print(f"source items: {len(base):,}")
    print(f"human workbooks: {len(human_files)}")
    print(f"human judgments: {len(long):,} ({int(long['usable'].sum()):,} usable)")
    print(f"open-model prediction sets: {len(model_roots)}")
    print("valid judgments by language:")
    for language in sorted(human_counts):
        print(f"  {language}: {human_counts[language]:,}")


if __name__ == "__main__":
    main()
