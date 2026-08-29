"""Build the released 10,000-row human-annotation table from the workbooks.

Run from the repository root:

    python analysis/prepare_annotations.py

Use ``--output`` to validate the transformation without replacing the released
table.  The script preserves the legacy CN/ZH language codes used in filenames.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, LANGUAGE_CODES, NLI_LABELS, normalize_label, require_columns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA / "processed" / "annotations_long.csv",
        help="Destination CSV (default: released processed table).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_path = DATA / "source" / "clean_base.csv"
    base = pd.read_csv(source_path, dtype={"pair_id": str})
    require_columns(
        base,
        {
            "pair_id",
            "source_dataset",
            "assigned_phenomenon",
            "label_en",
        },
        source_path,
    )
    base["label_en"] = base["label_en"].map(normalize_label)
    if not base["label_en"].isin(NLI_LABELS).all():
        raise ValueError("The source file contains an invalid NLI label")

    frames: list[pd.DataFrame] = []
    for language in LANGUAGE_CODES:
        workbook = DATA / "human" / f"annotations_{language}.xlsx"
        frame = pd.read_excel(workbook, sheet_name="Annotations", dtype={"id": str})
        require_columns(frame, {"id", "premise", "hypothesis", "relation"}, workbook)
        frame = frame.rename(
            columns={
                "id": "pair_id",
                "premise": "premise_mt",
                "hypothesis": "hypothesis_mt",
                "relation": "label_annot",
            }
        )
        frame["pair_id"] = frame["pair_id"].str.strip()
        frame["label_annot"] = frame["label_annot"].map(normalize_label)
        frame["language"] = language.lower()
        frames.append(frame[["pair_id", "language", "premise_mt", "hypothesis_mt", "label_annot"]])

    annotations = pd.concat(frames, ignore_index=True)
    annotations = annotations.merge(
        base[
            [
                "pair_id",
                "source_dataset",
                "assigned_phenomenon",
                "label_en",
            ]
        ],
        on="pair_id",
        how="left",
        validate="many_to_one",
    ).rename(columns={"label_en": "label_gold"})

    annotations["is_nonsense"] = annotations["label_annot"].eq("nonsense")
    annotations["usable"] = annotations["label_annot"].isin(NLI_LABELS)
    annotations["match"] = np.where(
        annotations["usable"],
        annotations["label_annot"].eq(annotations["label_gold"]).astype(float),
        np.nan,
    )
    columns = [
        "pair_id",
        "language",
        "source_dataset",
        "assigned_phenomenon",
        "label_gold",
        "label_annot",
        "premise_mt",
        "hypothesis_mt",
        "is_nonsense",
        "usable",
        "match",
    ]
    annotations = annotations[columns]

    if len(annotations) != 10_000:
        raise AssertionError(f"Expected 10,000 rows, found {len(annotations):,}")
    if annotations[["pair_id", "language"]].duplicated().any():
        raise AssertionError("Duplicate item-language rows were found")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    annotations.to_csv(args.output, index=False)
    print(f"Wrote {len(annotations):,} annotations to {args.output}")
    print(
        f"Usable E/N/C labels: {int(annotations['usable'].sum()):,}; "
        f"NonSense: {int(annotations['is_nonsense'].sum()):,}"
    )


if __name__ == "__main__":
    main()
