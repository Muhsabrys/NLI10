"""Regenerate compact CSV tables for every quantitative manuscript section."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef

from common import DATA, LABEL_CODES, NLI_LABELS, TARGET_LANGUAGE_CODES


OUT = DATA / "manuscript_tables"
TARGETS = tuple(code.lower() for code in TARGET_LANGUAGE_CODES)


def reference_metrics() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for reference in ("gold", "en_annot"):
        data = pd.read_csv(DATA / "audit_tables" / f"prepared_{reference}.csv")
        for language in TARGETS:
            group = data[data["lang"].eq(language)]
            group = group[
                group["label_en"].isin(NLI_LABELS) & group["label_mt"].isin(NLI_LABELS)
            ]
            agreement = float(group["label_en"].eq(group["label_mt"]).mean())
            recalls = {}
            for label in NLI_LABELS:
                source = group["label_en"].eq(label)
                recalls[label] = float(
                    (source & group["label_mt"].eq(label)).sum() / source.sum()
                )
            observed = agreement
            source_distribution = group["label_en"].value_counts(normalize=True)
            target_distribution = group["label_mt"].value_counts(normalize=True)
            expected = sum(
                source_distribution.get(label, 0.0) * target_distribution.get(label, 0.0)
                for label in NLI_LABELS
            )
            rows.append(
                {
                    "reference": reference,
                    "language": language,
                    "n": len(group),
                    "agreement": agreement,
                    "kappa": (observed - expected) / (1.0 - expected),
                    "mcc": matthews_corrcoef(group["label_en"], group["label_mt"]),
                    **{f"recall_{label}": value for label, value in recalls.items()},
                    "macro_recall": float(np.mean(list(recalls.values()))),
                }
            )
    return pd.DataFrame(rows)


def phenomenon_language_detail() -> pd.DataFrame:
    gold = pd.read_csv(DATA / "audit_tables" / "prepared_gold.csv")
    english = pd.read_csv(DATA / "audit_tables" / "prepared_en_annot.csv")
    rows: list[dict[str, object]] = []
    for language in TARGETS:
        for phenomenon in gold["phen"].drop_duplicates():
            gold_group = gold[gold["lang"].eq(language) & gold["phen"].eq(phenomenon)]
            english_group = english[
                english["lang"].eq(language) & english["phen"].eq(phenomenon)
            ]
            gold_valid = gold_group[
                gold_group["label_en"].isin(NLI_LABELS)
                & gold_group["label_mt"].isin(NLI_LABELS)
            ]
            english_valid = english_group[
                english_group["label_en"].isin(NLI_LABELS)
                & english_group["label_mt"].isin(NLI_LABELS)
            ]
            changes = english_valid.loc[english_valid["drift_type"].ne("stable"), "drift_type"]
            main_change = changes.value_counts().index[0] if len(changes) else "--"
            sampled = {
                "comparatives|quantifier_scope": 100,
                "conditionality": 300,
                "intensionality": 300,
                "modality": 300,
            }[str(phenomenon)]
            rows.append(
                {
                    "language": language,
                    "phenomenon": phenomenon,
                    "valid": len(gold_group),
                    "nonsense": sampled - len(gold_group),
                    "original_agreement": float(
                        gold_valid["label_en"].eq(gold_valid["label_mt"]).mean()
                    ),
                    "english_human_agreement": float(
                        english_valid["label_en"].eq(english_valid["label_mt"]).mean()
                    ),
                    "main_change": main_change,
                }
            )
    return pd.DataFrame(rows)


def global_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    long = pd.read_csv(DATA / "processed" / "annotations_long.csv")
    translations = long[long["language"].isin(TARGETS) & long["usable"].astype(bool)].copy()
    wide = translations.pivot(index="pair_id", columns="language", values="label_annot")
    complete = wide.dropna(subset=list(TARGETS))
    converged = complete.nunique(axis=1).eq(1)

    english = long[long["language"].eq("en") & long["usable"].astype(bool)]
    source_disagreements = int(english["label_gold"].ne(english["label_annot"]).sum())
    rows = [
        {"metric": "translated_rows", "count": len(translations), "rate": np.nan},
        {
            "metric": "complete_nine_language_items",
            "count": len(complete),
            "rate": np.nan,
        },
        {
            "metric": "complete_nine_language_convergence",
            "count": int(converged.sum()),
            "rate": float(converged.mean()),
        },
        {
            "metric": "valid_native_english_items",
            "count": len(english),
            "rate": np.nan,
        },
        {
            "metric": "original_native_english_disagreement",
            "count": source_disagreements,
            "rate": source_disagreements / len(english),
        },
        {
            "metric": "mean_pairwise_human_agreement",
            "count": np.nan,
            "rate": float(
                pd.read_csv(DATA / "audit_tables" / "inter_annotator_matrix.csv", index_col=0)
                .loc[list(TARGETS), list(TARGETS)]
                .where(~np.eye(len(TARGETS), dtype=bool))
                .stack()
                .mean()
            ),
        },
    ]
    return pd.DataFrame(rows)


def model_human_table() -> pd.DataFrame:
    data = pd.read_csv(
        DATA
        / "model_predictions"
        / "HumanA_All_Model_Comparison"
        / "all_model_experiments_long.csv"
    )
    return data[["model", "language", "rows_evaluated", "accuracy", "macro_f1"]].copy()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = reference_metrics()
    metrics.to_csv(OUT / "reference_agreement_kappa_mcc_recall.csv", index=False)

    variability_rows = []
    for reference, group in metrics.groupby("reference"):
        for metric in ("agreement", "macro_recall"):
            values = group[metric]
            variability_rows.append(
                {
                    "reference": reference,
                    "metric": metric,
                    "mean": values.mean(),
                    "std_dev": values.std(ddof=1),
                    "coefficient_of_variation": values.std(ddof=1) / values.mean(),
                }
            )
    pd.DataFrame(variability_rows).to_csv(OUT / "crosslingual_variability.csv", index=False)

    phenomenon_language_detail().to_csv(
        OUT / "phenomenon_language_detail.csv", index=False
    )
    global_summary(metrics).to_csv(OUT / "global_summary.csv", index=False)
    model_human_table().to_csv(OUT / "model_human_agreement.csv", index=False)
    print(f"Regenerated manuscript tables in {OUT}")


if __name__ == "__main__":
    main()
