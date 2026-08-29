"""Regenerate the human agreement and translation-drift audit tables.

The analysis is run twice: once against the original dataset label and once
against the independent native-English annotation.  NonSense target judgments
and the English control are excluded from target-language agreement estimates.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from common import DATA, LABEL_CODES, NLI_LABELS


OUT = DATA / "audit_tables"
BOOTSTRAPS = 2_000
SEED = 0


def expected_agreement(a: pd.Series, b: pd.Series) -> float:
    pa = a.value_counts(normalize=True)
    pb = b.value_counts(normalize=True)
    return float(sum(pa.get(label, 0.0) * pb.get(label, 0.0) for label in NLI_LABELS))


def cohens_kappa(a: pd.Series, b: pd.Series) -> float:
    observed = float(a.eq(b).mean())
    expected = expected_agreement(a, b)
    return (observed - expected) / (1.0 - expected) if expected < 1.0 else float("nan")


def drift_type(source: object, target: object) -> str:
    if source not in NLI_LABELS or target not in NLI_LABELS:
        return "invalid"
    if source == target:
        return "stable"
    return f"{LABEL_CODES[str(source)]}->{LABEL_CODES[str(target)]}"


def cluster_bootstrap_mean(values: pd.Series, clusters: pd.Series) -> tuple[float, float, float]:
    values_array = values.to_numpy(dtype=float)
    cluster_array = clusters.astype(str).to_numpy()
    unique = np.unique(cluster_array)
    groups = [np.flatnonzero(cluster_array == cluster) for cluster in unique]
    rng = np.random.default_rng(SEED)
    samples = np.empty(BOOTSTRAPS)
    for index in range(BOOTSTRAPS):
        selected = rng.integers(0, len(groups), len(groups))
        rows = np.concatenate([groups[position] for position in selected])
        samples[index] = values_array[rows].mean()
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(values_array.mean()), float(low), float(high)


def load_joined() -> pd.DataFrame:
    base = pd.read_csv(DATA / "source" / "clean_base.csv", dtype={"pair_id": str}).rename(
        columns={
            "pair_id": "id",
            "source_dataset": "source",
            "assigned_phenomenon": "phen",
            "label_en": "label_gold_base",
        }
    )
    long = pd.read_csv(
        DATA / "processed" / "annotations_long.csv", dtype={"pair_id": str}
    ).rename(columns={"pair_id": "id", "language": "lang"})
    joined = long.merge(
        base[
            [
                "id",
                "source",
                "phen",
                "premise_en",
                "hypothesis_en",
                "label_gold_base",
            ]
        ],
        on="id",
        how="left",
        validate="many_to_one",
    )
    joined["ref_gold"] = joined["label_gold_base"]
    english = (
        joined[joined["lang"].eq("en")]
        .drop_duplicates("id")
        .set_index("id")["label_annot"]
    )
    joined["ref_en_annot"] = joined["id"].map(english)
    return joined


def prepare(joined: pd.DataFrame, reference: str) -> pd.DataFrame:
    reference_column = {"gold": "ref_gold", "en_annot": "ref_en_annot"}[reference]
    data = joined[joined["label_annot"].ne("nonsense") & joined["lang"].ne("en")].copy()
    data["reference"] = reference
    data["label_en"] = data[reference_column]
    data["label_mt"] = data["label_annot"]
    data["drift_type"] = [drift_type(a, b) for a, b in zip(data["label_en"], data["label_mt"])]
    data["drifted"] = ~data["drift_type"].isin(["stable", "invalid"])
    data["to_neutral"] = data["drift_type"].isin(["E->N", "C->N"])
    data["adds_commitment"] = data["drift_type"].isin(["N->E", "N->C"])
    return data.reset_index(drop=True)


def agreement_by_language(data: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for language, group in data.groupby("lang"):
        valid = group[group["label_en"].isin(NLI_LABELS) & group["label_mt"].isin(NLI_LABELS)]
        rows.append(
            {
                "lang": language,
                "n": len(valid),
                "agreement": float(valid["label_en"].eq(valid["label_mt"]).mean()),
                "chance": expected_agreement(valid["label_en"], valid["label_mt"]),
                "kappa": cohens_kappa(valid["label_en"], valid["label_mt"]),
            }
        )
    return pd.DataFrame(rows).sort_values("agreement", ascending=False)


def transition_matrix(data: pd.DataFrame) -> pd.DataFrame:
    valid = data[data["label_en"].isin(NLI_LABELS) & data["label_mt"].isin(NLI_LABELS)]
    matrix = pd.crosstab(valid["label_en"], valid["label_mt"]).reindex(
        index=NLI_LABELS, columns=NLI_LABELS, fill_value=0
    )
    return matrix.div(matrix.sum(axis=1), axis=0)


def inter_annotator_matrix(joined: pd.DataFrame) -> pd.DataFrame:
    wide = joined.pivot_table(index="id", columns="lang", values="label_annot", aggfunc="first")
    languages = sorted(wide.columns)
    matrix = pd.DataFrame(index=languages, columns=languages, dtype=float)
    for first, second in combinations(languages, 2):
        valid = wide[first].isin(NLI_LABELS) & wide[second].isin(NLI_LABELS)
        matrix.loc[first, second] = matrix.loc[second, first] = float(
            wide.loc[valid, first].eq(wide.loc[valid, second]).mean()
        )
    for language in languages:
        matrix.loc[language, language] = 1.0
    matrix.index.name = "lang"
    return matrix


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    joined = load_joined()
    prepared: dict[str, pd.DataFrame] = {}
    agreements: dict[str, pd.DataFrame] = {}

    for reference in ("gold", "en_annot"):
        data = prepare(joined, reference)
        prepared[reference] = data
        data.to_csv(OUT / f"prepared_{reference}.csv", index=False)

        agreement = agreement_by_language(data)
        agreements[reference] = agreement
        agreement.to_csv(OUT / f"agreement_by_language_{reference}.csv", index=False)

        drift_rows = []
        for language, group in data.groupby("lang"):
            mean, low, high = cluster_bootstrap_mean(group["drifted"], group["id"])
            drift_rows.append(
                {"lang": language, "n": len(group), "drift_rate": mean, "lo": low, "hi": high}
            )
        pd.DataFrame(drift_rows).sort_values("drift_rate", ascending=False).to_csv(
            OUT / f"drift_rate_{reference}.csv", index=False
        )

        transition_matrix(data).to_csv(OUT / f"transition_matrix_{reference}.csv")
        for column in ("lang", "phen", "source"):
            counts = pd.crosstab(data[column], data["drift_type"])
            counts.div(counts.sum(axis=1), axis=0).to_csv(OUT / f"drift_by_{column}_{reference}.csv")

    comparison = agreements["en_annot"][["lang", "agreement"]].rename(
        columns={"agreement": "en_annot"}
    )
    comparison = comparison.merge(
        agreements["gold"][["lang", "agreement"]].rename(columns={"agreement": "gold"}),
        on="lang",
        validate="one_to_one",
    )
    comparison["difference"] = comparison["en_annot"] - comparison["gold"]
    comparison["rank_gold"] = comparison["gold"].rank(ascending=False).astype(int)
    comparison["rank_en"] = comparison["en_annot"].rank(ascending=False).astype(int)
    comparison["rank_shift"] = comparison["rank_gold"] - comparison["rank_en"]
    comparison["spearman"] = comparison["gold"].corr(comparison["en_annot"], method="spearman")
    comparison.sort_values("lang").to_csv(OUT / "reference_comparison.csv", index=False)

    robust = joined.copy()
    valid = (
        robust["ref_gold"].isin(NLI_LABELS)
        & robust["ref_en_annot"].isin(NLI_LABELS)
        & robust["label_annot"].isin(NLI_LABELS)
    )
    references_agree = valid & robust["ref_gold"].eq(robust["ref_en_annot"])
    robust["robust_drift"] = references_agree & robust["label_annot"].ne(robust["ref_gold"])
    robust["robust_stable"] = references_agree & robust["label_annot"].eq(robust["ref_gold"])
    robust["refs_agree"] = references_agree
    robust.groupby("lang")[["robust_drift", "robust_stable", "refs_agree"]].sum().astype(int).reset_index().to_csv(
        OUT / "robust_drift_by_language.csv", index=False
    )
    robust[robust["robust_drift"]].to_csv(OUT / "robust_drift_rows.csv", index=False)

    inter_annotator_matrix(joined).to_csv(OUT / "inter_annotator_matrix.csv")
    print(f"Regenerated human-analysis tables in {OUT}")


if __name__ == "__main__":
    main()
