"""Regenerate model-human metrics from the released item-level predictions."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from common import DATA, LANGUAGE_CODES, NLI_LABELS
from evaluate_nli_models import MODELS


COMPARISON_OUT = DATA / "model_predictions" / "HumanA_All_Model_Comparison"
MODEL_ORDER = (
    "DeBERTa-v3-large (EN-supervised)",
    "MiniLMv2-L12",
    "XLM-R-large-XNLI",
    "mDeBERTa-v3-base",
)


def summarize_file(path: Path, model: str, language: str) -> tuple[dict[str, object], pd.DataFrame]:
    data = pd.read_csv(path)
    valid = data[data["human_label"].isin(NLI_LABELS) & data["predicted_label"].isin(NLI_LABELS)]
    report = classification_report(
        valid["human_label"],
        valid["predicted_label"],
        labels=NLI_LABELS,
        output_dict=True,
        zero_division=0,
    )
    report_frame = pd.DataFrame(report).T.reset_index(names="label")
    counts_human = valid["human_label"].value_counts()
    counts_model = valid["predicted_label"].value_counts()
    row = {
        "model": model,
        "language": language,
        "rows_evaluated": len(valid),
        "accuracy": accuracy_score(valid["human_label"], valid["predicted_label"]),
        "macro_f1": f1_score(
            valid["human_label"], valid["predicted_label"], labels=NLI_LABELS, average="macro"
        ),
        "weighted_f1": f1_score(
            valid["human_label"], valid["predicted_label"], labels=NLI_LABELS, average="weighted"
        ),
        **{f"human_{label}": int(counts_human.get(label, 0)) for label in NLI_LABELS},
        **{f"model_{label}": int(counts_model.get(label, 0)) for label in NLI_LABELS},
        "file": f"annotations_{language}.xlsx",
        "rows_in_file": len(data),
        "rows_scored": len(data),
        "invalid_human_labels": len(data) - len(valid),
    }
    return row, report_frame


def main() -> None:
    rows: list[dict[str, object]] = []
    for spec in MODELS.values():
        model_directory = DATA / "model_predictions" / spec.output_directory
        model_rows: list[dict[str, object]] = []
        for language in LANGUAGE_CODES:
            path = model_directory / f"annotations_{language}_with_predictions.csv"
            row, report = summarize_file(path, spec.display_name, language)
            rows.append(row)
            model_rows.append(row)
            report.set_index("label").rename_axis(None).to_csv(
                model_directory / f"classification_report_{language}.csv"
            )
        summary_columns = [
            "language",
            "file",
            "rows_in_file",
            "rows_scored",
            "rows_evaluated",
            "invalid_human_labels",
            "accuracy",
            "macro_f1",
            "weighted_f1",
            "human_entailment",
            "human_neutral",
            "human_contradiction",
            "model_entailment",
            "model_neutral",
            "model_contradiction",
        ]
        pd.DataFrame(model_rows)[summary_columns].to_csv(
            model_directory / "evaluation_summary.csv", index=False, encoding="utf-8-sig"
        )

    combined = pd.DataFrame(rows)
    combined["model"] = pd.Categorical(combined["model"], MODEL_ORDER, ordered=True)
    combined["language"] = pd.Categorical(combined["language"], LANGUAGE_CODES, ordered=True)
    combined = combined.sort_values(["language", "model"])
    combined["model"] = combined["model"].astype(str)
    combined["language"] = combined["language"].astype(str)
    COMPARISON_OUT.mkdir(parents=True, exist_ok=True)
    combined.to_csv(
        COMPARISON_OUT / "all_model_experiments_long.csv", index=False, encoding="utf-8-sig"
    )

    table = combined.pivot(index="language", columns="model", values=["accuracy", "macro_f1"])
    table = table.reindex(columns=pd.MultiIndex.from_product([["accuracy", "macro_f1"], MODEL_ORDER]))
    table.columns = [f"{model}_{metric}" for metric, model in table.columns]
    table.loc["MEAN"] = table.mean(axis=0)
    table.to_csv(
        COMPARISON_OUT / "all_models_comparison_table.csv",
        index_label="language",
        encoding="utf-8-sig",
    )
    means = (
        combined.groupby("model", observed=True)
        .agg(
            mean_accuracy=("accuracy", "mean"),
            mean_macro_f1=("macro_f1", "mean"),
            mean_weighted_f1=("weighted_f1", "mean"),
            languages=("language", "nunique"),
            total_items=("rows_evaluated", "sum"),
        )
        .sort_values("mean_accuracy", ascending=False)
        .reset_index()
    )
    means.to_csv(
        COMPARISON_OUT / "model_mean_performance.csv", index=False, encoding="utf-8-sig"
    )

    x = np.arange(len(MODEL_ORDER))
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), sharey=True)
    for axis, metric, title in zip(
        axes, ("accuracy", "macro_f1"), ("Accuracy", "Macro-F1")
    ):
        values = [combined.loc[combined["model"].eq(model), metric].mean() for model in MODEL_ORDER]
        bars = axis.bar(x, values, color=["#8D6E63", "#78909C", "#5C6BC0", "#2A788E"])
        axis.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
        axis.set_xticks(x, ["DeBERTa\n(EN-sup.)", "MiniLM", "XLM-R", "mDeBERTa"])
        axis.set_title(title)
        axis.set_ylim(0, 0.72)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Mean score across ten languages")
    figure.tight_layout()
    figure.savefig(COMPARISON_OUT / "all_models_accuracy_macro_f1.png", dpi=300)
    plt.close(figure)
    print(f"Regenerated model summaries in {COMPARISON_OUT}")


if __name__ == "__main__":
    main()
