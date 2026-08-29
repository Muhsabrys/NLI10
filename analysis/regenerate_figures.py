"""Regenerate the post-audit figures released with NLI10.

Human-agreement values come from ``data/audit_tables`` and model predictions
come from ``data/model_predictions``.  The two human reference conditions are:

1. the original dataset gold label; and
2. the independent native-English reannotation.

Run from the repository root with Python 3.12:

    python analysis/regenerate_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "data" / "audit_tables"
REPORTS = ROOT / "data" / "model_predictions"
OUT = ROOT / "figures"

LANG_ORDER = ["ar", "cn", "de", "es", "pt", "th", "tr", "ur", "zh"]
LANG_LABELS = ["AR", "CN", "DE", "ES", "PT", "TH", "TR", "UR", "ZH"]
CLASS_ORDER = ["entailment", "neutral", "contradiction"]
CLASS_LABELS = ["Entailment", "Neutral", "Contradiction"]
COLORS = {"gold": "#315C72", "english": "#C46F44"}


def style() -> None:
    plt.rcParams.update(
        {
            # Match the manuscript's EMNLP/ACL typography exactly.
            "font.family": "Times New Roman",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def valid_rows(reference: str) -> pd.DataFrame:
    data = pd.read_csv(TABLES / f"prepared_{reference}.csv")
    return data[
        data["usable"].astype(bool)
        & data["label_en"].isin(CLASS_ORDER)
        & data["label_mt"].isin(CLASS_ORDER)
    ].copy()


def per_language_metrics(reference: str) -> pd.DataFrame:
    data = valid_rows(reference)
    rows: list[dict[str, float | str | int]] = []
    for lang in LANG_ORDER:
        group = data[data["lang"] == lang]
        recalls = []
        for label in CLASS_ORDER:
            source = group["label_en"] == label
            recalls.append(float((source & (group["label_mt"] == label)).sum() / source.sum()))
        rows.append(
            {
                "lang": lang,
                "n": len(group),
                "agreement": float((group["label_en"] == group["label_mt"]).mean()),
                "macro_recall": float(np.mean(recalls)),
                **{f"recall_{label}": value for label, value in zip(CLASS_ORDER, recalls)},
            }
        )
    return pd.DataFrame(rows)


def annotate_heatmap(ax: plt.Axes, values: np.ndarray, fmt: str = ".2f") -> None:
    threshold = (np.nanmin(values) + np.nanmax(values)) / 2
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            ax.text(
                col,
                row,
                format(value, fmt),
                ha="center",
                va="center",
                fontsize=7.2,
                color="white" if value > threshold else "#17212b",
            )


def reference_agreement() -> None:
    gold = pd.read_csv(TABLES / "agreement_by_language_gold.csv").set_index("lang").loc[LANG_ORDER]
    english = pd.read_csv(TABLES / "agreement_by_language_en_annot.csv").set_index("lang").loc[LANG_ORDER]
    x = np.arange(len(LANG_ORDER))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.1, 3.35))
    first = ax.bar(x - width / 2, 100 * gold["agreement"], width, label="Original dataset label", color=COLORS["gold"])
    second = ax.bar(x + width / 2, 100 * english["agreement"], width, label="Native-English annotation", color=COLORS["english"])
    for bars in (first, second):
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=6.8)
    ax.set_ylabel("Agreement with translated human label (%)")
    ax.set_xticks(x, LANG_LABELS)
    ax.set_ylim(0, 75)
    ax.set_yticks(np.arange(0, 76, 10))
    ax.grid(axis="y", color="#D9DEE3", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(OUT / "updated_reference_agreement.png", bbox_inches="tight")
    plt.close(fig)


def pairwise_agreement() -> None:
    matrix = pd.read_csv(TABLES / "inter_annotator_matrix.csv", index_col=0)
    order = ["en", *LANG_ORDER]
    values = matrix.loc[order, order].to_numpy()
    labels = ["EN", *LANG_LABELS]
    fig, ax = plt.subplots(figsize=(5.5, 4.7))
    image = ax.imshow(values, vmin=0.5, vmax=1.0, cmap="YlGnBu")
    annotate_heatmap(ax, values)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Human annotation language")
    ax.set_ylabel("Human annotation language")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Raw pairwise agreement")
    fig.tight_layout()
    fig.savefig(OUT / "updated_pairwise_agreement.png", bbox_inches="tight")
    plt.close(fig)


def per_label_recall() -> None:
    metrics = [per_language_metrics("gold"), per_language_metrics("en_annot")]
    titles = ["Original dataset label as reference", "Native-English annotation as reference"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.45), sharey=True)
    for ax, data, title in zip(axes, metrics, titles):
        values = data[[f"recall_{label}" for label in CLASS_ORDER]].to_numpy()
        sns.heatmap(
            values,
            ax=ax,
            annot=True,
            fmt=".2f",
            cmap="YlGnBu",
            cbar=ax is axes[1],
            cbar_kws={
                "label": "Per-label recall",
                "fraction": 0.045,
                "pad": 0.05,
            },
            xticklabels=["E", "N", "C"],
            yticklabels=LANG_LABELS,
            vmin=0.4,
            vmax=0.8,
            annot_kws={"fontsize": 7.2},
        )
        ax.set_xlabel("Source relation")
        ax.set_title(title)
        ax.tick_params(axis="y", labelrotation=0)
    axes[0].set_ylabel("Translation language")
    axes[1].set_ylabel("")
    fig.tight_layout()
    fig.savefig(OUT / "updated_per_label_recall.png", bbox_inches="tight")
    plt.close(fig)


def transition_matrices() -> None:
    matrices = [
        pd.read_csv(TABLES / "transition_matrix_gold.csv", index_col=0).loc[CLASS_ORDER, CLASS_ORDER],
        pd.read_csv(TABLES / "transition_matrix_en_annot.csv", index_col=0).loc[CLASS_ORDER, CLASS_ORDER],
    ]
    titles = ["Original dataset label as reference", "Native-English annotation as reference"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.15), sharey=True)
    for ax, frame, title in zip(axes, matrices, titles):
        values = frame.to_numpy()
        sns.heatmap(
            values,
            ax=ax,
            annot=True,
            fmt=".2f",
            cmap="YlGnBu",
            cbar=ax is axes[1],
            cbar_kws={
                "label": "Conditional proportion",
                "fraction": 0.045,
                "pad": 0.04,
                "shrink": 0.90,
            },
            xticklabels=["E", "N", "C"],
            yticklabels=["E", "N", "C"],
            vmin=0,
            vmax=0.75,
            annot_kws={"fontsize": 7.2},
        )
        ax.set_xlabel("Translated-language human label")
        ax.set_title(title)
        ax.tick_params(axis="y", labelrotation=0)
    axes[0].set_ylabel("English reference label")
    axes[1].set_ylabel("")
    fig.tight_layout()
    fig.savefig(OUT / "updated_transition_matrices.png", bbox_inches="tight")
    plt.close(fig)


def phenomenon_drift() -> None:
    gold = valid_rows("gold").groupby("phen")["drifted"].mean()
    english = valid_rows("en_annot").groupby("phen")["drifted"].mean()
    phenomena = ["comparatives|quantifier_scope", "conditionality", "intensionality", "modality"]
    labels = ["Comparatives /\nquantifier scope", "Conditionality", "Intensionality", "Modality"]
    x = np.arange(len(phenomena))
    width = 0.36
    fig, ax = plt.subplots(figsize=(6.7, 3.3))
    first = ax.bar(x - width / 2, 100 * gold.loc[phenomena], width, label="Original dataset label", color=COLORS["gold"])
    second = ax.bar(x + width / 2, 100 * english.loc[phenomena], width, label="Native-English annotation", color=COLORS["english"])
    for bars in (first, second):
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=7)
    ax.set_ylabel("Human label-drift rate (%)")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 48)
    ax.grid(axis="y", color="#D9DEE3", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(OUT / "updated_phenomenon_drift.png", bbox_inches="tight")
    plt.close(fig)


def nonsense_rates() -> None:
    data = pd.read_csv(ROOT / "data" / "processed" / "annotations_long.csv")
    data = data[data["language"].isin(LANG_ORDER)]
    rates = data.groupby("language")["is_nonsense"].agg(["sum", "mean"]).loc[LANG_ORDER]
    fig, ax = plt.subplots(figsize=(6.5, 3.1))
    bars = ax.bar(np.arange(len(LANG_ORDER)), 100 * rates["mean"], color="#795A8B")
    ax.bar_label(bars, labels=[f"{int(n)}" for n in rates["sum"]], padding=2, fontsize=7)
    ax.set_xticks(np.arange(len(LANG_ORDER)), LANG_LABELS)
    ax.set_ylabel("NonSense annotations (%)")
    ax.set_ylim(0, 15)
    ax.grid(axis="y", color="#D9DEE3", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.text(0.99, 0.95, "Numbers above bars are counts (of 1,000)", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.5, color="#4F5963")
    fig.tight_layout()
    fig.savefig(OUT / "updated_nonsense_rates.png", bbox_inches="tight")
    plt.close(fig)


def model_human_confusions() -> None:
    """Plot updated target-language model predictions against human labels."""
    models = [
        ("mDeBERTa-v3-base", REPORTS / "HumanA_mDeBERTa_predictions" / "all_languages_with_predictions.csv"),
        ("XLM-R-large-XNLI", REPORTS / "HumanA_XLMR_large_XNLI_predictions" / "all_languages_with_predictions.csv"),
        ("MiniLMv2-L12", REPORTS / "HumanA_MiniLMv2_L12_predictions" / "all_languages_with_predictions.csv"),
        ("DeBERTa-v3-large (EN-sup.)", REPORTS / "HumanA_DeBERTa_v3_large_predictions" / "all_languages_with_predictions.csv"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharex=True, sharey=True)
    image = None
    for ax, (model, path) in zip(axes.flat, models):
        data = pd.read_csv(path)
        data = data[
            data["language"].str.lower().isin(LANG_ORDER)
            & data["human_label"].isin(CLASS_ORDER)
            & data["predicted_label"].isin(CLASS_ORDER)
        ]
        counts = pd.crosstab(data["human_label"], data["predicted_label"]).reindex(
            index=CLASS_ORDER, columns=CLASS_ORDER, fill_value=0
        )
        proportions = counts.div(counts.sum(axis=1), axis=0).to_numpy()
        image = ax.imshow(proportions, vmin=0, vmax=0.70, cmap="YlGnBu")
        threshold = 0.40
        for row in range(3):
            for col in range(3):
                value = proportions[row, col]
                ax.text(
                    col,
                    row,
                    f"{counts.iloc[row, col]:,}\n({100 * value:.1f}%)",
                    ha="center",
                    va="center",
                    fontsize=6.8,
                    color="white" if value > threshold else "#17212b",
                )
        agreement = float((data["human_label"] == data["predicted_label"]).mean())
        ax.set_title(f"{model}\nagreement = {100 * agreement:.1f}%", fontsize=8.5)
        ax.set_xticks(range(3), ["E", "N", "C"])
        ax.set_yticks(range(3), ["E", "N", "C"])
        ax.set_xlabel("Model prediction")
        ax.set_ylabel("Human label")
    assert image is not None
    fig.subplots_adjust(left=0.08, right=0.84, bottom=0.08, top=0.91, wspace=0.28, hspace=0.36)
    colorbar_axis = fig.add_axes([0.88, 0.19, 0.025, 0.64])
    colorbar = fig.colorbar(image, cax=colorbar_axis)
    colorbar.set_label("Within-human-label proportion")
    fig.savefig(OUT / "updated_model_human_confusions.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    style()
    reference_agreement()
    pairwise_agreement()
    per_label_recall()
    transition_matrices()
    phenomenon_drift()
    nonsense_rates()
    model_human_confusions()
    print(f"Wrote seven updated manuscript figures to {OUT}")


if __name__ == "__main__":
    main()
