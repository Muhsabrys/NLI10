"""Recreate the preliminary 5,000-pair Arabic LingNLI diagnostic figure.

The third-party Arabic MT subset is not redistributed.  The released aggregate
confusion counts are embedded here so the appendix figure and reported accuracy
and macro-F1 can be reproduced without redistributing those source examples.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import f1_score

from common import ROOT


COUNTS = np.array(
    [
        [666, 702, 290],
        [126, 1234, 276],
        [88, 611, 1007],
    ],
    dtype=int,
)
LABELS = ("Entailment", "Neutral", "Contradiction")


def main() -> None:
    total = int(COUNTS.sum())
    accuracy = float(np.trace(COUNTS) / total)
    gold = np.repeat(np.arange(3), COUNTS.sum(axis=1))
    prediction = np.concatenate(
        [np.repeat(np.arange(3), COUNTS[row]) for row in range(3)]
    )
    macro_f1 = f1_score(gold, prediction, average="macro")
    if total != 5_000 or round(accuracy, 4) != 0.5814 or round(macro_f1, 4) != 0.5763:
        raise AssertionError("The released diagnostic counts do not match the manuscript")

    figure, axis = plt.subplots(figsize=(5.0, 4.2))
    sns.heatmap(
        COUNTS,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar_kws={"label": "Count"},
        xticklabels=LABELS,
        yticklabels=LABELS,
        ax=axis,
    )
    axis.set_title(f"Model Predictions vs. Original Gold Labels\nGold-label agreement = {accuracy:.4f}")
    axis.set_xlabel("Model-predicted label")
    axis.set_ylabel("Original gold-standard label")
    figure.tight_layout()
    output = ROOT / "figures" / "preliminary_arabic_lingnli.png"
    figure.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"Accuracy: {accuracy:.4f}; macro-F1: {macro_f1:.4f}; n={total:,}")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
