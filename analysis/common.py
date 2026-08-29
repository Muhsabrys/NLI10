"""Shared constants and label utilities for the NLI10 analysis scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
NLI_LABELS = ("entailment", "neutral", "contradiction")
LABEL_CODES = {"entailment": "E", "neutral": "N", "contradiction": "C"}
LANGUAGE_CODES = ("AR", "CN", "DE", "EN", "ES", "PT", "TH", "TR", "UR", "ZH")
TARGET_LANGUAGE_CODES = tuple(code for code in LANGUAGE_CODES if code != "EN")

LABEL_ALIASES = {
    "0": "entailment",
    "e": "entailment",
    "entail": "entailment",
    "entailment": "entailment",
    "1": "neutral",
    "n": "neutral",
    "neutral": "neutral",
    "2": "contradiction",
    "c": "contradiction",
    "contradict": "contradiction",
    "contradiction": "contradiction",
    "nonsense": "nonsense",
    "non-sense": "nonsense",
    "non sense": "nonsense",
}


def normalize_label(value: Any) -> str | None:
    """Map numeric and textual label variants to the released lowercase labels."""
    if value is None or pd.isna(value):
        return None
    return LABEL_ALIASES.get(str(value).strip().lower())


def require_columns(frame: pd.DataFrame, columns: set[str], source: Path) -> None:
    missing = columns - set(frame.columns)
    if missing:
        raise ValueError(f"{source} is missing columns: {sorted(missing)}")
