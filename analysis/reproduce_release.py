"""Run the deterministic NLI10 processing, analysis, and figure pipeline.

Model inference is intentionally separate because it downloads large checkpoints
and may require a GPU.  Released prediction CSVs are used by default.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path


ANALYSIS = Path(__file__).resolve().parent
SCRIPTS = (
    "prepare_annotations.py",
    "analyze_human_annotations.py",
    "aggregate_model_results.py",
    "audit_deberta_source_alignment.py",
    "manuscript_tables.py",
    "regenerate_figures.py",
    "preliminary_arabic_diagnostic.py",
    "validate_release.py",
)


def main() -> None:
    environment = os.environ.copy()
    matplotlib_cache = Path(tempfile.gettempdir()) / "nli10-matplotlib"
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    environment.setdefault("MPLCONFIGDIR", str(matplotlib_cache))
    environment.setdefault("MPLBACKEND", "Agg")
    xdg_cache = Path(tempfile.gettempdir()) / "nli10-cache"
    xdg_cache.mkdir(parents=True, exist_ok=True)
    environment.setdefault("XDG_CACHE_HOME", str(xdg_cache))
    for script in SCRIPTS:
        print(f"\n==> {script}", flush=True)
        subprocess.run([sys.executable, str(ANALYSIS / script)], check=True, env=environment)
    print("\nNLI10 deterministic release reproduction completed successfully.")


if __name__ == "__main__":
    main()
