# AI-assistance disclosure

AI assistants were used for limited technical support during preparation of the
paper and repository. Specifically, they assisted with:

- formatting LaTeX tables and figures;
- drafting and debugging Python code used for annotation-table construction,
  statistical summaries, model-output aggregation, and figure generation; and
- identifying formatting or runtime errors during local compilation and testing.

The authors reviewed the resulting code and manuscript changes, reran the
deterministic analysis pipeline, checked the reported values against the released
tables, and retain responsibility for the study design, annotations,
interpretation, claims, and final text. AI-generated labels from ChatGPT or
Gemini are not included in NLI10 and are not part of the reported study.

The relevant code is maintained in [`analysis/`](analysis/). The principal entry
points are documented in [`CODE_REPRODUCIBILITY.md`](CODE_REPRODUCIBILITY.md).
