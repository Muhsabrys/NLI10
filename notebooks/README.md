# Original model-evaluation notebook

`model_evaluation_original.ipynb` is the archival Colab notebook used to run the
four model-human evaluation experiments and combine their summaries. Its nine
code cells are preserved exactly from the supplied notebook. Execution outputs
and execution counts were cleared before release; no source code was changed.

The notebook expects Colab paths such as `/content/HumanA` and writes to
`/content/Reports`. For a portable command-line version that reads the repository
layout directly, use `analysis/evaluate_nli_models.py`.

The four checkpoints in the notebook are:

- `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`
- `joeddav/xlm-roberta-large-xnli`
- `MoritzLaurer/multilingual-MiniLMv2-L12-mnli-xnli`
- `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`
