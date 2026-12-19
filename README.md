# bioinfo-capstone-dataset-analysis

Two-group public bioinformatics dataset analysis with Benjamini-Hochberg FDR and limitations.

## Biological Question
Which measured features show significant expression or abundance shifts between two defined groups after normalisation and multiple-testing control?

## Dataset & Scope
- Expected inputs: `data/expression.csv` (features × samples) and `data/metadata.csv` (`sample_id`, `group` with two groups) from a public source such as NCBI GEO, Kaggle, or UCI.
- Note: If `data/` files are not yet added, `scripts/analyze.py` falls back to a synthetic placeholder for pipeline testing only—replace it with a real public dataset before final grading.

## How to Run
```bash
pip install -r requirements.txt
python scripts/analyze.py
