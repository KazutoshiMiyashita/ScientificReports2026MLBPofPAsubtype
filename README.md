# Machine learning-based prediction of primary aldosteronism subtype

Code and data for

> Mizutani Y, Miyashita K, Nakamura T, Nagase J, et al. Machine learning-based prediction of primary aldosteronism subtype using comprehensive clinical features. *Scientific Reports* **16**, 10071 (2026). https://doi.org/10.1038/s41598-026-41005-4

The code and data as released with the paper are kept under the tag [`paper-scirep-2026`](https://github.com/KazutoshiMiyashita/ScientificReports2026MLBPofPAsubtype/tree/paper-scirep-2026) (commit `4abb310`, 7 March 2026). This README, `requirements.txt` and `additional_validation/` were added later and are not part of the paper.

## Contents

| Path | What it is |
|---|---|
| `PA_differentiation_analysis_refactored.ipynb` | The analysis in the paper: univariate analysis, five models (logistic regression with Lasso, SVM, random forest, LightGBM, MLP), feature importance, and category-wise random forests |
| `data/inputs/PA-differentiation-analysis_InputData.csv` | 274 patients × (ID, 196 features, `AVS result`). `AVS result` = 1 for unilateral PA (uPA), 0 for bilateral PA (bPA). MD5 `9c91f0c3e080400e6e7afd04bdc5650f` |
| `additional_validation/` | Validation added after publication: exact reproduction of the paper's numbers, 100 repeated train/test splits, rank stability of category contributions, a permutation null for the category contributions, and category Shapley values. See its [README](additional_validation/README.md) |
| `requirements.txt` | Package versions |

The 196 features are ordered by category, and the notebook assigns categories by column position:

| Category | Columns (after `ID`) | Features |
|---|---|---|
| A: PA-related tests (outpatient) | 1–23 (`age` … `tumor size`) | 23 |
| B: challenge tests and diurnal profile (inpatient) | 24–70 (`PAC at 8:00` …) | 47 |
| C: general biochemistry and blood count (outpatient) | 71–107 (`WBC` …) | 37 |
| D: urinary steroid profile (inpatient) | 108–196 (`An` … `18OHF/(THE+THF)`) | 89 |

## Running

Python 3.11 with the versions in `requirements.txt`:

```bash
pip install -r requirements.txt
```

- The notebook reads `data/inputs/` and writes to `data/outputs/`. The grid search is skipped and the best hyperparameters found in the original run are written in the notebook (cells 24–27).
- With scikit-learn 1.5.0 and LightGBM 4.4.0, `additional_validation/validate.py reproduce` reproduces the ROC-AUC, accuracy and category contributions of all five models in the paper to three decimals.

## Notes on the analysis

These points are visible in the notebook; the additional validation checks how much they matter.

- Missing values are imputed with age-quartile × sex group means computed on all 274 patients before the train/test split, and the training and test splits are standardised separately.
- The train/test split is a single random split (`random_state=42`, 75/25, not stratified), and the hyperparameters were tuned on its training part.
- Permutation importances (SVM, LightGBM, MLP) are computed on the test split and their absolute values are used.

## License

Apache License 2.0 (see `LICENSE`).
