# Additional validation

Added in November 2026 (J. Nagase) using only the public data in `data/inputs/` and the preprocessing, hyperparameters and importance measures of `PA_differentiation_analysis_refactored.ipynb`. This analysis is **not part of the peer-reviewed paper**.

The paper evaluates the models on one random train/test split (`random_state=42`). Here the same models are re-evaluated on 100 random splits, and the category contribution $W_c$ is compared with a second category measure (Shapley values of ROC-AUC).

## Files

| File | Contents |
|---|---|
| `validate.py` | All experiments (see the docstring). `python validate.py <experiment>`; results go to `results/` |
| `results/reproduce.json` | The original split: performance, $W_c$ and the 196 importances of each model |
| `results/repeated.json`, `repeated_{paper,fixed}_raw.csv` | 100 random splits (seeds 0–99, 75/25, not stratified). `paper`: preprocessing as in the notebook; `fixed`: imputation and scaling fitted on the training split only |
| `results/null_reproduce.json`, `null_repeated.json` | Permutation null for $W_c$ (category labels of sizes 23/47/37/89 reassigned at random, 20,000 times), using the importances of the original split or their mean over the 100 splits |
| `results/shapley.json`, `shapley_{paper,fixed}_raw.csv` | Random forests on all 15 unions of the categories (hyperparameters of the all-feature random forest), 100 splits; category Shapley values and pairwise interaction indices of ROC-AUC |
| `results/catrf.json`, `catrf_raw.csv` | The 8 category-wise random forests of the paper with the paper's per-set hyperparameters, 100 splits |
| `results/challenge.json`, `challenge_raw.csv` | With / without the challenge tests (category B) on every base set, and the role of tumor size; paired differences over the same 100 splits |
| `results/tumor.json`, `tumor_raw.csv` | Tumor size versus the challenge tests: the five models without tumor size, and Shapley values over five groups (A without tumor size, tumor size, B, C, D) |
| `results/missing.json`, `missing_raw.csv` | Sensitivity to the imputation of the challenge tests: B imputed, left missing, imputed with missing indicators, and the cases with no missing B value |

## Results

### 1. Reproduction of the original split

| Model | ROC-AUC (paper) | Accuracy (paper) | $W_A, W_B, W_C, W_D$ | (paper) |
|---|---|---|---|---|
| LR (Lasso) | 0.920 (0.920) | 0.797 (0.797) | 0.611, 0.311, 0.025, 0.053 | 0.611, 0.311, 0.025, 0.053 |
| SVM | 0.932 (0.932) | 0.870 (0.870) | 0.207, 0.448, 0.000, 0.345 | 0.207, 0.448, 0.000, 0.345 |
| Random forest | 0.972 (0.972) | 0.913 (0.913) | 0.247, 0.473, 0.073, 0.208 | 0.247, 0.473, 0.073, 0.208 |
| GBDT (LightGBM) | 0.929 (0.929) | 0.884 (0.884) | 0.148, 0.397, 0.097, 0.358 | 0.148, 0.397, 0.097, 0.358 |
| MLP | 0.926 (0.926) | 0.884 (0.884) | 0.146, 0.274, 0.180, 0.401 | 0.146, 0.274, 0.180, 0.401 |

All values match the paper. The category-wise random forests with the per-set hyperparameters also match on the original split (A 0.917, B 0.943, C 0.645, D 0.855, A∪B 0.960, A∪C 0.813, A∪D 0.907, all 0.972).

### 2. Performance over 100 splits

| Model | ROC-AUC mean [2.5%, 97.5%] | Original split | Accuracy mean | Sensitivity mean | Specificity mean |
|---|---|---|---|---|---|
| LR (Lasso) | 0.880 [0.803, 0.942] | 0.920 | 0.797 | 0.497 | 0.923 |
| SVM | 0.863 [0.779, 0.942] | 0.932 | 0.795 | 0.375 | 0.968 |
| Random forest | 0.882 [0.807, 0.966] | 0.972 | 0.829 | 0.580 | 0.935 |
| GBDT (LightGBM) | 0.860 [0.776, 0.945] | 0.929 | 0.818 | 0.602 | 0.911 |
| MLP | 0.845 [0.750, 0.927] | 0.926 | 0.802 | 0.643 | 0.870 |

- The original split (`random_state=42`) is one of the 100 splits. It gives higher ROC-AUC than the mean for all five models; its rank among the 100 splits is LR 17, SVM 6, RF 2, GBDT 7, MLP 4 (1 = highest).
- Model with the highest ROC-AUC per split: LR 30, SVM 11, RF 41, GBDT 11, MLP 7 (out of 100).

### 3. Category contributions $W_c$ over 100 splits

| Model | Mean $W_A, W_B, W_C, W_D$ | B ranked 1st | B in top 2 | C ranked last |
|---|---|---|---|---|
| LR (Lasso) | 0.498, 0.367, 0.030, 0.105 | 26% | 99% | 86% |
| SVM | 0.256, 0.287, 0.103, 0.354 | 18% | 66% | 74% |
| Random forest | 0.227, 0.448, 0.067, 0.258 | 94% | 99% | 100% |
| GBDT (LightGBM) | 0.208, 0.325, 0.129, 0.337 | 47% | 82% | 79% |
| MLP | 0.136, 0.247, 0.188, 0.429 | 1% | 89% | 17% |

### 4. Rank stability across splits

Kendall's coefficient of concordance $W$ of the rankings over the 100 splits (1 = identical ranking every time).

| Model | Categories (4) | Individual features (196) | Same top category | Same top feature |
|---|---|---|---|---|
| LR (Lasso) | 0.87 | 0.54 | 74% (A) | 44% (tumor size) |
| SVM | 0.48 | 0.24 | 64% (D) | 11% (tumor size) |
| Random forest | 0.88 | 0.39 | 94% (B) | 92% (CCT90-PAC) |
| GBDT (LightGBM) | 0.58 | 0.21 | 49% (D) | 34% (CCT90-PAC) |
| MLP | 0.89 | 0.11 | 99% (D) | 13% (tumor size) |

The individual-feature $W$ also includes the reshuffling of features with near-zero importance.

### 5. Is $W_c$ just counting features?

$d = \tfrac12\sum_c |W_c - q_c|$ with $q_c$ the share of features in category $c$, compared with random category assignments of the same sizes.

| Model | $d$ (original split) | p | $d$ (mean over 100 splits) | p | non-zero importances (mean) |
|---|---|---|---|---|---|
| LR (Lasso) | 0.565 | 0.046 | 0.508 | 0.004 | 73 |
| SVM | 0.298 | 0.188 | 0.186 | <0.001 | 196 |
| Random forest | 0.362 | 0.002 | 0.318 | 0.003 | 196 |
| GBDT (LightGBM) | 0.188 | 0.090 | 0.176 | <0.001 | 195 |
| MLP | 0.063 | 0.217 | 0.026 | 0.116 | 196 |

### 6. Category-wise random forests over 100 splits

| Feature set | ROC-AUC mean, common hyperparameters [2.5%, 97.5%] | ROC-AUC mean, paper's per-set hyperparameters |
|---|---|---|
| A | 0.876 [0.778, 0.948] | 0.871 |
| B | 0.823 [0.717, 0.941] | 0.828 |
| C | 0.588 [0.447, 0.729] | 0.574 |
| D | 0.774 [0.661, 0.869] | 0.759 |
| A∪B | 0.884 [0.787, 0.962] | 0.880 |
| A∪C | 0.876 [0.778, 0.941] | 0.848 |
| A∪D | 0.866 [0.763, 0.942] | 0.856 |
| All | 0.882 [0.807, 0.966] | 0.882 |

- With the paper's hyperparameters, B alone beats A alone in 16% of the splits, and A∪C is below A in 73% (the A∪C forest has only 10 trees). With common hyperparameters, A∪C is below A in 46%.

### 7. Category Shapley values of ROC-AUC (random forest)

$v(S)$ = ROC-AUC of a random forest trained on the categories in $S$ ($v(\emptyset)=0.5$); $\phi_c = \sum_{S \not\ni c} \frac{|S|!(3-|S|)!}{4!}\{v(S\cup\{c\}) - v(S)\}$, computed per split and averaged.

| Category | Shapley value [2.5%, 97.5%] |
|---|---|
| A | 0.155 [0.103, 0.198] |
| B | 0.120 [0.048, 0.201] |
| C | 0.023 [-0.018, 0.066] |
| D | 0.085 [0.031, 0.126] |

Pairwise interaction indices: A–B -0.174, A–C -0.030, A–D -0.137, B–C -0.025, B–D -0.107, C–D -0.032. The negative A–B, A–D and B–D interactions mean that these categories carry overlapping information.

$W_c$ (what the all-feature model uses) ranks B first for the random forest, while the Shapley value (how much a category adds to the prediction) ranks A first. With overlapping information the two measures answer different questions.

### 8. With and without the challenge tests (category B)

Random forests with the all-feature hyperparameters; paired differences of ROC-AUC over the same 100 splits. p values from the corrected resampled t-test (Nadeau & Bengio, 2003), which accounts for the overlap between splits. Tumor size (from CT) is the only imaging feature and belongs to category A; A' is category A without it.

| Base set | ROC-AUC without B | with B | Difference [2.5%, 97.5%] | Gain in | p |
|---|---|---|---|---|---|
| A | 0.876 | 0.884 | +0.007 [-0.078, +0.069] | 59% | 0.751 |
| C | 0.588 | 0.833 | +0.245 [+0.052, +0.422] | 99% | <0.001 |
| D | 0.774 | 0.848 | +0.074 [-0.019, +0.172] | 95% | 0.019 |
| A∪C | 0.876 | 0.884 | +0.008 [-0.063, +0.072] | 60% | 0.700 |
| A∪D | 0.866 | 0.881 | +0.015 [-0.051, +0.080] | 69% | 0.454 |
| C∪D | 0.771 | 0.846 | +0.075 [-0.036, +0.180] | 93% | 0.019 |
| A∪C∪D | 0.865 | 0.882 | +0.017 [-0.048, +0.097] | 64% | 0.438 |
| A' | 0.836 | 0.859 | +0.023 [-0.048, +0.103] | 68% | 0.351 |
| tumor size only | 0.771 | 0.867 | +0.096 [-0.021, +0.203] | 93% | 0.007 |

B alone: 0.823. Adding B helps when category A is absent, but not when A is present, even after removing tumor size from A. Tumor size itself: A' 0.836 vs A 0.876 (p = 0.019); B 0.823 vs B + tumor size 0.867 (p = 0.002).

### 9. Tumor size versus the challenge tests

Tumor size is a single feature of category A (100 of 274 patients have 0: 96 of 195 bPA and 4 of 79 uPA). A value of 0 means that no tumor was detected on CT; tumors of 5 mm or smaller are usually not visible on CT, so a small tumor may still be present. The challenge tests are 47 features measured during hospitalization; 49% of patients have at least one missing value among them, imputed with age-quartile x sex group means.

**The five models without tumor size** (same 100 splits as section 2; p from the corrected resampled t-test):

| Model | ROC-AUC with / without tumor size | Difference [2.5%, 97.5%] | p | Share of tumor size in the importances | B ranked 1st (with → without) |
|---|---|---|---|---|---|
| LR (Lasso) | 0.880 / 0.847 | -0.032 [-0.077, +0.027] | 0.064 | 0.223 | 26% → 74% |
| SVM | 0.863 / 0.857 | -0.007 [-0.022, +0.008] | 0.163 | 0.051 | 18% → 28% |
| Random forest | 0.882 / 0.863 | -0.019 [-0.049, +0.016] | 0.094 | 0.081 | 94% → 94% |
| GBDT (LightGBM) | 0.860 / 0.845 | -0.015 [-0.060, +0.036] | 0.332 | 0.061 | 47% → 38% |
| MLP | 0.845 / 0.812 | -0.033 [-0.117, +0.035] | 0.143 | 0.013 | 1% → 1% |

**Random-forest Shapley values over five groups** (A' = category A without tumor size, T = tumor size):

| Group | Features | Shapley value [2.5%, 97.5%] |
|---|---|---|
| A' | 22 | 0.107 [0.060, 0.150] |
| T | 1 | 0.085 [0.039, 0.119] |
| B | 47 | 0.103 [0.035, 0.174] |
| C | 37 | 0.019 [-0.017, 0.056] |
| D | 89 | 0.068 [0.016, 0.107] |

Pairwise interactions: A'-T -0.078, A'-B -0.124, A'-C -0.023, A'-D -0.093, T-B -0.081, T-C -0.017, T-D -0.076, B-C -0.020, B-D -0.081, C-D -0.027.

Adding tumor size raises the mean ROC-AUC on all 15 base sets (e.g. A' +0.040 (p = 0.019), B +0.044 (p = 0.003), A'+B+C+D +0.019 (p = 0.094)); adding the 47 challenge-test features to all other features gives +0.017 (p = 0.438).

### 10. Missing values of the challenge tests

35 of the 47 challenge-test features have missing values (14.8% of the cells; mostly the furosemide upright test and the ACTH stimulation test). 140 cases (35 unilateral) have no missing challenge-test value. Random forests, 100 splits:

| B handled as | A alone | B alone | A∪B | A∪B − A [2.5%, 97.5%] | p |
|---|---|---|---|---|---|
| imputed (notebook) | 0.876 | 0.823 | 0.884 | +0.007 [-0.078, +0.069] | 0.751 |
| left missing (native support) | 0.876 | 0.821 | 0.883 | +0.007 [-0.070, +0.071] | 0.757 |
| imputed + missing indicators | 0.876 | 0.823 | 0.883 | +0.006 [-0.069, +0.066] | 0.769 |
| complete cases only (n = 140) | 0.876 | 0.889 | 0.897 | +0.021 [-0.084, +0.144] | 0.553 |

- How the missing values are handled makes no difference (the same holds for GBDT, which handles missing values natively: A∪B − A +0.000, p = 0.986).
- In the cases with all challenge tests, B alone (0.889) is on a par with A alone (0.876; p = 0.781). The all-case forest trained on B is weaker on the test cases with a missing B value (0.793) than on those without (0.858); for A the two are 0.870 and 0.882. B falls behind A mainly because some tests were not done.
- Adding B to A adds little in every variant: categories A and B carry overlapping information about the subtype.

### 11. Preprocessing

Fitting the imputation and the scaler on the training split only (`fixed`) gives nearly the same results: random-forest ROC-AUC mean 0.887 (paper preprocessing 0.882), B ranked 1st for the random forest in 92%, Shapley values A 0.152, B 0.122, C 0.023, D 0.090.

## Limitations

- The hyperparameters are those tuned on the training part of the original split and are kept fixed (no nested cross-validation).
- The 100 splits overlap, so the 2.5–97.5% ranges describe the variation over splits, not confidence intervals.
- The p-values of the with/without comparisons are not corrected for multiple comparisons.
- Single centre; no external validation.

## Reproducing

```bash
pip install -r ../requirements.txt   # Python 3.11
python validate.py reproduce
python validate.py repeated --R 100
python validate.py null --src reproduce
python validate.py null --src repeated
python validate.py shapley --R 100
python validate.py catrf --R 100
python validate.py challenge --R 100
python validate.py tumor --R 100
python validate.py missing --R 100
```

On an 8-core laptop `repeated` takes about 4 minutes and `shapley` about 5 minutes.
