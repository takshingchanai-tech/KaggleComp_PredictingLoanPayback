# Predicting Loan Payback

Kaggle binary classification competition: predict whether a borrower will repay their loan (`loan_paid_back`: 1 = paid, 0 = defaulted).

## Results

| Metric | Baseline (manual params) | Tuned (Optuna) |
|---|---|---|
| CV AUC (5-fold mean) | 0.92118 | **0.92218** |
| CV AUC std | ±0.00058 | ±0.00061 |
| Overall OOF AUC | 0.92117 | **0.92217** |

Optuna hyperparameter search (`tune.py`, 40 trials, TPE sampler, 2-fold CV per trial for speed) found a configuration that beats the manually-set baseline by **+0.00100 AUC**, verified with the same 5-fold CV protocol as the baseline for a fair comparison. `submission.csv` is generated from the tuned ensemble (`finalize_tuned.py`).

## Dataset

| Split | Rows | Columns |
|---|---|---|
| Train | 593,994 | 13 (12 features + target) |
| Test | 254,569 | 12 |

**Class balance:** ~79.9% paid back, ~20.1% defaulted (4:1 ratio)

### Features

| Column | Type | Description |
|---|---|---|
| `annual_income` | numeric | Borrower's annual income |
| `debt_to_income_ratio` | numeric | Debt-to-income ratio |
| `credit_score` | numeric | Credit score |
| `loan_amount` | numeric | Loan amount requested |
| `interest_rate` | numeric | Interest rate on the loan |
| `gender` | categorical | Borrower gender |
| `marital_status` | categorical | Marital status |
| `education_level` | categorical | Highest education level |
| `employment_status` | categorical | Employment status |
| `loan_purpose` | categorical | Purpose of the loan |
| `grade_subgrade` | categorical | Loan grade + subgrade (e.g., C3, D1) |

## Approach

### Feature Engineering

Engineered features on top of the raw columns:

| Feature | Description |
|---|---|
| `grade_letter` | Letter component of `grade_subgrade` (A–F) |
| `grade_num` | Numeric component of `grade_subgrade` (1–5) |
| `grade_ordinal` | Combined ordinal score (1–30) |
| `loan_to_income` | `loan_amount / annual_income` |
| `debt_service_ratio` | `(interest_rate / 100) * loan_amount / annual_income` |
| `dti_x_rate` | `debt_to_income_ratio * interest_rate` |
| `credit_band` | Binned credit score (Poor / Fair / Good / VeryGood / Exceptional) |

### Model

**LightGBM** with 5-fold stratified cross-validation. Native categorical handling via LightGBM's built-in categorical splits (no one-hot / label encoding needed).

Baseline parameters (hand-set, single configuration, no search):
- `num_leaves`: 127, `learning_rate`: 0.05
- `n_estimators`: up to 1000 (early stopping, patience=50)
- `feature_fraction` / `bagging_fraction`: 0.8
- `scale_pos_weight`: 3.97 (handles class imbalance)

### Hyperparameter Tuning

The baseline params above were manual guesses, not searched. `tune.py` runs a real **Bayesian optimization** search with [Optuna](https://optuna.org/) (TPE sampler, 40 trials, 2-fold CV per trial for speed) over `num_leaves`, `learning_rate`, `feature_fraction`, `bagging_fraction`, `bagging_freq`, `reg_alpha`, `reg_lambda`, `min_split_gain`, `min_child_samples`, and `cat_smooth`.

Best params found (vs. the manual baseline):

| Param | Baseline | Tuned |
|---|---|---|
| `num_leaves` | 127 | 93 |
| `learning_rate` | 0.05 | 0.0358 |
| `feature_fraction` | 0.8 | 0.856 |
| `bagging_fraction` | 0.8 | 0.997 |
| `bagging_freq` | 5 | 1 |
| `reg_alpha` | 0.1 | 9.229 |
| `reg_lambda` | 1.0 | 0.016 |
| `min_split_gain` | 0.01 | 0.091 |
| `cat_smooth` | 10 | 36.8 |

The largest swing is regularization balance — Optuna found a much stronger L1 penalty paired with a much weaker L2 penalty than the manual guess, an interaction effect unlikely to be found by tuning parameters one at a time by hand.

### Fold Results (tuned model, `finalize_tuned.py`)

| Fold | Best Iteration | AUC |
|---|---|---|
| 1 | 514 | 0.92293 |
| 2 | 850 | 0.92265 |
| 3 | 811 | 0.92140 |
| 4 | 841 | 0.92239 |
| 5 | 755 | 0.92154 |
| **Mean** | | **0.92218 ± 0.00061** |

Feature importance ranking is unchanged from the baseline — tuning improved the score without changing which features matter. Top 5 by gain: `employment_status`, `debt_to_income_ratio`, `credit_score`, `dti_x_rate`, `grade_ordinal`.

## Project Structure

```
.
├── train.csv              # Training data (593,994 rows)
├── test.csv               # Test data (254,569 rows)
├── sample_submission.csv  # Submission format
├── submission.csv         # Generated predictions (tuned ensemble)
├── loan_prediction.ipynb  # Main notebook (EDA, feature engineering, baseline training)
├── tune.py                # Optuna hyperparameter search (standalone script)
├── tune_results.json      # Search output: best params + search-CV score
├── finalize_tuned.py      # Retrains 5-fold ensemble with tuned params, writes submission.csv
├── finalize_results.json  # Tuned model's fold AUCs, OOF AUC, feature importance
└── CLAUDE.md              # Claude Code instructions
```

## Notebook Walkthrough

| Cell | Description |
|---|---|
| 1 | Imports & config |
| 2 | Load train/test data |
| 3 | EDA: class balance (bar + pie) |
| 4 | EDA: numeric feature distributions by class |
| 5 | EDA: categorical payback rates |
| 6 | EDA: correlation heatmap |
| 7 | Feature engineering |
| 8 | Categorical dtype setup for LightGBM |
| 9 | Feature/target definition |
| 10 | LightGBM hyperparameters |
| 11 | 5-fold CV training loop |
| 12 | OOF analysis & probability distributions |
| 13 | Feature importance (gain + split) |
| 14 | Generate `submission.csv` |
| 15 | XGBoost ensemble placeholder (commented out) |
| 16 | Optuna hyperparameter tuning — markdown summary |
| 17 | Loads and prints `tune.py` / `finalize_tuned.py` results (search params, tuned fold AUCs, comparison vs. baseline) |

## Submission Format

`submission.csv` contains float probabilities (not binary labels):

```
id,loan_paid_back
593994,0.976369
593995,0.995823
...
```

Prediction range: [0.0009, 0.9999], mean: 0.8678

## Environment

```
pandas, numpy, scikit-learn, lightgbm, matplotlib, seaborn, optuna
Python 3.x   (tune.py / finalize_tuned.py run in a local .venv — see .venv/)
```

## Next Steps

- Activate XGBoost ensemble (Cell 15) and blend with tuned LightGBM predictions
- ~~Hyperparameter tuning (Optuna / grid search)~~ — done, see `tune.py` / Results above
- Additional feature interactions
- Threshold optimization for the final binary decision
