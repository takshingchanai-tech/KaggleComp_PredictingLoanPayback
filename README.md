# Predicting Loan Payback

Kaggle binary classification competition: predict whether a borrower will repay their loan (`loan_paid_back`: 1 = paid, 0 = defaulted).

## Results

| Metric | Score |
|---|---|
| CV AUC (5-fold mean) | 0.92118 |
| CV AUC std | ±0.00058 |
| Overall OOF AUC | 0.92117 |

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

**LightGBM** with 5-fold stratified cross-validation.

Key parameters:
- `num_leaves`: 127
- `learning_rate`: 0.05
- `n_estimators`: up to 1000 (early stopping, patience=50)
- `feature_fraction` / `bagging_fraction`: 0.8
- `scale_pos_weight`: 3.97 (handles class imbalance)
- Native categorical handling via LightGBM's built-in categorical splits

### Fold Results

| Fold | Best Iteration | AUC |
|---|---|---|
| 1 | 294 | 0.92210 |
| 2 | 431 | 0.92145 |
| 3 | 303 | 0.92052 |
| 4 | 347 | 0.92121 |
| 5 | 396 | 0.92061 |
| **Mean** | | **0.92118 ± 0.00058** |

## Project Structure

```
.
├── train.csv              # Training data (593,994 rows)
├── test.csv               # Test data (254,569 rows)
├── sample_submission.csv  # Submission format
├── submission.csv         # Generated predictions
├── loan_prediction.ipynb  # Main notebook (EDA, feature engineering, training)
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
pandas, numpy, scikit-learn, lightgbm, matplotlib, seaborn
Python 3.x
```

## Next Steps

- Activate XGBoost ensemble (Cell 15) and blend with LightGBM predictions
- Hyperparameter tuning (Optuna / grid search)
- Additional feature interactions
- Threshold optimization for the final binary decision
