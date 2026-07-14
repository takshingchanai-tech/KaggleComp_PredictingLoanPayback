"""Optuna hyperparameter search for the loan-payback LightGBM model.

Mirrors the feature engineering and CV setup from loan_prediction.ipynb
(cells 7-11) so the tuned result is directly comparable to the notebook's
baseline 0.92118 +/- 0.00058 CV AUC.
"""
import sys
import time

import numpy as np
import pandas as pd
import lightgbm as lgb
import optuna
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

SEED = 42
N_FOLDS = 5
DATA_DIR = "/Users/tak/Desktop/TakWork/Work/AI/AI_learning/AI_learning_ML/KaggleCompetitions/Predicting Loan Payback"

GRADE_LETTER_ORDER = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5}


def engineer_features(df):
    df = df.copy().drop(columns=["id"])
    df["grade_letter"] = df["grade_subgrade"].str[0]
    df["grade_num"] = df["grade_subgrade"].str[1].astype(int)
    df["grade_ordinal"] = df["grade_letter"].map(GRADE_LETTER_ORDER) * 5 + df["grade_num"]
    df["loan_to_income"] = df["loan_amount"] / (df["annual_income"] + 1)
    df["debt_service_ratio"] = (df["interest_rate"] / 100) * df["loan_amount"] / (df["annual_income"] + 1)
    df["dti_x_rate"] = df["debt_to_income_ratio"] * df["interest_rate"]
    df["credit_band"] = pd.cut(
        df["credit_score"],
        bins=[0, 580, 670, 740, 800, 850],
        labels=["Poor", "Fair", "Good", "VeryGood", "Exceptional"],
    )
    return df


def load_data():
    train = pd.read_csv(f"{DATA_DIR}/train.csv")
    test = pd.read_csv(f"{DATA_DIR}/test.csv")

    train_fe = engineer_features(train.drop(columns=["loan_paid_back"]))
    train_fe["loan_paid_back"] = train["loan_paid_back"].values
    test_fe = engineer_features(test)

    CAT_COLS = ["gender", "marital_status", "education_level", "employment_status",
                "loan_purpose", "grade_subgrade", "grade_letter", "credit_band"]
    all_data = pd.concat([train_fe.drop(columns=["loan_paid_back"]), test_fe])
    for col in CAT_COLS:
        cats = pd.Categorical(all_data[col]).categories
        train_fe[col] = pd.Categorical(train_fe[col], categories=cats)
        test_fe[col] = pd.Categorical(test_fe[col], categories=cats)

    TARGET = "loan_paid_back"
    FEATURE_COLS = [c for c in train_fe.columns if c != TARGET]
    X = train_fe[FEATURE_COLS]
    y = train_fe[TARGET].astype(int)
    scale_pos_weight = (y == 1).sum() / (y == 0).sum()
    return X, y, scale_pos_weight, FEATURE_COLS


def cv_auc(params, X, y, n_folds, seed=SEED, verbose=False):
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    aucs = []
    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
        dtrain = lgb.Dataset(X_tr, label=y_tr, free_raw_data=False)
        dval = lgb.Dataset(X_val, label=y_val, reference=dtrain, free_raw_data=False)
        model = lgb.train(
            params, dtrain, num_boost_round=1000,
            valid_sets=[dval], valid_names=["val"],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        preds = model.predict(X_val, num_iteration=model.best_iteration)
        auc = roc_auc_score(y_val, preds)
        aucs.append(auc)
        if verbose:
            print(f"  fold {fold}: AUC={auc:.5f} best_iter={model.best_iteration}")
    return float(np.mean(aucs)), float(np.std(aucs))


def make_objective(X, y, scale_pos_weight, search_folds):
    def objective(trial):
        params = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "num_leaves": trial.suggest_int("num_leaves", 31, 255),
            "max_depth": -1,
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
            "bagging_freq": trial.suggest_int("bagging_freq", 1, 7),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.1),
            "scale_pos_weight": scale_pos_weight,
            "cat_smooth": trial.suggest_float("cat_smooth", 1, 50),
            "max_cat_threshold": 32,
            "n_jobs": -1,
            "verbose": -1,
            "random_state": SEED,
        }
        mean_auc, _ = cv_auc(params, X, y, n_folds=search_folds)
        return mean_auc
    return objective


if __name__ == "__main__":
    n_trials = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    search_folds = int(sys.argv[2]) if len(sys.argv) > 2 else 3

    print("Loading + engineering features...")
    t0 = time.time()
    X, y, scale_pos_weight, feature_cols = load_data()
    print(f"  X shape: {X.shape}  scale_pos_weight: {scale_pos_weight:.4f}  ({time.time()-t0:.1f}s)")

    print(f"\nRunning Optuna search: {n_trials} trials, {search_folds}-fold CV per trial...")
    t0 = time.time()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(make_objective(X, y, scale_pos_weight, search_folds), n_trials=n_trials, show_progress_bar=False)
    print(f"Search done in {time.time()-t0:.1f}s")

    print(f"\nBest search-CV AUC ({search_folds}-fold): {study.best_value:.5f}")
    print("Best params:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")

    best_params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "max_depth": -1,
        "scale_pos_weight": scale_pos_weight,
        "max_cat_threshold": 32,
        "n_jobs": -1,
        "verbose": -1,
        "random_state": SEED,
        **study.best_params,
    }

    print(f"\nRunning final {N_FOLDS}-fold CV with best params (for apples-to-apples comparison)...")
    t0 = time.time()
    mean_auc, std_auc = cv_auc(best_params, X, y, n_folds=N_FOLDS, verbose=True)
    print(f"\nFinal {N_FOLDS}-fold mean AUC: {mean_auc:.5f} +/- {std_auc:.5f}  ({time.time()-t0:.1f}s)")
    print(f"Baseline (untuned) was:        0.92118 +/- 0.00058")
    print(f"Delta: {mean_auc - 0.92118:+.5f}")

    import json
    with open("tune_results.json", "w") as f:
        json.dump({
            "n_trials": n_trials,
            "search_folds": search_folds,
            "best_params": best_params,
            "final_cv_mean_auc": mean_auc,
            "final_cv_std_auc": std_auc,
            "baseline_mean_auc": 0.92118,
            "baseline_std_auc": 0.00058,
        }, f, indent=2, default=str)
    print("\nSaved tune_results.json")
