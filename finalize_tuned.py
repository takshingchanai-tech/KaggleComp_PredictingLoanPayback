"""Retrain the 5-fold LightGBM ensemble with Optuna-tuned params, matching
the notebook's original cell-11 logic exactly, but with tune_results.json's
best_params instead of the manual baseline. Regenerates submission.csv and
reports OOF AUC + feature importance for comparison against the baseline.
"""
import json
import time

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from tune import engineer_features, DATA_DIR, SEED, N_FOLDS, GRADE_LETTER_ORDER  # noqa: F401

with open("tune_results.json") as f:
    tuned = json.load(f)
BEST_PARAMS = tuned["best_params"]
BEST_PARAMS["n_estimators"] = 1000

print("Loading + engineering features...")
train = pd.read_csv(f"{DATA_DIR}/train.csv")
test = pd.read_csv(f"{DATA_DIR}/test.csv")
sub = pd.read_csv(f"{DATA_DIR}/sample_submission.csv")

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
X_test = test_fe[FEATURE_COLS]

print(f"X shape: {X.shape}  X_test shape: {X_test.shape}")
print(f"Best params: {BEST_PARAMS}\n")

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
oof_preds = np.zeros(len(X))
test_preds = np.zeros(len(X_test))
fold_aucs = []
fi_list = []

t0 = time.time()
for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

    dtrain = lgb.Dataset(X_tr, label=y_tr, free_raw_data=False)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain, free_raw_data=False)

    model = lgb.train(
        BEST_PARAMS, dtrain, num_boost_round=1000,
        valid_sets=[dtrain, dval], valid_names=["train", "val"],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False),
                   lgb.log_evaluation(period=0)],
    )

    oof_preds[val_idx] = model.predict(X_val)
    test_preds += model.predict(X_test) / N_FOLDS

    fold_auc = roc_auc_score(y_val, oof_preds[val_idx])
    fold_aucs.append(fold_auc)
    print(f"Fold {fold} AUC: {fold_auc:.5f}  best_iteration: {model.best_iteration}")

    fi_list.append(pd.DataFrame({
        "feature": FEATURE_COLS,
        "gain": model.feature_importance("gain"),
        "split": model.feature_importance("split"),
        "fold": fold,
    }))

overall_oof_auc = roc_auc_score(y, oof_preds)
mean_auc = float(np.mean(fold_aucs))
std_auc = float(np.std(fold_aucs))
print(f"\nFold AUCs : {[round(a, 5) for a in fold_aucs]}")
print(f"Mean AUC  : {mean_auc:.5f} +/- {std_auc:.5f}")
print(f"Overall OOF AUC: {overall_oof_auc:.5f}")
print(f"Elapsed: {time.time()-t0:.1f}s")

fi_df = pd.concat(fi_list, ignore_index=True)
fi_mean = fi_df.groupby("feature")[["gain", "split"]].mean().sort_values("gain", ascending=False)
print("\nTop 10 features by mean gain (tuned model):")
print(fi_mean.head(10).to_string())

sub["loan_paid_back"] = test_preds
sub.to_csv("submission.csv", index=False)
print(f"\nWrote submission.csv  range=[{test_preds.min():.4f}, {test_preds.max():.4f}]  mean={test_preds.mean():.4f}")

with open("finalize_results.json", "w") as f:
    json.dump({
        "fold_aucs": fold_aucs,
        "mean_auc": mean_auc,
        "std_auc": std_auc,
        "overall_oof_auc": overall_oof_auc,
        "top_features_by_gain": fi_mean.head(10).index.tolist(),
        "best_params": BEST_PARAMS,
    }, f, indent=2, default=str)
print("Saved finalize_results.json")
