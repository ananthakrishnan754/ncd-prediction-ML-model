import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import optuna
from optuna.samplers import TPESampler

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_recall_curve, confusion_matrix,
)

import lightgbm as lgb
import xgboost as xgb
import shap

warnings.filterwarnings("ignore")
np.random.seed(42)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODEL_DIR = Path(__file__).resolve().parent
MODEL_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(DATA_DIR / "synthetic_ncd_10k.parquet")
with open(DATA_DIR / "features_schema.json") as f:
    schema = json.load(f)

FEATURES = schema["feature_columns"]
TARGETS = ["has_diabetes", "has_hypertension"]
TARGET_LABELS = {"has_diabetes": "Diabetes", "has_hypertension": "Hypertension"}

X = df[FEATURES].copy()


def sensitivity_at_specificity(y_true, y_prob, target_spec=0.90):
    fpr, tpr, roc_thresholds = __import__("sklearn.metrics", fromlist=["roc_curve"]).roc_curve(y_true, y_prob)
    specificities = 1 - fpr
    idx = np.argmin(np.abs(specificities - target_spec))
    best_thresh = roc_thresholds[idx]
    y_pred = (y_prob >= best_thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0
    return sens, spec, best_thresh


def evaluate(y_true, y_prob, model_name):
    auc_roc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    sens, spec, thresh = sensitivity_at_specificity(y_true, y_prob)
    print(f"  ROC-AUC:       {auc_roc:.4f}")
    print(f"  PR-AUC:        {pr_auc:.4f}")
    print(f"  Sens@90%Spec:  {sens:.3f}  (spec={spec:.3f}, thresh={thresh:.3f})")
    return {"roc_auc": auc_roc, "pr_auc": pr_auc, "sensitivity": sens, "specificity": spec, "threshold": thresh}


def train_for_target(target_col):
    label = TARGET_LABELS[target_col]
    print(f"\n{'='*60}")
    print(f"  Training: {label} ({target_col})")
    print(f"{'='*60}")

    y = df[target_col].copy()
    print(f"  Prevalence: {y.mean():.3f}")

    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.15 / 0.85, stratify=y_temp, random_state=42
    )
    print(f"  Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Logistic Regression
    lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    lr.fit(X_train_scaled, y_train)
    lr_prob = lr.predict_proba(X_val_scaled)[:, 1]
    print(f"\n  LogisticRegression:")
    evaluate(y_val, lr_prob, "LR")

    # LightGBM with Optuna
    def objective_lgb(trial):
        params = {
            "objective": "binary",
            "metric": "average_precision",
            "boosting_type": "gbdt",
            "num_leaves": trial.suggest_int("num_leaves", 16, 96, step=8),
            "max_depth": trial.suggest_int("max_depth", 4, 16),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10, log=True),
            "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.5),
            "class_weight": "balanced",
            "verbose": -1,
            "random_state": 42,
        }
        model = lgb.LGBMClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], eval_metric="average_precision",
                  callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)])
        y_prob = model.predict_proba(X_val)[:, 1]
        return average_precision_score(y_val, y_prob)

    print(f"\n  Tuning LightGBM with Optuna...")
    study_lgb = optuna.create_study(direction="maximize", sampler=TPESampler(seed=42))
    study_lgb.optimize(objective_lgb, n_trials=30, show_progress_bar=True)
    print(f"  Best LightGBM PR-AUC: {study_lgb.best_value:.4f}")

    best_lgb = lgb.LGBMClassifier(**study_lgb.best_params, verbose=-1, random_state=42)
    best_lgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], eval_metric="average_precision",
                 callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)])
    lgb_prob = best_lgb.predict_proba(X_val)[:, 1]
    print(f"\n  LightGBM (Tuned):")
    lgb_metrics = evaluate(y_val, lgb_prob, "LGB")

    # XGBoost
    xgb_model = xgb.XGBClassifier(
        objective="binary:logistic", eval_metric="aucpr",
        scale_pos_weight=(1 - y_train.mean()) / y_train.mean(),
        random_state=42, n_estimators=300, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, verbosity=0,
    )
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    xgb_prob = xgb_model.predict_proba(X_val)[:, 1]
    print(f"\n  XGBoost:")
    xgb_metrics = evaluate(y_val, xgb_prob, "XGB")

    # Select best model
    scores = {"LightGBM": lgb_metrics, "XGBoost": xgb_metrics}
    best_name = max(scores, key=lambda k: scores[k]["pr_auc"])
    best_model = best_lgb if best_name == "LightGBM" else xgb_model
    print(f"\n  Best: {best_name} (PR-AUC={scores[best_name]['pr_auc']:.4f})")

    # Test set evaluation
    test_prob = best_model.predict_proba(X_test)[:, 1]
    test_metrics = evaluate(y_test, test_prob, f"{best_name} (Test)")

    # SHAP
    print(f"  Computing SHAP...")
    explainer = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X_test)
    shap_importance = pd.DataFrame({
        "feature": FEATURES,
        "importance": np.abs(shap_values).mean(axis=0),
    }).sort_values("importance", ascending=False)

    # Save model artifacts
    suffix = target_col.replace("has_", "")
    model_path = MODEL_DIR / f"model_{suffix}.pkl"
    scaler_path = MODEL_DIR / f"scaler_{suffix}.pkl"
    explainer_path = MODEL_DIR / f"shap_explainer_{suffix}.pkl"
    joblib.dump(best_model, model_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump(explainer, explainer_path)

    print(f"  Saved: {model_path.name}")

    return {
        "target": target_col,
        "label": label,
        "model_name": best_name,
        "model_file": str(model_path.name),
        "scaler_file": str(scaler_path.name),
        "explainer_file": str(explainer_path.name),
        "metrics": {
            "roc_auc": round(test_metrics["roc_auc"], 4),
            "pr_auc": round(test_metrics["pr_auc"], 4),
            "sensitivity_at_90_specificity": round(test_metrics["sensitivity"], 4),
            "specificity": round(test_metrics["specificity"], 4),
        },
        "feature_importance": {
            row["feature"]: round(row["importance"], 4) for _, row in shap_importance.iterrows()
        },
        "optimal_threshold": round(test_metrics.get("threshold", 0.5), 3),
    }


results = [train_for_target(t) for t in TARGETS]

model_config = {
    "version": "v2",
    "features": FEATURES,
    "models": {
        r["target"]: {
            "label": r["label"],
            "model_name": r["model_name"],
            "model_file": r["model_file"],
            "scaler_file": r["scaler_file"],
            "explainer_file": r["explainer_file"],
            "metrics": r["metrics"],
            "feature_importance": r["feature_importance"],
            "optimal_threshold": r["optimal_threshold"],
        }
        for r in results
    },
}

with open(MODEL_DIR / "model_config.json", "w") as f:
    json.dump(model_config, f, indent=2)

print(f"\n{'='*60}")
print("  Training Complete")
print(f"{'='*60}")
for r in results:
    m = r["metrics"]
    print(f"  {r['label']:15s} ROC-AUC={m['roc_auc']:.3f}  PR-AUC={m['pr_auc']:.3f}")
