from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

from src.features.pipeline import FEATURE_COLUMNS


def benchmark_four_models(df: pd.DataFrame) -> dict[str, Any]:
    """Train & temporally benchmark 4 algorithms and compute SHAP attributions."""
    clean = df.dropna(subset=["disruption_label"]).reset_index(drop=True)
    split_idx = int(len(clean) * 0.75)
    train_df = clean.iloc[:split_idx]
    test_df = clean.iloc[split_idx:]

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["disruption_label"].astype(int)
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["disruption_label"].astype(int)

    candidates = {
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=42)),
        "RandomForest": RandomForestClassifier(n_estimators=120, max_depth=6, random_state=42),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.08, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.08,
            eval_metric="logloss",
            random_state=42,
        ),
    }

    leaderboard: list[dict[str, Any]] = []
    trained_models: dict[str, Any] = {}

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]
        leaderboard.append(
            {
                "model": name,
                "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
                "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, probs)), 4)
                if len(np.unique(y_test)) > 1
                else 0.0,
            }
        )
        trained_models[name] = model

    leaderboard.sort(key=lambda r: r["f1"], reverse=True)

    # SHAP explainability on XGBoost model (TreeExplainer with version-safe Explainer fallback)
    xgb_model = trained_models["XGBoost"]
    try:
        explainer = shap.TreeExplainer(xgb_model)
        shap_vals = explainer.shap_values(X_test)
        if isinstance(shap_vals, list):
            shap_matrix = np.asarray(shap_vals[1])
        else:
            shap_matrix = np.asarray(shap_vals)
    except ValueError:
        explainer = shap.Explainer(lambda data: xgb_model.predict_proba(data)[:, 1], X_train)
        shap_matrix = np.asarray(explainer(X_test).values)

    mean_abs_shap = np.mean(np.abs(shap_matrix), axis=0)
    shap_summary = [
        {"feature": col, "mean_abs_shap": round(float(val), 4)}
        for col, val in sorted(
            zip(FEATURE_COLUMNS, mean_abs_shap), key=lambda x: x[1], reverse=True
        )
    ]

    return {
        "leaderboard": leaderboard,
        "xgb_model": xgb_model,
        "shap_summary": shap_summary,
        "shap_matrix": shap_matrix,
        "X_test": X_test,
        "test_periods": test_df["period"].tolist(),
        "test_probs": xgb_model.predict_proba(X_test)[:, 1].tolist(),
    }
