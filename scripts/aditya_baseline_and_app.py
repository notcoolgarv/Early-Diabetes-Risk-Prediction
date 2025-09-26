
import os, json, warnings
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from utils_data import load_dataset, prepare_features, build_preprocessor, evaluate_model, save_pipeline

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "diabetes_prediction_dataset.csv")
OUT_DIR   = os.path.join(os.path.dirname(__file__), "..", "outputs")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

def main():
    df = load_dataset(DATA_PATH)
    X, y, info = prepare_features(df)
    pre = build_preprocessor(info["numeric"], info["categorical"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    lr = Pipeline(steps=[("pre", pre),
                        ("model", LogisticRegression(max_iter=600, class_weight="balanced"))])

    rf = Pipeline(steps=[("pre", pre),
                        ("model", RandomForestClassifier(
                            n_estimators=300, random_state=42, class_weight="balanced_subsample", n_jobs=-1
                        ))])
    gb = Pipeline(steps=[("pre", pre),
                        ("model", GradientBoostingClassifier(
                            n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42
                        ))])

    candidates = {"logreg": lr, "random_forest": rf, "grad_boost": gb}

    try:
        from xgboost import XGBClassifier
        xgb = Pipeline(steps=[("pre", pre),
                              ("model", XGBClassifier(
                                  n_estimators=350, max_depth=5, learning_rate=0.05,
                                  subsample=0.9, colsample_bytree=0.9, random_state=42,
                                  eval_metric="logloss"
                              ))])
        candidates["xgboost"] = xgb
    except Exception as e:
        warnings.warn(f"xgboost not available: {e}")

    scores = {}
    for name, pipe in candidates.items():
        scores[name] = evaluate_model(pipe, X_train, y_train, X_test, y_test, label=name, out_dir=OUT_DIR)

    def key(m): return ((m.get("roc_auc") if m.get("roc_auc") is not None else -1), m.get("f1", 0))
    best_name = max(scores.keys(), key=lambda k: key(scores[k]))
    best_pipe = candidates[best_name]

    save_pipeline(best_pipe, os.path.join(MODEL_DIR, "best_overall.joblib"))
    with open(os.path.join(OUT_DIR, "model_comparison.json"), "w") as f:
        json.dump(scores, f, indent=2)

    print("Best model:", best_name)
    print(json.dumps(scores[best_name], indent=2))

if __name__ == "__main__":
    main()
