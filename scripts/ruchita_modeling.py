import os
import json
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline

from utils_data import load_dataset, prepare_features, build_preprocessor, evaluate_model, subgroup_metrics, save_pipeline

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "diabetes_prediction_dataset.csv")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

def main():
    # Load and prepare data
    df = load_dataset(DATA_PATH)
    X, y, info = prepare_features(df)
    pre = build_preprocessor(info["numeric"], info["categorical"])

    # Train-test split with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Balanced Random Forest model to address class imbalance
    rf = Pipeline(steps=[
        ('pre', pre),
        ('model', BalancedRandomForestClassifier(
            n_estimators=500,
            random_state=42,
            n_jobs=-1
        ))
    ])

    # Gradient Boosting model with tuned hyperparameters
    gb = Pipeline(steps=[
        ('pre', pre),
        ('model', GradientBoostingClassifier(
            n_estimators=500,
            learning_rate=0.01,
            max_depth=4,
            random_state=42,
        ))
    ])

    # Evaluate models on test set
    rf_metrics = evaluate_model(rf, X_train, y_train, X_test, y_test, label="random_forest", out_dir=OUT_DIR)
    gb_metrics = evaluate_model(gb, X_train, y_train, X_test, y_test, label="gradient_boosting", out_dir=OUT_DIR)

    # Choose best model based on balanced_accuracy and f1 score
    def pick_score(m):
        return (m.get("balanced_accuracy", 0) or -1, m.get("f1", 0) or 0)

    if pick_score(rf_metrics) >= pick_score(gb_metrics):
        best_label, best_pipe, best_metrics = "random_forest", rf, rf_metrics
    else:
        best_label, best_pipe, best_metrics = "gradient_boosting", gb, gb_metrics

    # Save best model pipeline and metrics
    save_pipeline(best_pipe, os.path.join(MODEL_DIR, "best_ensemble.joblib"))
    with open(os.path.join(OUT_DIR, "best_ensemble_metrics.json"), "w") as f:
        json.dump({"best": best_label, "metrics": best_metrics}, f, indent=2)

    # Generate and save subgroup metrics
    subgroup_path = os.path.join(OUT_DIR, "subgroup_metrics.csv")
    subgroup_df = subgroup_metrics(best_pipe, X_test, y_test, info["colmap"], subgroup_path)
    print("Saved subgroup metrics to:", subgroup_path)
    print(subgroup_df.head())

if __name__ == "__main__":
    main()
