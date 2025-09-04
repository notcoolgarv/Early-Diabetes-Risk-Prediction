
import os, json, warnings
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt

from utils_data import load_dataset, prepare_features, build_preprocessor, save_pipeline

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "diabetes_prediction_dataset.csv")
OUT_DIR   = os.path.join(os.path.dirname(__file__), "..", "outputs")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

def plot_barh(names, values, title, out_png):
    plt.figure(figsize=(8, max(3, len(names)*0.35)))
    order = np.argsort(values)
    plt.barh(np.array(names)[order], np.array(values)[order])
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()

def main():
    df = load_dataset(DATA_PATH)
    X, y, info = prepare_features(df)
    pre = build_preprocessor(info["numeric"], info["categorical"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    rf = Pipeline(steps=[("pre", pre),
                        ("model", RandomForestClassifier(
                            n_estimators=300, random_state=42, class_weight="balanced_subsample", n_jobs=-1
                        ))])
    rf.fit(X_train, y_train)
    save_pipeline(rf, os.path.join(MODEL_DIR, "explainable_rf.joblib"))

    feat_names = rf.named_steps["pre"].get_feature_names_out()
    model = rf.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        fi = model.feature_importances_
        pd.DataFrame({"feature": feat_names, "importance": fi}).to_csv(
            os.path.join(OUT_DIR, "feature_importance_model.csv"), index=False
        )
        plot_barh(feat_names, fi, "RandomForest Feature Importance", os.path.join(OUT_DIR, "feature_importance_model.png"))

    pi = permutation_importance(rf, X_test, y_test, n_repeats=5, random_state=42, n_jobs=-1)
    pd.DataFrame({"feature": feat_names, "importance_mean": pi.importances_mean, "importance_std": pi.importances_std}).to_csv(
        os.path.join(OUT_DIR, "feature_importance_permutation.csv"), index=False
    )
    plot_barh(feat_names, pi.importances_mean, "Permutation Importance (Test)", os.path.join(OUT_DIR, "feature_importance_permutation.png"))

    try:
        import shap
        X_train_trans = rf.named_steps["pre"].fit_transform(X_train)
        explainer = shap.Explainer(rf.named_steps["model"], feature_names=feat_names)
        shap_values = explainer(X_train_trans[:150])
        shap.summary_plot(shap_values, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "shap_summary.png"), dpi=220)
        plt.close()
    except Exception as e:
        warnings.warn(f"SHAP step skipped: {e}")

    print("Explainability artifacts saved to:", OUT_DIR)

if __name__ == "__main__":
    main()
