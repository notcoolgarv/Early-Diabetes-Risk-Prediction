import os
import json
import joblib
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Any

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score, precision_score,
    recall_score, confusion_matrix, classification_report,
    average_precision_score, balanced_accuracy_score
)

EXPECTED_COLUMNS = {
    "gender": ["gender"],
    "age": ["age"],
    "hypertension": ["hypertension", "hypertention", "htn"],
    "heart_disease": ["heart_disease", "heart disease", "heart"],
    "smoking_history": ["smoking_history", "smoking history", "smoking", "smoker"],
    "bmi": ["bmi", "body_mass_index"],
    "hba1c_level": ["hba1c_level", "hba1c", "hba1clevel"],
    "blood_glucose_level": ["blood_glucose_level", "glucose", "blood_glucose"],
    "diabetes": ["diabetes", "is_diabetic", "diabetic"]
}

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    return df

def auto_map_columns(df: pd.DataFrame) -> Dict[str, str]:
    mapping = {}
    cols = list(df.columns)
    for key, candidates in EXPECTED_COLUMNS.items():
        key_lower = key.lower()
        chosen = None
        for cand in candidates:
            cand_lower = cand.lower()
            if cand_lower in cols:
                chosen = cand_lower
                break
        if chosen is None:
            for c in cols:
                if key_lower in c:
                    chosen = c
                    break
        if chosen:
            mapping[key] = chosen
    return mapping

def load_dataset(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df = normalize_columns(df)
    mapping = auto_map_columns(df)
    df = df.rename(columns=mapping)
    return df

def prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    X = df.drop(columns=[col for col in df.columns if col in ['diabetes', 'is_diabetic', 'diabetic']])
    target_candidates = [col for col in df.columns if col in ['diabetes', 'is_diabetic', 'diabetic']]
    y = df[target_candidates[0]] if target_candidates else pd.Series(dtype=int)

    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

    colmap = {**{e: e for e in numeric_features}, **{e: e for e in categorical_features}}

    info = {
        "numeric": numeric_features,
        "categorical": categorical_features,
        "colmap": colmap
    }
    return X, y, info

def build_preprocessor(numeric_features: List[str], categorical_features: List[str]) -> ColumnTransformer:
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    return preprocessor

def save_pipeline(pipeline: Pipeline, filepath: str):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(pipeline, filepath)

def evaluate_model(clf, X_train, y_train, X_test, y_test, label: str, out_dir: str) -> Dict[str, Any]:
    clf.fit(X_train, y_train)
    proba = clf.predict_proba(X_test)[:, 1] if hasattr(clf, "predict_proba") else None
    pred = clf.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "f1": f1_score(y_test, pred, zero_division=0),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
    }
    if proba is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(y_test, proba)
        except Exception:
            metrics["roc_auc"] = None
        try:
            metrics["pr_auc"] = average_precision_score(y_test, proba)
        except Exception:
            metrics["pr_auc"] = None

    os.makedirs(out_dir, exist_ok=True)
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    with open(os.path.join(out_dir, f"{label}_classification_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    cm = confusion_matrix(y_test, pred).tolist()
    with open(os.path.join(out_dir, f"{label}_confusion_matrix.json"), "w") as f:
        json.dump({"confusion_matrix": cm}, f, indent=2)

    with open(os.path.join(out_dir, f"{label}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics

def subgroup_metrics(pipeline, X_test: pd.DataFrame, y_test: pd.Series, colmap: Dict[str, str], out_path: str) -> pd.DataFrame:
    df = X_test.copy()
    df["__target__"] = y_test.values

    age_col = colmap["age"]
    bins = [0, 30, 45, 60, 200]
    labels = ["0-29", "30-44", "45-59", "60+"]
    df["age_bin"] = pd.cut(df[age_col], bins=bins, labels=labels, right=False, include_lowest=True)

    gender_col = colmap["gender"]

    rows = []
    from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, average_precision_score

    def safe_scores(y_true, y_pred, y_proba=None):
        results = {}
        results["balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred)
        results["f1_score"] = f1_score(y_true, y_pred, zero_division=0)
        results["precision"] = precision_score(y_true, y_pred, zero_division=0)
        results["recall"] = recall_score(y_true, y_pred, zero_division=0)
        if y_proba is not None:
            try:
                results["roc_auc"] = roc_auc_score(y_true, y_proba)
            except Exception:
                results["roc_auc"] = None
            try:
                results["average_precision"] = average_precision_score(y_true, y_proba)
            except Exception:
                results["average_precision"] = None
        else:
            results["roc_auc"] = None
            results["average_precision"] = None
        return results

    for age_bin in labels:
        for gender in df[gender_col].unique():
            sub_df = df[(df["age_bin"] == age_bin) & (df[gender_col] == gender)]
            if len(sub_df) < 10:
                continue
            X_sub = sub_df.drop(columns=["__target__", "age_bin"])
            y_sub = sub_df["__target__"]
            pred = pipeline.predict(X_sub)
            proba = pipeline.predict_proba(X_sub)[:, 1] if hasattr(pipeline, "predict_proba") else None
            scores = safe_scores(y_sub, pred, proba)
            row = {
                "age_bin": age_bin,
                "gender": gender,
                **scores,
                "n_samples": len(sub_df)
            }
            rows.append(row)

    df_metrics = pd.DataFrame(rows)
    df_metrics.to_csv(out_path, index=False)
    return df_metrics
