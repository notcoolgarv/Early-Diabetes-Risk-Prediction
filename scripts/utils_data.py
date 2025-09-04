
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
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, precision_score,
                             recall_score, confusion_matrix, classification_report,
                             average_precision_score, balanced_accuracy_score)

EXPECTED_COLUMNS = {
    "gender": ["gender"],
    "age": ["age"],
    "hypertension": ["hypertension", "hypertention", "htn"],
    "heart_disease": ["heart_disease", "heart disease", "heart"],
    "smoking_history": ["smoking_history", "smoking history", "smoking", "smoker"],
    "bmi": ["bmi", "body_mass_index"],
    "HbA1c_level": ["hba1c_level", "hba1c", "hba1c_level", "hba1c"],
    "blood_glucose_level": ["blood_glucose_level", "glucose", "blood_glucose"],
    "diabetes": ["diabetes", "is_diabetic", "diabetic"]
}

def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    return df

def _auto_map_columns(df: pd.DataFrame) -> Dict[str, str]:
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
        if chosen is None:
            raise ValueError(f"Required column '{key}' not found. Present columns: {cols}")
        mapping[key] = chosen
    return mapping

def load_dataset(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found at {csv_path}. Please put the dataset there.")
    df = pd.read_csv(csv_path)
    df = _normalize_columns(df)
    return df

def prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    df = df.drop_duplicates().copy()
    colmap = _auto_map_columns(df)

    y = df[colmap["diabetes"]]
    if y.dtype == "O":
        y = y.astype(str).str.strip().str.lower().map({"yes":1, "true":1, "1":1, "no":0, "false":0, "0":0})
    y = y.astype(int)

    X = df[[colmap[k] for k in ["gender","age","hypertension","heart_disease","smoking_history","bmi","HbA1c_level","blood_glucose_level"]]].copy()

    for bin_col in [colmap["hypertension"], colmap["heart_disease"]]:
        X[bin_col] = pd.to_numeric(X[bin_col], errors="coerce").fillna(0).astype(int)

    numeric_cols = [colmap["age"], colmap["bmi"], colmap["HbA1c_level"], colmap["blood_glucose_level"]]
    categorical_cols = [colmap["gender"], colmap["smoking_history"], colmap["hypertension"], colmap["heart_disease"]]

    return X, y, {"numeric": numeric_cols, "categorical": categorical_cols, "colmap": colmap}

def build_preprocessor(numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    pre = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols)
        ]
    )
    return pre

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
    labels = ["0-29","30-44","45-59","60+"]
    df["age_bin"] = pd.cut(df[age_col], bins=bins, labels=labels, right=False, include_lowest=True)

    gender_col = colmap["gender"]

    rows = []
    from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, average_precision_score

    def safe_scores(yg, proba, pred):
        out = {
            "accuracy": float((pred==yg).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(yg, pred)),
            "f1": float(f1_score(yg, pred, zero_division=0)),
            "precision": float(precision_score(yg, pred, zero_division=0)),
            "recall": float(recall_score(yg, pred, zero_division=0)),
        }
        try:
            out["roc_auc"] = float(roc_auc_score(yg, proba))
        except Exception:
            out["roc_auc"] = None
        try:
            out["pr_auc"] = float(average_precision_score(yg, proba))
        except Exception:
            out["pr_auc"] = None
        return out

    for g in sorted(df[gender_col].dropna().astype(str).unique()):
        mask = df[gender_col].astype(str) == g
        if mask.sum() < 10:
            continue
        Xg = X_test[mask]
        yg = y_test[mask]
        proba = pipeline.predict_proba(Xg)[:,1]
        pred  = (proba >= 0.5).astype(int)
        sc = safe_scores(yg, proba, pred)
        sc.update({"slice": f"gender={g}", "n": int(mask.sum())})
        rows.append(sc)

    for a in labels:
        mask = (df["age_bin"].astype(str) == a)
        if mask.sum() < 10:
            continue
        Xg = X_test[mask]
        yg = y_test[mask]
        proba = pipeline.predict_proba(Xg)[:,1]
        pred  = (proba >= 0.5).astype(int)
        sc = safe_scores(yg, proba, pred)
        sc.update({"slice": f"age={a}", "n": int(mask.sum())})
        rows.append(sc)

    out_df = pd.DataFrame(rows).sort_values("slice")
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    return out_df

def save_pipeline(pipeline, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(pipeline, path)

def load_pipeline(path: str):
    return joblib.load(path)
