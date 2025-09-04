
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATHS = [
    os.path.join(os.path.dirname(__file__), "..", "models", "best_overall.joblib"),
    os.path.join(os.path.dirname(__file__), "..", "models", "best_ensemble.joblib"),
    os.path.join(os.path.dirname(__file__), "..", "models", "explainable_rf.joblib"),
]

def load_any_pipeline():
    for p in MODEL_PATHS:
        if os.path.exists(p):
            return joblib.load(p), p
    st.error("No trained model found. Please run the training scripts first.")
    st.stop()

st.set_page_config(page_title="Diabetes Risk Predictor", page_icon="🩺", layout="centered")
st.title("🩺 Early Diabetes Risk Predictor")
st.write("Enter patient details below to estimate diabetes risk (probability).")

pipe, used_path = load_any_pipeline()
st.caption(f"Loaded model: `{os.path.basename(used_path)}`")

col1, col2 = st.columns(2)
with col1:
    gender = st.selectbox("Gender", ["Female","Male","Other"])
    age = st.number_input("Age", min_value=0, max_value=120, value=40, step=1)
    hypertension = st.selectbox("Hypertension", ["No","Yes"])
    heart_disease = st.selectbox("Heart Disease", ["No","Yes"])

with col2:
    smoking_history = st.selectbox("Smoking History", ["never","former","current","ever","not current","unknown"])
    bmi = st.number_input("BMI", min_value=10.0, max_value=80.0, value=28.5, step=0.1)
    hba1c = st.number_input("HbA1c Level", min_value=3.5, max_value=20.0, value=5.8, step=0.1)
    glucose = st.number_input("Blood Glucose Level (mg/dL)", min_value=50, max_value=400, value=110, step=1)

if st.button("Predict Risk"):
    row = pd.DataFrame([{
        "gender": gender,
        "age": age,
        "hypertension": 1 if hypertension=="Yes" else 0,
        "heart_disease": 1 if heart_disease=="Yes" else 0,
        "smoking_history": smoking_history,
        "bmi": bmi,
        "hba1c_level": hba1c,
        "blood_glucose_level": glucose,
    }])
    proba = pipe.predict_proba(row)[0,1] if hasattr(pipe, "predict_proba") else float(pipe.decision_function(row))
    st.metric("Estimated diabetes risk", f"{proba*100:.1f}%")
    if proba >= 0.5:
        st.warning("High risk — consider clinical testing and lifestyle interventions.")
    elif proba >= 0.2:
        st.info("Moderate risk — monitor regularly and maintain healthy habits.")
    else:
        st.success("Low risk — keep up healthy habits.")

st.divider()
st.caption("DISCLAIMER: Educational demo, not a medical diagnosis.")
