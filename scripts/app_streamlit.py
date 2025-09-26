import os
import joblib
import pandas as pd
import streamlit as st

MODELPATHS = [
    os.path.join(os.path.dirname(__file__), "..", "models", "best_ensemble.joblib"),
    os.path.join(os.path.dirname(__file__), "..", "models", "best_overall.joblib"),
    os.path.join(os.path.dirname(__file__), "..", "models", "explainable_rf.joblib"),
]

def load_any_pipeline():
    for p in MODELPATHS:
        if os.path.exists(p):
            return joblib.load(p), p
    st.error("No trained model found. Please run the training scripts first.")
    st.stop()

st.set_page_config(page_title="Diabetes Risk Predictor", layout="centered")
st.title("Early Diabetes Risk Predictor")
st.write("Enter patient details below to estimate diabetes risk probability.")

pipe, used_path = load_any_pipeline()
st.caption(f"Loaded model: {os.path.basename(used_path)}")

col1, col2 = st.columns(2)
with col1:
    gender = st.selectbox("Gender", ["Female", "Male", "Other"])
    age = st.number_input("Age", min_value=0, max_value=120, value=40, step=1)
    hypertension = st.selectbox("Hypertension", ["No", "Yes"])
    heart_disease = st.selectbox("Heart Disease", ["No", "Yes"])

with col2:
    smoking_history = st.selectbox("Smoking History", ["never", "former", "current", "unknown"])
    bmi = st.number_input("BMI", min_value=0.0, max_value=100.0, value=25.0, step=0.1, format="%.2f")
    hba1c_level = st.number_input("HbA1c Level", min_value=0.0, max_value=20.0, value=5.5, step=0.1, format="%.2f")
    blood_glucose_level = st.number_input("Blood Glucose Level (mg/dL)", min_value=0.0, max_value=1000.0, value=100.0, step=1.0)

gender_map = {"Female": 0, "Male": 1, "Other": 2}
hypertension_map = {"No": 0, "Yes": 1}
heart_disease_map = {"No": 0, "Yes": 1}

if st.button("Calculate"):
    input_df = pd.DataFrame([{
        "gender": gender_map[gender],
        "age": age,
        "hypertension": hypertension_map[hypertension],
        "heart_disease": heart_disease_map[heart_disease],
        "smoking_history": smoking_history,
        "bmi": bmi,
        "hba1c_level": hba1c_level,
        "blood_glucose_level": blood_glucose_level
    }])

    # Predict diabetes risk probability
    if hasattr(pipe, "predict_proba"):
        proba = pipe.predict_proba(input_df)[0,1]
    else:
        proba = pipe.decision_function(input_df)
    proba_percent = round(proba * 100, 1)

    st.metric(label="Estimated diabetes risk", value=f"{proba_percent}%")
