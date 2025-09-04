# app.py
import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load the trained model and feature names
model = joblib.load('diabetes_rf_model.joblib')
feature_names = joblib.load('feature_names.joblib')

st.title('Early Diabetes Risk Prediction 🩺')
st.write("Enter the patient's details below to predict their diabetes risk.")

# Create input fields for user
gender = st.selectbox('Gender', ['Male', 'Female'])
age = st.number_input('Age', min_value=0, max_value=120, value=50)
hypertension = st.selectbox('Hypertension', ['No', 'Yes'])
heart_disease = st.selectbox('Heart Disease', ['No', 'Yes'])
smoking_history = st.selectbox('Smoking History', ['never', 'No Info', 'current', 'former', 'ever', 'not current'])
bmi = st.number_input('Body Mass Index (BMI)', min_value=10.0, max_value=70.0, value=25.0)
hbA1c_level = st.number_input('HbA1c Level', min_value=3.0, max_value=15.0, value=6.0)
blood_glucose_level = st.number_input('Blood Glucose Level', min_value=50, max_value=300, value=100)

# Prediction button
if st.button('Predict Diabetes Risk'):
    # --- Preprocess user input to match model's training data ---

    # Create a dictionary for the input
    user_data = {
        'gender': 1 if gender == 'Male' else 0,
        'age': age,
        'hypertension': 1 if hypertension == 'Yes' else 0,
        'heart_disease': 1 if heart_disease == 'Yes' else 0,
        'bmi': bmi,
        'HbA1c_level': hbA1c_level,
        'blood_glucose_level': blood_glucose_level,
        'smoking_history_No Info': 1 if smoking_history == 'No Info' else 0,
        'smoking_history_current': 1 if smoking_history == 'current' else 0,
        'smoking_history_ever': 1 if smoking_history == 'ever' else 0,
        'smoking_history_former': 1 if smoking_history == 'former' else 0,
        'smoking_history_never': 1 if smoking_history == 'never' else 0,
        'smoking_history_not current': 1 if smoking_history == 'not current' else 0,
    }

    # Convert to DataFrame
    input_df = pd.DataFrame([user_data])

    # The dummy columns for smoking history need to be handled carefully.
    # The 'drop_first' in the original code dropped 'No Info', so we need to align.
    # We will create a full feature DataFrame and fill with 0s.
    final_input = pd.DataFrame(columns=feature_names)
    final_input = final_input.append(input_df, ignore_index=True).fillna(0)

    # Ensure the column order is exactly the same
    final_input = final_input[feature_names]

    # --- Make Prediction ---
    prediction = model.predict(final_input)
    prediction_proba = model.predict_proba(final_input)

    st.subheader('Prediction Result')
    if prediction[0] == 1:
        st.error(f'High Risk of Diabetes (Probability: {prediction_proba[0][1]:.2f})')
        st.write(
            "This result is based on the provided data. Please consult a healthcare professional for a formal diagnosis.")
    else:
        st.success(f'Low Risk of Diabetes (Probability: {prediction_proba[0][1]:.2f})')
        st.write(
            "While the risk is low, maintaining a healthy lifestyle is always recommended. Consult a doctor for any health concerns.")
