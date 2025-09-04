import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import joblib
import numpy as np

# --- 0. SETUP AND DATA PREPROCESSING ---
print("--- [STATUS] Starting Data Preprocessing ---")

# Load the dataset
df = pd.read_csv(r"C:\Users\heyim\OneDrive - vit.ac.in (1)\VIT\Fourth year\ML\diabetes_project\data\diabetes_prediction_dataset.csv")

# Data Cleaning
df['gender'] = df['gender'].replace('Other', df['gender'].mode()[0])

# Feature Engineering
label_encoder = LabelEncoder()
df['gender'] = label_encoder.fit_transform(df['gender'])
df = pd.get_dummies(df, columns=['smoking_history'], drop_first=True)

# Define features (X) and target (y)
X = df.drop('diabetes', axis=1)
y = df['diabetes']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Save feature names for the UI
joblib.dump(X_train.columns.tolist(), 'feature_names.joblib')

print("--- [SUCCESS] Data Preprocessing Complete ---\n")


# --- 1. RUCHITA CHOWDHARY's TASKS: Model Building and Fairness Evaluation ---
print("--- [RUCHITA] Starting Task 1: Building Ensemble Model ---")

# Build a Random Forest model
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)

# Make predictions
y_pred_rf = rf_model.predict(X_test)

# Evaluate the model
print("Random Forest Model - Overall Performance:")
print(classification_report(y_test, y_pred_rf))
print(f"Overall Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")

# Save the trained model for later use
joblib.dump(rf_model, 'diabetes_rf_model.joblib')
print("--- [SUCCESS] Task 1 Complete: Model built and saved ---\n")

print("--- [RUCHITA] Starting Task 2: Evaluating Model Fairness ---")
# Create a copy of the test set to avoid warnings
X_test_subgroup = X_test.copy()
X_test_subgroup['true_label'] = y_test

# Evaluate performance across gender
# Gender -> 0: Female, 1: Male
gender_accuracy = X_test_subgroup.groupby('gender').apply(lambda x: accuracy_score(x['true_label'], rf_model.predict(x.drop('true_label', axis=1))))
print("Model Accuracy by Gender:")
print(f"  - Female (0): {gender_accuracy[0]:.4f}")
print(f"  - Male (1):   {gender_accuracy[1]:.4f}\n")

# Evaluate performance across age subgroups
bins = [0, 40, 60, 100]
labels = ['Under 40', '40-60', 'Over 60']
X_test_subgroup['age_group'] = pd.cut(X_test_subgroup['age'], bins=bins, labels=labels, right=False)
age_accuracy = X_test_subgroup.groupby('age_group').apply(lambda x: accuracy_score(x['true_label'], rf_model.predict(x.drop(['true_label', 'age_group'], axis=1))))
print("Model Accuracy by Age Group:")
print(age_accuracy)
print("--- [SUCCESS] Task 2 Complete: Fairness evaluation done ---\n")


# --- 2. GARV JAIN's TASKS: Feature Importance and SHAP Analysis ---
print("--- [GARV] Starting Task 1: Feature Importance Analysis ---")

# Get feature importances from the trained model
importances = rf_model.feature_importances_
feature_names = X_train.columns
feature_importance_df = pd.DataFrame({'feature': feature_names, 'importance': importances}).sort_values('importance', ascending=False)

# Plot feature importances
plt.figure(figsize=(12, 8))
sns.barplot(x='importance', y='feature', data=feature_importance_df.head(10))
plt.title('Top 10 Feature Importances for Diabetes Prediction')
plt.tight_layout()
plt.savefig('feature_importance.png')
print("Feature importance plot saved as 'feature_importance.png'")
print(feature_importance_df)
print("--- [SUCCESS] Task 1 Complete ---\n")

print("--- [GARV] Starting Task 2: SHAP Explanations ---")
# Use a smaller subset for SHAP to speed up computation
X_shap = shap.sample(X_test, 1000)

# Explain the model's predictions using SHAP
explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(X_shap)

# Global Explanation: SHAP Summary Plot
plt.figure()
shap.summary_plot(shap_values, X_shap, plot_type="bar", show=False)
plt.title('Global Feature Importance (SHAP)')
plt.tight_layout()
plt.savefig('shap_global_summary.png')
print("SHAP global summary plot saved as 'shap_global_summary.png'")

# Individual Explanation: Force plot for a single prediction
# Let's explain the first prediction in our sample
plt.figure()
shap.force_plot(explainer.expected_value[1], shap_values[1][0,:], X_shap.iloc[0,:], matplotlib=True, show=False)
plt.tight_layout()
plt.savefig('shap_individual_force_plot.png')
print("SHAP individual force plot saved as 'shap_individual_force_plot.png'")
print("--- [SUCCESS] Task 2 Complete ---\n")


# --- 3. ADITYA SAREEN's TASKS: Model Comparison and UI ---
print("--- [ADITYA] Starting Task 1: Benchmarking with Logistic Regression ---")

# Build and train a Logistic Regression model
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)

# Evaluate the baseline model
print("Logistic Regression Model - Performance:")
print(classification_report(y_test, y_pred_lr))
lr_accuracy = accuracy_score(y_test, y_pred_lr)
rf_accuracy = accuracy_score(y_test, y_pred_rf)

# Compare models
print("\n--- Model Comparison ---")
print(f"Logistic Regression Accuracy: {lr_accuracy:.4f}")
print(f"Random Forest Accuracy:       {rf_accuracy:.4f}")
print(f"Improvement from Ensemble:    {rf_accuracy - lr_accuracy:.4f}")
print("--- [SUCCESS] Task 1 Complete ---\n")

print("--- [ADITYA] Task 2: User Interface ---")
print("The model has been saved as 'diabetes_rf_model.joblib'.")
print("To run the user interface, save the Streamlit code in a file named 'app.py' and run 'streamlit run app.py' in your terminal.")
print("--- [SUCCESS] Project Execution Finished ---")