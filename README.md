
# ML Project — BCSE209L (End-to-End)

This repo includes:
- Data prep pipeline (impute/scale/one-hot)
- Baseline vs Ensembles + optional XGBoost
- Robust metrics & **subgroup fairness** (gender, age bins)
- **Explainability**: feature importance, permutation importance, optional SHAP
- **Streamlit** demo app

## How to run
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/ruchita_modeling.py       # Ruchita
python scripts/garv_explainability.py    # Garv
python scripts/aditya_baseline_and_app.py # Aditya
streamlit run scripts/app_streamlit.py   # Demo app
```

The dataset CSV should be placed at: `data/diabetes_prediction_dataset.csv`  
A small synthetic CSV is already included so scripts run immediately.

## Roles (from your brief)
- **Ruchita** — Ensembles + fairness slices (gender & age). Output metrics and best ensemble model.
- **Garv** — Explainability: feature importances (model & permutation) and SHAP (if installed).
- **Aditya** — Baseline vs Ensemble comparison, save best model, wire to Streamlit app.
