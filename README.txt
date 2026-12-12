CardioCheck: Heart Disease Risk Screening Assistant
===================================================
Files
  processed.cleveland.data   UCI Cleveland dataset (303 patients)
  train_models.py            Steps 1-5: preprocessing, 4 models, CV, tuning, confusion matrices, feature importance
  app.py                     Step 6: Streamlit user interface
  .streamlit/config.toml     Theme + toolbar (keeps the Deploy button visible)
  results.json, best_model.joblib, run_output.txt   produced by train_models.py

How to run
  1. pip install -r requirements.txt
  2. python train_models.py
  3. streamlit run app.py     (opens http://localhost:8501)

How to deploy (Streamlit Community Cloud)
  1. Push this folder to a GitHub repository (include .streamlit/, best_model.joblib, results.json, processed.cleveland.data).
  2. Click "Deploy" in the top-right of the running app, or go to share.streamlit.io, choose the repo and app.py.
