CardioCheck: Heart Disease Risk Screening Assistant
===================================================
Files
  processed.cleveland.data   UCI Cleveland dataset (303 patients)
  train_models.py            Steps 1-5: preprocessing, 4 models, CV, confusion matrices, feature importance
  app.py                     Step 6: Streamlit user interface
  results.json, best_model.joblib, run_output.txt   produced by train_models.py
  figures/                   EDA, feature importance and confusion-matrix plots
  screenshots/               screenshots of the running UI
  code_screenshots/          code and output images used in the report

How to run
  1. pip install -r requirements.txt
  2. python train_models.py
  3. streamlit run app.py     (opens http://localhost:8501)
