# ClaimGuard AI — Healthcare Insurance Fraud Detection Platform

End-to-end Medicare provider fraud detection system using **XGBoost**, **TreeSHAP**, **FastAPI**, **Zero-Node React + Tailwind CSS**, and a **RAG Policy Investigation Copilot**.

## Project Structure
```text
fraud detection project/
├── backend/
│   ├── main.py                              # FastAPI REST API + serves React frontend
│   ├── ml_service.py                        # Loads xgb_best.pkl, threshold.pkl, TreeSHAP & batch CSV scorer
│   ├── rag_service.py                       # TF-IDF RAG retrieval + optional Gemini/OpenAI LLM brief
│   └── knowledge/
│       └── medicare_fraud_policies.md       # Medicare audit guidelines for RAG grounding
├── frontend/
│   ├── index.html                           # Zero-Node React 18 + Tailwind CSS shell
│   └── app.js                               # Dashboard, Provider Inspector, What-If & CSV Upload UI
├── data/
│   └── provider_features.csv                # 5,410 providers x 28 behavioral features
├── models/
│   ├── xgb_best.pkl                         # Tuned XGBoost classifier
│   └── threshold.pkl                        # F2-score optimal decision threshold
├── src/
│   ├── train.py                             # Baseline comparison (LogReg, RF, XGBoost)
│   ├── evaluate_cv.py                       # 5-Fold Stratified CV + F2 threshold evaluation
│   ├── tune.py                              # RandomizedSearchCV tuning & model export
│   └── explain.py                           # Global SHAP summary plots
├── run.py                                   # One-command server launcher
└── requirements.txt
```

## How to Run
1. Activate the virtual environment:
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
2. Start the platform (serves both FastAPI backend & React/Tailwind UI):
   ```powershell
   python run.py
   ```
3. Open in your browser:
   - **Dashboard:** http://127.0.0.1:8000
   - **API Docs (Swagger):** http://127.0.0.1:8000/docs

*(Optional)* Set `GEMINI_API_KEY` or `OPENAI_API_KEY` in your environment to upgrade the RAG Copilot from offline policy synthesis to live LLM narrative generation.
