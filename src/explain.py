import os
import numpy as np
import pandas as pd
import joblib
import shap
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

prov = pd.read_csv('data/provider_features.csv')
X = prov.drop(columns=['Provider', 'PotentialFraud'])
y = prov['PotentialFraud']
_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

model = joblib.load('models/xgb_best.pkl')

# XGBoost oda built-in SHAP values (shap.TreeExplainer thevai illa)
contribs = model.get_booster().predict(xgb.DMatrix(X_test), pred_contribs=True)
sv = contribs[:, :-1]   # last column = bias, adhai remove pannurom

os.makedirs('reports', exist_ok=True)

plt.figure()
shap.summary_plot(sv, X_test, show=False)
plt.savefig('reports/shap_summary.png', dpi=150, bbox_inches='tight')
plt.close()

plt.figure()
shap.summary_plot(sv, X_test, plot_type='bar', show=False)
plt.savefig('reports/shap_bar.png', dpi=150, bbox_inches='tight')
plt.close()

imp = pd.Series(np.abs(sv).mean(axis=0), index=X_test.columns).sort_values(ascending=False)
print("Top 10 features (mean |SHAP|):")
print(imp.head(10).round(3))
print("\nCharts saved in reports/ folder")