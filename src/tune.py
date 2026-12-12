import os
import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     RandomizedSearchCV, cross_val_predict)
from sklearn.metrics import (precision_recall_curve, average_precision_score,
                             roc_auc_score, classification_report, confusion_matrix)
from xgboost import XGBClassifier

prov = pd.read_csv('data/provider_features.csv')
X = prov.drop(columns=['Provider', 'PotentialFraud'])
y = prov['PotentialFraud']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

ratio = (y_train == 0).sum() / (y_train == 1).sum()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

param_dist = {
    'n_estimators': randint(100, 500),
    'max_depth': randint(2, 7),
    'learning_rate': uniform(0.01, 0.19),
    'subsample': uniform(0.6, 0.4),
    'colsample_bytree': uniform(0.6, 0.4),
    'min_child_weight': randint(1, 10),
    'scale_pos_weight': [1, float(np.sqrt(ratio)), float(ratio)],
}

search = RandomizedSearchCV(
    XGBClassifier(eval_metric='logloss', random_state=42),
    param_distributions=param_dist,
    n_iter=30,
    scoring='average_precision',   # PR-AUC, imbalanced data ku best
    cv=skf,
    random_state=42,
    n_jobs=1,
    verbose=1,
)
search.fit(X_train, y_train)

print("\nBest params:", search.best_params_)
print("Best CV PR-AUC:", round(search.best_score_, 3))

best = search.best_estimator_

# Threshold: train data la CV vechu select
oof = cross_val_predict(best, X_train, y_train, cv=skf, method='predict_proba')[:, 1]
print("CV ROC-AUC:", round(roc_auc_score(y_train, oof), 3))
print("CV PR-AUC :", round(average_precision_score(y_train, oof), 3))

prec, rec, thr = precision_recall_curve(y_train, oof)
f2 = 5 * prec * rec / (4 * prec + rec + 1e-9)
best_thr = float(thr[np.argmax(f2[:-1])])
print("Best threshold (F2):", round(best_thr, 3))

# Test data la oru thadava mattum
proba = best.predict_proba(X_test)[:, 1]
pred = (proba >= best_thr).astype(int)
print("\n=== Tuned XGBoost (Test set) ===")
print(classification_report(y_test, pred, digits=3))
print("Confusion matrix:\n", confusion_matrix(y_test, pred))
print("Test ROC-AUC:", round(roc_auc_score(y_test, proba), 3))
print("Test PR-AUC :", round(average_precision_score(y_test, proba), 3))

# Save
os.makedirs('models', exist_ok=True)
joblib.dump(best, 'models/xgb_best.pkl')
joblib.dump(best_thr, 'models/threshold.pkl')
print("\nSaved: models/xgb_best.pkl")