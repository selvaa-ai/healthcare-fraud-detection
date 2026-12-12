import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (precision_recall_curve, average_precision_score,
                             roc_auc_score, classification_report, confusion_matrix)
from xgboost import XGBClassifier

prov = pd.read_csv('data/provider_features.csv')
X = prov.drop(columns=['Provider', 'PotentialFraud'])
y = prov['PotentialFraud']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

ratio = (y_train == 0).sum() / (y_train == 1).sum()

models = {
    'Logistic Regression': make_pipeline(
        StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=1000)),
    'Random Forest': RandomForestClassifier(
        class_weight='balanced', n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(
        scale_pos_weight=ratio, n_estimators=100, eval_metric='logloss', random_state=42),
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    # 1. Train data la mattum cross-validation (test data touch panna koodadhu)
    oof = cross_val_predict(model, X_train, y_train, cv=skf, method='predict_proba')[:, 1]
    print(f"\n=== {name} ===")
    print("CV ROC-AUC:", round(roc_auc_score(y_train, oof), 3))
    print("CV PR-AUC :", round(average_precision_score(y_train, oof), 3))

    # 2. Threshold select (F2 = recall ku athiga mukkiyathuvam)
    prec, rec, thr = precision_recall_curve(y_train, oof)
    f2 = 5 * prec * rec / (4 * prec + rec + 1e-9)
    best_thr = thr[np.argmax(f2[:-1])]
    print("Best threshold (F2):", round(best_thr, 3))

    # 3. Full train data la fit panni, test la oru thadava mattum evaluate
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= best_thr).astype(int)
    print(classification_report(y_test, pred, digits=3))
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))