import pandas as pd
import time
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, average_precision_score
from xgboost import XGBClassifier

prov = pd.read_csv('data/provider_features.csv')
X = prov.drop(columns=['Provider', 'PotentialFraud'])
y = prov['PotentialFraud']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

print("Train:", X_train.shape, "| Test:", X_test.shape)
ratio = (y_train == 0).sum() / (y_train == 1).sum()

models = {
    'Logistic Regression': make_pipeline(
        StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=1000)),
    'Random Forest': RandomForestClassifier(
        class_weight='balanced', n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(
        scale_pos_weight=ratio, n_estimators=100, eval_metric='logloss', random_state=42),
}

for name, model in models.items():
    t = time.time()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    print(f"\n=== {name} ({round(time.time() - t, 1)} sec) ===")
    print(classification_report(y_test, pred, digits=3))
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))
    print("ROC-AUC:", round(roc_auc_score(y_test, proba), 3))
    print("PR-AUC :", round(average_precision_score(y_test, proba), 3))