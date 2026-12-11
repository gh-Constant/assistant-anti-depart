"""Évaluer le modèle sur les clients du test : précision, rappel, AUC, calibration.     Lancement : python 1_ia_predictive/04_evaluer_modele.py"""
from assistant import chemins
import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score

modele = joblib.load(chemins.MODELE)
test = pd.read_csv(chemins.TEST)
X_test = test.drop(columns=["customerID", "churn"])
y_test = test["churn"]

proba = modele.predict_proba(X_test)[:, 1]
prediction = (proba >= 0.5).astype(int)

vn, fp, fn, vp = confusion_matrix(y_test, prediction).ravel()
print("vrais négatifs", vn, "| fausses alertes", fp, "| départs ratés", fn, "| départs repérés", vp)
print("précision :", round(precision_score(y_test, prediction), 2))
print("rappel :", round(recall_score(y_test, prediction), 2))
print("AUC :", round(roc_auc_score(y_test, proba), 3))

for seuil in [0.2, 0.5, 0.7]:
    p = (proba >= seuil).astype(int)
    print(seuil, p.sum(), round(precision_score(y_test, p), 2), round(recall_score(y_test, p), 2))

tranches = pd.cut(proba, bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
calibration = pd.DataFrame({"tranche": tranches, "proba": proba, "parti": y_test})
print(calibration.groupby("tranche", observed=True)[["proba", "parti"]].mean())
