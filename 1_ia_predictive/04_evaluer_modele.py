"""Évaluer le modèle sur les clients du test : précision, rappel, AUC, calibration.     Lancement : python 1_ia_predictive/04_evaluer_modele.py"""
from assistant import chemins
import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, precision_score, recall_score,
                             roc_auc_score)

modele = joblib.load(chemins.MODELE)
test = pd.read_csv(chemins.TEST)
X_test = test.drop(columns=["customerID", "churn"])
y_test = test["churn"]

proba = modele.predict_proba(X_test)[:, 1]
prediction = (proba >= 0.5).astype(int)

# Expérience : le modèle « bête » (il donne à tout le monde le taux de départ moyen) contre la régression logistique,
# tous les deux sur les clients du test
train = pd.read_csv(chemins.TRAIN)
bete = DummyClassifier(strategy="prior").fit(train.drop(columns=["customerID", "churn"]), train["churn"])
for nom, p in [("modèle bête", bete.predict_proba(X_test)[:, 1]), ("régression logistique", proba)]:
    print(f"{nom:22} exactitude {accuracy_score(y_test, p >= 0.5):.3f} | AUC {roc_auc_score(y_test, p):.3f}"
          f" | Brier {brier_score_loss(y_test, p):.3f}")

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
