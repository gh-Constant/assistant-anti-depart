"""Expérience 1 (classification) : la régression logistique contre un modèle « bête », sur le jeu de test.

    python evaluer_modele.py
"""
import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, precision_score, recall_score,
                             roc_auc_score)

from assistant.donnees import CHEMIN_MODELE, VARIABLES, charger_clients

entrainement, test = charger_clients()
X_test, y_test = test[VARIABLES], test["churn"]

modele = joblib.load(CHEMIN_MODELE)
# Le modèle « bête » donne à tout le monde le même risque : le taux de départ moyen
bete = DummyClassifier(strategy="prior").fit(entrainement[VARIABLES], entrainement["churn"])
proba = modele.predict_proba(X_test)[:, 1]

print(f"Test : {len(test)} clients jamais vus à l'entraînement\n")
for nom, p in [("modèle bête", bete.predict_proba(X_test)[:, 1]), ("régression logistique", proba)]:
    print(f"{nom:22} exactitude {accuracy_score(y_test, p >= 0.5):.3f} | AUC {roc_auc_score(y_test, p):.3f}"
          f" | Brier {brier_score_loss(y_test, p):.3f}")

vn, fp, fn, vp = confusion_matrix(y_test, proba >= 0.5).ravel()
print(f"\nAu seuil 0,5 : {vp} départs repérés, {fn} ratés, {fp} fausses alertes, {vn} fidèles bien reconnus")

print("\nEffet du seuil d'alerte")
for seuil in [0.2, 0.5, 0.7]:
    alerte = proba >= seuil
    print(f"  seuil {seuil} : {alerte.sum():4} alertes | précision {precision_score(y_test, alerte):.2f}"
          f" | rappel {recall_score(y_test, alerte):.2f}")

print("\nCalibration : risque annoncé contre part réelle de départs, par tranche")
tranches = pd.cut(proba, bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
calibration = pd.DataFrame({"tranche": tranches, "annoncé": proba, "réel": y_test.values})
print(calibration.groupby("tranche", observed=True)[["annoncé", "réel"]].mean().round(2))
