"""Expérience 1 (classification) : la régression logistique contre un modèle « bête » et contre XGBoost.

    python evaluer_modele.py
"""
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from assistant.donnees import CHEMIN_MODELE, VARIABLES, charger_clients

entrainement, test = charger_clients()
X_test, y_test = test[VARIABLES], test["churn"]

modele = joblib.load(CHEMIN_MODELE)
# Le modèle « bête » donne à tout le monde le même risque : le taux de départ moyen
bete = DummyClassifier(strategy="prior").fit(entrainement[VARIABLES], entrainement["churn"])
proba = modele.predict_proba(X_test)[:, 1]

# XGBoost, réglé comme au TP3 : petits pas, beaucoup d'arbres, et arrêt quand il ne progresse plus sur un jeu de
# validation pris dans l'entraînement (le test ne sert qu'à la note finale). Même préparation des variables.
X_appris, X_valid, y_appris, y_valid = train_test_split(
    entrainement[VARIABLES], entrainement["churn"], test_size=0.2, stratify=entrainement["churn"], random_state=42)
preparation = clone(modele.named_steps["preparation"]).fit(X_appris)
xgboost = XGBClassifier(n_estimators=3000, learning_rate=0.05, max_depth=3, early_stopping_rounds=50,
                        eval_metric="logloss", random_state=42)
xgboost.fit(preparation.transform(X_appris), y_appris,
            eval_set=[(preparation.transform(X_valid), y_valid)], verbose=False)
proba_xgboost = xgboost.predict_proba(preparation.transform(X_test))[:, 1]

print(f"Test : {len(test)} clients jamais vus à l'entraînement\n")
for nom, p in [("modèle bête", bete.predict_proba(X_test)[:, 1]), ("régression logistique", proba),
               ("XGBoost", proba_xgboost)]:
    print(f"{nom:22} exactitude {accuracy_score(y_test, p >= 0.5):.3f} | AUC {roc_auc_score(y_test, p):.3f}"
          f" | Brier {brier_score_loss(y_test, p):.3f}")
print(f"(XGBoost s'est arrêté à {xgboost.best_iteration + 1} arbres)")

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
