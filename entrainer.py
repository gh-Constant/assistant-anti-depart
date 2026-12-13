"""Entraîne le modèle de résiliation et l'enregistre dans modele/modele.joblib.

    python entrainer.py
"""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from assistant.donnees import CATEGORIES, CHEMIN_MODELE, NUMERIQUES, VARIABLES, charger_clients

entrainement, _ = charger_clients()

# La préparation : les nombres sont mis à la même échelle, chaque catégorie devient des colonnes de 0 et de 1
preparation = ColumnTransformer([
    ("nombres", StandardScaler(), NUMERIQUES),
    ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIES),
])
modele = Pipeline([
    ("preparation", preparation),
    ("regression", LogisticRegression(C=0.1, max_iter=1000)),
])
modele.fit(entrainement[VARIABLES], entrainement["churn"])
joblib.dump(modele, CHEMIN_MODELE)

# Les poids appris : positif = fait monter le risque, négatif = le fait baisser
poids = pd.Series(modele.named_steps["regression"].coef_[0],
                  index=modele.named_steps["preparation"].get_feature_names_out())
print(poids.sort_values().round(2).to_string())
print(f"\nModèle entraîné sur {len(entrainement)} clients et enregistré dans {CHEMIN_MODELE}")
