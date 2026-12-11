"""Entraîner la régression logistique et l'enregistrer (→ modele/modele.joblib).     Lancement : python 1_ia_predictive/03_entrainer_modele.py"""
from assistant import chemins
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIQUES = ["tenure", "SeniorCitizen"]
CATEGORIES = ["Contract", "InternetService", "PaymentMethod", "OnlineSecurity", "TechSupport", "PaperlessBilling"]

train = pd.read_csv(chemins.TRAIN)
X_train = train.drop(columns=["customerID", "churn"])
y_train = train["churn"]

bete = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
print("modèle bête :", bete.score(X_train, y_train))

preparation = ColumnTransformer([
    ("nombres", StandardScaler(), NUMERIQUES),
    ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
])
modele = Pipeline([
    ("preparation", preparation),
    ("regression", LogisticRegression(C=0.1, max_iter=1000)),
])
modele.fit(X_train, y_train)
print("régression logistique :", modele.score(X_train, y_train))

noms = modele.named_steps["preparation"].get_feature_names_out()
poids = modele.named_steps["regression"].coef_[0]
print(pd.Series(poids, index=noms).sort_values())

joblib.dump(modele, chemins.MODELE)
