"""Choisir les variables et couper les clients en entraînement / test (→ data/train.csv, data/test.csv).     Lancement : python 1_ia_predictive/02_preparer_donnees.py"""
from assistant import chemins
import pandas as pd
from sklearn.model_selection import train_test_split

VARIABLES = ["tenure", "SeniorCitizen", "Contract", "InternetService", "PaymentMethod",
             "OnlineSecurity", "TechSupport", "PaperlessBilling"]

# On lit le tableaux des clients
df = pd.read_csv(chemins.DONNEES)

# On crée une nouvelle colonne churn en int : 1 si le client est parti, 0 sinon (c'est la cible à prédire)
df["churn"] = (df["Churn"] == "Yes").astype(int)

# On ne garde que l'identifiant, les 8 variables que le modèle a le droit de regarder, et la cible
df = df[["customerID"] + VARIABLES + ["churn"]]

# On coupe les clients au hasard : 80 % pour entraîner le modèle, 20 % mis de côté pour le tester
# stratify garde la même part de départs des deux côtés, random_state=42 refait toujours le même tirage
train, test = train_test_split(df, test_size=0.2, stratify=df["churn"], random_state=42)

# On enregistre les deux morceaux, sans la colonne de numéros de ligne (index=False)
train.to_csv(chemins.TRAIN, index=False)
test.to_csv(chemins.TEST, index=False)

# On vérifie : le nombre de clients et la part de départs de chaque morceau
print(len(train), train["churn"].mean())
print(len(test), test["churn"].mean())
