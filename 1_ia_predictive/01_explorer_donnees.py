"""Regarder les données avant de faire de l'IA.     Lancement : python 1_ia_predictive/01_explorer_donnees.py"""
from assistant import chemins
import pandas as pd

# On lit les données : une ligne par client, avec ses caractéristiques et s'il est parti (Churn)
df = pd.read_csv(chemins.DONNEES)

# La taille du tableau : (nombre de clients, nombre de colonnes)
print(df.shape)

# Le premier client, en exemple
print(df.iloc[0])

# Combien de clients sont partis (Yes) et restés (No)
print(df["Churn"].value_counts())
# La part des clients partis : 26,5 %, donc des classes déséquilibrées
print((df["Churn"] == "Yes").mean())

# Une colonne 1 (parti) / 0 (resté), pour pouvoir faire des moyennes
df["parti"] = (df["Churn"] == "Yes").astype(int)
# Le taux de départ selon le contrat
print(df.groupby("Contract")["parti"].mean())
# Le taux de départ selon l'accès internet
print(df.groupby("InternetService")["parti"].mean())

# On range les clients par tranche d'ancienneté en mois : 0-6, 7-12, 13-24, 25-48, 49-72
tranches = pd.cut(df["tenure"], bins=[-1, 6, 12, 24, 48, 72])
# Le taux de départ de chaque tranche
print(df.groupby(tranches, observed=True)["parti"].mean())
