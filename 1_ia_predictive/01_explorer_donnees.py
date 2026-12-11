"""Regarder les données avant de faire de l'IA.     Lancement : python 1_ia_predictive/01_explorer_donnees.py"""
from assistant import chemins
import pandas as pd

# On lis le csv telco_churn.csv (il répertorie le churn de chaque personne en fonctions de critéres)
df = pd.read_csv(chemins.DONNEES)

# On affiche la tailles du tableaux en affichant le nombre de personnes
print(df.shape)

# On affiche plus spécifiquement en exemple la premiére personne
print(df.iloc[0])

# pas compris à quoi sa sert d'affiche le nombre d'endroit ou y'a churn ? y'a pas churn dans chaque personne en flase ou true ?
print(df["Churn"].value_counts())
# On affiche le pourcnetage de cas ou la personne à churn = Yes
print((df["Churn"] == "Yes").mean())

# Création d'une colonne parti
df["parti"] = (df["Churn"] == "Yes").astype(int)
# Affichage du pourcentage de churn en fonction du contrat
print(df.groupby("Contract")["parti"].mean())
# Affichage du pourcentage de churn en fonction de la connexion internet
print(df.groupby("InternetService")["parti"].mean())

# on crée des les tranches de (-1 à 6,7 à 12, 13 à 24, 25, 48 49 à 72) depuis le tableaux des clients
tranches = pd.cut(df["tenure"], bins=[-1, 6, 12, 24, 48, 72])
# On affiche les clients en triant par groupby leur tranches en affichant à coté le pourcnetage de parti/churn
print(df.groupby(tranches, observed=True)["parti"].mean())
