"""Ce que les trois outils partagent : le modèle entraîné et les clients, chargés une seule fois."""
import joblib
import pandas as pd

from assistant import chemins

MODELE = joblib.load(chemins.MODELE)

# Les clients du jeu de test : le modèle ne les a jamais vus, ce sont les « vrais clients » de l'assistant
CLIENTS = pd.read_csv(chemins.TEST).set_index("customerID")


def profil(id_client):
    """Le profil d'un client, tel que le modèle l'attend (une ligne, sans la cible). Erreur claire s'il n'existe pas."""
    if id_client not in CLIENTS.index:
        raise ValueError(f"client inconnu : {id_client}")
    return CLIENTS.loc[[id_client]].drop(columns=["churn"])
