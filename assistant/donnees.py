"""Les données clients : chemins, variables retenues et découpage entraînement / test."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RACINE = Path(__file__).resolve().parent.parent
CHEMIN_DONNEES = RACINE / "data" / "telco_churn.csv"
CHEMIN_MODELE = RACINE / "modele" / "modele.joblib"

# Les 8 variables que le modèle a le droit de regarder
NUMERIQUES = ["tenure", "SeniorCitizen"]
CATEGORIES = ["Contract", "InternetService", "PaymentMethod", "OnlineSecurity", "TechSupport", "PaperlessBilling"]
VARIABLES = NUMERIQUES + CATEGORIES


def charger_clients():
    """Renvoie (entrainement, test), indexés par identifiant client. La colonne « churn » vaut 1 si parti.

    Le découpage est toujours le même (random_state=42) : le modèle n'apprend que sur les 80 % d'entraînement,
    et les 20 % de test servent à l'évaluer puis de portefeuille clients à l'assistant.
    """
    clients = pd.read_csv(CHEMIN_DONNEES).set_index("customerID")
    clients["churn"] = (clients["Churn"] == "Yes").astype(int)
    clients = clients[VARIABLES + ["churn"]]
    # stratify : la même proportion de départs des deux côtés
    return train_test_split(clients, test_size=0.2, stratify=clients["churn"], random_state=42)
