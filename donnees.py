"""Chargement des données Telco et correspondance entre les noms du jeu (anglais) et ceux de l'assistant (français).

Ce module est partagé par le notebook d'entraînement (01_Modele_Churn.ipynb) et par les outils de l'agent
(outils.py) : la préparation des données est donc exactement la même à l'entraînement et en production.
"""
from pathlib import Path

import pandas as pd

DOSSIER = Path(__file__).resolve().parent
FICHIER_DONNEES = DOSSIER / "data" / "telco_churn.csv"
FICHIER_MODELE = DOSSIER / "modele" / "modele_churn.joblib"
FICHIER_INFOS = DOSSIER / "modele" / "infos_modele.json"
RANDOM_STATE = 42

# Variables écartées du modèle (voir 01_Modele_Churn.ipynb, partie 3) :
# - customerID : un identifiant, aucune information ;
# - gender : n'apporte rien (AUC identique) et pose un problème d'équité ;
# - TotalCharges : ≈ ancienneté × facture mensuelle, redondante, et rendrait les simulations incohérentes ;
# - MonthlyCharges : déterminée à 99,9 % par les services souscrits (R² = 0,999), donc redondante ; elle faisait
#   croire au modèle qu'une facture plus élevée réduit le risque. Un modèle de prix à part l'estime (modele_prix).
VARIABLES_ECARTEES = ["customerID", "gender", "TotalCharges", "MonthlyCharges"]
CIBLE = "Churn"

VARIABLES_NUMERIQUES = ["tenure", "SeniorCitizen"]
VARIABLES_CATEGORIELLES = [
    "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]
VARIABLES = VARIABLES_NUMERIQUES + VARIABLES_CATEGORIELLES

# ---------------------------------------------------------------------------------------------
# Traduction : nom de la variable dans le jeu  →  (nom français, {valeur du jeu: valeur française})
# C'est la « fonction interface » du TP7 : le LLM et le conseiller parlent français,
# le modèle reçoit exactement les valeurs qu'il a vues à l'entraînement.
# ---------------------------------------------------------------------------------------------
OUI_NON = {"Yes": "oui", "No": "non"}
OPTION_INTERNET = {"Yes": "oui", "No": "non", "No internet service": "sans internet"}

TRADUCTION = {
    "SeniorCitizen": ("senior", {1: "oui", 0: "non"}),
    "Partner": ("en_couple", OUI_NON),
    "Dependents": ("personnes_a_charge", OUI_NON),
    "tenure": ("anciennete_mois", None),
    "PhoneService": ("telephone", OUI_NON),
    "MultipleLines": ("lignes_multiples", {"Yes": "oui", "No": "non", "No phone service": "sans téléphone"}),
    "InternetService": ("internet", {"DSL": "DSL", "Fiber optic": "fibre", "No": "aucun"}),
    "OnlineSecurity": ("securite_en_ligne", OPTION_INTERNET),
    "OnlineBackup": ("sauvegarde_en_ligne", OPTION_INTERNET),
    "DeviceProtection": ("protection_appareil", OPTION_INTERNET),
    "TechSupport": ("support_technique", OPTION_INTERNET),
    "StreamingTV": ("streaming_tv", OPTION_INTERNET),
    "StreamingMovies": ("streaming_films", OPTION_INTERNET),
    "Contract": ("contrat", {"Month-to-month": "mensuel", "One year": "un an", "Two year": "deux ans"}),
    "PaperlessBilling": ("facture_dematerialisee", OUI_NON),
    "PaymentMethod": ("paiement", {
        "Electronic check": "chèque électronique",
        "Mailed check": "chèque postal",
        "Bank transfer (automatic)": "virement automatique",
        "Credit card (automatic)": "carte bancaire automatique",
    }),
    "MonthlyCharges": ("facture_mensuelle", None),
}
NOM_FRANCAIS = {anglais: francais for anglais, (francais, _) in TRADUCTION.items()}
NOM_ANGLAIS = {francais: anglais for anglais, francais in NOM_FRANCAIS.items()}

# Libellés lisibles, pour les explications et l'interface
LIBELLES = {
    "senior": "Client senior (65 ans et plus)",
    "en_couple": "En couple",
    "personnes_a_charge": "Personnes à charge",
    "anciennete_mois": "Ancienneté (mois)",
    "telephone": "Ligne téléphonique",
    "lignes_multiples": "Lignes multiples",
    "internet": "Accès internet",
    "securite_en_ligne": "Option sécurité en ligne",
    "sauvegarde_en_ligne": "Option sauvegarde en ligne",
    "protection_appareil": "Option protection de l'appareil",
    "support_technique": "Option support technique",
    "streaming_tv": "Option streaming TV",
    "streaming_films": "Option streaming films",
    "contrat": "Type de contrat",
    "facture_dematerialisee": "Facture dématérialisée",
    "paiement": "Moyen de paiement",
    "facture_mensuelle": "Facture mensuelle ($)",
}

# Les services souscrits, qui déterminent le prix de l'abonnement (modèle de prix, 01_Modele_Churn.ipynb partie 3)
SERVICES = ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"]
OPTIONS_INTERNET = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


def charger_donnees():
    """Lit le CSV et corrige ses défauts (TP2, partie 1) : renvoie le DataFrame complet, cible `churn` en 0/1."""
    df = pd.read_csv(FICHIER_DONNEES)
    # TotalCharges est lu comme du texte (11 chaînes vides pour des clients de 0 mois) : on le convertit,
    # même si le modèle ne l'utilise pas, pour que le DataFrame soit propre.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["churn"] = (df[CIBLE] == "Yes").astype(int)
    return df


def vers_francais(ligne):
    """Convertit une ligne du jeu (Series, noms anglais) en dictionnaire lisible (noms et valeurs en français)."""
    profil = {}
    for anglais, (francais, valeurs) in TRADUCTION.items():
        valeur = ligne[anglais]
        if valeurs is None:
            profil[francais] = round(float(valeur), 2) if anglais == "MonthlyCharges" else int(valeur)
        else:
            profil[francais] = valeurs[valeur]
    return profil


def valeur_anglaise(variable_anglaise, valeur_francaise):
    """Traduit une valeur française vers la valeur du jeu de données (lève ValueError si elle n'existe pas)."""
    _, valeurs = TRADUCTION[variable_anglaise]
    if valeurs is None:
        return valeur_francaise
    inverse = {fr: en for en, fr in valeurs.items()}
    if valeur_francaise not in inverse:
        raise ValueError(f"valeur « {valeur_francaise} » impossible pour {NOM_FRANCAIS[variable_anglaise]} : "
                         f"valeurs permises {list(inverse)}")
    return inverse[valeur_francaise]
