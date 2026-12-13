"""IA prédictive : les trois actions possibles avec le modèle entraîné.

predire_risque      quelle est la probabilité que ce client parte ?
expliquer_risque    quels facteurs la font monter ou baisser ?
simuler_changement  que devient-elle si son contrat ou ses options changent ?
"""
import joblib
import numpy as np
import pandas as pd

from assistant.donnees import CHEMIN_MODELE, VARIABLES, charger_clients

# Chargés une seule fois, au démarrage
modele = joblib.load(CHEMIN_MODELE)
entrainement, clients = charger_clients()     # « clients » = le jeu de test, jamais vu par le modèle

preparation = modele.named_steps["preparation"]
regression = modele.named_steps["regression"]
colonnes = preparation.get_feature_names_out()                            # ex. « categories__Contract_One year »
client_moyen = preparation.transform(entrainement[VARIABLES]).mean(axis=0)

# Ce qu'on a le droit de simuler
CHANGEMENTS_POSSIBLES = {
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    "OnlineSecurity": ["Yes", "No"],
    "TechSupport": ["Yes", "No"],
    "PaperlessBilling": ["Yes", "No"],
}

# Des noms en français pour les explications
LIBELLES = {"tenure": "ancienneté (en mois)", "SeniorCitizen": "client de plus de 65 ans",
            "Contract": "type de contrat", "InternetService": "accès internet", "PaymentMethod": "moyen de paiement",
            "OnlineSecurity": "option sécurité en ligne", "TechSupport": "option support technique",
            "PaperlessBilling": "facture électronique"}
TRADUCTIONS = {"Month-to-month": "mensuel (sans engagement)", "One year": "un an", "Two year": "deux ans",
               "Fiber optic": "fibre", "No internet service": "sans internet", "Yes": "oui", "No": "non",
               "Electronic check": "chèque électronique (paiement manuel)", "Mailed check": "chèque postal",
               "Bank transfer (automatic)": "virement automatique",
               "Credit card (automatic)": "carte bancaire automatique"}


def profil(id_client):
    """La ligne du client, telle que le modèle l'attend."""
    if id_client not in clients.index:
        raise ValueError(f"client inconnu : {id_client}")
    return clients.loc[[id_client], VARIABLES]


def pourcent(probabilite):
    return round(float(100 * probabilite), 1)


def sigmoide(score):
    """Transforme le score de la régression logistique en probabilité entre 0 et 1."""
    return 1 / (1 + np.exp(-score))


def predire_risque(id_client):
    proba = modele.predict_proba(profil(id_client))[0, 1]
    niveau = "élevé" if proba >= 0.5 else "modéré" if proba >= 0.2 else "faible"
    return {"id_client": id_client, "probabilite_depart_pourcent": pourcent(proba), "niveau": niveau}


def expliquer_risque(id_client):
    client = profil(id_client)
    valeurs = preparation.transform(client)[0]

    # La contribution d'une colonne = son poids × l'écart entre ce client et le client moyen
    contributions = pd.Series(regression.coef_[0] * (valeurs - client_moyen), index=colonnes)
    # Une variable à catégories occupe plusieurs colonnes : on additionne leurs contributions
    variable_de = {c: v for c in colonnes for v in VARIABLES
                   if c.split("__")[1] == v or c.split("__")[1].startswith(v + "_")}
    contributions = contributions.groupby(variable_de).sum()

    score_moyen = regression.intercept_[0] + regression.coef_[0] @ client_moyen
    score = score_moyen + contributions.sum()

    facteurs = []
    for variable, contribution in contributions.sort_values(key=abs, ascending=False).head(5).items():
        valeur = str(client.iloc[0][variable])
        facteurs.append({
            "facteur": LIBELLES[variable],
            "valeur_du_client": TRADUCTIONS.get(valeur, valeur),
            "effet": "augmente le risque" if contribution > 0 else "diminue le risque",
            "effet_en_points": pourcent(sigmoide(score) - sigmoide(score - contribution)),
        })
    return {"id_client": id_client,
            "probabilite_depart_pourcent": pourcent(sigmoide(score)),
            "risque_d_un_client_moyen_pourcent": pourcent(sigmoide(score_moyen)),
            "facteurs": facteurs,
            "a_savoir": "les effets en points ne s'additionnent pas ; ils décrivent le modèle, pas une cause"}


def simuler_changement(id_client, changements):
    avant = profil(id_client)
    apres = avant.copy()
    for variable, valeur in changements.items():
        if valeur not in CHANGEMENTS_POSSIBLES.get(variable, []):
            raise ValueError(f"changement impossible : {variable} = {valeur}. Possibles : {CHANGEMENTS_POSSIBLES}")
        if variable in ("OnlineSecurity", "TechSupport") and avant.iloc[0]["InternetService"] == "No":
            raise ValueError(f"impossible : {variable} demande un accès internet, et ce client n'en a pas")
        apres[variable] = valeur

    risque_avant = modele.predict_proba(avant)[0, 1]
    risque_apres = modele.predict_proba(apres)[0, 1]
    return {"id_client": id_client, "changements": changements,
            "risque_actuel_pourcent": pourcent(risque_avant),
            "risque_apres_changement_pourcent": pourcent(risque_apres),
            "variation_en_points": pourcent(risque_apres - risque_avant),
            "attention": "c'est ce que prédit le modèle (une corrélation), pas une garantie"}
