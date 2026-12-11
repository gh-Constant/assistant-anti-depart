"""Outil 3 : simuler un « et si… ? » en rejouant le modèle sur un profil modifié.     Démonstration : python 1_ia_predictive/07_simuler.py"""
from assistant.outils.chargement import MODELE, profil

VALEURS_PERMISES = {
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    "OnlineSecurity": ["Yes", "No"],
    "TechSupport": ["Yes", "No"],
    "PaperlessBilling": ["Yes", "No"],
}


def simuler_changement(id_client, changements):
    avant = profil(id_client)
    apres = avant.copy()
    for colonne, valeur in changements.items():
        if colonne not in VALEURS_PERMISES:
            raise ValueError(f"« {colonne} » ne peut pas être simulé. Possibles : {list(VALEURS_PERMISES)}")
        if valeur not in VALEURS_PERMISES[colonne]:
            raise ValueError(f"valeur « {valeur} » impossible pour {colonne}. Possibles : {VALEURS_PERMISES[colonne]}")
        if colonne in ("OnlineSecurity", "TechSupport") and avant.iloc[0]["InternetService"] == "No":
            raise ValueError(f"impossible : {colonne} demande un accès internet, et ce client n'en a pas")
        apres[colonne] = valeur
    p_avant = MODELE.predict_proba(avant)[0, 1]
    p_apres = MODELE.predict_proba(apres)[0, 1]
    return {"id_client": id_client, "changements": changements,
            "risque_actuel_pourcent": round(float(100 * p_avant), 1),
            "risque_apres_changement_pourcent": round(float(100 * p_apres), 1),
            "variation_en_points": round(float(100 * (p_apres - p_avant)), 1),
            "attention": "c'est ce que prédit le modèle (une corrélation), pas une garantie"}
