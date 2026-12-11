"""Outil 1 : prédire le risque de départ d'un client.     Démonstration : python 1_ia_predictive/05_predire.py"""
from assistant.outils.chargement import MODELE, profil


def predire_risque(id_client):
    proba = MODELE.predict_proba(profil(id_client))[0, 1]
    if proba >= 0.5:
        niveau = "élevé"
    elif proba >= 0.2:
        niveau = "modéré"
    else:
        niveau = "faible"
    return {"id_client": id_client, "probabilite_depart_pourcent": round(float(100 * proba), 1), "niveau": niveau}
