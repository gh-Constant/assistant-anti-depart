"""Expérience 3 : et si on demandait directement le risque à un LLM, sans modèle entraîné ?

Haiku et Sonnet reçoivent les mêmes 8 informations que la régression logistique, pour les mêmes 200 clients du test.
Nécessite la clé d'API (400 appels facturés).

    python evaluer_llm.py
"""
import json
from concurrent.futures import ThreadPoolExecutor

import anthropic
import joblib
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from assistant.donnees import CHEMIN_MODELE, VARIABLES, charger_clients
from assistant.outils import LIBELLES, TRADUCTIONS

LLMS = ["claude-haiku-5-5", "claude-sonnet-5-5"]
NOMBRE_DE_CLIENTS = 200

# On impose la forme de la réponse (sorties structurées) : un JSON avec un seul nombre
FORMAT = {"type": "json_schema", "schema": {
    "type": "object",
    "properties": {"risque_pourcent": {"type": "integer", "description": "entre 0 et 100"}},
    "required": ["risque_pourcent"],
    "additionalProperties": False,
}}

load_dotenv()
client = anthropic.Anthropic()


def fiche(ligne):
    """La fiche du client en français, avec exactement les variables du modèle."""
    lignes = []
    for variable in VARIABLES:
        valeur = str(ligne[variable])
        if variable == "SeniorCitizen":
            valeur = "oui" if valeur == "1" else "non"
        lignes.append(f"- {LIBELLES[variable]} : {TRADUCTIONS.get(valeur, valeur)}")
    return "\n".join(lignes)


def demander(llm, ligne, taux_moyen):
    question = (f"Voici la fiche d'un client d'un opérateur télécom. En moyenne, {taux_moyen:.0%} des clients "
                f"résilient leur abonnement.\n\n{fiche(ligne)}\n\nEstime la probabilité que ce client résilie.")
    reponse = client.messages.create(model=llm, max_tokens=4000, messages=[{"role": "user", "content": question}],
                                     output_config={"effort": "low", "format": FORMAT})
    if reponse.stop_reason != "end_turn":
        raise RuntimeError(f"réponse incomplète : {reponse.stop_reason}")
    texte = "".join(bloc.text for bloc in reponse.content if bloc.type == "text")
    return min(max(json.loads(texte)["risque_pourcent"], 0), 100) / 100


entrainement, test = charger_clients()
# 200 clients du test, avec la même proportion de départs que le test entier
echantillon, _ = train_test_split(test, train_size=NOMBRE_DE_CLIENTS, stratify=test["churn"], random_state=42)
reel = echantillon["churn"]
taux_moyen = entrainement["churn"].mean()
lignes = [ligne for _, ligne in echantillon.iterrows()]

probabilites = {
    "modèle bête": [taux_moyen] * len(echantillon),
    "régression logistique": joblib.load(CHEMIN_MODELE).predict_proba(echantillon[VARIABLES])[:, 1],
}
for llm in LLMS:
    with ThreadPoolExecutor(max_workers=8) as executeur:      # 8 appels en même temps
        probabilites[llm] = list(executeur.map(lambda ligne: demander(llm, ligne, taux_moyen), lignes))

print(f"{len(echantillon)} clients du test, dont {reel.sum()} partis\n")
for nom, proba in probabilites.items():
    alertes = [p >= 0.5 for p in proba]
    print(f"{nom:22} exactitude {accuracy_score(reel, alertes):.3f} | AUC {roc_auc_score(reel, proba):.3f}"
          f" | Brier {brier_score_loss(reel, proba):.3f}")
