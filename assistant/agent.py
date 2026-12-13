"""IA générative : l'agent. Le LLM lit la question, demande un outil, lit son résultat et rédige la réponse.

Le LLM ne calcule aucun risque : il choisit la fonction et ses arguments, c'est notre code qui l'exécute.
"""
import json
import os

import anthropic
from dotenv import load_dotenv

from assistant.outils import CHANGEMENTS_POSSIBLES, expliquer_risque, predire_risque, simuler_changement

load_dotenv()                                    # lit la clé d'API dans le fichier .env (jamais publié)
NOM_LLM = os.getenv("LLM_MODEL", "claude-opus-5-5")
REGLAGES = {
    "max_tokens": 16000,
    "output_config": {"effort": "low"},          # peu de réflexion : la tâche est simple
    "betas": ["server-side-fallback-2026-07-01"],
    "fallbacks": "default",                      # si le modèle refuse, un modèle de secours répond
}

CONSIGNE = ("Tu es l'assistant anti-départ d'un opérateur télécom. Tu aides un conseiller clientèle. "
            "Tout chiffre sur un client doit venir d'un outil : n'invente jamais. « Va-t-il partir ? » → "
            "predire_risque ; « pourquoi ? » → expliquer_risque ; « et si… ? » → simuler_changement. "
            "Réponds en français, en quelques phrases. Après une simulation, rappelle que c'est une "
            "prédiction du modèle, pas une garantie.")

# La description des outils : c'est tout ce que le LLM sait d'eux
ID_CLIENT = {"type": "string",
             "description": "identifiant du client tel que le conseiller le donne, par exemple 6230-BSUXY"}
DESCRIPTIONS_CHANGEMENTS = {
    "Contract": "contrat : au mois, un an (= contrat annuel), deux ans",
    "PaymentMethod": "moyen de paiement (les deux derniers = prélèvement automatique)",
    "OnlineSecurity": "option sécurité en ligne",
    "TechSupport": "option support technique",
    "PaperlessBilling": "facture électronique",
}
OUTILS = [
    {
        "name": "predire_risque",
        "description": ("Prédit avec le modèle de l'entreprise la probabilité (en %) qu'un client résilie son "
                        "abonnement, et son niveau de risque. À utiliser pour « va-t-il partir ? », « quel risque ? »."),
        "input_schema": {"type": "object", "properties": {"id_client": ID_CLIENT}, "required": ["id_client"]},
    },
    {
        "name": "expliquer_risque",
        "description": ("Explique POURQUOI le modèle donne ce risque au client : les 5 facteurs qui l'augmentent ou "
                        "le diminuent le plus, avec leur effet en points de %. À utiliser pour « pourquoi ? »."),
        "input_schema": {"type": "object", "properties": {"id_client": ID_CLIENT}, "required": ["id_client"]},
    },
    {
        "name": "simuler_changement",
        "description": ("Simule un « et si… ? » : redonne le risque du client si son contrat, son paiement ou ses "
                        "options changeaient, et le compare à son risque actuel. Un appel par scénario."),
        "input_schema": {
            "type": "object",
            "properties": {
                "id_client": ID_CLIENT,
                "changements": {
                    "type": "object",
                    "description": "seulement ce qui change, avec la nouvelle valeur",
                    "properties": {
                        variable: {"type": "string", "enum": valeurs,   # enum : le LLM ne peut pas inventer
                                   "description": DESCRIPTIONS_CHANGEMENTS[variable]}
                        for variable, valeurs in CHANGEMENTS_POSSIBLES.items()
                    },
                },
            },
            "required": ["id_client", "changements"],
        },
    },
]
# Le lien entre le nom demandé par le LLM et la vraie fonction Python
FONCTIONS = {"predire_risque": predire_risque,
             "expliquer_risque": expliquer_risque,
             "simuler_changement": simuler_changement}


def appeler_llm(conversation, consigne=CONSIGNE, outils=OUTILS):
    return anthropic.Anthropic().beta.messages.create(model=NOM_LLM, system=consigne, tools=outils,
                                                      messages=conversation, **REGLAGES)


def executer(appel):
    """Exécute l'outil demandé. Une erreur est renvoyée au LLM en texte, pour qu'il puisse l'expliquer."""
    try:
        return json.dumps(FONCTIONS[appel.name](**appel.input), ensure_ascii=False)
    except Exception as erreur:
        return f"Erreur : {erreur}"


def repondre(conversation, question, client_ouvert=None, max_etapes=5):
    """Répond à une question. Renvoie (réponse, journal des outils appelés).

    « conversation » est la mémoire de l'agent : la liste de tous les messages, renvoyée en entier à chaque appel.
    """
    if client_ouvert:
        # La fiche ouverte est écrite dans la question et pas dans la consigne : la consigne ne doit jamais changer
        # au cours d'une conversation, sinon l'API refuse la requête.
        question = f"(Fiche ouverte : client {client_ouvert}. « Ce client » = lui.)\n{question}"
    conversation.append({"role": "user", "content": question})
    journal = []

    for _ in range(max_etapes):                  # limite : jamais de boucle sans fin
        reponse = appeler_llm(conversation)
        if reponse.stop_reason == "refusal":
            return "Le modèle a refusé de répondre à cette demande.", journal
        conversation.append({"role": "assistant", "content": reponse.content})

        appels = [bloc for bloc in reponse.content if bloc.type == "tool_use"]
        if not appels:                           # plus d'outil demandé : c'est la réponse finale
            return "".join(bloc.text for bloc in reponse.content if bloc.type == "text"), journal

        resultats = []
        for appel in appels:
            resultat = executer(appel)
            journal.append((appel.name, appel.input, resultat))
            resultats.append({"type": "tool_result", "tool_use_id": appel.id, "content": resultat})
        conversation.append({"role": "user", "content": resultats})

    return "Je n'ai pas réussi à répondre, reformulez la question.", journal
