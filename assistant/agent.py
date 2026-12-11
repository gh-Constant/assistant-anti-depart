"""L'agent : la consigne et la boucle LLM + outils, avec la mémoire de la conversation.     Démonstration : python 2_ia_generative/10_agent.py"""
import json

from assistant.llm import MODELE, REGLAGES, client, texte
from assistant.outils.descriptions import FONCTIONS, OUTILS

CONSIGNE = ("Tu es l'assistant anti-départ d'un opérateur télécom. Tu aides un conseiller clientèle. "
            "Tout chiffre sur un client doit venir d'un outil : n'invente jamais. « Va-t-il partir ? » → "
            "predire_risque ; « pourquoi ? » → expliquer_risque ; « et si… ? » → simuler_changement. "
            "Réponds en français, en quelques phrases. Après une simulation, rappelle que c'est une "
            "prédiction du modèle, pas une garantie.")


def executer(appel):
    try:
        return json.dumps(FONCTIONS[appel.name](**appel.input), ensure_ascii=False)
    except Exception as erreur:
        return f"Erreur : {erreur}"


def repondre(conversation, question, client_ouvert=None, max_etapes=5):
    conversation.append({"role": "user", "content": question})
    # L'API n'accepte que les rôles "user" et "assistant" dans messages : le client ouvert va donc dans la consigne
    consigne = CONSIGNE
    if client_ouvert:
        consigne += f"\nLe conseiller a ouvert la fiche du client {client_ouvert} : « ce client » = lui."
    journal = []
    for _ in range(max_etapes):
        reponse = client.beta.messages.create(model=MODELE, **REGLAGES, system=consigne, tools=OUTILS,
                                              messages=conversation)
        if reponse.stop_reason == "refusal":
            return "Le modèle a refusé de répondre à cette demande.", journal
        conversation.append({"role": "assistant", "content": reponse.content})
        appels = [bloc for bloc in reponse.content if bloc.type == "tool_use"]
        if not appels:
            return texte(reponse), journal
        resultats = []
        for appel in appels:
            resultat = executer(appel)
            journal.append((appel.name, appel.input, resultat))
            resultats.append({"type": "tool_result", "tool_use_id": appel.id, "content": resultat})
        conversation.append({"role": "user", "content": resultats})
    return "Je n'ai pas réussi à répondre, reformulez la question.", journal
