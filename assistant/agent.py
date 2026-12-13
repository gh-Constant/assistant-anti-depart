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
    # Le client ouvert est écrit dans le message de la question, pas dans la consigne : la consigne et l'historique
    # ne changent jamais, ils ne font que s'allonger. Modifier la consigne quand le conseiller change de fiche fait
    # refuser la requête par l'API (les blocs de réflexion déjà reçus sont liés à la consigne d'origine).
    contenu = question
    if client_ouvert:
        contenu = f"(Fiche ouverte : client {client_ouvert}. « Ce client » = lui.)\n{question}"
    conversation.append({"role": "user", "content": contenu})
    journal = []
    for _ in range(max_etapes):
        reponse = client.beta.messages.create(model=MODELE, **REGLAGES, system=CONSIGNE, tools=OUTILS,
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
