import json
import sys

from llm import MODELE, REGLAGES, client, texte
from mes_outils import FONCTIONS, OUTILS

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
    if client_ouvert:
        conversation.append({"role": "system",
                             "content": f"Le conseiller a ouvert la fiche du client {client_ouvert} : « ce client » = lui."})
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


if __name__ == "__main__":
    conversation = []
    if "--demo" in sys.argv:
        for question in ["Ce client risque-t-il de partir ?", "Pourquoi ?", "Et s'il passait en contrat annuel ?"]:
            texte_reponse, journal = repondre(conversation, question, client_ouvert="6230-BSUXY")
            print(question)
            for nom, arguments, _ in journal:
                print("  ", nom, arguments)
            print(texte_reponse, "\n")
    else:
        while question := input("> ").strip():
            texte_reponse, journal = repondre(conversation, question)
            for nom, arguments, _ in journal:
                print("  ", nom, arguments)
            print(texte_reponse)
