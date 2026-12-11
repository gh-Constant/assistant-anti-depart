"""Ce que le LLM sait faire seul, sans outil : il ne connaît pas nos clients et n'a pas de mémoire.     Lancement : python 2_ia_generative/08_llm_seul.py"""
from assistant.llm import MODELE, REGLAGES, client, texte


def demander(messages, consigne="Tu es un assistant."):
    reponse = client.beta.messages.create(model=MODELE, **REGLAGES, system=consigne, messages=messages)
    return texte(reponse)


if __name__ == "__main__":
    print(demander([{"role": "user", "content": "Pourquoi un client d'opérateur télécom résilie-t-il son abonnement ?"}],
                   consigne="Tu es un assistant. Réponds en une phrase."))

    print(demander([{"role": "user", "content": "Le client 6230-BSUXY va-t-il résilier son abonnement ? Donne une probabilité."}]))

    print(demander([{"role": "user", "content": "Retiens ceci : le client ouvert est 6230-BSUXY."}]))
    print(demander([{"role": "user", "content": "Quel est le client ouvert ?"}]))
    print(demander([
        {"role": "user", "content": "Retiens ceci : le client ouvert est 6230-BSUXY."},
        {"role": "assistant", "content": "D'accord, le client ouvert est 6230-BSUXY."},
        {"role": "user", "content": "Quel est le client ouvert ?"},
    ]))
