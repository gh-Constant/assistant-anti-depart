"""Mesurer si l'agent choisit le bon outil, sur 10 questions annotées à la main.     Lancement : python 2_ia_generative/12_evaluer_agent.py"""
from assistant.agent import CONSIGNE, OUTILS
from assistant.llm import MODELE, REGLAGES, client

QUESTIONS = [
    ("Le client 6230-BSUXY va-t-il partir ?", "predire_risque"),
    ("Quel est le risque de départ du client 4376-KFVRS ?", "predire_risque"),
    ("Pourquoi le client 6230-BSUXY est-il à risque ?", "expliquer_risque"),
    ("Quels facteurs expliquent le risque du client 0480-KYJVA ?", "expliquer_risque"),
    ("Et si le client 6230-BSUXY passait en contrat annuel ?", "simuler_changement"),
    ("Le client 6230-BSUXY partirait-il moins s'il payait par carte automatique ?", "simuler_changement"),
    ("Que se passe-t-il si 4376-KFVRS repasse en contrat mensuel ?", "simuler_changement"),
    ("Bonjour !", "aucun"),
    ("Qu'est-ce qu'un contrat sans engagement ?", "aucun"),
    ("Rédige un SMS de bienvenue pour un nouveau client.", "aucun"),
]


def premier_outil(question, consigne, outils):
    reponse = client.beta.messages.create(model=MODELE, **REGLAGES, system=consigne, tools=outils,
                                          messages=[{"role": "user", "content": question}])
    appels = [bloc.name for bloc in reponse.content if bloc.type == "tool_use"]
    return appels[0] if appels else "aucun"


# Expérience : la consigne et les descriptions des outils sont le « prompt » de l'agent. Que se passe-t-il sans elles ?
# Sans elles, le LLM ne voit plus que le nom des outils et de leurs paramètres.
OUTILS_SANS_DESCRIPTION = [{**outil, "description": ""} for outil in OUTILS]
VERSIONS = [("avec consigne et descriptions", CONSIGNE, OUTILS),
            ("sans consigne ni descriptions", "Tu es un assistant.", OUTILS_SANS_DESCRIPTION)]

if __name__ == "__main__":
    scores = []
    for version, consigne, outils in VERSIONS:
        print(f"--- {version}")
        bons = 0
        for question, attendu in QUESTIONS:
            obtenu = premier_outil(question, consigne, outils)
            bons += obtenu == attendu
            print("✅" if obtenu == attendu else "❌", question, "|", attendu, "|", obtenu)
        scores.append(f"{version} : {bons} / {len(QUESTIONS)}")
    print()
    print("\n".join(scores))
