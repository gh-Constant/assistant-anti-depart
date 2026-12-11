"""L'agent en console (la boucle est dans assistant/agent.py).     Lancement : python 2_ia_generative/10_agent.py --demo, ou python 2_ia_generative/10_agent.py pour discuter"""
import sys

from assistant.agent import repondre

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
