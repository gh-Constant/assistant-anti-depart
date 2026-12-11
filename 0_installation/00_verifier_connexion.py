"""Vérifier que la connexion à Claude marche (clé API, nom du modèle).     Lancement : python 0_installation/00_verifier_connexion.py"""
# On importe le client, le modèle et les réglages définis dans llm.py
# (c'est llm.py qui charge les variables d'environnement et instancie le client avec la librairie Anthropic)

from assistant.llm import MODELE, REGLAGES, client, texte

# On crée une requête de test pour tester la connexion du client Anthropic

reponse = client.beta.messages.create(
    model=MODELE, **REGLAGES,
    messages=[{"role": "user", "content": "Réponds juste : bonjour !"}],
)

# On affiche la réponse

print(MODELE, ":", texte(reponse))
