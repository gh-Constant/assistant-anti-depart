"""Le modèle devient une fonction : predire_risque (assistant/outils/predire.py).     Lancement : python 1_ia_predictive/05_predire.py"""
from assistant.outils.chargement import CLIENTS
from assistant.outils.predire import predire_risque

for id_client in ["6230-BSUXY", "0480-KYJVA", "4376-KFVRS"]:
    print(predire_risque(id_client), "| réalité :", CLIENTS.loc[id_client, "churn"])
