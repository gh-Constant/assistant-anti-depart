"""Expliquer : expliquer_risque (assistant/outils/expliquer.py).     Lancement : python 1_ia_predictive/06_expliquer.py"""
from assistant.outils.expliquer import expliquer_risque

resultat = expliquer_risque("6230-BSUXY")
print(resultat["probabilite_depart_pourcent"], resultat["risque_d_un_client_moyen_pourcent"])
for facteur in resultat["facteurs"]:
    print(facteur)
