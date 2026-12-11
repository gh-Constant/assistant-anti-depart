"""Simuler un « et si… ? » : simuler_changement (assistant/outils/simuler.py).     Lancement : python 1_ia_predictive/07_simuler.py"""
from assistant.outils.simuler import simuler_changement

print(simuler_changement("6230-BSUXY", {"Contract": "One year"}))
print(simuler_changement("6230-BSUXY", {"Contract": "Two year"}))
print(simuler_changement("6230-BSUXY", {"Contract": "Two year", "PaymentMethod": "Credit card (automatic)",
                                        "TechSupport": "Yes"}))
