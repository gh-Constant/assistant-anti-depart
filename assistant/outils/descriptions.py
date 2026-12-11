"""Les outils de l'agent : les 3 fonctions, et leur description (JSON Schema) envoyée au LLM.

OUTILS est tout ce que le LLM sait des outils ; FONCTIONS relie le nom qu'il demande à la vraie fonction Python.
"""
from assistant.outils.expliquer import expliquer_risque
from assistant.outils.predire import predire_risque
from assistant.outils.simuler import simuler_changement

ID_CLIENT = {"type": "string",
             "description": "identifiant du client tel que le conseiller le donne, par exemple 6230-BSUXY"}

OUTIL_PREDIRE = {
    "name": "predire_risque",
    "description": ("Prédit avec le modèle de l'entreprise la probabilité (en %) qu'un client résilie son "
                    "abonnement, et son niveau de risque. À utiliser pour « va-t-il partir ? », « quel risque ? »."),
    "input_schema": {"type": "object", "properties": {"id_client": ID_CLIENT}, "required": ["id_client"]},
}

OUTIL_EXPLIQUER = {
    "name": "expliquer_risque",
    "description": ("Explique POURQUOI le modèle donne ce risque au client : les 5 facteurs qui l'augmentent ou "
                    "le diminuent le plus, avec leur effet en points de %. À utiliser pour « pourquoi ? »."),
    "input_schema": {"type": "object", "properties": {"id_client": ID_CLIENT}, "required": ["id_client"]},
}

OUTIL_SIMULER = {
    "name": "simuler_changement",
    "description": ("Simule un « et si… ? » : redonne le risque du client si son contrat, son paiement ou ses "
                    "options changeaient, et le compare à son risque actuel. Un appel par scénario."),
    "input_schema": {
        "type": "object",
        "properties": {
            "id_client": ID_CLIENT,
            "changements": {
                "type": "object",
                "description": "seulement ce qui change, avec la nouvelle valeur",
                "properties": {
                    "Contract": {"type": "string", "enum": ["Month-to-month", "One year", "Two year"],
                                 "description": "contrat : au mois, un an (= contrat annuel), deux ans"},
                    "PaymentMethod": {"type": "string", "enum": ["Electronic check", "Mailed check",
                                                                 "Bank transfer (automatic)",
                                                                 "Credit card (automatic)"],
                                      "description": "moyen de paiement (les deux derniers = prélèvement automatique)"},
                    "OnlineSecurity": {"type": "string", "enum": ["Yes", "No"], "description": "option sécurité en ligne"},
                    "TechSupport": {"type": "string", "enum": ["Yes", "No"], "description": "option support technique"},
                    "PaperlessBilling": {"type": "string", "enum": ["Yes", "No"], "description": "facture électronique"},
                },
            },
        },
        "required": ["id_client", "changements"],
    },
}

OUTILS = [OUTIL_PREDIRE, OUTIL_EXPLIQUER, OUTIL_SIMULER]
FONCTIONS = {"predire_risque": predire_risque,
             "expliquer_risque": expliquer_risque,
             "simuler_changement": simuler_changement}
