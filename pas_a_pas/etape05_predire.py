import joblib
import pandas as pd

modele = joblib.load("modele.joblib")
clients = pd.read_csv("data/test.csv").set_index("customerID")


def predire_risque(id_client):
    if id_client not in clients.index:
        raise ValueError(f"client inconnu : {id_client}")
    client = clients.loc[[id_client]].drop(columns=["churn"])
    proba = modele.predict_proba(client)[0, 1]
    if proba >= 0.5:
        niveau = "élevé"
    elif proba >= 0.2:
        niveau = "modéré"
    else:
        niveau = "faible"
    return {"id_client": id_client, "probabilite_depart_pourcent": round(float(100 * proba), 1), "niveau": niveau}


if __name__ == "__main__":
    for id_client in ["6230-BSUXY", "0480-KYJVA", "4376-KFVRS"]:
        print(predire_risque(id_client), "| réalité :", clients.loc[id_client, "churn"])
