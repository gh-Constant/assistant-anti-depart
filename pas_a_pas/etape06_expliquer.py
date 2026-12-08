import joblib
import numpy as np
import pandas as pd

modele = joblib.load("modele.joblib")
clients = pd.read_csv("data/test.csv").set_index("customerID")
preparation = modele.named_steps["preparation"]
regression = modele.named_steps["regression"]
poids = regression.coef_[0]
noms_colonnes = preparation.get_feature_names_out()
VARIABLES = list(clients.columns.drop("churn"))

X_train = pd.read_csv("data/train.csv").drop(columns=["customerID", "churn"])
moyennes = np.asarray(preparation.transform(X_train).mean(axis=0)).ravel()

LIBELLES = {"tenure": "ancienneté (en mois)", "SeniorCitizen": "client de plus de 65 ans",
            "Contract": "type de contrat", "InternetService": "accès internet", "PaymentMethod": "moyen de paiement",
            "OnlineSecurity": "option sécurité en ligne", "TechSupport": "option support technique",
            "PaperlessBilling": "facture électronique"}
TRADUCTIONS = {"Month-to-month": "mensuel (sans engagement)", "One year": "un an", "Two year": "deux ans",
               "Fiber optic": "fibre", "No internet service": "sans internet", "Yes": "oui", "No": "non",
               "Electronic check": "chèque électronique (paiement manuel)", "Mailed check": "chèque postal",
               "Bank transfer (automatic)": "virement automatique", "Credit card (automatic)": "carte bancaire automatique"}


def variable_d_origine(nom_colonne):
    nom = nom_colonne.split("__", 1)[1]
    return next(v for v in VARIABLES if nom == v or nom.startswith(v + "_"))


def sigmoide(score):
    return 1 / (1 + np.exp(-score))


def expliquer_risque(id_client):
    if id_client not in clients.index:
        raise ValueError(f"client inconnu : {id_client}")
    client = clients.loc[[id_client]].drop(columns=["churn"])
    x = preparation.transform(client)
    x = np.asarray(x.toarray() if hasattr(x, "toarray") else x).ravel()

    contributions = pd.Series(poids * (x - moyennes), index=[variable_d_origine(n) for n in noms_colonnes])
    contributions = contributions.groupby(level=0).sum()

    score_moyen = regression.intercept_[0] + poids @ moyennes
    score = score_moyen + contributions.sum()

    facteurs = []
    for variable, c in contributions.sort_values(key=abs, ascending=False).items():
        valeur = str(client.iloc[0][variable])
        facteurs.append({
            "facteur": LIBELLES[variable],
            "valeur_du_client": TRADUCTIONS.get(valeur, valeur),
            "effet": "augmente le risque" if c > 0 else "diminue le risque",
            "effet_en_points": round(float(100 * (sigmoide(score) - sigmoide(score - c))), 1),
        })
    return {"id_client": id_client,
            "probabilite_depart_pourcent": round(float(100 * sigmoide(score)), 1),
            "risque_d_un_client_moyen_pourcent": round(float(100 * sigmoide(score_moyen)), 1),
            "facteurs": facteurs[:5],
            "a_savoir": "les effets en points ne s'additionnent pas ; ils décrivent le modèle, pas une cause"}


if __name__ == "__main__":
    resultat = expliquer_risque("6230-BSUXY")
    print(resultat["probabilite_depart_pourcent"], resultat["risque_d_un_client_moyen_pourcent"])
    for facteur in resultat["facteurs"]:
        print(facteur)
