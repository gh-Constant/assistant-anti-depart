"""Les outils de l'agent : des fonctions Python qui interrogent le modèle de résiliation, et leurs descriptions.

Chaque outil est une « fonction interface » (TP7, section 6) : elle reçoit des valeurs en français, dans les unités du
conseiller, les traduit pour le modèle, vérifie qu'elles sont permises, et renvoie un dictionnaire lisible.
Le LLM ne voit jamais le modèle : il ne connaît que les descriptions OUTILS, en bas de ce fichier.

Tous les outils sont en LECTURE SEULE (principe du moindre privilège, TP7 section 8.2) : aucun ne modifie les données
ni ne contacte le client. Le pire qu'un détournement puisse produire est une mauvaise réponse, jamais une action.
"""
import json

import joblib
import numpy as np
import pandas as pd

import donnees as d

# ------------------------------------------------------------------------------------------------
# Chargement, une seule fois, du modèle entraîné dans 01_Modele_Churn.ipynb (jamais réentraîné ici)
# ------------------------------------------------------------------------------------------------
_PAQUET = joblib.load(d.FICHIER_MODELE)
PIPELINE = _PAQUET["pipeline"]                       # préparation + régression logistique
MODELE_PRIX = _PAQUET["modele_prix"]                 # facture mensuelle ~ services souscrits
_MOYENNES = _PAQUET["moyennes_transformees"]         # x̄_j des colonnes transformées (entraînement)
_ORIGINE = np.array(_PAQUET["variable_origine"])     # variable d'origine de chaque colonne transformée
with open(d.FICHIER_INFOS, encoding="utf-8") as f:
    INFOS = json.load(f)

_TOUS = d.charger_donnees().set_index("customerID")
# Le portefeuille de l'application = les clients du jeu de test, que le modèle n'a jamais vus.
PORTEFEUILLE = _TOUS.loc[INFOS["clients_portefeuille"]]
_PROBAS_PORTEFEUILLE = pd.Series(PIPELINE.predict_proba(PORTEFEUILLE[d.VARIABLES])[:, 1], index=PORTEFEUILLE.index)

TAUX_MOYEN = INFOS["taux_depart_entrainement"]
NIVEAUX = INFOS["niveaux"]
AVERTISSEMENT_CAUSAL = ("Ce chiffre est ce que le modèle prédit pour un client ayant ces caractéristiques : il décrit "
                        "une corrélation apprise sur des clients passés, pas l'effet garanti d'une action.")


def _sigmoide(z):
    return 1 / (1 + np.exp(-z))


def _pourcent(p):
    return round(100 * float(p), 1)


def _niveau(p):
    return [n["nom"] for n in NIVEAUX if p >= n["borne_basse"]][-1]


def _client(id_client):
    """Retrouve un client du portefeuille (lève ValueError avec un message utile pour le LLM sinon)."""
    identifiant = str(id_client).strip().upper()
    if identifiant not in PORTEFEUILLE.index:
        raise ValueError(f"client introuvable dans le portefeuille : « {id_client} ». Les identifiants ont la forme "
                         f"4 chiffres, un tiret, 5 lettres (par exemple {PORTEFEUILLE.index[0]}). "
                         f"Demande au conseiller de vérifier.")
    return identifiant, PORTEFEUILLE.loc[identifiant]


def _probabilite(ligne):
    return float(PIPELINE.predict_proba(ligne[d.VARIABLES].to_frame().T)[0, 1])


def _contributions(ligne):
    """Contributions exactes de chaque variable au score (logit) : w_j (x_j − x̄_j), sommées par variable d'origine.
    C'est la valeur SHAP d'un modèle linéaire (01_Modele_Churn.ipynb, partie 6)."""
    clf = PIPELINE.named_steps["clf"]
    x = PIPELINE.named_steps["prep"].transform(ligne[d.VARIABLES].to_frame().T)
    x = np.asarray(x.todense() if hasattr(x, "todense") else x).ravel()
    contrib = clf.coef_[0] * (x - _MOYENNES)
    base = float(clf.intercept_[0] + clf.coef_[0] @ _MOYENNES)
    return base, pd.Series(contrib, index=_ORIGINE).groupby(level=0).sum()


def _facture_estimee(ligne):
    return float(MODELE_PRIX.predict(ligne[d.SERVICES].to_frame().T)[0])


# ================================================================================================
# 1. Profil d'un client
# ================================================================================================
def profil_client(id_client):
    """Caractéristiques d'un client : contrat, services, ancienneté, paiement, facture."""
    identifiant, ligne = _client(id_client)
    return {"id_client": identifiant, "profil": d.vers_francais(ligne),
            "unites": "facture_mensuelle en dollars américains, anciennete_mois en mois"}


# ================================================================================================
# 2. Prédire le risque de départ
# ================================================================================================
def predire_risque(id_client):
    """Probabilité de résiliation d'un client, son niveau de risque et sa position dans le portefeuille."""
    identifiant, ligne = _client(id_client)
    p = _probabilite(ligne)
    rang = float((_PROBAS_PORTEFEUILLE < p).mean())
    niveau = _niveau(p)
    taux_niveau = next(n["taux_depart_reel_test"] for n in NIVEAUX if n["nom"] == niveau)
    return {
        "id_client": identifiant,
        "probabilite_depart_pourcent": _pourcent(p),
        "niveau_de_risque": niveau,
        "position_portefeuille": f"plus risqué que {rang:.0%} des {len(PORTEFEUILLE)} clients du portefeuille",
        "taux_de_depart_moyen_pourcent": _pourcent(TAUX_MOYEN),
        "repere": (f"parmi les clients classés « {niveau} » sur le jeu de test, {taux_niveau:.0%} sont réellement "
                   f"partis (niveaux : faible < 20 %, modéré 20-50 %, élevé ≥ 50 %)"),
        "fiabilite_du_modele": (f"régression logistique, AUC = {INFOS['metriques_test']['auc']:.2f} sur des clients "
                                f"jamais vus ; probabilités bien calibrées"),
    }


# ================================================================================================
# 3. Expliquer les facteurs
# ================================================================================================
def expliquer_risque(id_client, nb_facteurs=5):
    """Les facteurs qui augmentent ou diminuent le risque de ce client, par rapport à un client moyen."""
    identifiant, ligne = _client(id_client)
    nb_facteurs = max(1, min(int(nb_facteurs), len(d.VARIABLES)))
    base, contributions = _contributions(ligne)
    score = base + contributions.sum()
    p = _sigmoide(score)
    profil = d.vers_francais(ligne)
    facteurs = []
    for variable, c in contributions.sort_values(key=abs, ascending=False).head(nb_facteurs).items():
        nom = d.NOM_FRANCAIS[variable]
        sans = _sigmoide(score - c)          # le risque si ce facteur était au niveau d'un client moyen
        facteurs.append({
            "facteur": d.LIBELLES[nom],
            "valeur_du_client": profil[nom],
            "effet": "augmente le risque" if c > 0 else "diminue le risque",
            "effet_en_points": round(100 * (p - sans), 1),
            "risque_si_ce_facteur_etait_celui_d_un_client_moyen_pourcent": _pourcent(sans),
        })
    return {
        "id_client": identifiant,
        "probabilite_depart_pourcent": _pourcent(p),
        "risque_client_moyen_pourcent": _pourcent(_sigmoide(base)),
        "facteurs_principaux": facteurs,
        "methode": ("contributions exactes de la régression logistique (valeurs SHAP d'un modèle linéaire), "
                    "mesurées par rapport à un client moyen. Ce n'est PAS une simulation d'action : pour savoir "
                    "ce que changerait un nouveau contrat ou un service, il faut appeler simuler_changement."),
        "avertissement": "Un facteur explique la prédiction du modèle, pas la cause réelle du départ.",
    }


# ================================================================================================
# 4. Simuler un changement
# ================================================================================================
# Les leviers que le conseiller peut actionner. Les caractéristiques personnelles (senior, en couple,
# personnes à charge) ne sont pas simulables : ce ne sont pas des leviers commerciaux.
LEVIERS = ["contrat", "paiement", "facture_dematerialisee", "internet", "telephone", "lignes_multiples",
           "securite_en_ligne", "sauvegarde_en_ligne", "protection_appareil", "support_technique",
           "streaming_tv", "streaming_films", "anciennete_mois"]


def simuler_changement(id_client, changements):
    """Prédit le risque du client si certaines de ses caractéristiques changeaient, et compare à son risque actuel."""
    identifiant, ligne = _client(id_client)
    if isinstance(changements, str):                 # certains modèles envoient l'objet sous forme de chaîne JSON
        changements = json.loads(changements)
    if not isinstance(changements, dict) or not changements:
        raise ValueError("indique au moins un changement, par exemple {\"contrat\": \"un an\"}")

    nouvelle = ligne.copy()
    for nom, valeur in changements.items():
        if nom == "facture_mensuelle":
            raise ValueError("la facture n'est pas une variable du modèle : elle découle des services souscrits. "
                             "Une remise (mêmes services, prix plus bas) ne peut pas être simulée, car les données "
                             "n'en contiennent aucune. Simule plutôt un changement de contrat ou de services.")
        if nom not in LEVIERS:
            raise ValueError(f"« {nom} » n'est pas un levier simulable. Leviers permis : {LEVIERS}")
        variable = d.NOM_ANGLAIS[nom]
        if variable == "tenure":
            mois = int(valeur)
            mini, maxi = INFOS["bornes"]["tenure"]
            if not mini <= mois <= maxi:
                raise ValueError(f"ancienneté hors des données d'entraînement ({mini} à {maxi} mois) : {mois}")
            nouvelle[variable] = mois
        else:
            if valeur in ("sans internet", "sans téléphone"):
                raise ValueError(f"pour {nom}, utilise « oui » ou « non » ; pour retirer internet ou le téléphone, "
                                 f"change « internet » ou « telephone »")
            nouvelle[variable] = d.valeur_anglaise(variable, valeur)

    # Cohérence entre services (règles des données) : on ajuste automatiquement, et on le signale.
    ajustements = []
    if nouvelle["InternetService"] == "No":
        for option in d.OPTIONS_INTERNET:
            if d.NOM_FRANCAIS[option] in changements and nouvelle[option] == "Yes":
                raise ValueError(f"impossible : « {d.NOM_FRANCAIS[option]} = oui » sans accès internet")
            nouvelle[option] = "No internet service"
    else:
        for option in d.OPTIONS_INTERNET:
            if nouvelle[option] == "No internet service":
                nouvelle[option] = "No"
                ajustements.append(f"{d.LIBELLES[d.NOM_FRANCAIS[option]]} : non (le client n'avait pas internet)")
    if nouvelle["PhoneService"] == "No":
        if "lignes_multiples" in changements and nouvelle["MultipleLines"] == "Yes":
            raise ValueError("impossible : « lignes_multiples = oui » sans ligne téléphonique")
        nouvelle["MultipleLines"] = "No phone service"
    elif nouvelle["MultipleLines"] == "No phone service":
        nouvelle["MultipleLines"] = "No"
    if nouvelle["PhoneService"] == "No" and nouvelle["InternetService"] == "No":
        raise ValueError("impossible : un client sans téléphone ni internet n'a plus aucun abonnement")

    avant, apres = _probabilite(ligne), _probabilite(nouvelle)
    profil_avant, profil_apres = d.vers_francais(ligne), d.vers_francais(nouvelle)
    modifies = [{"caracteristique": d.LIBELLES[nom], "avant": profil_avant[nom], "apres": profil_apres[nom]}
                for nom in profil_avant if nom != "facture_mensuelle" and profil_avant[nom] != profil_apres[nom]]
    resultat = {
        "id_client": identifiant,
        "changements_simules": modifies or "aucun : le client a déjà ces caractéristiques",
        "risque_actuel_pourcent": _pourcent(avant),
        "risque_apres_changement_pourcent": _pourcent(apres),
        "variation_en_points": round(100 * (apres - avant), 1),
        "niveau_actuel": _niveau(avant),
        "niveau_apres_changement": _niveau(apres),
        "avertissement": AVERTISSEMENT_CAUSAL,
    }
    if ajustements:
        resultat["ajustements_automatiques"] = ajustements
    if any(ligne[s] != nouvelle[s] for s in d.SERVICES):   # services modifiés : nouvelle facture estimée
        ecart = _facture_estimee(nouvelle) - _facture_estimee(ligne)
        resultat["facture_mensuelle_actuelle_dollars"] = round(float(ligne["MonthlyCharges"]), 2)
        resultat["facture_mensuelle_estimee_apres_dollars"] = round(float(ligne["MonthlyCharges"]) + ecart, 2)
    return resultat


# ================================================================================================
# 5. Lister les clients les plus à risque
# ================================================================================================
def lister_clients_a_risque(nombre=5, contrat=None):
    """Les clients du portefeuille au risque de départ le plus élevé, éventuellement pour un type de contrat."""
    nombre = max(1, min(int(nombre), 20))
    probas = _PROBAS_PORTEFEUILLE
    if contrat:
        probas = probas[PORTEFEUILLE["Contract"] == d.valeur_anglaise("Contract", contrat)]
    clients = []
    for identifiant, p in probas.sort_values(ascending=False).head(nombre).items():
        profil = d.vers_francais(PORTEFEUILLE.loc[identifiant])
        clients.append({"id_client": identifiant, "probabilite_depart_pourcent": _pourcent(p), "niveau": _niveau(p),
                        "contrat": profil["contrat"], "anciennete_mois": profil["anciennete_mois"],
                        "internet": profil["internet"], "facture_mensuelle_dollars": profil["facture_mensuelle"]})
    return {"nb_clients_concernes": int(len(probas)),
            "nb_clients_a_risque_eleve": int((probas >= 0.5).sum()),
            "clients": clients}


# ================================================================================================
# Les descriptions des outils, envoyées au LLM à chaque appel (JSON Schema, TP7 section 3)
# ================================================================================================
_ID = {"type": "string", "description": ("identifiant du client, recopié tel quel : 4 chiffres, un tiret, 5 lettres "
                                         "(par exemple 7590-VHVEG ou 5178-LMXOP)")}
_OUI_NON = {"type": "string", "enum": ["oui", "non"]}

OUTIL_PROFIL = {"type": "function", "function": {
    "name": "profil_client",
    "description": ("Donne les caractéristiques d'un client : contrat, ancienneté, services souscrits (internet, "
                    "options), moyen de paiement, facture mensuelle. À utiliser SEULEMENT pour décrire un client : "
                    "inutile avant les autres outils, qui lisent eux-mêmes le profil."),
    "parameters": {"type": "object", "properties": {"id_client": _ID}, "required": ["id_client"]}}}

OUTIL_PREDIRE = {"type": "function", "function": {
    "name": "predire_risque",
    "description": ("Prédit, avec le modèle d'apprentissage automatique de l'entreprise, la probabilité (en %) que "
                    "le client résilie son abonnement, son niveau de risque (faible, modéré, élevé) et sa position "
                    "dans le portefeuille. À utiliser pour toute question sur le risque de départ d'un client."),
    "parameters": {"type": "object", "properties": {"id_client": _ID}, "required": ["id_client"]}}}

OUTIL_EXPLIQUER = {"type": "function", "function": {
    "name": "expliquer_risque",
    "description": ("Explique POURQUOI le modèle donne ce risque à ce client : les facteurs qui l'augmentent ou le "
                    "diminuent le plus, avec leur effet en points de pourcentage. À utiliser pour les questions "
                    "« pourquoi », « quels facteurs », « qu'est-ce qui explique »."),
    "parameters": {"type": "object", "properties": {
        "id_client": _ID,
        "nb_facteurs": {"type": "integer", "description": "nombre de facteurs à renvoyer, de 1 à 16 (5 par défaut)"},
    }, "required": ["id_client"]}}}

OUTIL_SIMULER = {"type": "function", "function": {
    "name": "simuler_changement",
    "description": ("Simule un scénario « et si… ? » : prédit le risque de départ du client si une ou plusieurs de "
                    "ses caractéristiques changeaient (contrat, services, paiement, ancienneté), et le compare à son "
                    "risque actuel. Indique aussi la nouvelle facture estimée si les services changent. Pour comparer "
                    "plusieurs scénarios, appelle l'outil une fois par scénario. Une remise de prix ne peut pas être "
                    "simulée."),
    "parameters": {"type": "object", "properties": {
        "id_client": _ID,
        "changements": {
            "type": "object",
            "description": "les seules caractéristiques qui changent, avec leur nouvelle valeur",
            "properties": {
                "contrat": {"type": "string", "enum": ["mensuel", "un an", "deux ans"],
                            "description": "durée d'engagement ; « contrat annuel » = « un an »"},
                "paiement": {"type": "string", "enum": ["chèque électronique", "chèque postal",
                                                        "virement automatique", "carte bancaire automatique"]},
                "facture_dematerialisee": {**_OUI_NON, "description": "facture électronique, sans papier"},
                "internet": {"type": "string", "enum": ["DSL", "fibre", "aucun"]},
                "telephone": {**_OUI_NON, "description": "ligne téléphonique"},
                "lignes_multiples": {**_OUI_NON, "description": "plusieurs lignes téléphoniques"},
                "securite_en_ligne": {**_OUI_NON, "description": "option sécurité en ligne (nécessite internet)"},
                "sauvegarde_en_ligne": {**_OUI_NON, "description": "option sauvegarde en ligne (nécessite internet)"},
                "protection_appareil": {**_OUI_NON, "description": "option protection de l'appareil (nécessite internet)"},
                "support_technique": {**_OUI_NON, "description": "option support technique (nécessite internet)"},
                "streaming_tv": {**_OUI_NON, "description": "option streaming TV (nécessite internet)"},
                "streaming_films": {**_OUI_NON, "description": "option streaming films (nécessite internet)"},
                "anciennete_mois": {"type": "integer",
                                    "description": "nouvelle ancienneté totale en mois, de 0 à 72 (par exemple "
                                                   "ancienneté actuelle + 12 pour « dans un an »)"},
            },
        },
    }, "required": ["id_client", "changements"]}}}

OUTIL_LISTER = {"type": "function", "function": {
    "name": "lister_clients_a_risque",
    "description": ("Liste les clients du portefeuille qui ont le plus fort risque de départ selon le modèle, du plus "
                    "risqué au moins risqué, et combien sont à risque élevé. À utiliser pour « quels clients "
                    "appeler en priorité ? », « les clients les plus à risque », « combien de clients à risque ? »."),
    "parameters": {"type": "object", "properties": {
        "nombre": {"type": "integer", "description": "nombre de clients à lister, de 1 à 20 (5 par défaut)"},
        "contrat": {"type": "string", "enum": ["mensuel", "un an", "deux ans"],
                    "description": "facultatif : à ne préciser que si le conseiller le demande ; sinon, "
                                   "tous les contrats"},
    }}}}

OUTILS = [OUTIL_PROFIL, OUTIL_PREDIRE, OUTIL_EXPLIQUER, OUTIL_SIMULER, OUTIL_LISTER]
FONCTIONS = {
    "profil_client": profil_client,
    "predire_risque": predire_risque,
    "expliquer_risque": expliquer_risque,
    "simuler_changement": simuler_changement,
    "lister_clients_a_risque": lister_clients_a_risque,
}
