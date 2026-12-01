"""Tests sans LLM ni clé d'API :  python -m pytest -q

Ils vérifient que les outils disent la même chose que le modèle, que les garde-fous fonctionnent, et que la boucle de
l'agent exécute bien les demandes d'outils (avec un faux LLM qui joue un scénario écrit à l'avance).
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agent  # noqa: E402
import outils  # noqa: E402

CLIENT = outils.PORTEFEUILLE.index[0]
MENSUEL = outils.PORTEFEUILLE.index[outils.PORTEFEUILLE["Contract"] == "Month-to-month"][0]


def test_prediction_identique_au_modele():
    proba = outils.PIPELINE.predict_proba(outils.PORTEFEUILLE.loc[[CLIENT], outils.d.VARIABLES])[0, 1]
    assert outils.predire_risque(CLIENT)["probabilite_depart_pourcent"] == round(100 * proba, 1)


def test_contributions_exactes():
    """base + somme des contributions = score du modèle (décomposition SHAP exacte d'un modèle linéaire)."""
    ligne = outils.PORTEFEUILLE.loc[CLIENT]
    base, contributions = outils._contributions(ligne)
    proba = outils.PIPELINE.predict_proba(ligne[outils.d.VARIABLES].to_frame().T)[0, 1]
    assert np.isclose(outils._sigmoide(base + contributions.sum()), proba)


def test_identifiant_normalise_et_inconnu():
    assert outils.predire_risque(f"  {CLIENT.lower()} ")["id_client"] == CLIENT
    with pytest.raises(ValueError, match="introuvable"):
        outils.predire_risque("0000-ZZZZZ")


def test_contrat_annuel_baisse_le_risque():
    resultat = outils.simuler_changement(MENSUEL, {"contrat": "un an"})
    assert resultat["variation_en_points"] < 0


@pytest.mark.parametrize("changements, message", [
    ({"facture_mensuelle": 40}, "remise"),
    ({"senior": "non"}, "levier"),
    ({"contrat": "annuel"}, "impossible"),
    ({"anciennete_mois": 500}, "hors"),
    ({"internet": "aucun", "streaming_tv": "oui"}, "sans accès internet"),
    ({}, "au moins un changement"),
])
def test_garde_fous_de_la_simulation(changements, message):
    with pytest.raises(ValueError, match=message):
        outils.simuler_changement(CLIENT, changements)


def test_changement_de_services_donne_une_facture():
    sans_support = outils.PORTEFEUILLE.index[outils.PORTEFEUILLE["TechSupport"] == "No"][0]
    resultat = outils.simuler_changement(sans_support, {"support_technique": "oui"})
    assert resultat["facture_mensuelle_estimee_apres_dollars"] > resultat["facture_mensuelle_actuelle_dollars"]


def test_executer_ne_plante_jamais():
    appel = SimpleNamespace(function=SimpleNamespace(name="predire_risque", arguments='{"id_client": "nope"}'))
    assert agent.executer(appel).startswith("Erreur :")
    appel = SimpleNamespace(function=SimpleNamespace(name="outil_imaginaire", arguments="{}"))
    assert agent.executer(appel).startswith("Erreur :")
    appel = SimpleNamespace(function=SimpleNamespace(name="predire_risque", arguments="{pas du json"))
    assert agent.executer(appel).startswith("Erreur :")


def test_descriptions_coherentes_avec_les_fonctions():
    noms = [o["function"]["name"] for o in outils.OUTILS]
    assert noms == list(outils.FONCTIONS)
    leviers = outils.OUTIL_SIMULER["function"]["parameters"]["properties"]["changements"]["properties"]
    assert set(leviers) == set(outils.LEVIERS)


class FauxLLM:
    """Imite client.chat.completions.create : demande d'abord deux outils, puis répond par du texte."""

    def __init__(self, id_client):
        self.tours = [
            [("predire_risque", {"id_client": id_client}), ("simuler_changement",
                                                            {"id_client": id_client, "changements": {"contrat": "un an"}})],
            "Réponse finale.",
        ]
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.messages_recus = []

    def create(self, model, messages, **parametres):
        self.messages_recus.append(messages)
        tour = self.tours.pop(0)
        if isinstance(tour, str):
            message = SimpleNamespace(content=tour, tool_calls=None)
        else:
            appels = [SimpleNamespace(id=f"appel{i}", type="function",
                                      function=SimpleNamespace(name=nom, arguments=json.dumps(args)),
                                      model_dump=lambda i=i, nom=nom, args=args: {
                                          "id": f"appel{i}", "type": "function",
                                          "function": {"name": nom, "arguments": json.dumps(args)}})
                      for i, (nom, args) in enumerate(tour)]
            message = SimpleNamespace(content=None, tool_calls=appels)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_boucle_de_l_agent():
    faux = FauxLLM(MENSUEL)
    conversation = []
    reponse, journal = agent.repondre(conversation, "Ce client va-t-il partir ?", faux, "faux-modele",
                                      id_client_ouvert=MENSUEL)
    assert reponse == "Réponse finale."
    assert [e["outil"] for e in journal] == ["predire_risque", "simuler_changement"]
    # le second appel au LLM contient bien les deux résultats d'outils, reliés à leur demande
    roles = [(m["role"], m.get("tool_call_id")) for m in faux.messages_recus[1]]
    assert ("tool", "appel0") in roles and ("tool", "appel1") in roles
    # le client ouvert est transmis dans la consigne système
    assert MENSUEL in faux.messages_recus[0][0]["content"]
    # la conversation garde tout pour la question suivante : user, assistant (outils), 2 × tool, assistant
    assert [m["role"] for m in conversation] == ["user", "assistant", "tool", "tool", "assistant"]
