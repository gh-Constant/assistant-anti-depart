"""Application web de l'assistant anti-départ (Streamlit).  Lancement :  streamlit run app.py

À gauche, la discussion avec l'agent (IA générative + appel d'outils) ; chaque réponse montre les outils appelés,
leurs arguments et leurs résultats. À droite, la fiche du client ouvert, calculée directement par le modèle
(IA prédictive), sans passer par le LLM : on peut ainsi comparer ce que dit l'agent à ce que dit le modèle.
"""
import json
import random

import altair as alt
import pandas as pd
import streamlit as st

import agent
import donnees as d
import outils

st.set_page_config(page_title="Assistant anti-départ", page_icon="📞", layout="wide")

EXEMPLES = [
    "Ce client risque-t-il de partir ?",
    "Pourquoi ?",
    "Et s'il passait en contrat annuel ?",
    "Compare un contrat d'un an et un contrat de deux ans avec prélèvement automatique.",
    "Quels clients au mois faut-il appeler en priorité ?",
]


@st.cache_resource
def connexion_llm():
    """Client du LLM, créé une seule fois (renvoie l'erreur à afficher si le .env est incomplet)."""
    try:
        return agent.creer_client(), None
    except RuntimeError as erreur:
        return (None, None), str(erreur)


@st.cache_data
def liste_clients():
    """Les clients du portefeuille, du plus risqué au moins risqué, pour la liste de sélection."""
    probas = outils._PROBAS_PORTEFEUILLE.sort_values(ascending=False)
    return list(probas.index), {i: f"{i} — {p:.0%}" for i, p in probas.items()}


(client_llm, modele_llm), erreur_llm = connexion_llm()
ids, libelles = liste_clients()
etat = st.session_state
etat.setdefault("conversation", [])       # messages envoyés au LLM (avec les outils)
etat.setdefault("affichage", [])          # ce qu'on affiche : (rôle, texte, journal des outils)
etat.setdefault("id_client", ids[0])

# ------------------------------------------------------------------ barre latérale
with st.sidebar:
    st.header("📞 Assistant anti-départ")
    if st.button("🎲 Client au hasard", use_container_width=True):
        etat.id_client = random.choice(ids)
    etat.id_client = st.selectbox("Fiche client ouverte (triés par risque)", ids, index=ids.index(etat.id_client),
                                  format_func=libelles.get)
    verite = st.toggle("Montrer ce qui s'est réellement passé (démo)", value=False,
                       help="Les clients du portefeuille sont ceux du jeu de test : on connaît leur départ réel, "
                            "que ni le modèle ni l'agent ne voient.")
    if st.button("🧹 Nouvelle conversation", use_container_width=True):
        etat.conversation, etat.affichage = [], []
    st.divider()
    st.caption("**IA prédictive** : régression logistique, 16 variables")
    m = outils.INFOS["metriques_test"]
    st.caption(f"AUC test = {m['auc']:.3f} · précision {m['precision_0_5']:.2f} · rappel {m['rappel_0_5']:.2f} "
               f"(seuil 0,5) · Brier {m['brier']:.3f}")
    st.caption(f"**IA générative** : `{modele_llm or 'non configuré'}` · {len(outils.OUTILS)} outils en lecture seule")
    st.caption("Données : Telco Customer Churn (IBM, Apache 2.0) · portefeuille = 1 409 clients du jeu de test")

colonne_chat, colonne_fiche = st.columns([3, 2], gap="large")

# ------------------------------------------------------------------ fiche client (modèle seul, sans LLM)
with colonne_fiche:
    risque = outils.predire_risque(etat.id_client)
    explication = outils.expliquer_risque(etat.id_client, nb_facteurs=6)
    profil = outils.profil_client(etat.id_client)["profil"]
    couleur = {"faible": "🟢", "modéré": "🟠", "élevé": "🔴"}[risque["niveau_de_risque"]]
    st.subheader(f"Fiche {etat.id_client}")
    a, b = st.columns(2)
    a.metric("Risque de départ", f"{risque['probabilite_depart_pourcent']:.0f} %",
             f"{risque['probabilite_depart_pourcent'] - risque['taux_de_depart_moyen_pourcent']:+.0f} pts vs moyenne",
             delta_color="inverse")
    b.metric("Niveau", f"{couleur} {risque['niveau_de_risque']}")
    st.caption(risque["position_portefeuille"])
    if verite:
        parti = outils.PORTEFEUILLE.loc[etat.id_client, "churn"] == 1
        st.info("Réalité : ce client **est parti**." if parti else "Réalité : ce client **est resté**.")

    st.markdown("**Pourquoi ? Les facteurs principaux** (effet en points de %)")
    facteurs = pd.DataFrame(explication["facteurs_principaux"])
    facteurs["libellé"] = facteurs["facteur"] + " : " + facteurs["valeur_du_client"].astype(str)
    graphique = alt.Chart(facteurs).mark_bar().encode(
        x=alt.X("effet_en_points:Q", title="effet sur le risque (points)"),
        y=alt.Y("libellé:N", sort=None, title=None, axis=alt.Axis(labelLimit=320)),
        color=alt.Color("effet:N", scale=alt.Scale(domain=["augmente le risque", "diminue le risque"],
                                                   range=["#d62728", "#2ca02c"]), legend=None),
        tooltip=["facteur", "valeur_du_client", "effet_en_points"],
    ).properties(height=210)
    st.altair_chart(graphique, use_container_width=True)

    with st.expander("Profil complet"):
        st.dataframe(pd.DataFrame({"valeur": {d.LIBELLES[k]: str(v) for k, v in profil.items()}}),
                     use_container_width=True)
    with st.expander("Simulation manuelle (sans LLM)"):
        contrat = st.selectbox("Contrat", ["mensuel", "un an", "deux ans"],
                               index=["mensuel", "un an", "deux ans"].index(profil["contrat"]))
        paiement = st.selectbox("Paiement", ["chèque électronique", "chèque postal", "virement automatique",
                                             "carte bancaire automatique"],
                                index=["chèque électronique", "chèque postal", "virement automatique",
                                       "carte bancaire automatique"].index(profil["paiement"]))
        simulation = outils.simuler_changement(etat.id_client, {"contrat": contrat, "paiement": paiement})
        st.metric("Risque après changement", f"{simulation['risque_apres_changement_pourcent']:.0f} %",
                  f"{simulation['variation_en_points']:+.1f} pts", delta_color="inverse")

# ------------------------------------------------------------------ discussion avec l'agent
with colonne_chat:
    st.subheader("Discussion avec l'agent")
    if erreur_llm:
        st.error(f"LLM non disponible : {erreur_llm}. La fiche client (à droite) fonctionne sans LLM.")

    for role, texte, journal in etat.affichage:
        with st.chat_message(role):
            if journal:
                with st.expander(f"🔧 {len(journal)} appel(s) d'outil"):
                    for etape in journal:
                        st.markdown(f"**`{etape['outil']}`** `{etape['arguments']}`")
                        try:
                            st.json(json.loads(etape["resultat"]), expanded=False)
                        except json.JSONDecodeError:
                            st.warning(etape["resultat"])
            st.markdown(texte)

    st.caption("Exemples :")
    boutons = st.columns(3)
    question = None
    for i, exemple in enumerate(EXEMPLES):
        if boutons[i % 3].button(exemple, use_container_width=True, disabled=bool(erreur_llm)):
            question = exemple
    question = st.chat_input("Posez une question sur un client…", disabled=bool(erreur_llm)) or question

    if question:
        etat.affichage.append(("user", question, None))
        with st.chat_message("user"):
            st.markdown(question)
        taille = len(etat.conversation)
        with st.spinner("L'agent réfléchit et appelle ses outils…"):
            try:
                reponse, journal = agent.repondre(etat.conversation, question, client_llm, modele_llm,
                                                  id_client_ouvert=etat.id_client)
            except Exception as erreur:          # panne réseau, clé invalide… : on l'affiche sans planter
                reponse, journal = f"⚠️ Erreur lors de l'appel au LLM : {erreur}", []
                del etat.conversation[taille:]   # retire la question restée sans réponse
        etat.affichage.append(("assistant", reponse, journal))
        st.rerun()
