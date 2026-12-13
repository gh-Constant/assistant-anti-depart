"""L'application web de l'assistant anti-départ.

    streamlit run app.py
"""
import streamlit as st

from assistant.agent import repondre
from assistant.outils import clients, predire_risque

st.set_page_config(page_title="Assistant anti-départ", page_icon="📞")
st.title("📞 Assistant anti-départ")

# La barre latérale : la fiche du client et son risque, calculé par le modèle seul (sans le LLM)
identifiants = list(clients.index)
client_ouvert = st.sidebar.selectbox("Fiche client", identifiants, index=identifiants.index("6230-BSUXY"))
fiche = predire_risque(client_ouvert)
st.sidebar.metric("Risque selon le modèle", f"{fiche['probabilite_depart_pourcent']:.0f} %", fiche["niveau"],
                  delta_color="off")
if st.sidebar.button("Nouvelle conversation"):
    st.session_state.clear()

# Streamlit relance tout le script à chaque action : ce qui doit rester est rangé dans session_state
st.session_state.setdefault("conversation", [])   # la mémoire envoyée au LLM
st.session_state.setdefault("affichage", [])      # ce qu'on montre à l'écran

for role, texte, journal in st.session_state.affichage:
    with st.chat_message(role):
        for nom, arguments, resultat in journal:
            with st.expander(f"🔧 outil appelé : {nom}"):
                st.code(f"arguments : {arguments}\nrésultat  : {resultat}", wrap_lines=True)
        st.markdown(texte)

question = st.chat_input("Ex. : Ce client risque-t-il de partir ? Pourquoi ? Et s'il passait en contrat annuel ?")
if question:
    avant = len(st.session_state.conversation)
    try:
        with st.spinner("L'agent réfléchit…"):
            reponse, journal = repondre(st.session_state.conversation, question, client_ouvert=client_ouvert)
    except Exception as erreur:                   # clé d'API absente, réseau coupé…
        del st.session_state.conversation[avant:]  # on oublie l'échange raté
        st.error(f"Le LLM n'a pas pu répondre. Vérifiez la clé d'API dans le fichier .env.\n\n{erreur}")
    else:
        st.session_state.affichage += [("user", question, []), ("assistant", reponse, journal)]
        st.rerun()
