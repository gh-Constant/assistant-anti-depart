import pandas as pd
import streamlit as st

from etape05_predire import predire_risque
from etape10_agent import repondre

st.set_page_config(page_title="Assistant anti-départ", page_icon="📞")
st.title("📞 Assistant anti-départ")

clients = pd.read_csv("data/test.csv")["customerID"].tolist()
client_ouvert = st.sidebar.selectbox("Fiche client", clients, index=clients.index("6230-BSUXY"))
fiche = predire_risque(client_ouvert)
st.sidebar.metric("Risque selon le modèle", f"{fiche['probabilite_depart_pourcent']:.0f} %", fiche["niveau"])
if st.sidebar.button("Nouvelle conversation"):
    st.session_state.clear()

if "conversation" not in st.session_state:
    st.session_state.conversation = []
    st.session_state.affichage = []

for role, texte, journal in st.session_state.affichage:
    with st.chat_message(role):
        for nom, arguments, resultat in journal:
            with st.expander(f"🔧 outil appelé : {nom}"):
                st.code(f"arguments : {arguments}\nrésultat  : {resultat}")
        st.markdown(texte)

question = st.chat_input("Ex. : Ce client risque-t-il de partir ? Pourquoi ? Et s'il passait en contrat annuel ?")
if question:
    with st.spinner("L'agent réfléchit…"):
        texte, journal = repondre(st.session_state.conversation, question, client_ouvert=client_ouvert)
    st.session_state.affichage.append(("user", question, []))
    st.session_state.affichage.append(("assistant", texte, journal))
    st.rerun()
