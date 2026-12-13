"""L'application web de l'assistant anti-départ.

    python app.py        puis ouvrir http://127.0.0.1:7860
"""
import json

import gradio as gr

from assistant.agent import repondre
from assistant.outils import clients, predire_risque

CLIENT_PAR_DEFAUT = "6230-BSUXY"
EXEMPLES = ["Ce client risque-t-il de partir ?", "Pourquoi ?", "Et s'il passait en contrat annuel ?"]


def afficher_risque(id_client):
    """La fiche à gauche : le risque calculé par le modèle seul, sans le LLM."""
    fiche = predire_risque(id_client)
    return f"# {fiche['probabilite_depart_pourcent']:.0f} %\nRisque **{fiche['niveau']}** selon le modèle"


def message_outil(nom, arguments, resultat):
    """Un appel d'outil, affiché dans un encadré repliable."""
    if not resultat.startswith("Erreur"):
        resultat = json.dumps(json.loads(resultat), ensure_ascii=False, indent=2)
    contenu = f"```\narguments : {arguments}\nrésultat : {resultat}\n```"
    return gr.ChatMessage(role="assistant", content=contenu, metadata={"title": f"🔧 outil appelé : {nom}", "status": "done"})


def envoyer(question, id_client, conversation, messages):
    """Appelée quand le conseiller envoie une question. Chaque « yield » met la page à jour.

    « conversation » est la mémoire envoyée au LLM, « messages » ce qu'on montre à l'écran.
    """
    if not question.strip():
        return
    messages = messages + [gr.ChatMessage(role="user", content=question)]
    yield "", conversation, messages                  # la question s'affiche tout de suite

    avant = len(conversation)
    try:
        reponse, journal = repondre(conversation, question, client_ouvert=id_client)
    except Exception as erreur:                       # clé d'API absente, réseau coupé…
        del conversation[avant:]                      # on oublie l'échange raté
        reponse, journal = f"⚠️ Le LLM n'a pas pu répondre. Vérifiez la clé d'API dans `.env`.\n\n{erreur}", []

    messages += [message_outil(*appel) for appel in journal]
    messages.append(gr.ChatMessage(role="assistant", content=reponse))
    yield "", conversation, messages


with gr.Blocks(title="Assistant anti-départ", analytics_enabled=False) as application:
    gr.Markdown("# 📞 Assistant anti-départ")
    conversation = gr.State([])                       # une mémoire par visiteur
    with gr.Row():
        with gr.Column(scale=1, min_width=240):
            client = gr.Dropdown(list(clients.index), value=CLIENT_PAR_DEFAUT, label="Fiche client")
            risque = gr.Markdown(afficher_risque(CLIENT_PAR_DEFAUT))
            effacer = gr.Button("Nouvelle conversation")
        with gr.Column(scale=4):
            discussion = gr.Chatbot(label="Discussion", height=520)
            question = gr.Textbox(show_label=False, placeholder="Posez une question sur ce client, puis Entrée",
                                  submit_btn=True)
            gr.Examples(EXEMPLES, inputs=question)

    # Les liens entre les actions de l'utilisateur et nos fonctions
    client.change(afficher_risque, inputs=client, outputs=risque)
    question.submit(envoyer, inputs=[question, client, conversation, discussion],
                    outputs=[question, conversation, discussion])
    effacer.click(lambda: ([], []), outputs=[conversation, discussion])

if __name__ == "__main__":
    application.launch()
