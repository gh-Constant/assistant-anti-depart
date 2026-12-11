"""La connexion à Claude, partagée par l'agent et les expériences : client, nom du modèle, réglages."""
import os

import anthropic
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic()
MODELE = os.environ["LLM_MODEL"]

REGLAGES = {
    "max_tokens": 16000,
    "output_config": {"effort": "low"},
    "betas": ["server-side-fallback-2026-07-01"],
    "fallbacks": "default",
}


def texte(reponse):
    return "".join(bloc.text for bloc in reponse.content if bloc.type == "text")
