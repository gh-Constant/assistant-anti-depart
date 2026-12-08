# Assistant anti-départ client, pas à pas

Un conseiller demande en français « ce client risque-t-il de partir ? pourquoi ? et s'il passait en contrat annuel ? ». Un LLM (Claude) choisit un outil, et un modèle de classification (scikit-learn) calcule la réponse.

Le projet est découpé en étapes courtes : tout est expliqué dans **[GUIDE.md](GUIDE.md)**.

## Installation

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Mets ta clé API Anthropic dans `.env` (ce fichier n'est jamais publié), puis lance `python etape00_verifier.py`. Les étapes 1 à 7 marchent sans clé.

## Données

Telco Customer Churn (IBM), licence Apache 2.0.
