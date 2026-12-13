# Assistant anti-départ client

Projet du module *Introduction à l'apprentissage automatique* (BUT 3 informatique), **sujet 7 : Classification × Tool use**.

Un conseiller clientèle demande en français : « ce client risque-t-il de partir ? pourquoi ? et s'il passait en contrat annuel ? ». Un **LLM** (Claude) comprend la question et choisit un **outil** ; l'outil interroge un **modèle de classification** (régression logistique, scikit-learn) qui calcule la réponse ; le LLM la rédige.

> 📘 Toutes les explications, fichier par fichier, avec ce que chaque script doit afficher et des questions pour se tester : **[GUIDE.md](GUIDE.md)**.
>
> 🎤 Pourquoi chaque choix, les chiffres obtenus, le plan de l'exposé et les questions probables avec leurs réponses : **[EXPLICATIONS.md](EXPLICATIONS.md)**.

## Le rôle de chaque notion

| Notion | Rôle dans l'application | Si on l'enlève |
|---|---|---|
| **Classification** (IA prédictive) | prédit la probabilité de départ, explique les facteurs, rejoue la prédiction après un changement | le LLM ne connaît pas nos clients : il ne peut pas donner de chiffre fiable |
| **Tool use** (IA générative) | comprend la question, choisit l'outil, remplit les arguments, rédige la réponse | le conseiller doit manipuler le modèle lui-même |

## Les résultats des expériences

### Classification : modèle « bête » contre régression logistique

Mesuré sur les 1 409 clients du test, jamais vus à l'entraînement (`python 1_ia_predictive/04_evaluer_modele.py`).

| Modèle | Exactitude | AUC | Score de Brier |
|---|---|---|---|
| modèle bête (le même risque pour tout le monde) | 0,735 | 0,500 | 0,195 |
| **régression logistique** | **0,793** | **0,837** | **0,140** |

L'exactitude seule est trompeuse : le modèle bête a 73,5 % de bonnes réponses sans repérer un seul départ. Au seuil de 0,5, la régression logistique a une précision de 0,63 et un rappel de 0,53 ; au seuil de 0,2, un rappel de 0,85 pour une précision de 0,47.

### Tool use : avec ou sans consigne et descriptions des outils

10 questions annotées à la main avec l'outil attendu (`python 2_ia_generative/12_evaluer_agent.py`), Claude Opus 5.5, le 13 décembre 2026.

| Version | Bon outil choisi |
|---|---|
| avec la consigne et les descriptions | **10 / 10** |
| sans consigne ni descriptions (le LLM ne voit que les noms) | 8 / 10 |

Les deux erreurs sans descriptions : « Pourquoi le client est-il à risque ? » et « partirait-il moins s'il payait par carte ? » ont appelé `predire_risque`. Le prompt change donc les choix de l'agent. Avec 10 questions, c'est un ordre de grandeur.

## Installation

Python 3.10 ou plus récent. Depuis ce dossier :

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt     # installe aussi le dossier assistant/ (ligne -e .)
cp .env.example .env               # Windows : copy .env.example .env
```

Mets ta clé API Anthropic dans `.env`. Ce fichier est exclu du dépôt par `.gitignore` : **aucune clé n'est dans le code**. Le modèle et les outils marchent sans clé ; seuls l'agent, la page web et les expériences en ont besoin.

## Lancement

Toutes les commandes se lancent **depuis la racine du projet**. **Les fichiers numérotés (`00_` à `12_`) sont ceux à lancer, dans l'ordre**, rangés dans `0_installation/`, `1_ia_predictive/` et `2_ia_generative/`. Le dossier `assistant/` contient le code qu'ils réutilisent.

```bash
streamlit run 2_ia_generative/11_app.py      # la page web, puis http://localhost:8501
python 2_ia_generative/10_agent.py --demo    # l'agent en console, sur le scénario du sujet
python 1_ia_predictive/05_predire.py         # un outil seul, sans LLM (idem 06_expliquer.py, 07_simuler.py)
```

Le modèle est déjà entraîné (`modele/modele.joblib`). Pour tout refaire :

```bash
python 1_ia_predictive/01_explorer_donnees.py
python 1_ia_predictive/02_preparer_donnees.py  # → data/train.csv, data/test.csv
python 1_ia_predictive/03_entrainer_modele.py  # → modele/modele.joblib
python 1_ia_predictive/04_evaluer_modele.py
```

## Comment les fichiers s'enchaînent

```
data/telco_churn.csv ──► 1_ia_predictive/01 à 04 ──► data/train.csv, data/test.csv, modele/modele.joblib
                                                                                  │
             2_ia_generative/11_app.py ◄── assistant/agent.py ◄── assistant/outils/ ◄┘
                    (page web)                (LLM + boucle)          (3 outils)
```

### Les scripts à lancer, dans l'ordre (dossiers `0_`, `1_`, `2_`)

| Script | Ce qu'il fait |
|---|---|
| `0_installation/00_verifier_connexion.py` | Vérifie que la connexion à Claude marche (clé API, nom du modèle). |
| `1_ia_predictive/01_explorer_donnees.py` | Regarde les données : taille, taux de départ, départs selon le contrat, l'internet et l'ancienneté. |
| `1_ia_predictive/02_preparer_donnees.py` | Garde 8 variables et coupe les clients en 80 % d'entraînement et 20 % de test, avec stratification. |
| `1_ia_predictive/03_entrainer_modele.py` | Entraîne la régression logistique (après one-hot et standardisation) et l'enregistre. |
| `1_ia_predictive/04_evaluer_modele.py` | Évalue le modèle sur le test : matrice de confusion, précision, rappel, AUC, seuils, calibration. |
| `1_ia_predictive/05_predire.py`, `1_ia_predictive/06_expliquer.py`, `1_ia_predictive/07_simuler.py` | Montrent chacun un outil, sans LLM. |
| `2_ia_generative/08_llm_seul.py` | Montre ce que le LLM sait faire seul : il ne connaît pas nos clients et n'a pas de mémoire. |
| `2_ia_generative/09_un_outil_a_la_main.py` | Un appel d'outil fait à la main, message par message. |
| `2_ia_generative/10_agent.py` | L'agent en console : `--demo` enchaîne les 3 questions du sujet. |
| `2_ia_generative/11_app.py` | La **page web** Streamlit : choix du client, son risque calculé par le modèle seul, et la discussion avec l'agent. Chaque réponse montre les outils appelés, leurs arguments et leurs résultats. Lancement : `streamlit run 2_ia_generative/11_app.py`. |
| `2_ia_generative/12_evaluer_agent.py` | Mesure si l'agent choisit le bon outil, sur 10 questions annotées à la main. |

### Le code réutilisé par ces scripts (dossier `assistant/`)

Ces fichiers n'ont pas de numéro, car un fichier dont le nom commence par un chiffre ne peut pas être importé en Python. `pyproject.toml` décrit ce paquet pour que `pip` puisse l'installer.

| Fichier | Rôle |
|---|---|
| `assistant/agent.py` | L'**agent** : la consigne, et la boucle qui envoie la question et les outils au LLM, exécute les outils demandés, renvoie les résultats, jusqu'à la réponse finale. La conversation sert de mémoire. Importé par `2_ia_generative/10_agent.py` (console), `2_ia_generative/11_app.py` et `2_ia_generative/12_evaluer_agent.py`. |
| `assistant/llm.py` | La **connexion à Claude** (bibliothèque `anthropic`) : client, nom du modèle, réglages communs. |
| `assistant/chemins.py` | Les **chemins** des données et du modèle, pour que tout marche quel que soit le dossier de lancement. |
| `assistant/outils/descriptions.py` | Les **descriptions des outils** (JSON Schema) envoyées au LLM, et le lien entre leur nom et la fonction Python. Les `enum` empêchent le LLM d'inventer des valeurs. |
| `assistant/outils/chargement.py` | Charge **une seule fois** le modèle et les clients, et retrouve le profil d'un client. |
| `assistant/outils/predire.py` | `predire_risque` : probabilité de départ et niveau (faible, modéré, élevé). |
| `assistant/outils/expliquer.py` | `expliquer_risque` : les facteurs qui augmentent ou diminuent le risque, par rapport à un client moyen (contributions exactes de la régression logistique, c'est-à-dire des valeurs SHAP). |
| `assistant/outils/simuler.py` | `simuler_changement` : le risque si le contrat, le paiement ou une option changeait, avec vérification des valeurs reçues. |
| `data/` | `telco_churn.csv` (les données d'origine), `train.csv` et `test.csv` (produits par `1_ia_predictive/02_preparer_donnees.py`). Les clients du test, jamais vus par le modèle, sont les clients de l'assistant. |
| `modele/modele.joblib` | Le modèle entraîné (préparation + régression logistique), produit par `1_ia_predictive/03_entrainer_modele.py`. |

## Les données

**Telco Customer Churn**, IBM ([dépôt d'origine](https://github.com/IBM/telco-customer-churn-on-icp4d)), licence Apache 2.0 : 7 043 clients d'un opérateur télécom américain et la cible `Churn` (le client est-il parti ?), 26,5 % de départs.

## Limites

- **Corrélation n'est pas causalité** : les facteurs et les simulations décrivent ce que le modèle a appris sur des clients passés, pas l'effet garanti d'une action.
- **Rappel moyen** (environ 0,53 au seuil de 0,5) : l'agent donne une probabilité, pas un verdict ; le seuil d'appel est une décision métier.
- **Évaluation de l'agent sur 10 questions** seulement : un ordre de grandeur.
- **Confidentialité** : les résultats des outils (profils de clients) sont envoyés à Anthropic.
