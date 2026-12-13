# Assistant anti-départ client

Projet du module *Introduction à l'apprentissage automatique* (BUT 3 informatique), **sujet 7 : Classification × Tool use**.

Un conseiller clientèle demande en français : « ce client risque-t-il de partir ? pourquoi ? et s'il passait en contrat annuel ? ». Un **LLM** (Claude) comprend la question et choisit un **outil** ; l'outil interroge un **modèle de classification** (régression logistique, scikit-learn) qui calcule la réponse ; le LLM la rédige.

## Installation

Python 3.10 ou plus récent. Toutes les commandes se lancent depuis la racine du dépôt.

Avec [uv](https://docs.astral.sh/uv/) (recommandé) :

```bash
uv venv --python 3.12
source .venv/bin/activate        # Windows : .venv\Scripts\activate
uv pip install -r requirements.txt
```

Ou avec `venv` et `pip` :

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Sur Mac, XGBoost demande en plus la bibliothèque OpenMP : `brew install libomp`.

Puis la clé d'API :

```bash
cp .env.example .env             # Windows : copy .env.example .env
```

Mettez votre clé Anthropic dans `.env`. Ce fichier est exclu du dépôt par `.gitignore` : **aucune clé n'est dans le code**.

## Lancement

```bash
python app.py
```

La page s'ouvre sur <http://127.0.0.1:7860>. On choisit une fiche client à gauche (son risque est calculé par le modèle seul), puis on discute avec l'agent. Chaque réponse montre les outils appelés, leurs arguments et leurs résultats.

Le modèle est déjà entraîné (`modele/modele.joblib`). Pour le refaire et rejouer les deux expériences :

```bash
python entrainer.py          # entraîne et enregistre le modèle, affiche ses poids
python evaluer_modele.py     # expérience 1, sans clé d'API
python evaluer_agent.py      # expérience 2, avec clé d'API (20 appels facturés)
python evaluer_llm.py        # expérience 3, avec clé d'API (400 appels facturés)
```

## Comment le programme fonctionne

```
data/telco_churn.csv ──► entrainer.py ──► modele/modele.joblib
                                                  │
   app.py ──► assistant/agent.py ──► assistant/outils.py
 (page web)     (LLM + boucle)        (prédire, expliquer, simuler)
```

Pour une question du conseiller :

1. `app.py` transmet la question et la fiche ouverte à `repondre()` ;
2. l'agent envoie au LLM la conversation et la description des trois outils ;
3. le LLM répond « appelle tel outil avec tels arguments » ;
4. notre code exécute la fonction, qui interroge le modèle, et renvoie le résultat au LLM ;
5. le LLM rédige la réponse (ou demande un autre outil, 5 étapes au maximum).

| Fichier | Rôle |
|---|---|
| `app.py` | La page web (Gradio). |
| `assistant/agent.py` | L'agent : consigne, description des outils, boucle LLM + outils, mémoire de la conversation. |
| `assistant/outils.py` | Les trois outils : `predire_risque`, `expliquer_risque`, `simuler_changement`. |
| `assistant/donnees.py` | Les données : variables retenues et découpage 80 % / 20 %. |
| `entrainer.py` | Préparation des variables et entraînement de la régression logistique. |
| `evaluer_modele.py`, `evaluer_agent.py`, `evaluer_llm.py` | Les trois expériences. |

## Le rôle de chaque notion

| Notion | Rôle dans l'application | Si on l'enlève |
|---|---|---|
| **Classification** (IA prédictive) | prédit la probabilité de départ, explique les facteurs, rejoue la prédiction après un changement | le LLM ne connaît pas nos clients : il ne peut pas donner de chiffre fiable |
| **Tool use** (IA générative) | comprend la question, choisit l'outil, remplit les arguments, rédige la réponse | le conseiller doit manipuler le modèle lui-même |

## Les choix

- **8 variables** (ancienneté, plus de 65 ans, contrat, internet, paiement, sécurité, support, facture électronique) : celles qu'un conseiller peut lire sur une fiche et, pour certaines, proposer de changer.
- **Préparation** : les nombres sont standardisés, les catégories encodées en colonnes 0/1 (*one-hot*), pour ne pas inventer d'ordre entre elles.
- **Régression logistique** : elle donne une probabilité et chaque facteur s'explique par son poids. XGBoost fait à peine mieux (voir les résultats).
- **Explications** : contribution de chaque variable = poids × écart au client moyen (les valeurs SHAP d'un modèle linéaire).
- **Niveaux** : faible sous 20 %, élevé à partir de 50 %.

## Les résultats des expériences

### Classification : modèle « bête », régression logistique et XGBoost

Mesuré sur les 1 409 clients du test, jamais vus à l'entraînement (`python evaluer_modele.py`).

| Modèle | Exactitude | AUC | Score de Brier |
|---|---|---|---|
| modèle bête (le même risque pour tout le monde) | 0,735 | 0,500 | 0,195 |
| **régression logistique** (retenue) | **0,793** | **0,837** | **0,140** |
| XGBoost (112 arbres, arrêt anticipé) | 0,801 | 0,842 | 0,137 |

L'exactitude seule est trompeuse : le modèle bête a 73,5 % de bonnes réponses sans repérer un seul départ. Au seuil de 0,5, la régression logistique a une précision de 0,63 et un rappel de 0,53 ; au seuil de 0,2, un rappel de 0,85 pour une précision de 0,47.

XGBoost (boosting d'arbres, TP3), avec les mêmes 8 variables, ne gagne que 0,005 d'AUC. Nous gardons la régression logistique : ses poids donnent une explication directe et exacte de chaque prédiction, ce que demande le « pourquoi ? » du conseiller, pour une performance presque égale.

### Tool use : avec ou sans consigne et descriptions des outils

10 questions annotées à la main avec l'outil attendu (`python evaluer_agent.py`), Claude Opus 5.5, le 13 décembre 2026.

| Version | Bon outil choisi |
|---|---|
| avec la consigne et les descriptions | **10 / 10** |
| sans consigne ni descriptions (le LLM ne voit que les noms) | 8 / 10 |

Les deux erreurs sans descriptions : « Pourquoi le client est-il à risque ? » et « partirait-il moins s'il payait par carte ? » ont appelé `predire_risque`. Le prompt change donc les choix de l'agent.

### Modèle entraîné contre LLM interrogé directement

Pourquoi entraîner un modèle plutôt que demander le risque à un LLM ? `python evaluer_llm.py` donne à Claude Haiku 5.5 et Claude Sonnet 5.5 les mêmes 8 informations (et le taux de départ moyen), sur les mêmes 200 clients du test, dont 53 partis. Mesure du 13 décembre 2026, un essai par client.

| Qui estime le risque | Exactitude | AUC | Score de Brier |
|---|---|---|---|
| modèle bête | 0,735 | 0,500 | 0,195 |
| **régression logistique** | 0,780 | **0,827** | **0,146** |
| Claude Sonnet 5.5 | 0,790 | 0,806 | 0,152 |
| Claude Haiku 5.5 | 0,740 | 0,782 | 0,166 |

Sans avoir vu un seul client de cet opérateur, les LLM classent déjà correctement les clients : les grandes tendances (contrat, ancienneté) sont connues. Le modèle entraîné reste devant sur l'AUC et le Brier, ne coûte rien par prédiction, répond toujours la même chose et s'explique exactement. Sur 200 clients, l'écart avec Sonnet est petit : ce n'est pas une preuve définitive.

## Les données

**Telco Customer Churn**, IBM ([dépôt d'origine](https://github.com/IBM/telco-customer-churn-on-icp4d)), licence Apache 2.0 : 7 043 clients d'un opérateur télécom américain et la cible `Churn` (le client est-il parti ?), 26,5 % de départs.

## Les limites

- **Corrélation n'est pas causalité** : les facteurs et les simulations décrivent ce que le modèle a appris sur des clients passés, pas l'effet garanti d'une action.
- **Rappel moyen** (0,53 au seuil de 0,5) : presque un départ sur deux n'est pas repéré à ce seuil. L'agent donne une probabilité, pas un verdict ; le seuil d'appel est une décision métier.
- **Évaluation de l'agent sur 10 questions** seulement, avec un seul essai par question : un ordre de grandeur.
- **Comparaison avec les LLM** sur 200 clients seulement, avec un seul essai.
- **Confidentialité** : les résultats des outils (profils de clients) sont envoyés à Anthropic.
- **Clients figés** : l'assistant travaille sur les 1 409 clients du jeu de test, pas sur une base mise à jour.
