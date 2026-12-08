# Assistant anti-départ client

Projet du module *Introduction à l'apprentissage automatique* (BUT 3 informatique), **sujet 7 : Classification × Tool use**.

Un conseiller clientèle interroge un agent en langage naturel : « ce client risque-t-il de partir ? pourquoi ? et s'il passait en contrat annuel ? ». L'agent (un LLM) appelle des outils qui **prédisent** le risque avec un classifieur, **expliquent** les facteurs et **simulent** un changement, puis rédige la réponse.

> 📘 Toutes les explications détaillées (chaque choix, chaque formule, le plan de l'exposé et les questions probables) sont dans **[EXPLICATIONS.md](EXPLICATIONS.md)**.

## Installation et lancement

Python 3.10 ou plus récent. Depuis ce dossier :

```bash
uv venv --python 3.12
source .venv/bin/activate          # Windows : .venv\Scripts\activate
uv pip install -r requirements.txt
```

**Le LLM** : copiez `.env.example` en `.env` et complétez les trois lignes. Deux possibilités :

- **Mistral** (gratuit, comme aux TP6 et TP7) : une clé créée sur [console.mistral.ai](https://console.mistral.ai), modèle `ministral-8b-latest` ;
- **Ollama** (local, sans clé ni limite, rien ne quitte l'ordinateur) : `ollama pull ministral-3:3b`, puis `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_API_KEY=ollama`, `LLM_MODEL=ministral-3:3b`.

Le fichier `.env` est exclu du dépôt (`.gitignore`) : **aucune clé n'est dans le code**.

**Lancer l'application** :

```bash
streamlit run app.py
```

puis ouvrir http://localhost:8501. Le modèle est déjà entraîné (`modele/`) ; pour le réentraîner, exécutez `01_Modele_Churn.ipynb`.

**Autres commandes** :

```bash
python agent.py              # l'agent en mode console
python -m pytest -q          # 14 tests, sans LLM
```

## Les données

**Telco Customer Churn**, IBM, dépôt GitHub [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d), **licence Apache 2.0** (le jeu du TP2) : 7 043 clients d'un opérateur télécom américain (contrat, ancienneté, services, paiement, facture) et la cible `Churn` (le client est-il parti dans le dernier mois ?), 26,5 % de départs.

Découpage 80 / 20 stratifié (`random_state=42`). Le **jeu de test (1 409 clients) sert de portefeuille** à l'application : l'agent ne travaille que sur des clients que le modèle n'a jamais vus.

## Le rôle de chaque notion

| Notion | Rôle | Fichiers |
|---|---|---|
| **Classification** (IA prédictive) | Une régression logistique (16 variables) prédit la probabilité de départ. Ses contributions exactes (valeurs SHAP d'un modèle linéaire) expliquent chaque prédiction ; on rejoue la prédiction sur un profil modifié pour simuler un changement. | `01_Modele_Churn.ipynb`, `modele/` |
| **Tool use** (IA générative) | Un LLM comprend la question, choisit parmi 5 outils en lecture seule (`profil_client`, `predire_risque`, `expliquer_risque`, `simuler_changement`, `lister_clients_a_risque`), remplit leurs arguments, puis rédige la réponse à partir des résultats. | `outils.py`, `agent.py` |

Sans le classifieur, le LLM devrait inventer les chiffres (expérience C) ; sans le LLM, le conseiller devrait manipuler le modèle lui-même. L'interface montre les deux : la discussion, avec le détail de chaque appel d'outil, et la fiche du client, calculée par le modèle seul.

## Résultats des expériences

### Expérience 1 — Classification : quel modèle ? (notebook 01)

Validation croisée à 5 plis sur l'entraînement, AUC, hyperparamètres réglés par `GridSearchCV`. Règle fixée à l'avance : XGBoost n'est retenu que s'il bat la régression logistique de plus d'un écart-type.

| Modèle | AUC (CV) |
|---|---|
| Baseline (`DummyClassifier`) | 0,500 |
| **Régression logistique** (`C = 0,1`) — **retenue** | **0,845 ± 0,012** |
| XGBoost (profondeur 2, taux 0,03) | 0,850 ± 0,012 |

Écart de 0,005, inférieur à l'écart-type : on retient la régression logistique, aux explications exactes et aux probabilités calibrées.

**Évaluation finale, une seule fois, sur le test** : AUC **0,840** · précision 0,64 et rappel 0,55 au seuil de 0,5 · score de Brier **0,139** (baseline 0,195) · courbe de calibration proche de la diagonale ([figures/calibration.png](figures/calibration.png)).

**Choix des variables** : retirer `gender` (équité), `TotalCharges` (= ancienneté × facture) et `MonthlyCharges` (prédite à R² = 0,999 par les services souscrits, avec un coefficient trompeur) ne change pas l'AUC (0,846 → 0,845).

### Expérience 2 — Tool use : évaluer l'agent (notebook 02)

LLM : `ministral-3:3b` (local, Ollama), `temperature=0`, décembre 2026.

**A. Choix des outils et des arguments** sur 30 questions annotées à la main (23 avec des arguments attendus), avec les descriptions d'outils de l'application (soignées, avec `enum`) ou des descriptions minimales (une ligne, sans détail des paramètres). Mesure stricte au **premier tour** (un seul appel), puis sur le **tour complet** de l'agent (toute la boucle) :

| Descriptions | 1er tour : bon outil | 1er tour : bons arguments | 1er tour : appels acceptés par les outils | Tour complet : bon outil | Tour complet : bons arguments |
|---|---|---|---|---|---|
| **soignées** | **57 %** | **65 %** | **100 %** | 63 % | 74 % |
| minimales | 37 % | 48 % | 93 % | 70 % | 78 % |

Au premier tour, les descriptions soignées font gagner environ 20 points de bons choix et 17 points de bons arguments, et aucun appel n'est refusé : l'`enum` empêche le LLM d'inventer des valeurs. Sur le tour complet, l'écart disparaît dans le bruit : le petit modèle (3 milliards de paramètres) se rattrape parfois avec les descriptions minimales en lisant les erreurs, et il se trompe souvent, quelle que soit la version (il consulte le profil puis s'arrête, ou demande une précision au lieu d'appeler l'outil). Les scores varient d'un passage à l'autre : au premier tour, 67 %, 53 % puis 57 % pour la même version. **Avant la soutenance, relancer ce notebook avec un modèle plus gros (`ministral-8b-latest` chez Mistral).**

**B. Fidélité** sur 4 conversations de 3 questions (« risque ? », « pourquoi ? », « et s'il passait en contrat annuel ? »), avec l'agent complet : **12 tours sur 12** appellent le bon outil, **12 sur 12** reprennent le chiffre de l'outil (à un point près), et **4 simulations sur 4** sont suivies d'une mise en garde. Sur le scénario du sujet, l'agent est fiable.

**C. Le LLM seul contre le modèle**, sur 200 clients tirés au hasard (22 % de départs) : le LLM reçoit le profil **sans outil** et répond par une sortie structurée (Pydantic).

| | AUC | Score de Brier | Probabilité moyenne prédite |
|---|---|---|---|
| **Modèle (régression logistique)** | **0,85** | **0,121** | 27 % |
| LLM seul (`ministral-3:3b`) | 0,69 | 0,183 | 8 % |
| Donner à tous le taux moyen (26,5 %) | 0,50 | 0,174 | 26,5 % |

Le LLM seul classe les clients beaucoup moins bien, et ses probabilités sont **pires que de donner à tout le monde le taux moyen** : il sous-estime fortement le risque (8 % en moyenne pour 22 % de départs réels) et n'utilise que 11 valeurs différentes. Le classifieur est indispensable. (Un premier essai sur seulement 60 clients donnait deux AUC égales : un si petit échantillon trompe.)

## Limites

- **Corrélation n'est pas causalité** : les facteurs et les simulations décrivent ce que le modèle a appris sur des clients passés, pas l'effet garanti d'une action. Seul un test A/B mesurerait l'effet réel d'une offre.
- **Rappel moyen** (0,55 au seuil de 0,5) : les départs dus à des causes absentes des données restent invisibles. L'agent donne donc une probabilité, pas un verdict ; le seuil d'appel est une décision métier.
- **Données limitées** : un seul opérateur américain, sans date ni historique. Une **remise** ne peut pas être simulée (le prix est entièrement déterminé par les services dans les données).
- **Le petit LLM local se trompe souvent sur une question isolée** (environ 2 fois sur 3 seulement le bon outil sur le tour complet) : il demande des précisions inutiles ou s'arrête après avoir lu le profil. Il peut aussi mal lire un résultat : une première version présentait « le risque si ce facteur était moyen » comme « le risque avec un contrat annuel » (corrigé en renommant le champ). Le panneau des appels d'outil permet au conseiller de vérifier.
- **Les descriptions ont été retouchées après avoir lu les erreurs** du jeu de test (format de l'identifiant, outil de liste) : les scores de l'expérience A sont donc un peu optimistes ; il faudrait un second jeu de questions, jamais vu, pour les confirmer.
- **Évaluation de petite taille** (30 questions, 12 tours, 200 clients) : des ordres de grandeur. Les scores dépendent du LLM et de la date.
- **Confidentialité** : avec un fournisseur en ligne, les profils renvoyés par les outils partent chez lui. Avec Ollama, rien ne quitte l'ordinateur.

## Structure du dépôt

```
├── app.py                    interface web (Streamlit)
├── agent.py                  boucle de l'agent, consigne système, mode console
├── outils.py                 les 5 outils et leurs descriptions (JSON Schema)
├── donnees.py                chargement, nettoyage, traduction anglais ↔ français
├── 01_Modele_Churn.ipynb     expérience prédictive, évaluation, enregistrement du modèle
├── 02_Evaluation_Agent.ipynb expérience générative (A, B, C)
├── resultats_*.json / .csv    résultats bruts des expériences de l'agent
├── modele/                   modèle entraîné (joblib) et ses informations (JSON)
├── figures/                  courbes ROC, calibration, importance, LLM seul / modèle
├── data/telco_churn.csv      les données
├── tests/test_outils.py      tests automatiques (sans LLM)
├── EXPLICATIONS.md           explications détaillées et préparation de l'exposé
├── requirements.txt, .env.example, .gitignore
```

## Version pas à pas

Le même projet découpé en étapes courtes, avec Claude comme LLM : voir [pas_a_pas/GUIDE.md](pas_a_pas/GUIDE.md).
