# Comprendre (et présenter) l'assistant anti-départ, étape par étape

Ce document explique **chaque choix** du projet, dans l'ordre où il a été construit, avec les chiffres obtenus. Il sert à deux choses : comprendre le système en entier, et préparer l'exposé (plan, démonstration, questions probables à la fin).

Le [README](README.md) donne la version courte (installation, résultats, limites). Les notebooks [01_Modele_Churn.ipynb](01_Modele_Churn.ipynb) et [02_Evaluation_Agent.ipynb](02_Evaluation_Agent.ipynb) contiennent le code et les résultats exécutés.

---

## Sommaire

0. [Le projet en une minute](#0-le-projet-en-une-minute)
1. [L'architecture](#1-larchitecture)
2. [Les données](#2-les-données)
3. [Le découpage entraînement / test, et le portefeuille](#3-le-découpage-entraînement--test-et-le-portefeuille)
4. [Le choix des variables](#4-le-choix-des-variables)
5. [L'expérience prédictive : quel modèle ?](#5-lexpérience-prédictive--quel-modèle-)
6. [Évaluer le modèle retenu](#6-évaluer-le-modèle-retenu)
7. [Expliquer une prédiction](#7-expliquer-une-prédiction)
8. [Simuler un changement](#8-simuler-un-changement)
9. [Les outils de l'agent](#9-les-outils-de-lagent)
10. [La boucle de l'agent](#10-la-boucle-de-lagent)
11. [L'application web](#11-lapplication-web)
12. [L'expérience générative : évaluer l'agent](#12-lexpérience-générative--évaluer-lagent)
13. [Les limites](#13-les-limites)
14. [Préparer l'exposé](#14-préparer-lexposé)
15. [Questions probables et réponses](#15-questions-probables-et-réponses)
16. [Lexique](#16-lexique)

---

## 0. Le projet en une minute

**Sujet 7 : assistant anti-départ client.** Un conseiller clientèle d'un opérateur télécom pose des questions en français : « ce client risque-t-il de partir ? pourquoi ? et s'il passait en contrat annuel ? ». Un **agent** (un LLM qui appelle des outils) lui répond en s'appuyant sur un **classifieur** entraîné sur les données du TP2.

Les deux notions du cours :

| Notion | Rôle dans l'application | Ce qui se passe si on l'enlève |
|---|---|---|
| **Classification** (IA prédictive, TP2-TP3) | prédit la probabilité de départ, explique les facteurs, rejoue la prédiction après un changement | le LLM invente des chiffres (expérience C : il ne sait pas estimer un risque de façon fiable) |
| **Tool use** (IA générative, TP7) | comprend la question, choisit l'outil, remplit les arguments, rédige la réponse | le conseiller doit savoir manipuler le modèle (identifiants, variables en anglais, one-hot…) |

C'est le schéma « **le modèle devient un outil du LLM** » décrit dans le sujet du projet. Chacun fait ce qu'il sait faire : le LLM comprend et rédige, le modèle prédit.

---

## 1. L'architecture

```
 Conseiller ──« Et s'il passait en contrat annuel ? »──▶ ┌────────────────────────┐
                                                         │  app.py  (Streamlit)   │
                                                         │  discussion + fiche    │
                                                         └───────────┬────────────┘
                                                                     │
                                           ┌─────────────────────────▼──────────────────────────┐
                                           │  agent.py : la boucle de l'agent (TP7, section 5)   │
                                           │  1. envoie consigne + conversation + outils au LLM  │
                                           │  2. le LLM DEMANDE simuler_changement(...)           │
                                           │  3. le programme EXÉCUTE l'outil                     │
                                           │  4. renvoie le résultat (rôle "tool") au LLM         │
                                           │  5. le LLM rédige la réponse                         │
                                           └───────┬───────────────────────────────┬────────────┘
                                                   │ API compatible OpenAI          │ appel Python
                                         ┌─────────▼─────────┐        ┌─────────────▼──────────────┐
                                         │ LLM (Mistral ou   │        │ outils.py : 5 fonctions     │
                                         │ Ollama, via .env) │        │ interface, en lecture seule │
                                         └───────────────────┘        └─────────────┬──────────────┘
                                                                                    │ predict_proba
                                                                     ┌──────────────▼───────────────┐
                                                                     │ modele/modele_churn.joblib    │
                                                                     │ (entraîné dans le notebook 01)│
                                                                     └───────────────────────────────┘
```

| Fichier | Rôle |
|---|---|
| `donnees.py` | lecture et nettoyage du CSV, traduction anglais ↔ français des variables et des valeurs ; partagé par le notebook et l'application |
| `01_Modele_Churn.ipynb` | l'expérience prédictive, l'évaluation finale et l'enregistrement du modèle (`joblib.dump`) |
| `outils.py` | les 5 outils (fonctions Python) et leurs descriptions JSON Schema |
| `agent.py` | la consigne système, la boucle de l'agent, la gestion des erreurs ; `python agent.py` lance une version console |
| `app.py` | l'interface web |
| `02_Evaluation_Agent.ipynb` | l'expérience générative (expériences A, B, C) |
| `tests/test_outils.py` | 14 tests automatiques, sans LLM (`python -m pytest -q`) |

**Principe important** (consigne du projet) : le modèle est entraîné **une fois** dans le notebook, enregistré, puis seulement **chargé** par l'application. L'application ne réentraîne jamais rien.

---

## 2. Les données

**Telco Customer Churn** (IBM, licence Apache 2.0), le jeu du TP2 : **7 043 clients** d'un opérateur télécom américain, avec leur contrat, leur ancienneté, les services souscrits, leur moyen de paiement, leur facture, et la cible `Churn` : le client est-il parti dans le dernier mois ?

Ce qu'il faut savoir, et dire :

- **Le nettoyage du TP2** : `TotalCharges` est lue comme du texte, car 11 clients arrivés depuis 0 mois ont un total vide. `donnees.charger_donnees()` la convertit avec `pd.to_numeric(..., errors="coerce")`.
- **Les classes sont déséquilibrées** : 26,5 % de départs. Un modèle qui prédit « personne ne part » a 73 % d'exactitude sans rien apprendre. C'est pourquoi on évalue avec l'**AUC**, la **précision** et le **rappel**, pas l'exactitude.
- **Le contrat est très discriminant** : 43 % de départs au mois, 11 % sur un an, 3 % sur deux ans. C'est le levier de la question du sujet (« et s'il passait en contrat annuel ? »).

---

## 3. Le découpage entraînement / test, et le portefeuille

80 % pour l'entraînement (5 634 clients), 20 % pour le test (1 409 clients), **stratifié** (même taux de départ dans les deux jeux), `random_state=42` comme au TP2.

**Choix original du projet** : le jeu de test sert aussi de **portefeuille clients** de l'application. L'agent ne travaille que sur ces 1 409 clients, que le modèle n'a **jamais vus** pendant l'entraînement. Deux avantages :

1. ses prédictions sont honnêtes : elles ont la même qualité que sur de vrais nouveaux clients (une prédiction sur un client d'entraînement serait trop optimiste) ;
2. on connaît la réalité pour ces clients (partis ou restés). L'interface peut la montrer pendant la démonstration (« Montrer ce qui s'est réellement passé »), alors que ni le modèle ni l'agent n'y ont accès.

---

## 4. Le choix des variables

Le TP2 utilisait 19 variables. On en garde **16**, en retirant trois variables, chacune pour une raison précise, après avoir vérifié par validation croisée que cela ne coûte rien :

| Variables | AUC (validation croisée, 5 plis) |
|---|---|
| 19 variables du TP2 | 0,846 ± 0,012 |
| sans `gender` | 0,846 ± 0,012 |
| sans `gender` ni `TotalCharges` | 0,845 ± 0,012 |
| **sans `gender`, `TotalCharges` ni `MonthlyCharges` (retenu)** | **0,845 ± 0,012** |

Les écarts (un millième) sont dix fois plus petits que l'écart-type entre plis : **aucune différence réelle**.

- **`gender`** : il n'apporte rien, et un modèle qui traiterait les clients différemment selon leur sexe pose un problème d'**équité** (TP3, section 8.2). Sans gain, on l'enlève.
- **`TotalCharges`** : corrélation de **1,0** avec ancienneté × facture mensuelle. Elle est redondante, et rendrait les simulations incohérentes : pour simuler « et dans un an ? », il faudrait aussi recalculer le total.
- **`MonthlyCharges`** : c'est la découverte la plus intéressante du projet. Une régression linéaire (TP4) qui prédit la facture à partir des seuls **services souscrits** atteint un **R² de 0,999**, avec une erreur moyenne de **0,78 $**. La facture n'apporte donc **aucune information** en plus des services. Et elle est dangereuse : dans la régression logistique, son coefficient est **négatif** (−0,60), compensé par des coefficients positifs sur la fibre et le streaming (on l'avait remarqué au TP2, question 3.3). Avec elle, l'agent aurait expliqué qu'une facture élevée **protège** du départ, et une simulation de remise aurait **augmenté** le risque. C'est un effet de la **colinéarité** : quand deux variables portent la même information, le modèle répartit leur effet de façon arbitraire.

La facture n'est pas perdue : le petit modèle de prix (régression linéaire facture ~ services) est enregistré avec le classifieur, et l'outil de simulation l'utilise pour afficher la **nouvelle facture estimée** quand le conseiller ajoute ou retire un service. En revanche, une **remise** (mêmes services, prix plus bas) est impossible à simuler : les données n'en contiennent aucune, le modèle n'a rien pu en apprendre. L'outil refuse, et l'agent l'explique.

---

## 5. L'expérience prédictive : quel modèle ?

**Expérience mesurée n° 1** (exigée par le sujet) : trois modèles comparés par validation croisée à 5 plis sur le jeu d'entraînement, chacun avec un petit réglage d'hyperparamètres par `GridSearchCV` (`scoring="roc_auc"`).

| Modèle | Meilleurs hyperparamètres | AUC (CV) |
|---|---|---|
| Baseline (`DummyClassifier`) | aucun | 0,500 ± 0,000 |
| Régression logistique (TP2) | `C = 0,1` | **0,845 ± 0,012** |
| XGBoost (TP3) | profondeur 2, taux d'apprentissage 0,03, 300 arbres | 0,850 ± 0,012 |

**La règle de décision était fixée avant de lancer l'expérience** : XGBoost n'est retenu que s'il bat la régression logistique de plus d'un écart-type. L'écart est de **0,005**, l'écart-type de **0,012** : la différence n'est **pas significative**. On retient donc la **régression logistique**.

Pourquoi c'est le bon choix ici, et pas seulement le plus simple :

1. **Les explications sont exactes** (section 7). Avec XGBoost, il faudrait des valeurs SHAP par arbres, justes elles aussi, mais plus difficiles à expliquer à la classe et à vérifier.
2. **Les simulations sont régulières** : dans un modèle linéaire, passer au contrat annuel fait **toujours** baisser le risque. Un modèle à arbres peut donner des effets irréguliers d'un client à l'autre, déroutants pour un conseiller.
3. **Les probabilités sont bien calibrées** (section 6). L'agent annonce des pourcentages : ils doivent avoir un sens.

Que XGBoost ne fasse pas mieux n'est pas un échec : cela montre que, sur ces données, la relation entre les variables et le départ est presque **additive**. Le choix de la profondeur 2 (presque pas d'interactions) va dans le même sens.

`C = 0,1` signifie une régularisation **plus forte** que par défaut (`C = 1`) : les coefficients sont un peu tirés vers 0, ce qui stabilise le modèle sans perte d'AUC.

---

## 6. Évaluer le modèle retenu

Le jeu de test sert **une seule fois**, à la fin (sinon, on choisirait le modèle sur le test, et son score serait trop optimiste).

| Métrique (jeu de test, 1 409 clients) | Valeur | Ce qu'elle veut dire |
|---|---|---|
| **AUC** | **0,840** | si l'on tire un client parti et un client resté, le modèle donne un risque plus élevé au premier dans 84 % des cas ; cohérent avec la CV (0,845) |
| Précision (seuil 0,5) | 0,64 | parmi les clients annoncés « partants », 64 % partent vraiment |
| Rappel (seuil 0,5) | 0,55 | le modèle repère 55 % des clients qui partent |
| Exactitude | 0,80 | à comparer aux 0,73 de la baseline |
| **Score de Brier** | **0,139** (baseline 0,195) | erreur quadratique moyenne entre probabilité et réalité (0 = parfait) |

### Pourquoi l'agent ne répond pas « oui » ou « non »

Avec un seuil de 0,5, le modèle rate presque un départ sur deux. Mais le seuil n'est pas une propriété du modèle : c'est une **décision métier**. Le bonus du TP2 montrait qu'avec une offre à 50 $ et un client perdu à 500 $, le meilleur seuil est autour de 0,1. L'agent donne donc une **probabilité** et un **niveau**, et laisse au conseiller la décision d'appeler.

### La calibration

L'agent dit « ce client a 86 % de risque de partir ». Cette phrase n'a de sens que si, parmi les clients à qui le modèle donne environ 86 %, environ 86 % partent vraiment. C'est la **calibration**. La courbe de fiabilité (`figures/calibration.png`) suit la diagonale : la régression logistique est bien calibrée, parce qu'elle est entraînée en minimisant la *log loss*, qui pénalise directement les probabilités fausses.

### Les niveaux de risque

| Niveau | Probabilité | Part des clients du test | Taux de départ réel |
|---|---|---|---|
| faible | < 20 % | 52 % | 7 % |
| modéré | 20 à 50 % | 26 % | 32 % |
| élevé | ≥ 50 % | 23 % | 64 % |

Les seuils (20 % et 50 %) sont choisis pour être lisibles ; le tableau vérifie qu'ils séparent bien les clients. L'outil de prédiction renvoie ce « repère » à l'agent (« parmi les clients classés élevé, 64 % sont réellement partis »).

---

## 7. Expliquer une prédiction

Pour répondre à « **pourquoi** ? », l'outil `expliquer_risque` décompose la prédiction en **contributions** des variables : ce sont les **valeurs SHAP** du TP3, calculées de façon exacte pour un modèle linéaire.

### Le principe

La régression logistique calcule un **score** (le *logit*), puis le transforme en probabilité avec la sigmoïde :

```
score = b + w1·x1 + w2·x2 + … + wn·xn          probabilité = 1 / (1 + e^(−score))
```

On réécrit ce score par rapport à un **client moyen** (x̄ = moyenne de chaque colonne sur l'entraînement) :

```
score = [b + Σ wj·x̄j]  +  Σ wj·(xj − x̄j)
         valeur de base     contribution de la variable j
```

- la **valeur de base** est le score du client moyen (risque de 16,7 %) ;
- la **contribution** d'une variable est l'écart qu'elle crée par rapport à ce client moyen : positive, elle augmente le risque ; négative, elle le diminue ;
- une variable catégorielle comme le contrat occupe trois colonnes après le *one-hot encoding* (`Contract_Month-to-month`, `Contract_One year`, `Contract_Two year`) : on **additionne** leurs contributions.

La décomposition est **exacte** : base + somme des contributions redonne le score du modèle, au millième près. C'est vérifié dans le notebook 01 (partie 6) et par un test automatique.

### Traduire en points de pourcentage

Une contribution de +0,7 en logit ne parle à personne. L'outil la traduit : « si ce facteur était celui d'un client moyen, le risque serait de X % ». L'**effet en points** est l'écart entre le risque réel et ce risque-là.

**Exemple, client 5178-LMXOP** (le plus risqué du portefeuille, 86 %) :

| Facteur | Valeur | Effet |
|---|---|---|
| Ancienneté | 1 mois | +16,6 points |
| Type de contrat | mensuel | +6,0 points |
| Accès internet | fibre | +5,9 points |
| Moyen de paiement | chèque électronique | +3,1 points |
| Option sécurité en ligne | non | +2,4 points |

On retrouve le portrait du TP2 : un client récent, sans engagement, en fibre, qui paie par chèque électronique.

⚠️ Les effets en points **ne s'additionnent pas** (la sigmoïde n'est pas linéaire) : seules les contributions en logit s'additionnent exactement.

⚠️ **Une contribution explique le modèle, pas la réalité** : la fibre « augmente le risque » parce que, dans les données, les clients fibrés partent plus. Cela ne prouve pas que la fibre les fait partir (peut-être sont-ils plus sollicités par la concurrence, ou le service était-il de mauvaise qualité). L'outil renvoie cet avertissement.

---

## 8. Simuler un changement

L'outil `simuler_changement` répond aux « et si… ? » : il copie le profil du client, modifie une ou plusieurs caractéristiques, et redemande une prédiction au modèle.

**Exemple, client 5178-LMXOP** :

| Scénario | Risque | Variation | Facture estimée |
|---|---|---|---|
| actuel | 86,4 % | | 95,10 $ |
| contrat d'un an | 76,2 % | −10,2 points | inchangée |
| contrat de deux ans + virement automatique + support technique + sécurité en ligne | 37,9 % | −48,5 points | 105,19 $ |

Sur l'ensemble du portefeuille (notebook 01, partie 7), passer les 773 clients au mois en contrat d'un an fait baisser le risque moyen de **42,9 % à 29,8 %**, et le risque baisse pour **100 %** d'entre eux.

**Pourquoi −10 points pour ce client, mais −15 en médiane ?** Le contrat a toujours le même effet sur le **score** (logit), mais la sigmoïde « s'aplatit » près de 0 et de 100 % : un client à 86 % bouge moins en points qu'un client à 45 %. Bonne question à poser à la classe.

### Les garde-fous (vérifiés dans le code, pas par le LLM)

| Situation | Réaction de l'outil |
|---|---|
| valeur non permise (« annuel » au lieu de « un an ») | erreur, avec la liste des valeurs permises |
| caractéristique personnelle (senior, en couple, personnes à charge) | refus : ce n'est pas un levier commercial |
| remise sur la facture | refus expliqué : aucune remise dans les données |
| option internet sans internet, lignes multiples sans téléphone | refus : profil impossible |
| client qui n'avait pas internet et passe à la fibre | les options passent automatiquement de « sans internet » à « non », et l'outil le signale |
| ancienneté hors de 0 à 72 mois | refus : hors des données d'entraînement (extrapolation) |

C'est la règle « des arguments vérifiés » du TP7 (section 5.2) : les arguments sont écrits par le LLM, donc potentiellement faux.

### La limite essentielle : corrélation, pas causalité

La simulation dit ce que le modèle prédit **pour un client qui aurait ce contrat**. Elle ne dit pas ce qui se passerait si l'on **convainquait** ce client de le signer. Les clients en contrat annuel ont **choisi** de s'engager : ils étaient peut-être déjà plus fidèles. Le modèle a appris une **corrélation**, pas un effet **causal**. Pour mesurer le vrai effet d'une offre, il faudrait une expérience (un test A/B : proposer l'offre à un groupe tiré au hasard et comparer à un groupe témoin). L'agent le rappelle après chaque simulation, parce que la consigne système le lui demande et que l'outil renvoie l'avertissement.

---

## 9. Les outils de l'agent

Cinq outils, tous en **lecture seule** (aucun ne modifie de données ni ne contacte un client) :

| Outil | Question type | Ce qu'il renvoie |
|---|---|---|
| `profil_client` | « décris-moi ce client » | contrat, ancienneté, services, paiement, facture |
| `predire_risque` | « risque-t-il de partir ? » | probabilité, niveau, position dans le portefeuille, repère, fiabilité du modèle |
| `expliquer_risque` | « pourquoi ? » | les facteurs principaux, leur sens et leur effet en points |
| `simuler_changement` | « et s'il passait en contrat annuel ? » | risque avant / après, variation, nouvelle facture estimée, avertissement |
| `lister_clients_a_risque` | « qui appeler en priorité ? » | les clients les plus risqués, éventuellement par type de contrat |

### Des fonctions interface (TP7, section 6)

Le LLM ne voit jamais le modèle. Chaque outil est une **fonction interface** qui :

1. reçoit des valeurs **en français**, dans la langue du conseiller (`"contrat": "un an"`) ;
2. les **traduit** vers les valeurs du jeu de données (`Contract = "One year"`) grâce aux tables de `donnees.py` ;
3. les **vérifie** (section 8) ;
4. appelle `predict_proba` ;
5. renvoie un dictionnaire **lisible** (pourcentages arrondis, libellés français, avertissements).

### La description, c'est un prompt

Le LLM choisit ses outils en lisant leurs **descriptions** (JSON Schema), envoyées à chaque appel. Pour `simuler_changement`, la description liste les leviers et leurs **valeurs permises** avec des `enum` :

```json
"contrat": {"type": "string", "enum": ["mensuel", "un an", "deux ans"],
            "description": "durée d'engagement ; « contrat annuel » = « un an »"}
```

L'`enum` contraint le LLM aux seules valeurs que l'outil sait traiter. L'expérience A (section 12) mesure ce que ces descriptions apportent.

### Pourquoi des outils « en lecture seule »

C'est le **moindre privilège** du TP7 (section 8.2). Si l'agent était détourné (injection de prompt), le pire résultat serait une mauvaise réponse, jamais une action. Un outil qui **agirait** (envoyer une offre au client, modifier son contrat) devrait passer par une **confirmation humaine**, demandée par le programme et non par le modèle. Les données lues par les outils sont des nombres et des catégories, pas du texte libre : le risque d'injection indirecte est donc faible ici.

---

## 10. La boucle de l'agent

`agent.repondre` reprend la boucle du TP7 :

```python
for _ in range(max_etapes):
    message = appeler(client, modele, [système] + conversation, tools=OUTILS, temperature=0)
    conversation.append(message)              # la demande d'outil rejoint l'historique
    if not message.tool_calls:                # plus de demande : c'est la réponse
        return message.content
    for appel in message.tool_calls:          # on exécute CHAQUE outil demandé
        resultat = executer(appel)            # « Erreur : … » au lieu de planter
        conversation.append({"role": "tool", "tool_call_id": appel.id, "content": resultat})
```

Ce qu'il faut savoir expliquer :

- **Le modèle n'exécute rien.** Il répond par une **demande** structurée (`tool_calls` : nom + arguments en JSON). C'est le programme qui exécute la fonction, puis renvoie le résultat dans un message de rôle **`tool`**, relié à la demande par **`tool_call_id`**.
- **Plusieurs outils par tour** : pour « ce client risque-t-il de partir ? pourquoi ? et s'il passait en contrat annuel ? », le LLM demande plusieurs outils d'un coup (prédire, expliquer, simuler) ; la boucle les exécute tous avant de le rappeler.
- **La mémoire** : le LLM n'a pas de mémoire (TP6). La liste `conversation` garde toutes les questions, demandes d'outils et résultats, et elle est renvoyée à chaque appel. C'est pour cela que « Pourquoi ? », seul, fonctionne.
- **Le client ouvert** : la consigne système est complétée par « le conseiller a ouvert la fiche du client 5178-LMXOP ; "ce client" désigne ce client ». Sans fiche ouverte et sans identifiant, l'agent doit demander lequel.
- **Trois garde-fous** (TP7, section 5.2) : une limite d'étapes (6) contre les boucles infinies, les erreurs renvoyées au modèle (qui peut corriger son appel ou l'expliquer), et des arguments vérifiés dans le code.
- **`temperature=0`** : on veut des choix d'outils aussi reproductibles que possible.
- **La consigne système** fixe sept règles, dont la plus importante : « tout chiffre sur un client doit venir d'un outil ».
- **La clé d'API** est lue dans un fichier `.env`, exclu du dépôt par `.gitignore` (exigence du sujet). Le fournisseur se change en modifiant trois lignes : Mistral, Groq, Ollama…

---

## 11. L'application web

`streamlit run app.py`, puis http://localhost:8501.

- **À gauche, la discussion** avec l'agent. Sous chaque réponse, un encadré **« 🔧 N appel(s) d'outil »** montre chaque outil appelé, ses arguments et son résultat : on **observe** le tool use.
- **À droite, la fiche du client ouvert**, calculée **directement par le modèle, sans LLM** : risque, niveau, graphique des facteurs, profil complet, et une petite simulation manuelle (contrat et paiement). On **observe** la classification, et on peut vérifier que l'agent dit la même chose que le modèle.
- **Dans la barre latérale** : le choix du client (triés du plus au moins risqué), un client au hasard, les métriques du modèle, et l'interrupteur « Montrer ce qui s'est réellement passé » pour la démonstration.

Si le `.env` est absent ou incomplet, la fiche fonctionne quand même ; seule la discussion est désactivée, avec un message qui explique pourquoi.

---

## 12. L'expérience générative : évaluer l'agent

**Expérience mesurée n° 2** (notebook 02). Un assistant à outils peut se tromper à trois endroits (TP7, section 7) : le **choix de l'outil**, les **arguments**, la **lecture du résultat**. On mesure les trois, puis on vérifie qu'on a besoin du modèle.

Tous les chiffres viennent du LLM local `ministral-3:3b` (Ollama, 3 milliards de paramètres), à `temperature=0`, le 1er décembre 2026. Avec un autre LLM, il faut relancer le notebook 02 : les scores changent.

### A. Choix des outils et des arguments : les descriptions comptent-elles ?

30 questions annotées à la main : pour chacune, le client ouvert dans la fiche, les outils acceptables et, pour 23 d'entre elles, les arguments attendus. Elles couvrent les cinq outils, des questions sans outil (« Bonjour », « Quel temps fera-t-il demain ? », un client non précisé), des questions à plusieurs outils et des pièges (identifiant en minuscules, client inexistant, remise impossible, client sans internet à qui l'on propose la fibre).

Deux versions des descriptions des outils, tout le reste identique (même LLM, même consigne système) :

- **soignées** : celles de l'application (quand utiliser chaque outil, format de l'identifiant, `enum` des leviers et des valeurs) ;
- **minimales** : une ligne par outil, aucun détail sur les paramètres (l'expérience 7.3 du TP7).

Deux mesures : au **premier tour** (un seul appel au LLM, comme `premier_outil` au TP7), et sur le **tour complet** (l'agent entier, qui peut lire une erreur et se corriger ; `profil_client` est toléré en plus).

| Descriptions | 1er tour : bon outil | 1er tour : bons arguments | 1er tour : appels acceptés | Tour complet : bon outil | Tour complet : bons arguments |
|---|---|---|---|---|---|
| **soignées** | **57 %** | **65 %** | **100 %** | 63 % | 74 % |
| minimales | 37 % | 48 % | 93 % | 70 % | 78 % |

Comment le lire :

- **Au premier tour, les descriptions soignées gagnent nettement** : +20 points de bons choix, +17 points de bons arguments, et aucun appel refusé par les outils. Avec les descriptions minimales, le LLM invente des noms de leviers (`"type_contrat"`) ou des valeurs, que l'outil refuse. L'`enum` sert surtout aux **arguments**.
- **Sur le tour complet, l'écart disparaît** : en lisant les messages d'erreur des outils, le LLM se rattrape parfois avec les descriptions minimales. Et surtout, ce **petit** modèle se trompe souvent dans les deux versions : il consulte le profil puis s'arrête, appelle `predire_risque` au lieu de `simuler_changement`, ou demande une précision inutile.
- **Les scores varient d'un passage à l'autre**, même à température 0 : pour la même version, 67 %, 53 % puis 57 % de bons choix au premier tour sur trois passages. Avec 30 questions, une question vaut 3,3 points : ce sont des ordres de grandeur.

**Ce qu'on a appris en lisant les erreurs** (c'est le plus intéressant à raconter) :

1. La description de l'identifiant disait « au format `0000-XXXXX` ». Le petit modèle l'a lue **au pied de la lettre** et répondait « l'identifiant 5178-LMXOP ne correspond pas au format attendu » au lieu d'appeler l'outil. Corrigé en « 4 chiffres, un tiret, 5 lettres (par exemple 7590-VHVEG) », et la consigne dit maintenant de passer l'identifiant tel quel : c'est l'outil qui vérifie.
2. Pour « les 5 clients les plus à risque », le LLM demandait quel type de contrat choisir, parce que le paramètre `contrat` semblait nécessaire. Corrigé en précisant qu'il est facultatif.
3. En testant l'application, l'agent a écrit des factures en **euros** alors que les données sont en **dollars** : le champ s'appelait `facture_mensuelle`, sans unité. Renommé `facture_mensuelle_dollars`, avec une indication d'unités dans le profil. C'est la règle du TP7 (section 3.2) : **préciser les unités**, c'est la source d'erreur la plus fréquente.
4. Dans les réponses que nous avons relues, les erreurs du LLM sont surtout des erreurs de **prudence** (il demande une précision au lieu d'appeler l'outil), pas des pourcentages inventés. Ce n'est pas vérifié sur toutes les réponses : à surveiller pendant la démonstration.

⚠️ **Limite méthodologique** : ces descriptions ont été retouchées **après** avoir lu les erreurs du jeu de test. Le jeu n'est donc plus tout à fait indépendant, comme un jeu de test sur lequel on aurait réglé un hyperparamètre : les scores sont un peu optimistes. Il faudrait un second jeu de questions, jamais vu, pour les confirmer.

**Recommandation** : relancer le notebook 02 avec un modèle plus gros (`ministral-8b-latest` chez Mistral, celui des TP) avant la soutenance, et présenter les deux résultats : la comparaison montrerait l'effet de la taille du modèle sur la fiabilité de l'agent.

### B. Fidélité dans une vraie conversation

Le scénario du sujet (« risque ? », « pourquoi ? », « et s'il passait en contrat annuel ? ») sur 4 clients différents, avec l'agent complet et sa mémoire. À chaque tour, on vérifie automatiquement :

| Vérification | Résultat |
|---|---|
| l'outil attendu est appelé pendant le tour | **12 / 12** |
| la réponse reprend le chiffre de l'outil, à un point près (risque, effet du premier facteur, risque après changement) | **12 / 12** |
| après une simulation, la réponse met en garde (corrélation, pas une garantie) | **4 / 4** |

Sur le scénario du sujet, l'agent est donc fiable, même avec le petit modèle : la question « Pourquoi ? », qui ne contient ni client ni outil, fonctionne grâce à la **mémoire de la conversation** et au client ouvert dans la fiche.

Ce test ne vérifie que les chiffres principaux. En lisant les réponses, on a trouvé un défaut de **lecture du résultat** : une première version de l'outil d'explication renvoyait un champ « risque sans ce facteur », que le LLM présentait comme « le risque en passant à un contrat annuel ». C'est faux : c'est le risque si le contrat était celui d'un client moyen, pas une simulation. On a renommé le champ (`risque_si_ce_facteur_etait_celui_d_un_client_moyen_pourcent`) et précisé dans la méthode : « ce n'est pas une simulation d'action ». À retenir : **le LLM lit le nom d'un champ comme un prompt**.

### C. Le LLM seul peut-il remplacer le modèle ?

200 clients du portefeuille tirés au hasard (22 % de départs). Le LLM reçoit le profil complet, **sans outil**, et renvoie une probabilité par **sortie structurée** (schéma Pydantic, TP6). On compare, sur les mêmes clients :

| | AUC | Score de Brier | Probabilité moyenne |
|---|---|---|---|
| **Modèle** | **0,85** | **0,121** | 27 % |
| LLM seul | 0,69 | 0,183 | 8 % |
| Taux moyen pour tous | 0,50 | 0,174 | 26,5 % |

- Le LLM a une **intuition** du classement (AUC 0,69, mieux que le hasard : « contrat mensuel et fibre = risque » est une règle connue, et le jeu *Telco* est célèbre).
- Mais ses **probabilités sont fausses** : il annonce 8 % de risque en moyenne quand 22 % des clients partent, et son score de Brier est **pire que de donner à tout le monde le taux moyen**. Il n'utilise que 11 valeurs différentes (2 %, 3 %, 5 %, 10 %, 12 %, 15 %, 25 %, 35 %, 45 %, 55 % et 85 %).
- Le modèle, lui, est mesuré, calibré et explicable. Conclusion : le **chiffre** doit venir du modèle ; le LLM doit le **chercher** et l'**expliquer**. C'est exactement la répartition des rôles du projet.

**Une leçon de méthode en bonus** : un premier essai sur seulement **60** clients (30 partis, 30 restés) donnait deux AUC **égales** (0,84 et 0,84). Sur 200 clients, l'écart est net. Un échantillon trop petit peut faire conclure n'importe quoi.

---

## 13. Les limites

À dire honnêtement pendant l'exposé :

1. **Corrélation n'est pas causalité.** Les explications et les simulations décrivent ce que le modèle a appris, pas l'effet réel d'une action. Seule une expérience (test A/B) mesurerait l'effet d'une offre.
2. **Le rappel est moyen** : au seuil de 0,5, le modèle ne repère que 55 % des départs. Les clients qui partent pour des raisons absentes des données (déménagement, offre concurrente, incident de service) restent invisibles.
3. **Les données sont limitées** : un seul opérateur américain, des données anciennes et sans date, pas d'historique (pas d'évolution de la consommation, pas d'appels au service client). Le modèle ne vaut que pour des clients qui ressemblent à ceux-là.
4. **Les remises ne peuvent pas être simulées** : le prix est entièrement déterminé par les services dans les données.
5. **Le petit LLM local n'est pas fiable sur une question isolée** : environ 2 fois sur 3 seulement le bon outil sur le tour complet (expérience A), alors que le scénario du sujet fonctionne 12 fois sur 12 (expérience B). Il peut aussi mal lire un résultat (section 12). Un modèle plus gros ferait sans doute mieux ; le panneau « appels d'outil » permet au conseiller de vérifier.
6. **L'évaluation est petite** (30 questions, 4 conversations, 200 clients) et **variable** d'un passage à l'autre ; les descriptions ont été retouchées après lecture des erreurs, ce qui rend l'expérience A un peu optimiste.
7. **Confidentialité** : les résultats des outils (profil d'un client) partent chez le fournisseur du LLM. Avec des données réelles, il faudrait un LLM local (Ollama) ou un fournisseur sous contrat. Avec Ollama, rien ne quitte l'ordinateur.
8. **Le coût** : les descriptions des 5 outils sont envoyées à **chaque** appel, et une question en demande souvent deux ou trois.

---

## 14. Préparer l'exposé

15 minutes de cours inversé, puis 5 minutes de questions. La répartition de la parole est **tirée au sort** : chacun doit savoir présenter les deux notions.

### Plan proposé (15 minutes)

| Temps | Contenu | Support |
|---|---|---|
| 0:00 – 2:00 | **Le problème** : un client qui part coûte cher, le conseiller veut savoir qui appeler et quoi lui proposer. Démonstration immédiate : la question du sujet en une phrase. | application |
| 2:00 – 7:00 | **Notion 1, la classification** : intuition (apprendre à partir de clients passés), déséquilibre et choix de l'AUC, l'expérience (baseline / logistique / XGBoost, règle fixée avant), la calibration, les contributions (la formule de la section 7), la découverte sur `MonthlyCharges`. | notebook 01, figures |
| 7:00 – 11:00 | **Notion 2, le tool use** : « le modèle demande, le programme exécute », la description d'un outil (montrer l'`enum`), la boucle, le rôle `tool`, la mémoire. Démonstration en ouvrant le panneau des appels d'outil. | application, `outils.py` |
| 11:00 – 13:30 | **Les expériences de l'agent** : C d'abord (le LLM seul ne sait pas estimer le risque : 0,69 contre 0,85), puis B (le scénario du sujet : 12 / 12), puis A (descriptions soignées / minimales, et les erreurs du petit modèle). | notebook 02, `figures/llm_seul_vs_modele.png` |
| 13:30 – 15:00 | **Limites honnêtes** : corrélation et causalité, rappel, données, petit LLM. Ce qu'on ferait autrement. | |

### Le scénario de démonstration

1. Ouvrir la fiche **5178-LMXOP** (le plus risqué). Montrer la fiche (86 %, élevé, facteurs), **sans LLM**.
2. Poser : « Ce client risque-t-il de partir ? Pourquoi ? Et s'il passait en contrat annuel ? ». Ouvrir le panneau **« appels d'outil »** : montrer les demandes et les résultats.
3. Enchaîner : « Et en contrat de deux ans avec prélèvement automatique ? » (l'agent comprend « ce client » grâce à la mémoire).
4. Poser : « Et si on lui faisait une remise de 20 % ? » : l'agent explique que c'est impossible avec ces données.
5. Activer « Montrer ce qui s'est réellement passé ».
6. Demander : « Quels clients au mois faut-il appeler en priorité ? ».

Prévoir un **plan B** : une capture vidéo de la démonstration, ou le mode console `python agent.py`, au cas où le réseau ou le fournisseur de LLM tombe pendant l'exposé. Avec Ollama, l'application ne dépend d'aucune connexion.

### Faire participer la classe

Le sujet demande un **cours**, pas une démonstration. Quelques questions à poser à la classe :

- « Un modèle qui prédit que **personne** ne part a 73 % d'exactitude. Est-ce un bon modèle ? » (introduit l'AUC et le rappel)
- « À votre avis, un LLM qui lit le profil d'un client sait-il estimer son risque aussi bien que notre modèle ? » (avant de montrer l'expérience C : AUC 0,69 contre 0,85)
- « Le modèle donne un coefficient **négatif** à la facture mensuelle : une facture plus chère protège-t-elle du départ ? » (colinéarité)
- « Le contrat annuel fait baisser le risque de ce client de 10 points. Peut-on en conclure que lui proposer un contrat annuel le retiendra ? » (corrélation et causalité)
- « Pourquoi le même changement de contrat fait-il −10 points pour un client et −15 pour un autre ? » (la sigmoïde)
- « Si je retire l'`enum` de la description de l'outil, que va-t-il se passer ? » (expérience A)

---

## 15. Questions probables et réponses

**Pourquoi une régression logistique et pas XGBoost, vu au TP3 ?**
Parce que l'expérience ne montre aucune différence significative (0,005 d'AUC pour un écart-type de 0,012), et que la règle était fixée avant. À performance égale, la régression logistique donne des explications exactes, des simulations régulières et des probabilités bien calibrées.

**Qu'est-ce que l'AUC, concrètement ?**
La probabilité que le modèle donne un risque plus élevé à un client parti qu'à un client resté, tirés au hasard. 0,5 = hasard, 1 = parfait. Elle ne dépend pas du seuil, et reste pertinente avec des classes déséquilibrées.

**Pourquoi ne pas utiliser l'exactitude ?**
Avec 26,5 % de départs, prédire « personne ne part » donne 73 % d'exactitude sans rien apprendre.

**Comment sont calculés les facteurs ? Est-ce vraiment du SHAP ?**
Oui : pour un modèle linéaire, la valeur SHAP de la variable j vaut wj·(xj − x̄j) (en supposant les variables indépendantes). C'est exact : base + contributions = score du modèle, vérifié par un test.

**La fibre fait-elle partir les clients ?**
Le modèle ne peut pas le dire : il a appris que les clients fibrés partent plus souvent. C'est une corrélation. La cause peut être ailleurs (concurrence plus forte, qualité de service).

**Pourquoi avoir retiré la facture mensuelle ? Le prix ne compte pas ?**
Elle est déterminée à 99,9 % par les services souscrits : elle n'apporte aucune information de plus, et sa présence donnait un coefficient trompeur (une facture élevée « protégeait » du départ). Le prix compte peut-être, mais ces données ne permettent pas de séparer son effet de celui des services.

**Qu'est-ce qu'un outil, pour un LLM ? Le LLM exécute-t-il du Python ?**
Non. Le LLM reçoit la description des outils et répond par une demande (nom + arguments en JSON). C'est notre programme qui exécute la fonction et renvoie le résultat avec le rôle `tool`.

**Que se passe-t-il si le LLM se trompe d'argument ?**
L'outil vérifie les arguments et renvoie « Erreur : … » avec les valeurs permises. Le LLM lit l'erreur et peut corriger son appel. Le programme ne plante jamais.

**Pourquoi `temperature=0` ?**
Pour que les choix d'outils soient aussi reproductibles que possible ; on ne cherche pas de créativité.

**Pourquoi le portefeuille est-il le jeu de test ?**
Pour que chaque prédiction affichée soit faite sur un client que le modèle n'a jamais vu, comme en situation réelle, et pour pouvoir montrer ce qui s'est réellement passé.

**L'agent pourrait-il envoyer une offre au client ?**
Techniquement oui, avec un outil d'action. Il faudrait alors une **confirmation humaine** dans le programme (TP7, section 8.2). On a volontairement gardé des outils en lecture seule (moindre privilège).

**Combien coûte une question ?**
Avec Mistral, quelques centaines à quelques milliers de tokens par question (les descriptions des 5 outils sont envoyées à chaque appel, et une question demande souvent 2 ou 3 appels). Avec Ollama, rien, mais c'est plus lent.

**Votre agent ne choisit le bon outil que 6 fois sur 10 : est-il utilisable ?**
Sur le scénario du sujet, oui (12 tours sur 12 justes). Sur des questions variées, le petit modèle local (3 milliards de paramètres) se trompe souvent, surtout par excès de prudence (il demande une précision) dans les réponses relues. Le panneau des appels d'outil rend chaque erreur visible. Avec un modèle plus gros, comme celui de l'API Mistral, il faudrait refaire la mesure.

**Le LLM ne pourrait-il pas estimer le risque tout seul ?**
On l'a mesuré (expérience C) : AUC 0,69 contre 0,85, et des probabilités pires que le taux moyen (il annonce 8 % de risque en moyenne pour 22 % de départs réels). Le chiffre doit venir du modèle.

**Que feriez-vous avec plus de temps ?**
Un vrai test A/B pour mesurer l'effet causal d'une offre ; un seuil d'appel choisi selon les coûts ; un jeu de questions d'évaluation plus grand, et un second jeu jamais vu ; la comparaison de plusieurs LLM (3B local, 8B Mistral) ; un outil d'action (proposer une offre) avec confirmation humaine ; un modèle de survie pour prédire **quand** le client partira.

---

## 16. Lexique

| Terme | Définition |
|---|---|
| **Agent** | Programme qui fait tourner un LLM en boucle avec des outils, jusqu'à ce qu'il puisse répondre. |
| **AUC** | Aire sous la courbe ROC : probabilité qu'un client parti reçoive un risque plus élevé qu'un client resté. |
| **Calibration** | Accord entre les probabilités prédites et les fréquences réelles. |
| **Colinéarité** | Variables qui portent la même information ; le modèle répartit leur effet de façon arbitraire. |
| **Contribution (valeur SHAP)** | Part d'une variable dans l'écart entre la prédiction d'un client et celle d'un client moyen. |
| **Corrélation / causalité** | Deux choses qui vont ensemble ne sont pas forcément cause et effet. |
| **`enum`** | Liste fermée de valeurs permises dans un JSON Schema. |
| **Fonction interface** | Fonction qui adapte un outil au LLM : unités et langue de l'utilisateur, conversion, vérification. |
| **JSON Schema** | Format standard de description d'une donnée JSON, utilisé pour décrire les paramètres d'un outil. |
| **Logit** | Score du modèle avant la sigmoïde : log(p / (1 − p)). |
| **Moindre privilège** | Ne donner à l'agent que les outils strictement nécessaires, en lecture seule par défaut. |
| **Rôle `tool`** | Message qui porte le résultat d'un outil, relié à la demande par `tool_call_id`. |
| **Score de Brier** | Erreur quadratique moyenne entre la probabilité prédite et la réalité (0 ou 1). |
| **Sortie structurée** | Réponse d'un LLM contrainte à un schéma JSON (Pydantic, TP6). |
| **Validation croisée** | Découper l'entraînement en k plis, entraîner sur k − 1 et évaluer sur le dernier, k fois. |
