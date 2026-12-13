# Comprendre (et présenter) l'assistant anti-départ

Ce document explique **chaque choix** du projet, avec les chiffres obtenus, et prépare l'exposé : plan, démonstration, questions probables et réponses.

- Le [README](README.md) donne la version courte : installation, lancement, rôle de chaque fichier.
- Le [GUIDE](GUIDE.md) fait parcourir le code script par script (de `00_` à `12_`), avec ce que chaque script doit afficher.
- Ce document-ci explique **pourquoi**, et prépare la soutenance.

Tous les chiffres du modèle ci-dessous sont ceux des scripts `1_ia_predictive/01` à `07` (jeu de test de 1 409 clients, `random_state=42`). Ceux du LLM dépendent du modèle de langage et du jour : relance les scripts `2_ia_generative/` avant l'exposé.

---

## Sommaire

0. [Le projet en une minute](#0-le-projet-en-une-minute)
1. [L'architecture](#1-larchitecture)
2. [Les données](#2-les-données)
3. [Le découpage entraînement / test, et le portefeuille](#3-le-découpage-entraînement--test-et-le-portefeuille)
4. [Le choix des variables](#4-le-choix-des-variables)
5. [Le modèle : une régression logistique](#5-le-modèle--une-régression-logistique)
6. [Évaluer le modèle](#6-évaluer-le-modèle)
7. [Expliquer une prédiction](#7-expliquer-une-prédiction)
8. [Simuler un changement](#8-simuler-un-changement)
9. [Les outils de l'agent](#9-les-outils-de-lagent)
10. [La boucle de l'agent](#10-la-boucle-de-lagent)
11. [La page web](#11-la-page-web)
12. [Évaluer l'agent](#12-évaluer-lagent)
13. [Les limites](#13-les-limites)
14. [Préparer l'exposé](#14-préparer-lexposé)
15. [Questions probables et réponses](#15-questions-probables-et-réponses)
16. [Lexique](#16-lexique)

---

## 0. Le projet en une minute

**Sujet 7 : assistant anti-départ client.** Un conseiller clientèle d'un opérateur télécom pose des questions en français : « ce client risque-t-il de partir ? pourquoi ? et s'il passait en contrat annuel ? ». Un **agent** (Claude, un LLM qui appelle des outils) lui répond en s'appuyant sur un **classifieur** entraîné sur les données du TP2.

Les deux notions du cours :

| Notion | Rôle dans l'application | Ce qui se passe si on l'enlève |
|---|---|---|
| **Classification** (IA prédictive, TP2-TP3) | prédit la probabilité de départ, explique les facteurs, rejoue la prédiction après un changement | le LLM ne connaît pas nos clients : il refuse de donner un chiffre, ou il en invente un (script `08_llm_seul.py`) |
| **Tool use** (IA générative, TP7) | comprend la question, choisit l'outil, remplit les arguments, rédige la réponse | le conseiller doit manipuler le modèle lui-même (identifiants, variables en anglais, one-hot…) |

C'est le schéma « **le modèle devient un outil du LLM** » décrit dans le sujet. Chacun fait ce qu'il sait faire : le LLM comprend et rédige, le modèle calcule.

---

## 1. L'architecture

```
 Conseiller ──« Et s'il passait en contrat annuel ? »──▶ ┌──────────────────────────────┐
                                                         │ 2_ia_generative/11_app.py    │
                                                         │ (Streamlit) : client + chat  │
                                                         └──────────────┬───────────────┘
                                                                        │
                                          ┌─────────────────────────────▼──────────────────────────┐
                                          │ assistant/agent.py : la boucle de l'agent (TP7)          │
                                          │ 1. envoie consigne + conversation + outils à Claude      │
                                          │ 2. Claude DEMANDE simuler_changement(...) (bloc tool_use) │
                                          │ 3. le programme EXÉCUTE l'outil                          │
                                          │ 4. renvoie le résultat (bloc tool_result) à Claude       │
                                          │ 5. Claude rédige la réponse                              │
                                          └───────┬──────────────────────────────────┬─────────────┘
                                                  │ API Anthropic (assistant/llm.py) │ appel Python
                                        ┌─────────▼─────────┐        ┌───────────────▼────────────────┐
                                        │ Claude Opus 5.5   │        │ assistant/outils/ : 3 fonctions │
                                        │ (clé dans .env)   │        │ en lecture seule + descriptions │
                                        └───────────────────┘        └───────────────┬────────────────┘
                                                                                     │ predict_proba
                                                                     ┌───────────────▼────────────────┐
                                                                     │ modele/modele.joblib            │
                                                                     │ (03_entrainer_modele.py)        │
                                                                     └─────────────────────────────────┘
```

| Dossier | Rôle |
|---|---|
| `0_installation/` | `00` : vérifier que la connexion à Claude marche |
| `1_ia_predictive/` | `01` à `04` : explorer, préparer, entraîner, évaluer le modèle ; `05` à `07` : montrer les trois outils, sans LLM |
| `2_ia_generative/` | `08` : le LLM seul ; `09` : un appel d'outil à la main ; `10` : l'agent en console ; `11` : la page web ; `12` : évaluer l'agent |
| `assistant/` | le code réutilisé : `chemins.py`, `llm.py`, `agent.py`, `outils/` (chargement, prédire, expliquer, simuler, descriptions) |

**Principe important** (consigne du projet) : le modèle est entraîné **une fois** par `03_entrainer_modele.py`, enregistré avec `joblib.dump`, puis seulement **chargé** par les outils (`assistant/outils/chargement.py`). L'application ne réentraîne jamais rien.

---

## 2. Les données

**Telco Customer Churn** (IBM, licence Apache 2.0), le jeu du TP2 : **7 043 clients** d'un opérateur télécom américain, avec leur contrat, leur ancienneté, les services souscrits, leur moyen de paiement, leur facture, et la cible `Churn` : le client est-il parti dans le dernier mois ?

Ce qu'il faut savoir, et dire (script `01_explorer_donnees.py`) :

- **Les classes sont déséquilibrées** : 26,5 % de départs. Un modèle qui prédit « personne ne part » a 73,5 % d'exactitude sans rien apprendre. C'est pourquoi on évalue avec l'**AUC**, la **précision** et le **rappel**, pas l'exactitude.
- **Le contrat est très discriminant** : 43 % de départs au mois, 11 % sur un an, 3 % sur deux ans. C'est le levier de la question du sujet (« et s'il passait en contrat annuel ? »).
- **D'autres tendances se voient sans IA** : 42 % de départs chez les clients en fibre (19 % en DSL), 45 % chez ceux qui paient par chèque électronique (15 à 19 % pour les autres moyens), 53 % chez les clients arrivés depuis 6 mois ou moins (10 % au-delà de 4 ans).

---

## 3. Le découpage entraînement / test, et le portefeuille

80 % pour l'entraînement (5 634 clients), 20 % pour le test (1 409 clients), **stratifié** (26,5 % de départs dans les deux jeux), `random_state=42` comme au TP2. C'est `02_preparer_donnees.py`, qui écrit `data/train.csv` et `data/test.csv`.

**Choix du projet** : le jeu de test sert aussi de **portefeuille clients** de l'assistant. Les outils et la page web ne travaillent que sur ces 1 409 clients, que le modèle n'a **jamais vus** pendant l'entraînement. Deux avantages :

1. les prédictions sont honnêtes : elles ont la même qualité que sur de vrais nouveaux clients (une prédiction sur un client d'entraînement serait trop optimiste) ;
2. on connaît la réalité pour ces clients : `05_predire.py` l'affiche à côté de la prédiction (« réalité : 1 » = parti), alors que le modèle et l'agent n'y ont pas accès.

---

## 4. Le choix des variables

Le jeu contient 19 variables. Le modèle n'en regarde que **8** :

| Variable | Pourquoi la garder |
|---|---|
| `tenure` (ancienneté, en mois) | le facteur le plus fort : les clients récents partent beaucoup plus |
| `SeniorCitizen` | caractéristique du client, faible effet |
| `Contract` | le levier principal du conseiller |
| `InternetService` | la fibre est associée à beaucoup plus de départs |
| `PaymentMethod` | le chèque électronique est associé à beaucoup plus de départs ; levier simulable |
| `OnlineSecurity`, `TechSupport` | options qui « retiennent » ; leviers simulables |
| `PaperlessBilling` | levier simulable |

Ce sont les variables les plus parlantes au TP2, et la plupart sont des **leviers** que le conseiller peut proposer (contrat, paiement, options). Les autres variables ont été écartées pour garder un modèle simple à lire et à expliquer.

Ce qu'il faut savoir dire :

- **Retirer des variables coûte très peu** : avec 8 variables, l'AUC sur le test est de **0,837**. Une version précédente du projet, à 16 variables, obtenait 0,840 sur le même jeu de test. La différence est négligeable. Ce choix n'est pas le résultat d'une expérience refaite dans les scripts actuels : c'est un ordre de grandeur, à présenter comme tel.
- **`gender` est écarté** : un modèle qui traiterait les clients différemment selon leur sexe pose un problème d'**équité** (TP3, section 8.2).
- **La facture (`MonthlyCharges`, `TotalCharges`) est écartée** : `TotalCharges` vaut à peu près ancienneté × facture mensuelle, et la facture mensuelle est presque entièrement déterminée par les services souscrits (dans la version précédente, une régression linéaire la prédisait à partir des services avec un R² de 0,999). Ces variables sont donc **redondantes**. Pire, au TP2, la facture recevait un coefficient **négatif** (une facture élevée « protégerait » du départ), compensé par les coefficients de la fibre et du streaming : c'est la **colinéarité**. Un agent qui explique ses prédictions dirait alors des absurdités.
- **Conséquence** : une **remise** (mêmes services, prix plus bas) ne peut pas être simulée. Le modèle ne connaît pas le prix.

---

## 5. Le modèle : une régression logistique

`03_entrainer_modele.py` construit un **Pipeline** scikit-learn :

1. **la préparation** (`ColumnTransformer`) : les 2 variables numériques sont **standardisées** (`StandardScaler`), les 6 catégorielles passent en **one-hot** (`OneHotEncoder`). Les 8 variables deviennent **20 colonnes** ;
2. **la régression logistique**, avec `C = 0,1`.

Le script affiche d'abord le **modèle bête** (`DummyClassifier`, qui répond toujours « reste ») : 73,5 % de bonnes réponses, et pourtant il ne repère aucun départ. C'est le point de comparaison.

**Pourquoi une régression logistique ?**

1. **Les explications sont exactes** (section 7) : la prédiction se décompose exactement en contributions des variables.
2. **Les simulations sont régulières** : dans un modèle linéaire, passer au contrat annuel fait **toujours** baisser le risque, pour tous les clients. Un modèle à arbres peut donner des effets irréguliers d'un client à l'autre, déroutants pour un conseiller.
3. **Les probabilités sont bien calibrées** (section 6) : l'agent annonce des pourcentages, ils doivent avoir un sens.
4. **Les poids se lisent directement** : `Contract_Month-to-month` = +0,62, `InternetService_Fiber optic` = +0,58, `PaymentMethod_Electronic check` = +0,32 poussent vers le départ ; `tenure` = −0,68 et `Contract_Two year` = −0,57 retiennent. On retrouve ce qu'on voyait à l'œil nu à l'étape 1, mais **appris** par le modèle.

**Et XGBoost (TP3) ?** Les scripts actuels ne le testent pas. Dans la version précédente du projet, la comparaison en validation croisée donnait 0,850 pour XGBoost contre 0,845 pour la régression logistique, un écart plus petit que l'écart-type entre plis (0,012) : pas de différence significative. Sur ces données, la relation entre les variables et le départ est presque **additive**, et un modèle linéaire suffit.

`C = 0,1` signifie une régularisation **plus forte** que par défaut (`C = 1`) : les poids sont un peu tirés vers 0, ce qui stabilise le modèle.

---

## 6. Évaluer le modèle

`04_evaluer_modele.py`, sur le jeu de test, **une seule fois** (sinon, on choisirait le modèle sur le test, et son score serait trop optimiste).

| Métrique (jeu de test, 1 409 clients) | Valeur | Ce qu'elle veut dire |
|---|---|---|
| **AUC** | **0,837** | si l'on tire un client parti et un client resté, le modèle donne un risque plus élevé au premier dans 84 % des cas |
| Précision (seuil 0,5) | 0,63 | parmi les clients annoncés « partants », 63 % partent vraiment |
| Rappel (seuil 0,5) | 0,53 | le modèle repère 53 % des clients qui partent |
| Exactitude | 0,79 | à comparer aux 0,735 du modèle bête |
| **Score de Brier** | **0,140** (baseline 0,195) | erreur quadratique moyenne entre probabilité et réalité (0 = parfait) ; la baseline donne à tous le taux moyen |

Le script compare ces mesures au modèle bête, sur les mêmes clients du test : c'est l'**expérience** de la partie classification.

### Pourquoi l'agent ne répond pas « oui » ou « non »

Avec un seuil de 0,5, le modèle rate presque un départ sur deux. Mais le seuil n'est pas une propriété du modèle : c'est une **décision métier**. `04_evaluer_modele.py` le montre : à 20 %, on appelle 683 clients et on repère 85 % des départs ; à 70 %, on n'en appelle que 96 mais on ne repère que 19 % des départs. Le bonus du TP2 montrait qu'avec une offre à 50 $ et un client perdu à 500 $, le meilleur seuil est bas. L'agent donne donc une **probabilité** et un **niveau**, et laisse au conseiller la décision d'appeler.

### La calibration

L'agent dit « ce client a 79 % de risque de partir ». Cette phrase n'a de sens que si, parmi les clients à qui le modèle donne environ 79 %, environ 79 % partent vraiment. C'est la **calibration**. `04_evaluer_modele.py` range les clients par tranche de probabilité : dans la tranche 0,2-0,4, le modèle annonce 29 % en moyenne et 29 % partent vraiment ; dans la tranche 0,6-0,8, 70 % annoncés et 70 % réels. La régression logistique est bien calibrée parce qu'elle est entraînée en minimisant la *log loss*, qui pénalise directement les probabilités fausses.

### Les niveaux de risque

`predire_risque` traduit la probabilité en trois niveaux :

| Niveau | Probabilité | Part des clients du test | Taux de départ réel |
|---|---|---|---|
| faible | < 20 % | 52 % | 8 % |
| modéré | 20 à 50 % | 26 % | 33 % |
| élevé | ≥ 50 % | 22 % | 63 % |

Les seuils (20 % et 50 %) sont choisis pour être lisibles ; le tableau vérifie qu'ils séparent bien les clients. Ce tableau n'est pas affiché par les scripts : il est calculé pour ce document.

---

## 7. Expliquer une prédiction

Pour répondre à « **pourquoi** ? », l'outil `expliquer_risque` (`assistant/outils/expliquer.py`) décompose la prédiction en **contributions** des variables : ce sont les **valeurs SHAP** du TP3, calculées de façon exacte pour un modèle linéaire.

### Le principe

La régression logistique calcule un **score** (le *logit*), puis le transforme en probabilité avec la sigmoïde :

```
score = b + w1·x1 + w2·x2 + … + wn·xn          probabilité = 1 / (1 + e^(−score))
```

On réécrit ce score par rapport à un **client moyen** (x̄ = moyenne de chaque colonne préparée, sur les clients d'entraînement) :

```
score = [b + Σ wj·x̄j]  +  Σ wj·(xj − x̄j)
         valeur de base     contribution de la colonne j
```

- la **valeur de base** est le score du client moyen (risque de **17,1 %**) ;
- la **contribution** d'une colonne est l'écart qu'elle crée par rapport à ce client moyen : positive, elle augmente le risque ; négative, elle le diminue ;
- une variable catégorielle comme le contrat occupe trois colonnes après le one-hot (`Contract_Month-to-month`, `Contract_One year`, `Contract_Two year`) : on **additionne** leurs contributions (fonction `variable_d_origine`).

La décomposition est **exacte** : base + somme des contributions redonne le score du modèle. On le voit en lançant `05_predire.py` puis `06_expliquer.py` : le premier interroge le modèle, le second recalcule le risque à partir des contributions, et les deux donnent **79,3 %** pour le client 6230-BSUXY.

### Traduire en points de pourcentage

Une contribution de +0,7 en logit ne parle à personne. L'outil la traduit : « si ce facteur était celui d'un client moyen, le risque serait plus bas de X points ».

**Exemple, client 6230-BSUXY** (le plus risqué du portefeuille, 79,3 %, et qui est réellement parti) :

| Facteur | Valeur | Effet |
|---|---|---|
| Ancienneté | 1 mois | +17,8 points |
| Accès internet | fibre | +9,3 points |
| Type de contrat | mensuel (sans engagement) | +7,9 points |
| Moyen de paiement | chèque électronique | +5,1 points |
| Option sécurité en ligne | non | +4,5 points |

On retrouve le portrait du TP2 : un client récent, sans engagement, en fibre, qui paie par chèque électronique.

⚠️ Les effets en points **ne s'additionnent pas** (la sigmoïde n'est pas linéaire) : seules les contributions en logit s'additionnent exactement. L'outil le rappelle dans son champ `a_savoir`.

⚠️ **Une contribution explique le modèle, pas la réalité** : la fibre « augmente le risque » parce que, dans les données, les clients fibrés partent plus. Cela ne prouve pas que la fibre les fait partir (peut-être sont-ils plus sollicités par la concurrence, ou le service était-il de mauvaise qualité).

**Pourquoi des libellés en français ?** Dans une première version, l'outil renvoyait `tenure = 1`, et le LLM a écrit « 1 **an** d'ancienneté » au lieu de 1 mois. L'outil renvoie maintenant « ancienneté (en mois) » et des valeurs traduites (`LIBELLES`, `TRADUCTIONS`). C'est la règle du TP7 : **tout ce que lit un LLM doit être clair et avoir ses unités**.

---

## 8. Simuler un changement

L'outil `simuler_changement` (`assistant/outils/simuler.py`) répond aux « et si… ? » : il copie le profil du client, modifie une ou plusieurs caractéristiques, et redemande une prédiction au **même** modèle.

**Exemple, client 6230-BSUXY** (`07_simuler.py`) :

| Scénario | Risque | Variation |
|---|---|---|
| actuel | 79,3 % | |
| contrat d'un an | 66,3 % | −12,9 points |
| contrat de deux ans | 53,7 % | −25,5 points |
| deux ans + carte bancaire automatique + support technique | 34,5 % | −44,8 points |

Sur l'ensemble du portefeuille, passer les 773 clients au mois en contrat d'un an fait baisser le risque moyen de **42,9 % à 30,1 %**, et le risque baisse pour **100 %** d'entre eux (baisse médiane : 14,2 points). Ces deux chiffres sont calculés pour ce document, pas par les scripts.

**Pourquoi −12,9 points pour ce client, mais −14,2 en médiane ?** Le contrat a toujours le même effet sur le **score** (logit), mais la sigmoïde « s'aplatit » près de 0 et de 100 % : un client à 79 % bouge moins en points qu'un client à 45 %. Bonne question à poser à la classe.

### Les garde-fous (vérifiés dans le code, pas par le LLM)

| Situation | Réaction de l'outil |
|---|---|
| client inconnu | erreur « client inconnu » |
| variable qui n'est pas un levier (ancienneté, senior, internet…) | refus, avec la liste des leviers : `Contract`, `PaymentMethod`, `OnlineSecurity`, `TechSupport`, `PaperlessBilling` |
| valeur non permise (« annuel » au lieu de « One year ») | erreur, avec la liste des valeurs permises |
| option sécurité ou support technique pour un client sans internet | refus : profil impossible |
| remise sur la facture | refus : la facture n'est pas un levier (le modèle ne connaît pas le prix) |

C'est la règle « des arguments vérifiés » du TP7 : les arguments sont écrits par le LLM, donc potentiellement faux. En pratique, l'`enum` de la description (section 9) évite la plupart de ces erreurs avant même l'appel.

### La limite essentielle : corrélation, pas causalité

La simulation dit ce que le modèle prédit **pour un client qui aurait ce contrat**. Elle ne dit pas ce qui se passerait si l'on **convainquait** ce client de le signer. Les clients en contrat annuel ont **choisi** de s'engager : ils étaient peut-être déjà plus fidèles. Le modèle a appris une **corrélation**, pas un effet **causal**. Pour mesurer le vrai effet d'une offre, il faudrait une expérience (un test A/B : proposer l'offre à un groupe tiré au hasard et comparer à un groupe témoin). L'outil renvoie un avertissement (`attention`), et la consigne de l'agent lui demande de le rappeler après chaque simulation.

---

## 9. Les outils de l'agent

Trois outils, tous en **lecture seule** (aucun ne modifie de données ni ne contacte un client) :

| Outil | Question type | Ce qu'il renvoie |
|---|---|---|
| `predire_risque` | « risque-t-il de partir ? » | probabilité (en %) et niveau (faible, modéré, élevé) |
| `expliquer_risque` | « pourquoi ? » | risque du client et d'un client moyen, les 5 facteurs principaux, leur sens et leur effet en points |
| `simuler_changement` | « et s'il passait en contrat annuel ? » | risque avant / après, variation en points, avertissement |

Ils partagent `assistant/outils/chargement.py`, qui charge **une seule fois** le modèle et les clients du test.

### La description, c'est un prompt

Le LLM ne voit jamais le modèle ni le code. Il choisit ses outils en lisant leurs **descriptions** (JSON Schema, `assistant/outils/descriptions.py`), envoyées à chaque appel : un nom, une phrase qui dit **quand** s'en servir, et les paramètres attendus. Pour `simuler_changement`, les leviers et leurs **valeurs permises** sont donnés avec des `enum` :

```json
"Contract": {"type": "string", "enum": ["Month-to-month", "One year", "Two year"],
             "description": "contrat : au mois, un an (= contrat annuel), deux ans"}
```

L'`enum` contraint le LLM aux seules valeurs que l'outil sait traiter : c'est lui qui traduit « contrat annuel » en `"One year"`. La phrase de description fait le lien entre le français du conseiller et les valeurs anglaises du jeu de données.

`descriptions.py` contient aussi `FONCTIONS`, un dictionnaire qui relie le **nom** demandé par le LLM à la **vraie fonction Python**. Il n'est jamais envoyé au LLM : il sert à notre programme.

### Pourquoi des outils « en lecture seule »

C'est le **moindre privilège** du TP7 (section 8.2). Si l'agent était détourné (injection de prompt), le pire résultat serait une mauvaise réponse, jamais une action. Un outil qui **agirait** (envoyer une offre au client, modifier son contrat) devrait passer par une **confirmation humaine**, demandée par le programme et non par le modèle. Les données lues par les outils sont des nombres et des catégories, pas du texte libre : le risque d'injection indirecte est faible ici.

---

## 10. La boucle de l'agent

`09_un_outil_a_la_main.py` montre **un** appel d'outil, message par message. `assistant/agent.py` (fonction `repondre`) automatise la même chose pour n'importe quelle question :

```python
for _ in range(max_etapes):
    reponse = client.beta.messages.create(..., system=consigne, tools=OUTILS, messages=conversation)
    conversation.append({"role": "assistant", "content": reponse.content})   # la demande rejoint l'historique
    appels = [bloc for bloc in reponse.content if bloc.type == "tool_use"]
    if not appels:                                   # plus de demande : c'est la réponse
        return texte(reponse), journal
    resultats = [{"type": "tool_result", "tool_use_id": appel.id, "content": executer(appel)}
                 for appel in appels]                # on exécute CHAQUE outil demandé
    conversation.append({"role": "user", "content": resultats})
```

Ce qu'il faut savoir expliquer :

- **Le modèle n'exécute rien.** Claude répond par un **bloc `tool_use`** : une demande structurée (nom de l'outil + arguments). Son `stop_reason` vaut alors `tool_use`. C'est le programme qui exécute la fonction, puis renvoie le résultat dans un **bloc `tool_result`**, relié à la demande par **`tool_use_id`**, à l'intérieur d'un message `user`.
- **Plusieurs outils par tour** : pour une question composée, Claude peut demander plusieurs outils d'un coup ; la boucle les exécute tous et renvoie tous les résultats dans **un seul** message avant de le rappeler.
- **La mémoire** : le LLM n'a pas de mémoire (`08_llm_seul.py` le montre). La liste `conversation` garde questions, demandes d'outils et résultats, et elle est renvoyée à chaque appel. C'est pour cela que « Pourquoi ? », seul, fonctionne.
- **Le client ouvert** : la question est précédée de « (Fiche ouverte : client 6230-BSUXY. « Ce client » = lui.) ». Pourquoi pas dans la consigne (`system=`) ? Parce qu'il change quand le conseiller change de fiche : l'API refuse alors la requête (erreur 400), les blocs de réflexion déjà reçus étant liés à la consigne d'origine. La règle : on **ajoute** à la conversation, on ne modifie jamais ce qui est passé.
- **Les garde-fous** : une limite d'étapes (`max_etapes=5`) contre les boucles infinies ; `executer` renvoie « Erreur : … » au modèle au lieu de planter (il peut corriger son appel ou l'expliquer) ; un refus du modèle (`stop_reason == "refusal"`) est signalé au lieu de planter ; les arguments sont vérifiés dans les outils (section 8).
- **Les réglages** (`assistant/llm.py`) : `effort: "low"` (Claude réfléchit peu avant de répondre, ce qui suffit pour choisir un outil) ; `fallbacks` (si le modèle refuse une demande par sécurité, l'API la relance sur un autre modèle Claude) ; **pas de `temperature`**, que Claude Opus 5.5 n'accepte plus. Le texte varie donc d'une fois à l'autre ; les **chiffres** non, puisqu'ils viennent des outils.
- **La consigne** fixe les règles : « tout chiffre sur un client doit venir d'un outil », quel outil pour quelle question, réponses courtes en français, rappeler après une simulation que c'est une prédiction et pas une garantie.
- **La clé d'API** est lue dans le fichier `.env`, exclu du dépôt par `.gitignore` (exigence du sujet). Elle n'apparaît jamais dans le code.

---

## 11. La page web

`streamlit run 2_ia_generative/11_app.py`, puis http://localhost:8501.

- **Dans la barre latérale** : le choix du client ouvert (6230-BSUXY par défaut) et son risque, calculé **directement par le modèle, sans LLM** (`predire_risque`). On **observe** la classification, et on peut vérifier que l'agent dit la même chose que le modèle.
- **Au centre, la discussion** avec l'agent. Sous chaque réponse, un encadré **« 🔧 outil appelé »** montre chaque outil demandé, ses arguments et son résultat : on **observe** le tool use. Le sujet l'exige (« on peut utiliser et observer les deux notions »).
- **Un bouton « Nouvelle conversation »** vide la mémoire.

Streamlit relance tout le fichier à chaque clic : la conversation est rangée dans `st.session_state` pour ne pas être perdue. La page ne fait qu'une quarantaine de lignes, car elle réutilise `repondre` (l'agent) et `predire_risque` (le modèle).

---

## 12. Évaluer l'agent

Un assistant à outils peut se tromper à trois endroits (TP7, section 7) : le **choix de l'outil**, les **arguments**, la **lecture du résultat**. Le projet mesure le premier, et montre les deux autres sur des exemples.

### Le LLM seul (`08_llm_seul.py`)

Trois constats, à montrer avant l'agent :

1. **Il sait parler** : il explique en une phrase pourquoi un client résilie en général.
2. **Il ne connaît pas nos clients** : interrogé sur 6230-BSUXY, Claude Opus refuse de donner une probabilité fiable et cite seulement la moyenne du jeu *Telco* (environ 26,5 %), alors que notre modèle dit **79 %**. Un LLM plus petit (`ministral-3:3b`, essayé dans une version précédente) **inventait** un chiffre : c'est une **hallucination**. Dans les deux cas, le LLM seul ne peut pas faire le travail.
3. **Il n'a pas de mémoire** : deux appels séparés ne se souviennent pas l'un de l'autre ; il faut lui renvoyer toute la conversation.

### Le choix de l'outil (`12_evaluer_agent.py`)

On évalue l'agent **comme un classifieur** : 10 questions écrites à la main, chacune avec l'outil attendu, et on compte les bons choix au premier appel. Les questions couvrent les trois outils et trois questions qui n'en demandent **aucun** (« Bonjour ! », une question de culture générale, un SMS à rédiger) : un bon agent n'appelle pas d'outil pour dire bonjour.

Le script compare deux versions : avec la consigne et les descriptions, Claude Opus 5.5 obtient **10 / 10** ; sans elles (il ne voit que les noms des outils), **8 / 10** : deux questions « pourquoi » et « et si » finissent sur `predire_risque`. C'est l'**expérience** de la partie tool use : la description d'un outil est un prompt. **Relance le script avant l'exposé** : le résultat dépend du modèle et du jour, et avec 10 questions, une erreur coûte 10 points.

### Les arguments et la lecture du résultat

Ils ne sont pas mesurés automatiquement, mais on les voit dans l'encadré « outil appelé » de la page web et dans `10_agent.py --demo` :

- pour « Et s'il passait en contrat annuel ? », l'agent doit demander `simuler_changement` avec `{"Contract": "One year"}` : il a traduit « contrat annuel » grâce à l'`enum` ;
- la réponse doit reprendre **les chiffres de l'outil** (79,3 %, puis 66,3 %, soit −12,9 points) et rappeler que c'est une prédiction, pas une garantie.

**La leçon d'une version précédente** : un outil renvoyait un champ « risque sans ce facteur », que le LLM présentait comme « le risque en passant à un contrat annuel ». C'était faux : c'est le risque si le facteur était celui d'un client moyen, pas une simulation. À retenir : **le LLM lit le nom d'un champ comme un prompt**.

---

## 13. Les limites

À dire honnêtement pendant l'exposé :

1. **Corrélation n'est pas causalité.** Les explications et les simulations décrivent ce que le modèle a appris, pas l'effet réel d'une action. Seule une expérience (test A/B) mesurerait l'effet d'une offre.
2. **Le rappel est moyen** : au seuil de 0,5, le modèle ne repère que 53 % des départs. Les clients qui partent pour des raisons absentes des données (déménagement, offre concurrente, incident de service) restent invisibles.
3. **Le modèle est volontairement simple** : 8 variables sur 19, une régression logistique sans comparaison avec d'autres modèles dans les scripts actuels. Les comparaisons citées (16 variables, XGBoost) viennent d'une version précédente.
4. **Les données sont limitées** : un seul opérateur américain, des données anciennes et sans date, pas d'historique (pas d'évolution de la consommation, pas d'appels au service client). Le modèle ne vaut que pour des clients qui ressemblent à ceux-là.
5. **Peu de leviers simulables** : contrat, paiement, deux options et la facture électronique. Les remises ne peuvent pas être simulées : le modèle ne connaît pas le prix.
6. **L'évaluation de l'agent est petite** : 10 questions, et seulement le choix de l'outil. Les arguments et la fidélité des réponses se vérifient à la main.
7. **Le LLM reste imparfait** : il peut ajouter des interprétations que l'outil n'a pas données. Les **chiffres** viennent des outils, les **phrases** du LLM : il faut relire, et l'encadré « outil appelé » permet de vérifier.
8. **Confidentialité** : les résultats des outils (profil d'un client) partent chez Anthropic. Avec des données réelles, il faudrait un fournisseur sous contrat ou un LLM local.
9. **Le coût** : chaque appel est facturé, les descriptions des 3 outils sont envoyées à **chaque** appel, et une question en demande souvent deux (une demande d'outil, puis la rédaction).

---

## 14. Préparer l'exposé

15 minutes de cours inversé, puis 5 minutes de questions. La répartition de la parole est **tirée au sort** : chacun doit savoir présenter les deux notions.

### Plan proposé (15 minutes)

| Temps | Contenu | Support |
|---|---|---|
| 0:00 – 2:00 | **Le problème** : un client qui part coûte cher, le conseiller veut savoir qui appeler et quoi lui proposer. Démonstration immédiate : la question du sujet en une phrase. | page web |
| 2:00 – 7:00 | **Notion 1, la classification** : intuition (apprendre à partir de clients passés), déséquilibre et choix de l'AUC, la préparation (one-hot, standardisation), les poids, la calibration, les contributions (la formule de la section 7), la simulation. | scripts `01` à `07` |
| 7:00 – 11:00 | **Notion 2, le tool use** : le LLM seul (`08`), puis « le modèle demande, le programme exécute » message par message (`09`), la description d'un outil (montrer l'`enum`), la boucle, `tool_use` / `tool_result`, la mémoire. Démonstration en ouvrant les encadrés « outil appelé ». | scripts `08` à `11`, `descriptions.py` |
| 11:00 – 13:30 | **Évaluer l'agent** : 10 questions, dont 3 sans outil (`12`) ; puis la vérification à la main des arguments et des chiffres dans une conversation. | script `12`, page web |
| 13:30 – 15:00 | **Limites honnêtes** : corrélation et causalité, rappel, données, petite évaluation. Ce qu'on ferait autrement. | |

### Le scénario de démonstration

1. Ouvrir la page web : le client **6230-BSUXY** (le plus risqué du portefeuille) est ouvert, avec **79 %** calculé par le modèle, **sans LLM**.
2. Poser : « Ce client risque-t-il de partir ? », puis « Pourquoi ? », puis « Et s'il passait en contrat annuel ? ». Ouvrir les encadrés **« outil appelé »** : montrer les demandes et les résultats, et que « Pourquoi ? » marche grâce à la mémoire.
3. Enchaîner : « Et en contrat de deux ans avec prélèvement automatique ? » (l'agent doit choisir un des deux moyens de paiement automatiques).
4. Poser : « Et si on lui faisait une remise de 20 % ? » : la remise n'est pas un levier, l'agent doit expliquer qu'il ne peut pas la simuler.
5. Révéler la réalité : ce client **est parti** (`05_predire.py` l'affiche).

Prévoir un **plan B** : une capture vidéo de la démonstration, et les scripts `05` à `07`, qui marchent **sans connexion ni clé**. La page web et l'agent dépendent de l'API Anthropic : si le réseau tombe, la discussion ne marche plus.

### Faire participer la classe

Le sujet demande un **cours**, pas une démonstration. Quelques questions à poser à la classe :

- « Un modèle qui prédit que **personne** ne part a 73,5 % d'exactitude. Est-ce un bon modèle ? » (introduit l'AUC et le rappel)
- « À votre avis, un LLM qui lit la question sait-il dire si **ce** client va partir ? » (avant de montrer `08_llm_seul.py`)
- « Pourquoi ne pas remplacer "Month-to-month" par 1, "One year" par 2, "Two year" par 3 ? » (le one-hot)
- « Le contrat annuel fait baisser le risque de ce client de 13 points. Peut-on en conclure que lui proposer un contrat annuel le retiendra ? » (corrélation et causalité)
- « Pourquoi le même changement de contrat fait-il −12,9 points pour ce client et −14,2 en médiane ? » (la sigmoïde)
- « Le LLM a-t-il vu le modèle, les données ou le code Python ? » (non : seulement la description de l'outil et son résultat)
- « Si je retire l'`enum` de la description de l'outil, que va-t-il se passer ? » (le LLM risque d'inventer « annuel »)

---

## 15. Questions probables et réponses

**Pourquoi une régression logistique et pas XGBoost, vu au TP3 ?**
À performance égale (dans une version précédente, l'écart en validation croisée était de 0,005 d'AUC, plus petit que l'écart-type de 0,012), la régression logistique donne des explications exactes, des simulations régulières et des probabilités bien calibrées. C'est ce dont un agent qui **explique** a besoin.

**Pourquoi seulement 8 variables ?**
Pour garder un modèle lisible, centré sur les leviers du conseiller. L'AUC reste de 0,837, contre 0,840 avec 16 variables dans une version précédente : l'écart est négligeable.

**Qu'est-ce que l'AUC, concrètement ?**
La probabilité que le modèle donne un risque plus élevé à un client parti qu'à un client resté, tirés au hasard. 0,5 = hasard, 1 = parfait. Elle ne dépend pas du seuil, et reste pertinente avec des classes déséquilibrées.

**Pourquoi ne pas utiliser l'exactitude ?**
Avec 26,5 % de départs, prédire « personne ne part » donne 73,5 % d'exactitude sans rien apprendre.

**Comment sont calculés les facteurs ? Est-ce vraiment du SHAP ?**
Oui : pour un modèle linéaire, la valeur SHAP de la colonne j vaut wj·(xj − x̄j) (en supposant les variables indépendantes). C'est exact : base + contributions = score du modèle. `05_predire.py` (le modèle) et `06_expliquer.py` (la décomposition) donnent le même 79,3 %.

**La fibre fait-elle partir les clients ?**
Le modèle ne peut pas le dire : il a appris que les clients fibrés partent plus souvent. C'est une corrélation. La cause peut être ailleurs (concurrence plus forte, qualité de service).

**Pourquoi ne pas utiliser la facture mensuelle ? Le prix ne compte pas ?**
Elle est presque entièrement déterminée par les services souscrits : elle n'apporte pas d'information en plus, et au TP2 elle recevait un coefficient trompeur (une facture élevée « protégeait » du départ). Le prix compte peut-être, mais ces données ne permettent pas de séparer son effet de celui des services. Conséquence : on ne peut pas simuler une remise.

**Qu'est-ce qu'un outil, pour un LLM ? Le LLM exécute-t-il du Python ?**
Non. Le LLM reçoit la description des outils et répond par une demande (un bloc `tool_use` : nom + arguments). C'est notre programme qui exécute la fonction et renvoie le résultat dans un bloc `tool_result`.

**Que se passe-t-il si le LLM se trompe d'argument ?**
L'outil vérifie les arguments et renvoie « Erreur : … » avec les valeurs permises. Le LLM lit l'erreur et peut corriger son appel. Le programme ne plante jamais.

**Pourquoi n'avez-vous pas mis `temperature=0` ?**
Claude Opus 5.5 n'accepte plus ce paramètre. Les phrases varient donc d'une fois à l'autre, mais pas les chiffres, qui viennent des outils. Pour l'évaluation, il faut relancer plusieurs fois si l'on veut une mesure stable.

**Pourquoi le portefeuille est-il le jeu de test ?**
Pour que chaque prédiction affichée soit faite sur un client que le modèle n'a jamais vu, comme en situation réelle, et pour pouvoir montrer ce qui s'est réellement passé.

**L'agent pourrait-il envoyer une offre au client ?**
Techniquement oui, avec un outil d'action. Il faudrait alors une **confirmation humaine** dans le programme (TP7, section 8.2). On a volontairement gardé des outils en lecture seule (moindre privilège).

**Combien coûte une question ?**
Chaque appel est facturé par Anthropic. Les descriptions des 3 outils sont envoyées à chaque appel, et une question en demande souvent deux (la demande d'outil, puis la rédaction). Pour tout le parcours des scripts, quelques centimes.

**Votre évaluation sur 10 questions suffit-elle ?**
Non, c'est un ordre de grandeur : une erreur coûte 10 points. Il faudrait plus de questions, un second jeu jamais vu, et mesurer aussi les arguments et la fidélité des chiffres cités.

**Le LLM ne pourrait-il pas estimer le risque tout seul ?**
`08_llm_seul.py` montre que non : il ne connaît pas nos clients. Claude refuse et cite la moyenne du jeu de données ; un plus petit modèle inventait un chiffre. Le chiffre doit venir du modèle.

**Que feriez-vous avec plus de temps ?**
Un vrai test A/B pour mesurer l'effet causal d'une offre ; un seuil d'appel choisi selon les coûts ; comparer de nouveau plusieurs modèles (XGBoost) et plusieurs jeux de variables ; un jeu de questions d'évaluation plus grand, avec les arguments et la fidélité ; mesurer le LLM seul sur des centaines de clients (AUC, Brier) ; un outil qui liste les clients à appeler en priorité ; un outil d'action (proposer une offre) avec confirmation humaine.

---

## 16. Lexique

| Terme | Définition |
|---|---|
| **Agent** | Programme qui fait tourner un LLM en boucle avec des outils, jusqu'à ce qu'il puisse répondre. |
| **AUC** | Aire sous la courbe ROC : probabilité qu'un client parti reçoive un risque plus élevé qu'un client resté. |
| **Bloc `tool_use` / `tool_result`** | La demande d'outil du LLM / le résultat que notre programme lui renvoie, reliés par `tool_use_id`. |
| **Calibration** | Accord entre les probabilités prédites et les fréquences réelles. |
| **Colinéarité** | Variables qui portent la même information ; le modèle répartit leur effet de façon arbitraire. |
| **Contribution (valeur SHAP)** | Part d'une variable dans l'écart entre la prédiction d'un client et celle d'un client moyen. |
| **Corrélation / causalité** | Deux choses qui vont ensemble ne sont pas forcément cause et effet. |
| **`enum`** | Liste fermée de valeurs permises dans un JSON Schema. |
| **Hallucination** | Texte plausible mais faux, inventé par le LLM. |
| **JSON Schema** | Format standard de description d'une donnée JSON, utilisé pour décrire les paramètres d'un outil. |
| **Logit** | Score du modèle avant la sigmoïde : log(p / (1 − p)). |
| **Moindre privilège** | Ne donner à l'agent que les outils strictement nécessaires, en lecture seule par défaut. |
| **One-hot** | Transformer une catégorie en plusieurs colonnes 0/1, une par valeur possible. |
| **Pipeline** | Enchaînement préparation + modèle, enregistré d'un bloc : on lui donne un client brut, il fait tout. |
| **Précision / rappel** | « Quand il dit part, a-t-il raison ? » / « Repère-t-il ceux qui partent ? » |
| **Score de Brier** | Erreur quadratique moyenne entre la probabilité prédite et la réalité (0 ou 1). |
| **Standardisation** | Mettre une variable numérique à l'échelle : moyenne 0, écart-type 1. |
| **`stop_reason`** | Pourquoi le LLM s'est arrêté : `tool_use` (il demande un outil), `end_turn` (il a fini), `refusal` (il refuse). |
