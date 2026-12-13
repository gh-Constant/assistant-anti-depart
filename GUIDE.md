# L'assistant anti-départ, pas à pas

Ce guide parcourt le projet **en 12 petites étapes**. Chaque étape correspond à un fichier court qui fait **une seule chose**, se lance seul et affiche ce qui se passe. Fais-les **dans l'ordre** : chaque étape utilise ce que la précédente a produit.

L'objectif est de **comprendre toute la chaîne**, de la première ligne du CSV jusqu'à la réponse de l'agent dans la page web.

> 🎤 Une fois le parcours fini, [EXPLICATIONS.md](EXPLICATIONS.md) explique pourquoi chaque choix a été fait et prépare l'exposé (plan, démonstration, questions probables).

> 💡 Méthode conseillée pour chaque étape : 1) lis la section du guide, 2) lance le fichier, 3) compare avec « ce que tu dois voir », 4) ouvre le fichier et lis le code, 5) réponds au « teste-toi » sans regarder la réponse.

---

## La chaîne complète, en une image

```
  PARTIE 1 : L'IA PRÉDICTIVE (le modèle)                    PARTIE 2 : L'IA GÉNÉRATIVE (le LLM et ses outils)
  ─────────────────────────────────────                     ────────────────────────────────────────────────

  data/telco_churn.csv                                       étape 8   le LLM seul : il parle bien, mais il ne
        │                                                              connaît pas nos clients et n'a pas de mémoire
  étape 1  regarder les données                                         │
        │                                                    étape 9   UN outil, à la main :
  étape 2  préparer ──► data/train.csv + data/test.csv                 le LLM DEMANDE, notre programme EXÉCUTE
        │                                                               │
  étape 3  entraîner ──► modele/modele.joblib                  étape 10  l'agent : la boucle + 3 outils + la mémoire
        │                                                               │
  étape 4  évaluer (est-il bon ?)                            étape 11  la page web (Streamlit)
        │                                                               │
  étape 5  predire_risque(id)      ┐                         étape 12  mesurer si l'agent choisit le bon outil
  étape 6  expliquer_risque(id)    ├──► assistant/outils/ ─────────────┘
  étape 7  simuler_changement(...) ┘    (les 3 fonctions + leur description pour le LLM)
```

**L'idée de tout le projet en une phrase** : le **modèle** sait calculer un risque mais ne comprend pas le français ; le **LLM** comprend le français mais ne sait pas calculer un risque. On donne donc au LLM le droit de **demander** au programme d'utiliser le modèle.

---

## Avant de commencer

Tout se lance **depuis la racine du projet**, avec l'environnement Python activé :

```bash
source .venv/bin/activate          # Windows : .venv\Scripts\activate
```

**Les fichiers numérotés, de `00_` à `12_`, sont ceux à lancer, dans l'ordre** : un numéro = une étape de ce guide. Ils sont rangés dans trois dossiers numérotés eux aussi, qui suivent les parties du guide :

- `0_installation/` : l'étape 0 ;
- `1_ia_predictive/` : les étapes 1 à 7 (le modèle et ses trois fonctions) ;
- `2_ia_generative/` : les étapes 8 à 12 (le LLM, l'agent, la page web).

Le dossier `assistant/` contient le code **réutilisé** par ces scripts (`chemins.py`, `llm.py`, `agent.py`, `outils/`) : on ne le lance pas, on l'importe. La ligne `-e .` de `requirements.txt` l'installe dans l'environnement Python : c'est ce qui permet à un script de n'importe quel dossier d'écrire `from assistant.outils.predire import predire_risque`.

Le LLM utilisé est **Claude Opus 5.5** (Anthropic), appelé avec la bibliothèque officielle `anthropic`. Le fichier `.env` contient deux lignes : `ANTHROPIC_API_KEY` (ta clé, secrète) et `LLM_MODEL=claude-opus-5-5`. Chaque appel est **facturé** sur ton compte Anthropic (quelques centimes pour tout le parcours).

Le petit fichier **`assistant/llm.py`** est partagé par les étapes 0, 8, 9, 10 et 12. Il crée le `client`, lit le nom du modèle et définit les `REGLAGES` envoyés à chaque appel :

- `max_tokens` : longueur maximale de la réponse ;
- `effort: "low"` : Opus 5.5 réfléchit toujours un peu avant de répondre ; `low` lui demande de réfléchir peu (rapide et suffisant pour choisir un outil) ;
- `fallbacks: "default"` (avec le `betas` qui l'active) : si le modèle refuse une demande par sécurité, l'API la relance automatiquement sur un autre modèle Claude ;
- pas de `temperature` : Opus 5.5 ne l'accepte plus. Le texte varie donc d'une fois à l'autre ; les **chiffres** non, puisqu'ils viennent des outils.

La fonction `texte(reponse)` récupère le texte de la réponse : chez Anthropic, une réponse est une **liste de blocs** (`text`, `tool_use`, `thinking`…), pas une simple chaîne.

---

## Étape 0 — Vérifier que tout est installé

```bash
python 0_installation/00_verifier_connexion.py
```

🎯 **Objectif** : s'assurer que les bibliothèques, les données et le LLM répondent, avant de chercher des erreurs ailleurs.

👀 **Ce que tu dois voir** :

```
claude-opus-5-5 : Bonjour !
```

🧠 **À comprendre** : `load_dotenv()` (dans `assistant/llm.py`) lit le fichier `.env`, et `anthropic.Anthropic()` y trouve tout seul `ANTHROPIC_API_KEY`. La clé est un **secret** : elle n'est jamais écrite dans le code, et `.gitignore` empêche de publier `.env` sur GitHub.

---

## Étape 1 — Regarder les données

```bash
python 1_ia_predictive/01_explorer_donnees.py
```

🎯 **Objectif** : savoir à quoi ressemblent les clients **avant** de faire de l'IA.

👀 **Ce que tu dois voir** (extraits) :

```
(7043, 21)
...
Churn
No     5174
Yes    1869
Name: count, dtype: int64
0.2653698707936959
Contract
Month-to-month    0.427097
One year          0.112695
Two year          0.028319
Name: parti, dtype: float64
InternetService
DSL            0.189591
Fiber optic    0.418928
No             0.074050
Name: parti, dtype: float64
tenure
(-1, 6]     0.529372
(6, 12]     0.358865
(12, 24]    0.287109
(24, 48]    0.203890
(48, 72]    0.095132
Name: parti, dtype: float64
```

🧠 **À comprendre** :

- Une **ligne** = un client, une **colonne** = une information sur lui. La colonne `Churn` (Yes/No) est ce qu'on veut **prédire** : on l'appelle la **cible**.
- Déjà, sans aucune IA, on voit des tendances : les clients **au mois** partent 15 fois plus que ceux en contrat de deux ans, et les clients **récents** partent beaucoup plus.
- Seulement **26,5 %** des clients partent : les classes sont **déséquilibrées**. Retiens-le, ça va compter à l'étape 4.

<details><summary>❓ Teste-toi : pourquoi <code>(df["Churn"] == "Yes").mean()</code> donne-t-il le taux de départ ?</summary>

`df["Churn"] == "Yes"` donne une colonne de True/False. En calcul, True vaut 1 et False vaut 0, donc la moyenne = nombre de True / nombre de clients = la proportion de clients partis.
</details>

---

## Étape 2 — Préparer les données

```bash
python 1_ia_predictive/02_preparer_donnees.py
```

🎯 **Objectif** : choisir les colonnes que le modèle aura le droit de regarder, puis **couper** les clients en deux groupes.

👀 **Ce que tu dois voir** :

```
5634 0.2653532126375577
1409 0.2654364797728886
```

🧠 **À comprendre** :

- **La cible** `churn` devient un nombre : 1 = parti, 0 = resté.
- **8 variables** sont gardées (ancienneté, contrat, internet, paiement…). L'identifiant `customerID` est gardé pour **retrouver** un client, mais le modèle ne le verra jamais : un numéro de client ne dit rien sur son comportement.
- **Entraînement / test** : on cache 20 % des clients au modèle. Il apprend sur les 80 % (`train`), et on le juge sur les 20 % qu'il n'a **jamais vus** (`test`). C'est comme réviser avec des exercices corrigés, puis passer un examen avec des exercices nouveaux : sinon, on mesurerait sa mémoire, pas sa compréhension.
- `stratify` garde **la même proportion de départs** dans les deux groupes (26,5 %), et `random_state=42` donne **le même tirage** à chaque lancement.
- **Astuce du projet** : les clients du test serviront aussi de « vrais clients » à l'assistant (étapes 5 à 11). Comme le modèle ne les a jamais vus, ses prédictions sur eux sont honnêtes.

<details><summary>❓ Teste-toi : que se passerait-il si on évaluait le modèle sur les clients d'entraînement ?</summary>

Le score serait trop beau : le modèle a déjà vu ces clients et leur réponse. On ne saurait pas s'il marche sur de **nouveaux** clients, ce qui est pourtant le seul cas utile.
</details>

---

## Étape 3 — Entraîner le modèle

```bash
python 1_ia_predictive/03_entrainer_modele.py
```

🎯 **Objectif** : apprendre au modèle à reconnaître les clients qui partent, puis l'**enregistrer** dans `modele/modele.joblib`.

👀 **Ce que tu dois voir** (extraits) :

```
modèle bête : 0.7346467873624423
régression logistique : 0.7996095136670217
nombres__tenure                                       -0.683198
categories__Contract_Two year                         -0.572937
categories__InternetService_DSL                       -0.325322
categories__TechSupport_No internet service           -0.257232
categories__OnlineSecurity_No internet service        -0.257232
categories__InternetService_No                        -0.257232
categories__PaperlessBilling_No                       -0.213641
categories__PaymentMethod_Credit card (automatic)     -0.156172
categories__PaymentMethod_Bank transfer (automatic)   -0.116101
categories__OnlineSecurity_Yes                        -0.089051
categories__PaymentMethod_Mailed check                -0.050204
categories__Contract_One year                         -0.044325
categories__TechSupport_Yes                           -0.026139
nombres__SeniorCitizen                                 0.086967
categories__PaperlessBilling_Yes                       0.215022
categories__TechSupport_No                             0.284752
categories__PaymentMethod_Electronic check             0.323856
categories__OnlineSecurity_No                          0.347664
categories__InternetService_Fiber optic                0.583934
categories__Contract_Month-to-month                    0.618642
dtype: float64
```

🧠 **À comprendre** :

1. **Le modèle bête** répond toujours « reste » et a déjà 73,5 % de bonnes réponses, parce que 73,5 % des clients restent. Pourtant il ne sert **à rien** : il ne repère aucun départ. Le « % de bonnes réponses » (l'**exactitude**) est donc trompeur ici.
2. **La préparation** : un modèle ne comprend que des **nombres**.
   - les catégories passent en **one-hot** : `Contract = Month-to-month` devient trois colonnes `Contract_Month-to-month = 1`, `Contract_One year = 0`, `Contract_Two year = 0` ;
   - les nombres sont **standardisés** (mis à la même échelle) : `tenure = 35` devient 0,10, c'est-à-dire « un peu au-dessus de la moyenne ».
   Les 8 variables deviennent ainsi **20 colonnes**.
3. **La régression logistique** apprend **un poids par colonne**. Pour un client, elle calcule un **score** = somme des (poids × valeur) + une constante, puis transforme ce score en probabilité entre 0 et 1 (la **sigmoïde** : un score de 0 donne 50 %, un score très positif donne presque 100 %).
4. **Les poids se lisent directement** : `Contract_Month-to-month = +0,62` pousse vers le départ, `tenure = −0,68` retient (plus un client est ancien, moins il part). On retrouve ce qu'on avait vu à l'étape 1, mais cette fois **appris tout seul** par le modèle.
5. Le **Pipeline** colle la préparation et le modèle : on lui donne un client brut, il fait tout. On l'enregistre avec `joblib.dump` : **on n'entraîne qu'une fois**, ensuite on se contente de le recharger.

<details><summary>❓ Teste-toi : pourquoi ne pas simplement remplacer « Month-to-month » par 1, « One year » par 2, « Two year » par 3 ?</summary>

Le modèle croirait que « Two year » vaut 3 fois « Month-to-month » et que les valeurs sont dans un ordre avec des écarts égaux. Pour le paiement (chèque, carte, virement…), ça n'aurait aucun sens. Le one-hot évite d'inventer un ordre.
</details>

---

## Étape 4 — Évaluer le modèle

```bash
python 1_ia_predictive/04_evaluer_modele.py
```

🎯 **Objectif** : savoir si le modèle est bon, **sur les clients du test**, et choisir les bonnes mesures.

👀 **Ce que tu dois voir** (extraits) :

```
modèle bête            exactitude 0.735 | AUC 0.500 | Brier 0.195
régression logistique  exactitude 0.793 | AUC 0.837 | Brier 0.140
vrais négatifs 920 | fausses alertes 115 | départs ratés 176 | départs repérés 198
précision : 0.63
rappel : 0.53
AUC : 0.837
0.2 683 0.47 0.85
0.5 313 0.63 0.53
0.7 96 0.74 0.19
               proba     parti
tranche                       
(0.0, 0.2]  0.071027  0.075758
(0.2, 0.4]  0.292452  0.288538
(0.4, 0.6]  0.497615  0.463519
(0.6, 0.8]  0.696193  0.700508
```

🧠 **À comprendre** :

- **La matrice de confusion** range les clients du test en 4 cases : les vrais départs repérés, les départs ratés, les fausses alertes, les clients restés bien reconnus.
- **La précision** : quand le modèle crie « il va partir », combien de fois a-t-il raison ? (63 %)
- **Le rappel** : parmi ceux qui partent vraiment, combien en repère-t-il ? (53 %)
- **L'AUC** (0,837) : si on prend un client parti et un client resté au hasard, le modèle donne un risque plus élevé au client parti dans 84 % des cas. Elle ne dépend d'aucun seuil, et le modèle bête aurait 0,5.
- **Le seuil** : en dessous de 50 %, on dit « reste » ; au-dessus, « part ». Mais si on baisse le seuil à 20 %, on repère 85 % des départs (en appelant plus de monde). Le bon seuil dépend du **coût** d'un appel et du coût d'un client perdu : c'est une décision **métier**, pas une décision du modèle. **C'est pour ça que l'assistant donnera une probabilité, pas un oui ou non.**
- **La calibration** : quand le modèle annonce environ 29 %, 29 % de ces clients partent vraiment. On peut donc **croire les pourcentages** que l'agent va annoncer.

<details><summary>❓ Teste-toi : pourquoi l'AUC plutôt que le % de bonnes réponses ?</summary>

Parce que 73,5 % des clients restent : un modèle qui ne repère personne a déjà 73,5 % de bonnes réponses. L'AUC mesure si le modèle **classe** bien les clients du moins au plus risqué ; le modèle bête obtient 0,5, comme le hasard.
</details>

---

## Étape 5 — Le modèle devient une fonction : `predire_risque`

```bash
python 1_ia_predictive/05_predire.py
```

🎯 **Objectif** : enfermer le modèle dans une fonction simple, qu'on appelle avec un identifiant client.

👀 **Ce que tu dois voir** :

```
{'id_client': '6230-BSUXY', 'probabilite_depart_pourcent': 79.3, 'niveau': 'élevé'} | réalité : 1
{'id_client': '0480-KYJVA', 'probabilite_depart_pourcent': 0.7, 'niveau': 'faible'} | réalité : 0
{'id_client': '4376-KFVRS', 'probabilite_depart_pourcent': 3.6, 'niveau': 'faible'} | réalité : 0
```

🧠 **À comprendre** :

- C'est **la transition la plus importante du projet** : à l'étape 9, c'est **cette fonction** que le LLM pourra demander. Le LLM ne verra jamais le modèle, seulement ce que la fonction renvoie.
- La fonction renvoie un **dictionnaire lisible** (des pourcentages arrondis, un niveau en mots), parce qu'il sera lu par un LLM, puis par un humain.
- Elle lève une **erreur claire** si le client n'existe pas : le LLM pourra la lire et l'expliquer au conseiller.
- La fonction est rangée dans `assistant/outils/predire.py`, et `1_ia_predictive/05_predire.py` ne contient que la démonstration. Pourquoi deux fichiers ? Plus tard, l'agent et la page web feront `from assistant.outils.predire import predire_risque` : on ne peut pas importer un fichier dont le nom commence par un chiffre (`from 05_predire import …` est une erreur de syntaxe en Python). Le numéro sert à savoir **quoi lancer**, le nom sans numéro sert à **importer**.
- Le client 6230-BSUXY (79 %) est le **fil rouge** des étapes suivantes : 1 mois d'ancienneté, contrat au mois, fibre, chèque électronique.

---

## Étape 6 — Expliquer : `expliquer_risque`

```bash
python 1_ia_predictive/06_expliquer.py
```

🎯 **Objectif** : répondre à « **pourquoi** ce client risque-t-il de partir ? ».

👀 **Ce que tu dois voir** :

```
79.3 17.1
{'facteur': 'ancienneté (en mois)', 'valeur_du_client': '1', 'effet': 'augmente le risque', 'effet_en_points': 17.8}
{'facteur': 'accès internet', 'valeur_du_client': 'fibre', 'effet': 'augmente le risque', 'effet_en_points': 9.3}
{'facteur': 'type de contrat', 'valeur_du_client': 'mensuel (sans engagement)', 'effet': 'augmente le risque', 'effet_en_points': 7.9}
{'facteur': 'moyen de paiement', 'valeur_du_client': 'chèque électronique (paiement manuel)', 'effet': 'augmente le risque', 'effet_en_points': 5.1}
{'facteur': 'option sécurité en ligne', 'valeur_du_client': 'non', 'effet': 'augmente le risque', 'effet_en_points': 4.5}
```

🧠 **À comprendre** :

- On compare le client à un **client moyen** (17 % de risque). Pour chaque colonne : **contribution = poids × (valeur du client − valeur moyenne)**. Positive : ce facteur pousse vers le départ. Négative : il retient le client.
- Score du client = score du client moyen + somme des contributions. C'est **exact** : la vérification redonne bien 79,3 %. On appelle ça les **valeurs SHAP** (TP3), dans le cas simple d'un modèle linéaire.
- Les « points » se lisent ainsi : « si son ancienneté était celle d'un client moyen, son risque serait 17,8 points plus bas ». Ces points **ne s'additionnent pas** (à cause de la sigmoïde).
- ⚠️ **Expliquer le modèle n'est pas expliquer la réalité** : « la fibre augmente le risque » veut dire que, dans les données, les clients fibrés partent plus souvent. Ça ne prouve pas que la fibre les fait partir.
- **Pourquoi des libellés en français** (`LIBELLES`, `TRADUCTIONS`) ? Dans une première version, la fonction renvoyait `tenure = 1`. Le LLM a écrit « 1 **an** d'ancienneté » au lieu de « 1 mois ». **Tout ce que lit un LLM doit être clair et avoir ses unités.**

<details><summary>❓ Teste-toi : le client moyen a 17 % de risque, celui-ci 79 %. Quelle variable l'éloigne le plus de la moyenne ?</summary>

L'ancienneté : 1 mois seulement, alors que les poids disent que l'ancienneté retient fortement les clients. C'est le facteur avec le plus grand effet (+17,8 points).
</details>

---

## Étape 7 — Simuler : `simuler_changement`

```bash
python 1_ia_predictive/07_simuler.py
```

🎯 **Objectif** : répondre à « **et s'il passait en contrat annuel ?** ».

👀 **Ce que tu dois voir** :

```
{'id_client': '6230-BSUXY', 'changements': {'Contract': 'One year'}, 'risque_actuel_pourcent': 79.3, 'risque_apres_changement_pourcent': 66.3, 'variation_en_points': -12.9, 'attention': "c'est ce que prédit le modèle (une corrélation), pas une garantie"}
{'id_client': '6230-BSUXY', 'changements': {'Contract': 'Two year'}, 'risque_actuel_pourcent': 79.3, 'risque_apres_changement_pourcent': 53.7, 'variation_en_points': -25.5, 'attention': "c'est ce que prédit le modèle (une corrélation), pas une garantie"}
{'id_client': '6230-BSUXY', 'changements': {'Contract': 'Two year', 'PaymentMethod': 'Credit card (automatic)', 'TechSupport': 'Yes'}, 'risque_actuel_pourcent': 79.3, 'risque_apres_changement_pourcent': 34.5, 'variation_en_points': -44.8, 'attention': "c'est ce que prédit le modèle (une corrélation), pas une garantie"}
```

🧠 **À comprendre** :

- C'est très simple : on **copie** le profil du client, on change une case, et on redemande une prédiction au **même** modèle.
- **On vérifie tout** ce qu'on reçoit (`VALEURS_PERMISES`) : plus tard, c'est le LLM qui remplira ces arguments, et il peut se tromper (« annuel » au lieu de « One year »). L'âge n'est pas simulable : ce n'est pas un levier commercial.
- ⚠️ **Corrélation, pas causalité** : le modèle dit ce qu'il prédit pour un client **qui aurait** ce contrat. Les clients en contrat annuel l'ont **choisi** : ils étaient peut-être déjà plus fidèles. Convaincre ce client de signer ne garantit pas une baisse de 13 points. Seule une vraie expérience (proposer l'offre à un groupe tiré au hasard, et comparer à un groupe témoin) le mesurerait.

---

## Le dossier `assistant/outils/` : on rassemble

Les trois fonctions des étapes 5, 6 et 7 sont rangées dans `assistant/outils/`. Elles partagent `assistant/outils/chargement.py`, qui charge **une seule fois** le modèle et les clients du test, et qui renvoie une erreur claire si un client n'existe pas.

Le fichier `assistant/outils/descriptions.py` **n'invente rien** : il importe les trois fonctions, et ajoute pour chacune une **description** au format JSON Schema. Ouvre-le : il y a deux listes à comprendre.

- `OUTILS` : les **descriptions**, envoyées au LLM. C'est **tout** ce qu'il sait des outils : un nom, une phrase qui dit quand s'en servir, et les paramètres attendus. Pour la simulation, le mot-clé **`enum`** donne la **liste fermée** des valeurs permises : le LLM ne peut pas inventer « annuel ».
- `FONCTIONS` : un dictionnaire `{"predire_risque": predire_risque, ...}` qui relie le **nom** demandé par le LLM à la **vraie fonction Python**. Il n'est jamais envoyé au LLM : il sert à **notre** programme.

---

## Étape 8 — Le LLM seul

```bash
python 2_ia_generative/08_llm_seul.py
```

🎯 **Objectif** : voir ce qu'un LLM sait faire seul, et surtout ce qu'il **ne** sait **pas** faire.

👀 **Ce que tu dois voir** (résumé, le texte change d'une fois à l'autre) :

```
Un client résilie généralement son abonnement parce qu'il trouve une offre moins chère ailleurs, ...
Je ne peux pas vous donner une probabilité fiable pour ce client : je n'ai pas accès à ses données. ...
   ... dans le dataset Telco, environ 26,5 % des clients résilient ...
C'est noté : le client ouvert est 6230-BSUXY.
Je n'ai pas accès à votre écran ... je ne peux pas voir quel client est actuellement ouvert ...
Le client ouvert est 6230-BSUXY.
```

🧠 **À comprendre** :

- Un appel au LLM, c'est une **consigne** (`system=`, écrite par le développeur) et une **liste de messages**, chacun avec un **rôle** : `user` (l'utilisateur) ou `assistant` (les réponses du LLM).
- **Il ne connaît pas nos clients** : Opus le reconnaît honnêtement et donne seulement la moyenne du jeu de données (26,5 %), alors que notre modèle dit **79 %** pour ce client. Un LLM plus petit (comme `ministral-3:3b`, essayé avant) **inventait** un chiffre : c'est une **hallucination**, un texte plausible mais faux. Dans les deux cas, le LLM seul ne peut pas faire le travail.
- **Il n'a pas de mémoire** : chaque appel repart de zéro. Pour qu'il « se souvienne », on doit lui **renvoyer toute la conversation** à chaque appel. C'est ce que fera la liste `conversation` à l'étape 10.

---

## Étape 9 — UN outil, à la main (le cœur du projet)

```bash
python 2_ia_generative/09_un_outil_a_la_main.py
```

🎯 **Objectif** : comprendre **exactement** comment un LLM utilise un outil, message par message.

👀 **Ce que tu dois voir** :

```
stop_reason : tool_use
blocs : ['tool_use']
demande : predire_risque {'id_client': '6230-BSUXY'}
résultat : {'id_client': '6230-BSUXY', 'probabilite_depart_pourcent': 79.3, 'niveau': 'élevé'}
user      : Le client 6230-BSUXY risque-t-il de partir ?
assistant : ['tool_use']
user      : [{'type': 'tool_result', 'tool_use_id': 'toolu_01W7...', 'content': '{"id_client": "6230-BSUXY", ...}'}]
Oui, le risque est élevé. D'après le modèle de l'entreprise, le client 6230-BSUXY a 79,3 % de chances de résilier ...
```

🧠 **À comprendre**, c'est **LE** point à savoir expliquer à l'oral :

1. On envoie au LLM la question **et** la description de l'outil (`tools=[OUTIL_PREDIRE]`).
2. Le LLM **ne répond pas** : `stop_reason` vaut `tool_use`, et sa réponse contient un **bloc `tool_use`**, c'est-à-dire une **demande** : « exécute `predire_risque` avec `id_client = "6230-BSUXY"` ». Il a lu la question, choisi l'outil et **extrait l'identifiant** du texte.
3. **Le LLM n'exécute jamais rien** : il ne produit que du texte. C'est **notre programme** qui lit les arguments (`appel.input`, déjà un dictionnaire) et appelle la vraie fonction de l'étape 5.
4. On ajoute à la conversation la réponse du LLM telle quelle (rôle `assistant`), puis un message `user` qui contient un **bloc `tool_result`** : le résultat, relié à la demande par son **`tool_use_id`**.
5. On rappelle le LLM avec toute la conversation : il **lit** le résultat et rédige la réponse en français.

Il faut donc **deux appels** au LLM, et entre les deux, c'est notre code qui travaille. Avantages : le chiffre vient du **modèle** (fiable, mesuré à l'étape 4), et c'est **nous** qui décidons de ce qui s'exécute.

<details><summary>❓ Teste-toi : le LLM a-t-il vu le modèle, les données ou le code Python ?</summary>

Non. Il n'a vu que la description JSON de l'outil (`OUTIL_PREDIRE` dans `assistant/outils/descriptions.py`) et le résultat renvoyé (le petit dictionnaire). Tout le reste est resté chez nous.
</details>

---

## Étape 10 — L'agent : la boucle, 3 outils, la mémoire

```bash
python 2_ia_generative/10_agent.py --demo     # les 3 questions du sujet, enchaînées
python 2_ia_generative/10_agent.py            # à toi de discuter avec lui (ligne vide pour quitter)
```

🎯 **Objectif** : automatiser l'étape 9 pour n'importe quelle question.

👀 **Ce que tu dois voir** (le texte varie, les chiffres non) :

```
Ce client risque-t-il de partir ?
   predire_risque {'id_client': '6230-BSUXY'}
Oui, le client 6230-BSUXY risque fortement de partir. D'après le modèle, il a 79,3 % de chances ...

Pourquoi ?
   expliquer_risque {'id_client': '6230-BSUXY'}
Le client 6230-BSUXY a un risque de 79,3 %, contre 17,1 % pour un client moyen. ...
1. Ancienneté d'un mois seulement : +17,8 points. ...

Et s'il passait en contrat annuel ?
   simuler_changement {'id_client': '6230-BSUXY', 'changements': {'Contract': 'One year'}}
Avec un contrat d'un an, le risque passerait de 79,3 % à 66,3 %, soit 12,9 points de moins. ...
C'est une prédiction du modèle, pas une garantie. ...
```

🧠 **À comprendre**, en lisant la fonction `repondre` :

- **La boucle** : on appelle le LLM ; si sa réponse contient des blocs `tool_use`, on exécute **tous** les outils demandés, on renvoie tous les `tool_result` dans **un seul** message `user`, et on recommence ; s'il n'y a plus de `tool_use`, c'est la réponse finale. C'est ça, un **agent**.
- **Le choix de l'outil**, c'est le LLM qui le fait, en lisant les descriptions de `assistant/outils/descriptions.py` et la **consigne** (`CONSIGNE`, passée avec `system=`).
- **La mémoire** : la liste `conversation` garde questions, demandes d'outils et résultats. « Pourquoi ? » ne contient ni client ni outil : le LLM comprend grâce à l'historique, et grâce à une ligne ajoutée devant chaque question : « (Fiche ouverte : client 6230-BSUXY.) ». La consigne, elle, ne change jamais : si on la modifie en cours de discussion, l'API refuse la requête.
- **Trois garde-fous** :
  - `executer` ne plante jamais : en cas de problème, elle renvoie « Erreur : … » au LLM, qui peut corriger son appel ;
  - `max_etapes=5` empêche une boucle infinie ;
  - si le modèle refuse (`stop_reason == "refusal"`), on le dit au lieu de planter ;
  - les arguments sont vérifiés dans les fonctions (étape 7).
- **Le LLM reste imparfait** : relis ses réponses. Il peut ajouter des interprétations que l'outil n'a pas données. Les **chiffres** viennent des outils, les **phrases** du LLM.

<details><summary>❓ Teste-toi : pour « Et s'il passait en contrat annuel ? », combien d'appels au LLM ?</summary>

Deux : un appel où il demande `simuler_changement` (avec `Contract = "One year"`, qu'il a traduit tout seul depuis « contrat annuel » grâce à l'`enum`), puis un appel où il lit le résultat et rédige.
</details>

---

## Étape 11 — La page web

```bash
streamlit run 2_ia_generative/11_app.py
```

puis ouvre http://localhost:8501.

🎯 **Objectif** : mettre l'agent dans une vraie page, sans rien changer à l'IA.

👀 **Ce que tu dois voir** : à gauche, le choix du client et son risque **calculé par le modèle seul** (79 %). Au centre, la discussion. Pose « Ce client risque-t-il de partir ? Pourquoi ? Et s'il passait en contrat annuel ? » : trois encadrés **🔧 outil appelé** apparaissent (`predire_risque`, `expliquer_risque`, `simuler_changement`), puis la réponse.

🧠 **À comprendre** :

- Le fichier fait 40 lignes : il **réutilise** `repondre` (étape 10) et `predire_risque` (étape 5).
- Streamlit **relance tout le fichier** à chaque clic. Pour ne pas perdre la discussion, on la range dans `st.session_state`.
- Les encadrés « outil appelé » rendent l'IA **observable** : on voit ce que le LLM a demandé et ce que le modèle a répondu. Le sujet du projet l'exige (« on peut utiliser et **observer** les deux notions »).

---

## Étape 12 — Mesurer l'agent

```bash
python 2_ia_generative/12_evaluer_agent.py
```

🎯 **Objectif** : vérifier que l'agent choisit le bon outil, avec un chiffre et pas une impression.

👀 **Ce que tu dois voir** :

```
✅ Le client 6230-BSUXY va-t-il partir ? | predire_risque | predire_risque
✅ Pourquoi le client 6230-BSUXY est-il à risque ? | expliquer_risque | expliquer_risque
...
✅ Bonjour ! | aucun | aucun
...
avec consigne et descriptions : 10 / 10
sans consigne ni descriptions : 8 / 10
```

🧠 **À comprendre** :

- On évalue l'agent **comme un classifieur** (étape 4) : des questions écrites à la main avec la bonne réponse (l'outil attendu), et on compte les bons choix.
- **L'expérience** : on rejoue les mêmes questions **sans** la consigne ni les descriptions. Le score baisse (8 / 10) : ce texte sert vraiment au LLM à choisir.
- Les questions « aucun » sont importantes : un bon agent n'appelle **pas** d'outil pour dire bonjour.
- 10 questions, c'est peu : une erreur coûte 10 points. Pour aller plus loin, il faudrait plus de questions, et mesurer aussi les **arguments** choisis et la **fidélité** des réponses (le chiffre cité est-il celui de l'outil ?).

---

## Le fil rouge : une question, de bout en bout

Le conseiller tape dans la page web : **« Et s'il passait en contrat annuel ? »** (fiche 6230-BSUXY ouverte). Voici tout ce qui se passe, fichier par fichier :

1. **`2_ia_generative/11_app.py`** reçoit le texte et appelle `repondre(conversation, question, client_ouvert="6230-BSUXY")`.
2. **`assistant/agent.py`** ajoute la question à la mémoire et envoie au LLM : la consigne + toute la conversation + les 3 descriptions de **`assistant/outils/descriptions.py`**.
3. **Le LLM** (Claude Opus 5.5) lit tout ça et renvoie une **demande** : `simuler_changement(id_client="6230-BSUXY", changements={"Contract": "One year"})`. Il a compris « ce client » grâce à la consigne, et traduit « contrat annuel » en `"One year"` grâce à l'`enum`.
4. **`executer`** trouve la fonction dans `FONCTIONS` et appelle `simuler_changement` de **`assistant/outils/simuler.py`**.
5. Cette fonction vérifie les arguments, copie le client depuis **`data/test.csv`** (produit à l'étape 2), change son contrat et appelle deux fois **`modele/modele.joblib`** (produit à l'étape 3, évalué à l'étape 4) : 79,3 %, puis 66,3 %.
6. Le résultat revient au LLM dans un bloc **`tool_result`**.
7. **Le LLM** rédige : « Avec un contrat d'un an, le risque passerait de 79,3 % à 66,3 % (−12,9 points). C'est une prédiction, pas une garantie. »
8. **`2_ia_generative/11_app.py`** affiche la réponse et l'encadré « 🔧 outil appelé : simuler_changement ».

Si tu sais raconter ces 8 étapes, tu as compris le projet.

---

## Petit lexique

| Mot | En clair |
|---|---|
| **Cible** | ce qu'on veut prédire (ici : le client part-il ?) |
| **Entraînement / test** | les clients pour apprendre / les clients cachés pour vérifier |
| **One-hot** | transformer une catégorie en plusieurs colonnes 0/1 |
| **Régression logistique** | modèle qui fait une somme pondérée des colonnes, puis la transforme en probabilité |
| **Poids** | le nombre appris pour chaque colonne : son influence sur le risque |
| **Précision / rappel** | « quand il dit part, a-t-il raison ? » / « repère-t-il ceux qui partent ? » |
| **AUC** | probabilité que le modèle classe un client parti au-dessus d'un client resté |
| **Calibration** | les pourcentages annoncés correspondent-ils à la réalité ? |
| **Contribution (SHAP)** | ce qu'un facteur ajoute ou retire au risque d'un client, par rapport à un client moyen |
| **LLM** | modèle de langage : il comprend et écrit du texte, mais ne calcule pas et ne connaît pas nos données |
| **Hallucination** | texte plausible mais faux, inventé par le LLM |
| **Outil** (*tool*) | fonction de notre programme que le LLM a le droit de **demander** |
| **Description d'outil** | nom + phrase + paramètres (JSON Schema) : tout ce que le LLM sait de l'outil |
| **`enum`** | liste fermée de valeurs permises pour un paramètre |
| **Bloc `tool_use` / `tool_result`** | la demande d'outil du LLM / le résultat que notre programme lui renvoie |
| **Agent** | programme qui fait tourner le LLM en boucle avec des outils jusqu'à pouvoir répondre |
