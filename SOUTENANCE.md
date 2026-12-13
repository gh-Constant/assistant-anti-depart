# Soutenance : le cours, minute par minute

15 minutes de cours inversé, puis 5 minutes de questions. La répartition de la parole est tirée au sort : **chacun doit savoir dire les deux parties**.

## Les règles pour être clair

1. **Une question avant la réponse.** La classe vote, puis on montre. On retient mieux ce qu'on a essayé de deviner.
2. **Laisser discuter 30 secondes à deux** quand les avis sont partagés, puis faire revoter.
3. **Un seul exemple, du début à la fin** : le client 6230-BSUXY.
4. **L'intuition d'abord, le mot technique ensuite.**
5. **Peu de chiffres à l'écran**, et chacun avec sa phrase : « ça veut dire que… ».
6. **Ne pas lire.** Les textes ci-dessous sont à reformuler avec ses mots.
7. Après une question à la classe, **compter jusqu'à cinq en silence**.

## Vue d'ensemble

| Minutes | Partie | La classe fait |
|---|---|---|
| 0 à 2 | Le problème et l'application | devine quel contrat perd le plus de clients |
| 2 à 8 | Notion 1 : la classification | vote sur le modèle qui dit toujours « reste » |
| 8 à 12 | Notion 2 : le tool use | devine qui exécute la fonction |
| 12 à 14 | Les expériences | parie : modèle entraîné ou Claude ? |
| 14 à 15 | Limite et récapitulatif | répond à trois questions éclair |

## 0 à 2 min : le problème

**Question à la classe :** « Un opérateur télécom perd des abonnés. À votre avis, qui part le plus : contrat au mois, un an ou deux ans ? Et dans quelle proportion ? »

Réponse : **43 %** au mois, **11 %** sur un an, **3 %** sur deux ans.

**À dire :**
> « Un conseiller a un client au téléphone. Il voudrait demander, en français : est-ce qu'il risque de partir ? Pourquoi ? Et si on lui proposait un contrat d'un an ? Notre application répond à ces trois questions. Elle combine deux notions : la classification, qui calcule le risque, et le tool use, qui permet à un LLM d'utiliser ce calcul. »

**Montrer** (10 secondes) : la page, la fiche 6230-BSUXY, les 79 %. « Ce chiffre ne vient pas d'un LLM. D'où vient-il ? C'est notre première notion. »

## 2 à 8 min : la classification

### L'idée

> « Classifier, c'est prédire une catégorie, ici part ou reste, à partir d'exemples dont on connaît la réponse. Nous avons 7 043 anciens clients, et pour chacun on sait s'il est parti. »

### Les données (1 min)

> « On garde 8 informations qu'un conseiller a sous les yeux : ancienneté, contrat, internet, moyen de paiement… On apprend sur 80 % des clients et on garde 20 % de côté pour l'examen. »

**Question :** « Pourquoi ne pas tester sur les clients qui ont servi à apprendre ? » Réponse : on mesurerait sa mémoire, comme un examen dont on connaît déjà les réponses.

### Le modèle (2 min)

> « Le modèle ne lit que des nombres. Un contrat devient des colonnes oui ou non : on ne l'écrit pas 1, 2, 3, car on inventerait un ordre et des écarts. »

> « La régression logistique apprend un poids par colonne. Un poids positif pousse vers le départ, un poids négatif retient. On additionne, ça donne un score. Une courbe en S, la sigmoïde, transforme ce score en probabilité entre 0 et 100 %. »

Au tableau :

```text
contrat au mois  +0,62        score 0     → 50 %
fibre            +0,58        score 1,34  → 79 %   (notre client)
ancienneté       −0,68        (plus on est ancien, moins on part)
```

### Juger le modèle (3 min)

**Question, avec vote :** « Un programme répond toujours *ce client reste*. Quel pourcentage de bonnes réponses a-t-il ? Est-il bon ? »

Réponse : **73,5 %**, et il ne repère **aucun** départ. C'est le moment fort : laisser la classe réagir.

> « C'est pour ça qu'on ne se contente pas de l'exactitude. La **précision** : quand le modèle dit "il part", a-t-il raison ? Ici 63 %. Le **rappel** : sur tous ceux qui partent, combien en trouve-t-on ? Ici 53 %. L'**AUC** : entre un client parti et un client resté, le modèle donne-t-il le plus gros risque au bon ? 84 fois sur 100. »

**Question :** « Comment repérer plus de départs ? » Réponse : baisser le seuil. À 20 % au lieu de 50 %, on trouve 85 % des départs, mais on appelle 683 clients et moins d'une alerte sur deux est juste.

**À quoi ça sert, et les pièges :** utile quand on a des exemples déjà étiquetés et une réponse en catégories (spam, fraude, maladie). Pièges : l'exactitude avec des classes déséquilibrées, évaluer sur les données d'apprentissage, prendre une corrélation pour une cause.

## 8 à 12 min : le tool use

**Question :** « Si je demande à Claude, sans rien d'autre, le risque du client 6230-BSUXY, que répond-il ? » Réponse : il ne connaît pas nos clients. Il dit qu'il ne sait pas, ou il invente.

> « Le tool use, c'est donner au LLM la liste des fonctions qu'il a le droit de demander. Pour chacune : un nom, une description, des paramètres. »

**Question, avec vote :** « Qui exécute la fonction : le LLM ou notre programme ? » Réponse : **notre programme**.

Au tableau :

```text
1. on envoie la question + la description des outils
2. Claude répond : « appelle simuler_changement, Contract = One year »
3. notre code exécute la fonction, qui interroge le modèle
4. on renvoie le résultat à Claude
5. Claude rédige la réponse (ou demande un autre outil)
```

**Démonstration en direct** (`python app.py`, puis http://127.0.0.1:7860) :

1. « Ce client risque-t-il de partir ? » → ouvrir l'encadré 🔧.
2. « Pourquoi ? » → il se souvient du client : on lui renvoie toute la conversation à chaque fois.
3. Avant d'envoyer la troisième : « à votre avis, de combien le risque va-t-il baisser en contrat annuel ? »
4. « Et s'il passait en contrat annuel ? » → de 79 % à 66 %.

**À quoi ça sert, et les pièges :** utile quand le LLM a besoin de données ou de calculs qu'il n'a pas. Pièges : descriptions vagues, arguments non vérifiés, boucle sans limite, laisser un outil agir sans accord humain. Nos trois outils ne font que lire.

## 12 à 14 min : les expériences

| Question posée | Résultat |
|---|---|
| Un modèle plus puissant fait-il mieux ? | XGBoost : AUC 0,842 contre 0,837 |
| La description des outils compte-t-elle ? | 10/10 avec, 8/10 sans |
| Et si on demandait le risque au LLM ? | sur 200 clients : régression 0,827, Sonnet 0,806, Haiku 0,782 |

**Faire parier la classe avant la dernière ligne :** « modèle entraîné ou Claude Sonnet, qui gagne ? »

> « XGBoost ajoute beaucoup de petits arbres qui corrigent les erreurs des précédents. Il gagne très peu : on garde le modèle qu'on peut expliquer. »

> « Sans avoir vu un seul client, les LLM devinent les grandes tendances. Notre modèle reste devant, ne coûte rien à chaque prédiction et s'explique. L'écart avec Sonnet est petit et mesuré sur 200 clients : on reste prudent. »

## 14 à 15 min : la limite et le récapitulatif

> « Notre plus grande limite : corrélation n'est pas causalité. Les clients en contrat annuel sont peut-être juste plus fidèles. Dire que passer un client en annuel fait baisser son risque de 13 points, c'est ce que prédit le modèle, pas une promesse. Il faudrait le tester sur de vrais clients. »

**Trois questions éclair à la classe :**
1. Que mesure le rappel ?
2. Qui exécute un outil ?
3. Pourquoi ne pas tester sur les données d'apprentissage ?

## Les 5 minutes de questions

| Question probable | Réponse courte |
|---|---|
| Pourquoi la régression logistique ? | Elle donne une probabilité, ses poids s'expliquent, et XGBoost ne fait presque pas mieux. |
| Comment le modèle apprend-il ? | Ses poids partent de 0, puis sont corrigés pour que les probabilités collent à ce qui s'est passé. |
| Pourquoi standardiser ? | Pour mettre les nombres à la même échelle et freiner les poids de façon équitable. |
| Comment expliquez-vous un risque ? | On compare le client à un client moyen : poids × écart, pour chaque information. |
| Le LLM voit-il les données ? | Seulement les résultats des outils qu'on lui renvoie. |
| Et s'il demande une valeur impossible ? | La liste des valeurs permises l'évite, et la fonction vérifie et renvoie une erreur. |
| Où est la clé d'API ? | Dans un fichier `.env` qui n'est pas dans le dépôt. |
| Pourquoi pas le sexe dans le modèle ? | Question d'équité : on ne veut pas traiter un client différemment pour ça. |
| Que feriez-vous avec plus de temps ? | Plus de questions pour évaluer l'agent, des données datées, un test sur de vrais clients. |

Si on ne sait pas : « Je ne l'ai pas mesuré, mais voici comment je le vérifierais. »

## La veille et le jour même

- [ ] Répéter une fois en entier, chronomètre en main, en échangeant les rôles.
- [ ] Vérifier la clé d'API et la connexion, puis lancer l'application **avant** de commencer.
- [ ] Zoomer l'écran pour le dernier rang.
- [ ] Garder des captures d'écran en secours si le réseau lâche.
