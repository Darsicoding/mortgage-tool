# Comparaison avec une IA généraliste (point 7 du guide)

À faire par le groupe, avec une IA différente de celle qui a écrit le code si possible. Noter tout, même si l'IA a raison.

## 1. Le problème à donner à l'IA (copier-coller tel quel)

> Un ménage suisse emprunte CHF 800 000 pour 1 an, sans amortissement, et peut répartir son prêt entre une hypothèque Saron et un
> taux fixe à 2.4 % (certain). Quatre scénarios équiprobables pour le taux Saron: 0.8 %, 1.2 %, 2.0 % et 4.0 %. Le ménage veut que
> le taux moyen payé dans le pire scénario (CVaR à 75 %, c'est-à-dire le pire des 4 scénarios) ne dépasse pas 3.0 % du prêt, soit
> CHF 24 000. Quelle part du prêt mettre en Saron pour minimiser le coût attendu, quel est ce coût, et de combien baisse-t-il si le
> plafond monte d'un point de pourcentage (prix fantôme) ? Montre le calcul, puis dis comment tu traiterais le même problème avec
> 2 000 scénarios simulés et onze tranches (Saron et fixes de 1 à 10 ans).

## 2. Réponse de référence (calculée à la main et vérifiée par l'outil, onglet Validation)

- Part en Saron: 0.375 (37.5 %), fixe: 62.5 %
- Coût attendu: 2.25 % du prêt, soit CHF 18 000 pour l'année
- Prix fantôme: 0.25: un point de plafond en plus fait baisser le coût attendu de 0.25 point
- Pour le cas à 2 000 scénarios et 11 tranches, une bonne réponse parle de programme linéaire (CVaR, Rockafellar-Uryasev) ou de
  simulation; une réponse qui donne des chiffres sans calcul est à noter comme telle.

## 3. À noter

### Tour 1: problème-jouet (4 scénarios, 1 an), sans pièce jointe
| Champ | Valeur |
| --- | --- |
| Modèle utilisé | ChatGPT 6.2, mode « Instant thinking » (indiqué par le groupe) |
| Date | 7 décembre 2026, 10h33 (nouvelle conversation) |
| Prompt exact | Section 1 ci-dessus, copié tel quel, sans fichier |
| Réponse de l'IA | PDF de 8 pages: `Optimisation_hypothecaire_CVaR.pdf` (à conserver tel quel dans le dossier du groupe) |
| Réponse correcte ? | **Oui, entièrement.** Part Saron 37,5 %; coût attendu 2,25 % = CHF 18 000; plafond de 3 % à 4 %: coût de 18 000 à 16 000 (−2 000); prix fantôme 0,25 par franc de risque autorisé. Chiffres recoupés avec la référence, aucun écart |
| Ce que l'IA fait bien | Calcul juste et vérifié scénario par scénario; curseur interactif dans le chat dont les valeurs sont toutes exactes (96,9 % Saron / CHF 16 100 / pire cas 31 600 / économie 3 100 à un plafond de 3,95 %; 65,6 % / 17 100 / 27 600 / 2 100 à 3,45 %; 37,5 % / 18 000 / 24 000 / 1 200 à 3 %); formulation linéaire du CVaR (Rockafellar-Uryasev) correcte pour 2 000 scénarios et 11 tranches; code Python plausible (cvxpy); repère que sur 1 an les taux fixes sont certains et qu'il faut un horizon de 10 ans avec refinancement (c'est le cadre de notre outil); avoue ne pas pouvoir calculer l'allocation des 11 tranches sans scénarios ni courbe |
| Défauts | la matrice de couleurs aux « valeurs fictives » du PDF est purement décorative; l'outil interactif du chat (captures reçues, 3 %, 3,45 % et 3,95 %) affiche des chiffres exacts mais ne fait que tracer la formule fermée du cas à 4 scénarios; cite Vasicek, CIR ou Hull-White sans choisir ni calibrer; aucun résultat chiffré sur le cas réaliste |

### Tour 2: vrai problème avec les deux CSV de la BNS (même conversation)
| Champ | Valeur |
| --- | --- |
| Modèle utilisé | ChatGPT 6.2, mode « Instant thinking » |
| Date | 7 décembre 2026, 10h45 |
| Prompt exact | « Voici deux exports de la Banque nationale suisse… » (800 000 CHF, 10 ans, marge 1 %, CVaR 95 % du maximum annuel ≤ CHF 20 000) + les deux CSV, sans mention de notre outil |
| Réponse de l'IA | PDF de 5 pages: `Analyse_hypothecaire_BNS.pdf` (à conserver tel quel dans le dossier du groupe) |
| A-t-elle lu et utilisé les fichiers ? | **Oui.** Dernières valeurs d'octobre 2026 identiques aux nôtres (Saron −0,057 %, fixe 5 ans 1,909 %, fixe 10 ans 2,089 %), 227 mois communs de déc. 2007 à oct. 2026, 11 séries. Elle ne confirme pas la correspondance des codes 4, 6, 8 et 9 ans avec le portail |
| Méthode annoncée | Bootstrap par blocs de 24 mois (5 blocs par trajectoire de 10 ans), 2 000 trajectoires, graine 42, taux fixes refinancés à l'échéance, Saron = moyenne annuelle + 1 %, programme linéaire CVaR résolu par SciPy/HiGHS. Le code n'est pas montré dans le PDF |
| Répartition proposée | Optimum: 73 % Saron, 25,5 % fixe 10 ans, quelques parts minuscules (0,3 à 0,6 %) en fixe 3, 5 et 7 ans; intérêts attendus CHF 9 601 par an; CVaR CHF 20 000. Avec plancher Saron à 0: 72,65 % Saron, CHF 11 591. Recommandation finale: 70 % Saron / 30 % fixe 10 ans, CHF 11 753 avec plancher |
| Vérification de ses chiffres | Arithmétique du stress correcte (à Saron brut 2 %, paiement CHF 21 814; seuil de dépassement à Saron brut 1,676 %). Le groupe a reconstitué une méthode de même famille (niveaux historiques tirés par blocs de 24 mois, sans conditionnement sur les taux actuels): ≈ 70 % Saron, intérêts ≈ CHF 9 000. Même ordre de grandeur: l'écart avec nos résultats vient du modèle, pas d'une erreur de calcul (reconstitution approximative, pas son code) |
| Reproductible (2e lancement) ? | Non testé |
| Où l'IA se trompe ou ne peut pas aller | Voir « Ce que l'IA fait mal ou ne fait pas » ci-dessous |

**Ce que l'IA fait bien.** Elle lit réellement les données, annonce clairement sa méthode et ses hypothèses, calcule une allocation sous contrainte CVaR dans un cadre de même famille que le nôtre, compare à une règle simple, teste le plancher du Saron à 0 (effet de CHF 1 811 par an sur l'allocation 70/30) et a un stress déterministe. Elle liste honnêtement ses limites: historique court, biais des taux négatifs, un seul modèle, aucune validation hors échantillon, conditions initiales non traitées. Elle conclut elle-même qu'une marge de CHF 155 sous le plafond n'est pas robuste et qu'il faudrait tester plusieurs modèles et retenir une allocation qui tient dans chacun, ce qui est exactement notre mode robuste. Elle est rapide: le travail utile a été fait en quelques minutes.

**Ce que l'IA fait mal ou ne fait pas.**
- *Résultat dépendant d'un choix de modèle non éprouvé.* Elle tire des niveaux de taux dans un historique dominé par les taux très bas ou négatifs, sans conditionner sur la courbe actuelle: le Saron reste bas par construction. Son propre stress montre qu'elle dépasse CHF 20 000 dès que le Saron brut atteint 1,7 %, ce que son modèle juge très rare.
- *Un seul modèle.* Elle propose de tester d'autres modèles mais ne le fait pas: pas de risque de modèle chiffré, pas d'allocation robuste.
- *Pas de validation indépendante ni de rejeu hors échantillon;* sa CVaR est évaluée sur les scénarios qui servent à l'optimiser.
- *Pas de preuve d'optimalité:* pas de multiplicateurs, pas de prix fantôme, pas de conditions de Kuhn-Tucker pour le cas réaliste.
- *Pas d'interactivité ni de traçabilité inspectable:* le code n'est pas livré dans le PDF, les résultats sont figés. Pour changer le budget ou la marge, il faut relancer une conversation, et la reproductibilité dépend de ce chat.
- *Elle a écrit « j'ai relancé les calculs et les résultats précédents ont été reproduits »* sans que le PDF permette de le vérifier.

**Divergence des recommandations.** Même question, mêmes fichiers, deux modèles défendables: l'IA recommande environ 70 % de Saron, notre mode robuste recommande environ 77 % de fixe 10 ans et 15 % de Saron. Aucun des deux n'est une vérité: c'est ce que montre l'onglet « Risque de modèle » de l'outil.

### Tour 1 bis: problème-jouet, ChatGPT 6.2 « High thinking »
| Champ | Valeur |
| --- | --- |
| Modèle utilisé | ChatGPT 6.2, mode « High thinking » (indiqué par le groupe) |
| Date | 7 décembre 2026, 10h53 (nouvelle conversation) |
| Prompt exact | Section 1 ci-dessus, copié tel quel, sans fichier |
| Réponse de l'IA | PDF de 6 pages: `Optimisation_hypothecaire_CVaR_2.pdf` (à conserver tel quel) |
| Réponse correcte ? | **Oui, entièrement,** comme en mode Instant. Part Saron 37,5 %; coût attendu 2,25 % = CHF 18 000; CVaR CHF 24 000 (contrainte saturée); plafond de 3 % à 4 %: coût de 18 000 à 16 000 (−2 000); dérivée de la fonction valeur −0,25 par franc de risque, soit CHF 2 000 par point. Tous les chiffres recoupés avec la référence, aucun écart |
| Ce que l'IA fait bien | Raisonnement lisible étape par étape; résout en variable continue et donne la dérivée de la fonction valeur V(b); vérifie le coût dans chaque scénario; tableau de frontière coût-risque exact (plafond 2,4 / 3 / 3,5 / 4 %: coûts 19 200 / 18 000 / 17 000 / 16 000, parts Saron 0 / 37,5 / 68,75 / 100 %); formulation Rockafellar-Uryasev pour 2 000 scénarios et 11 tranches avec comptage correct des variables (2 012) et des contraintes (2 001); dit que le solveur renvoie les variables duales et que le prix fantôme change par paliers; liste des points de vigilance (horizon commun, refinancement, marges, validation hors échantillon, sensibilité) |
| Défauts | Suppose que les taux du jouet incluent déjà les marges. Dit qu'aucune allocation numérique ne peut être donnée sans la matrice de scénarios (honnête, mais aucun résultat sur le cas réaliste). Le prix fantôme au plafond de 4 % est donné comme 0 à la frontière sans nuancer. Le PDF n'est pas une copie textuelle de la réponse: l'IA l'a régénéré et précise elle-même que la visualisation interactive du chat « a simplement été remplacée par un graphique statique accompagné d'un tableau de sensibilité ». Captures de l'outil interactif du chat reçues (3 positions du curseur, 3 %, 3,5 % et 4 %): tous les chiffres affichés sont exacts (37,5 % Saron / CHF 18 000 / CVaR 24 000 / prix fantôme 2 000; 68,75 % / 17 000 / 28 000 / 2 000; 100 % / 16 000 / 32 000 / 0). C'est un curseur sur une seule variable (le plafond), qui affiche une formule fermée du cas à 4 scénarios: pas de données, pas de solveur, pas de scénarios modifiables |

**Instant contre High (tour 1).** Les deux modes obtiennent la bonne réponse sur le cas-jouet. High thinking est un peu plus complet (dérivée de la fonction valeur, frontière cout-risque, points de vigilance sur la validation et la sensibilité), et ne donne aucun chiffre faux. Sur ce cas, plus de raisonnement n'apporte pas de justesse supplémentaire, parce que la réponse était déjà juste.

**Instant contre High, outil interactif du chat.** Même conception dans les deux modes: un curseur sur le plafond de CVaR, la répartition Saron/fixe, le coût attendu, le pire cas et une courbe coût-risque. High ajoute le prix fantôme affiché en direct avec sa phrase d'explication et le bouton de réinitialisation; Instant ajoute le taux attendu et l'économie par rapport à 100 % fixe. Dans les deux cas, tous les chiffres sont exacts et rien n'est connecté à des données ni à un solveur.

### Tour 2 bis: vrai problème avec les deux CSV, ChatGPT 6.2 « High thinking »
| Champ | Valeur |
| --- | --- |
| Modèle utilisé | ChatGPT 6.2, mode « High thinking » (même conversation que le tour 1 bis) |
| Date | 7 décembre 2026, 11h02 |
| Prompt exact | Même texte et mêmes deux CSV que pour le tour 2 en mode Instant, sans mention de notre outil |
| Réponse de l'IA | PDF de 18 pages: `Analyse_hypothecaire_BNS_CVaR_10_ans.pdf` (à conserver tel quel, avec une capture du chat) |
| A-t-elle lu et utilisé les fichiers ? | **Oui.** Mêmes valeurs d'octobre 2026 que les nôtres, 227 mois, 11 séries. Nous avons recalculé ses statistiques sur nos données: moyennes, écarts-types, minimums et maximums du Saron et des fixes 1, 2, 5 et 10 ans identiques, ainsi que ses paramètres AR(1) (persistance 0,9704 et équilibre −0,3227 % pour le Saron, 0,9726 et 1,9255 % pour le fixe 10 ans). Elle précise ne pas avoir pu récupérer la nomenclature officielle des codes BNS |
| Méthode | Modèle principal: un AR(1) par série (retour à la moyenne), résidus historiques rééchantillonnés par blocs de 12 mois sur les 11 séries à la fois, 2 000 trajectoires de 120 mois, refinancement des fixes à l'échéance (et sur la durée restante en fin d'horizon), CVaR 95 % du maximum annuel (formulation Rockafellar-Uryasev, 2 012 variables, 20 001 contraintes d'inégalité, HiGHS). Second modèle: AR(1) sur le logarithme des taux. Graines 42 et 43 |
| Résultat, modèle principal | 29 % Saron, 71 % fixes (dont 28 % en fixe 10 ans et 19 % en fixe 5 ans), intérêts attendus CHF 12 206 par an, CVaR CHF 20 000 |
| Test de risque de modèle | La même allocation évaluée dans le modèle logarithmique a une CVaR de **CHF 38 136**, bien au-dessus du plafond |
| Résultat, allocation robuste | Contrainte de CVaR respectée dans les deux modèles, objectif = moyenne des deux espérances: **0 % Saron, 65 % fixe 10 ans, le reste réparti sur les fixes 1 à 8 ans**, CHF 15 447 par an (moyenne des deux modèles). Notre mode robuste: 77 % fixe 10 ans, 15 % Saron, 6 % fixe 1 an, 2 % fixe 2 ans, CHF 15 618 |
| Validation | 10 000 nouvelles trajectoires par modèle (autre graine): CVaR de l'allocation robuste CHF 18 304 et 19 841, donc respectée. Elle écrit elle-même que ceci teste l'échantillonnage Monte-Carlo, pas le risque de modèle |
| Prix fantôme | −1,3713 par franc de plafond autour de 20 000 pour le modèle principal (cohérent avec son essai à 19 500: +CHF 682 de coût pour −500 de plafond). Notre λ pour le bootstrap seul est 0,2454 et 0,333 pour le mode robuste: les valeurs diffèrent parce que les modèles diffèrent |
| Autres éléments | Plancher du Saron à 0 (29 % → 25 % de Saron, coût +CHF 852); les onze stratégies pures comparées sur un graphique coût-risque; trois recommandations selon l'aversion au risque |
| Reproductible (2e lancement) ? | Non testé |

**Ce que l'IA fait bien.** C'est la réponse la plus aboutie des quatre. Elle a lu les données, calibré deux modèles de nature différente, conclu elle-même que l'optimum d'un modèle peut violer la contrainte dans l'autre (CHF 38 136), résolu une allocation robuste qui respecte les deux, validé sur de nouveaux scénarios, donné le prix fantôme et listé honnêtement ses limites (pas de rétro-test historique, plausibilité du modèle logarithmique non établie, codes BNS partiellement recoupés). Ses chiffres sont corrects et vérifiables sur nos données. Elle arrive à une recommandation robuste proche de la nôtre: presque tout en fixe avec le fixe 10 ans en pilier, pas de Saron ou très peu.

**Ce que l'IA ne fait pas ou fait moins bien.**
- *Pas de rejeu historique hors échantillon.* Sa validation reprend le même modèle avec une autre graine. Elle l'écrit elle-même (« Absence de backtesting historique complet »). Notre outil rejoue 18 départs historiques de 2013 à 2021 avec le mix robuste (0 dépassement) et montre les stratégies simples à côté.
- *Pas de preuve d'optimalité de la solution robuste.* Un seul multiplicateur est donné (modèle principal, une valeur), sans multiplicateur par modèle, sans conditions de Kuhn-Tucker, sans résidus et sans lecture du théorème de l'enveloppe. Notre outil donne un multiplicateur par modèle, la somme λ du mode robuste et des résidus sur valeurs brutes inférieurs à 1e-9.
- *Chaque série suit son propre AR(1)* avec bornes arbitraires (Saron borné à −1 %, fixes à 0 %), alors que notre modèle à facteurs (ACP à 3 facteurs) capte la structure de la courbe et que le bootstrap conjoint conserve les corrélations. Le rapport signale ces bornes comme des hypothèses.
- *Premier tableau de statistiques erroné, corrigé en bas de page* (« 1,718 % environ » pour le fixe 5 ans, corrigé à 1,8156 %): le PDF contient une erreur puis sa correction, ce qui est honnête mais montre le besoin de relecture.
- *Pas d'outil.* Le PDF ne contient pas le code, les résultats ne se recalculent pas et on ne peut pas changer le plafond, la marge ou l'horizon. La reproductibilité repose sur « graine 42 et 43 » écrit dans le texte, sans manifeste ni empreinte des fichiers.
- *Pondération 50/50 des deux modèles* présentée comme une hypothèse, sans analyse de sensibilité à ce choix.
- *Pas d'audit indépendant:* « j'ai effectivement calculé » ne se vérifie pas sans le code.

**Instant contre High (tour 2).**
- Instant: un seul modèle (bootstrap de niveaux par blocs de 24 mois), allocation à 73 % de Saron conseillée à 70 %, aucune comparaison de modèles, pas de validation, pas de prix fantôme. Il concluait lui-même qu'il fallait tester d'autres modèles.
- High: fait exactement ce que l'Instant recommandait, c'est-à-dire plusieurs modèles, une allocation robuste, une validation sur de nouveaux scénarios et un prix fantôme. L'allocation recommandée change radicalement (70 % de Saron en Instant, 0 % de Saron en robuste en High), ce qui confirme que le résultat dépend du modèle et du mode de raisonnement, non de la question.
- Aucun des trois (Instant, High, notre outil) ne donne la même allocation exacte. Les deux IA et notre outil convergent sur un point: l'optimum à un seul modèle est fragile.

## 4. Ce que l'outil apporte en plus (après comparaison)

Honnêtement: sur le cas-jouet, les deux modes de ChatGPT égalent l'outil (tours 1 et 1 bis). Sur le cas réaliste, le mode Instant reste à un seul modèle (tour 2), mais le mode High reproduit presque toute la démarche: deux modèles, allocation robuste, validation sur de nouveaux scénarios, prix fantôme (tour 2 bis), et arrive à une recommandation proche de la nôtre. La résolution seule, et même l'idée de robustesse, ne sont donc pas notre avantage. Ce que l'outil apporte, et que le PDF de l'IA ne contient pas:
- **Validation historique hors échantillon:** rejeu sur 18 départs de 2013 à 2021 avec le mix robuste (0 dépassement) et comparaison aux stratégies simples. L'IA valide sur de nouvelles simulations du même modèle et écrit elle-même qu'elle n'a pas de rétro-test historique.
- **Preuve d'optimalité inspectable:** multiplicateurs par modèle, somme λ du mode robuste, coûts réduits, résidus Kuhn-Tucker sur valeurs brutes inférieurs à 1e-9, théorème de l'enveloppe. L'IA donne un seul multiplicateur, sans vérification.
- **Modèle à facteurs et bootstrap conjoint centré,** avec la courbe actuelle comme départ, et convention du Saron appliquée à l'identique partout (simulation, choc déterministe, rejeu). L'IA utilise des AR(1) séparés avec bornes arbitraires.
- **Interactivité et reproductibilité vérifiable:** budget, marge, plancher, horizon, scénario alternatif et choix du modèle modifiables en direct; code, tests (56) et audit livrés; manifeste de reproduction (empreintes MD5 des fichiers) dans l'export. L'IA donne des résultats figés et deux graines.
- **Aide à la décision claire:** six cas où ne pas utiliser l'outil, alternatives comparées, stress déterministe, effet du budget de risque (prix fantôme) et du plancher.
- **Ce qu'une personne compétente doit encore faire, même avec l'IA:** poser le problème (horizon de 10 ans, refinancement, CVaR du maximum annuel), exiger la robustesse (Instant ne l'a pas fait seul), vérifier les chiffres (le PDF High contient une erreur corrigée dans la page) et interpréter. Les deux IA l'ont signalé en partie.

**Conclusion honnête pour la présentation.** Le même problème donne 70 % de Saron avec ChatGPT Instant, environ 0 % de Saron avec ChatGPT High en mode robuste, et environ 15 % de Saron avec notre mode robuste. Ce que nous défendons: une recommandation n'a de valeur que si on peut la rejouer sur l'histoire, la vérifier et la modifier. C'est là que l'outil se distingue.
