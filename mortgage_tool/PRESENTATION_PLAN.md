# Présentation de 4 minutes (strict) + Q&R. 7 diapos de contenu + annexes. Date: 7-11 décembre 2026 (créneau à confirmer sur Moodle).

| # | Temps | Contenu | Preuve / source |
| --- | --- | --- | --- |
| 1 | 0:00-0:30 | Problème: CHF 800 000, SARON ou fixe, combien de chaque ? Question de décision | Comparis 15.10.2026, UBS 3.11.2026 (SOURCES.md) |
| 2 | 0:30-1:00 | Données BNS (zikrepro, zimoma), 227 mois, observé / calculé / hypothèse | DATA_PROVENANCE.md |
| 3 | 1:00-1:45 | Modèle: courbe complète rééchantillonnée, 11 tranches, CVaR en programme linéaire (Rockafellar-Uryasev), Kuhn-Tucker, prix fantôme | Livre §6.6.6, §6.7, §6.9.3 |
| 4 | 1:45-2:30 | Démo de l'outil: budget 20 000 -> 76 % fixe 10 ans / 12 % fixe 1 an / 12 % Saron, prix fantôme 0.245; scénario alternatif (budget 30 000); choc de taux +2 points | Capture écran + tool live |
| 5 | 2:30-3:00 | Alternatives comparées: tout SARON, tout fixe, 50/50, mix optimisé (coût attendu, paiement en stress) | Onglet Recommandation |
| 6 | 3:00-3:30 | Validation: exemple à la main, grille sans solveur, extrêmes; rejeu hors échantillon sur 20 départs: le mix ne dépasse jamais le budget, le Saron seul 6 fois sur 20 (mais il est le moins cher en moyenne) -> prudence | Onglets Validation et Rétrospective |
| 7 | 3:30-4:00 | Limites et quand NE PAS utiliser l'outil + conclusion | README, SOURCES.md |
| Annexe A | - | Usage de l'IA (déclaration obligatoire) | AI_USAGE.md |
| Annexe B | - | Comparaison avec une IA généraliste (modèle, date, prompt, réponse) | AI_COMPARISON.md (à remplir) |
| Dernière | - | Sources (Comparis, UBS, PostFinance, rapport BNS 2026, portail BNS, livre du cours) | SOURCES.md |

## Questions probables (préparer une réponse à 3)
1. Pourquoi 3 tranches et pas 11 ? -> la solution d'un programme linéaire est un sommet; ici trois tranches suffisent (Saron et fixe 1 an très corrélés, fixe 10 ans certain).
2. Pourquoi le fixe 5 ans est à zéro ? -> son coût réduit est positif (condition de Kuhn-Tucker): le mix des trois autres le domine.
3. Que signifie λ ? -> théorème de l'enveloppe: d(coût optimal)/d(budget) = −λ.
4. Pourquoi centrer les variations ? -> sinon les scénarios prolongent la baisse 2008-2021; la part de fixe 10 ans passe de 76 % à 52 % et le prix fantôme de 0.25 à 0.92.
5. Pourquoi le Saron est moins cher en moyenne dans le passé ? -> baisse des taux et Saron négatif; mais il dépasse le budget dans 6 départs sur 20 (rejeu hors échantillon).
7. Pourquoi CVaR et pas le percentile ? -> le CVaR est convexe, se linéarise et s'applique au mix entier; le percentile ne se combine pas bien d'une tranche à l'autre.
6. Les taux publiés sont-ils des taux conclus ? -> non, des taux publiés (moyenne non pondérée) pour nouvelles affaires.
