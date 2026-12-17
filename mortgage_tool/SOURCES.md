# Journal de justification (chaque affirmation -> sa source). Consulté le 2 décembre 2026.

## Données (observées)
| Affirmation | Source |
| --- | --- |
| Taux hypothécaires publiés (nouvelles affaires, moyenne non pondérée, fin de mois, %), variable et fixes 1 à 10 ans, déc. 2007 - oct. 2026 | BNS, cube zikrepro, https://data.snb.ch/en/topics/ziredev/cube/zikrepro ; fichier `data/snb-data-zikrepro-en-all-20261201_1430.csv`, MD5 26d71eac5b12272eae79ce96ba55bbf7 |
| SARON (clôture, fin de mois, %), juin 1999 - nov. 2026 | BNS, cube zimoma, https://data.snb.ch/en/topics/ziredev/cube/zimoma ; fichier `data/snb-data-zimoma-en-all-20261201_1430.csv`, MD5 0a0a1a25ce8d2c1f2a9cfb976871bdd7 |
| Dernières valeurs: fixe 5 ans 1.909 %, fixe 10 ans 2.089 %, SARON -0.057 % (oct. 2026) | Les deux fichiers ci-dessus (vérifié par test automatique `test_real_snb_files_if_present`) |
| Correspondance codes -> échéances (50 = 5 ans, 10 = 10 ans, etc.) | Comparaison du CSV avec le tableau du portail (oct. 2025: 1 an 1.30, 2 ans 1.28, 3 ans 1.32, 5 ans 1.48, 7 ans 1.62, 10 ans 1.81). Codes 40/60/80/9 non utilisés dans le modèle, déduits par ordre |

## Contexte et alternatives (sources externes lues en entier, pas seulement les extraits de recherche)
| Affirmation | Source |
| --- | --- |
| SARON: taux adapté tous les 3 mois, pénalité de sortie plus faible; fixe: sécurité budgétaire; possibilité de répartir en tranches. Saron environ 0.8 - 1.2 %, fixes indicatifs 3 ans 1.75 %, 5 ans 1.90 %, 10 ans 2.07 % (30.9.2026) | Comparis, page du 15.10.2026, https://www.comparis.ch/hypotheken/hypothekarzinsen/vergleich-saronhypothek-festhypothek |
| Conseil de combiner SARON et fixe; coûts cumulés sur 10 ans pour CHF 1 million (en milliers): scénario de base fixe 10 ans 155, SARON 168; taux élevés fixe 10 ans 155, SARON 258; taux bas SARON 99 | UBS, article du 3.11.2026, https://www.ubs.com/ch/de/services/guide/mortgages-and-financing/articles/saron-or-fixed-rate-mortgage.html (scénarios de taux UBS, non garantis) |
| SARON-hypothèque PostFinance: Compounded SARON 3 mois + marge individuelle à partir de 1.00 %, fixe sur la durée (3 ans); taux au 02.12.2026 | PostFinance, https://www.postfinance.ch/de/privat/finanzieren/hypotheken/saron-hypothek.html -> marge de base de l'outil: 1.0 % (hypothèse, modifiable) |
| L'endettement hypothécaire reste élevé en Suisse; banques tournées vers le marché intérieur exposées à une forte hausse des taux combinée à une baisse des prix immobiliers; vulnérabilités du marché résidentiel persistantes | BNS, Rapport sur la stabilité financière 2026 (2 juillet 2026), résumé: https://www.snb.ch/public/asset/en/www-snb-ch/publications/financial-stability-report/2026/stabrep_2026/publications1_en/stabrep_2026_es.en.pdf |

## Alternatives comparées (point exigé par le guide)
1. Tout SARON. 2. Tout fixe 10 ans. 3. Tout fixe 5 ans. 4. Mix optimisé (notre outil). 5. Règle simple "mix 50/50" (UBS/Comparis: combiner). Comparaison chiffrée: onglet Rétrospective et Validation.

## Résultats de l'outil v3 (calculés, reproductibles: 2000 trajectoires, graine 42, variations centrées, CVaR 95 %, marge 1,0 %, prêt 800 000, budget de risque 20 000; script `scripts/recompute_results.py`, à lancer depuis le dossier du projet)
Chaque ligne indique son moteur. Convention de paiement Saron: max(Saron, 0) + marge.
- Marche aléatoire seule: 76 % fixe 10 ans, 12 % fixe 1 an, 12 % Saron; intérêts attendus CHF 15 907; CVaR 20 000; prix fantôme 0,2454.
- Facteurs seuls: 100 % Saron; CHF 9 418; CVaR 17 940 dans ce modèle mais 33 750 dans la marche aléatoire.
- Robuste (défaut): 77 % fixe 10 ans, 15 % Saron, 6 % fixe 1 an, 2 % fixe 2 ans; CHF 15 618; CVaR 20 000 / 17 149; prix fantôme 0,333 (λ = 0,333 pour la marche aléatoire, 0 pour les facteurs); budget minimal faisable CHF 16 713.
- Stratégies simples, moyenne des deux modèles / stress: tout Saron 11 308 / 33 750; tout fixe 10 ans 16 713 / 16 713; 50/50 14 011 / 25 232.
- Sans retirer la tendance: robuste 51 % fixe 10 ans, 29 % fixe 1 an, 19 % Saron, 1 % fixe 5 ans; prix fantôme 0,837.
- Rejeu hors échantillon (18 départs semestriels 2013-2021, 5 ans observés, 1 000 trajectoires, intérêts reconstruits): mix robuste 46 476 CHF, 0 dépassement sur 18; tout Saron 47 903, 6; tout fixe 10 ans 70 455, 2; 50/50 59 179, 0; facteurs seuls: 6 dépassements; bootstrap seul: 46 074, 0. Périodes chevauchantes: pas 18 expériences indépendantes.
- Résidus KKT bruts (solution robuste): faisabilité 1,9e-14, stationnarité 3,6e-15, complémentarité 6e-17, écart primal-dual 1,6e-15.
- Vérifications: exemple à la main (w 0,375, coût 2,25 %, λ 0,25); cas robuste analytique à deux modèles (w = 3/13, coût 243/104, Σλ = 11/104); pente locale du coût = −Σλ (différences finies); grille exhaustive sans solveur; tout dans `tests/`.


## Cours officiel (Mathematics for Economics and Finance)
| Affirmation | Source |
| --- | --- |
| Conditions de Kuhn-Tucker (stationnarité, complémentarité, multiplicateurs ≥ 0), théorème 6.25 | N. Schürhoff, *Mathematics for Economics and Finance*, Université de Lausanne, version du 16 août 2025, §6.7 |
| Le multiplicateur de Lagrange est le prix fantôme | Même ouvrage, §6.6.6 |
| La pente du coût optimal par rapport au budget vaut −λ (théorème de l'enveloppe) | Même ouvrage, §6.9.3, théorème 6.38 |
