# Réponse à l'audit externe (ChatGPT, 3 déc. 2026): constat → modification → preuve

L'audit a été relu contre le code avant toute modification. Tests: `python3 -m pytest -q` → 56 passés. Les cas de `tests/test_audit.py` sont synthétiques ou analytiques: ils valident les mathématiques et le logiciel, pas les résultats BNS.

| ID | Constat (vérifié par lecture du code) | Modification | Preuve |
| --- | --- | --- | --- |
| C1 | Plancher Saron en simulation, pas dans rejeu/choc | `curve.saron_paid` = max(Saron, 0) + marge, utilisée par simulation, choc et rejeu | `test_saron_convention_is_common_...`, `test_saron_paid_crosses_zero`; rejeu recalculé |
| C2 | Trous de calendrier non contrôlés | `curve_table` refuse trous, doublons, valeurs non finies | `test_calendar_gaps_duplicates_and_nan_rejected`; données BNS contiguës (227 mois) |
| C3 | Échec solveur affiché « budget trop bas » | `SolverError` distinct de l'infaisabilité (`None`) | `test_infeasible_returns_none_not_error` |
| C4/A1 | Diagnostics KKT tronqués, Lagrangien à un seul modèle | `CVaRSolution.diag`: résidus sur valeurs brutes; Lagrangien complet affiché | `test_two_model_robust_closed_form`, onglet KKT |
| C5 | alpha non validé | validation aux frontières du moteur | `test_invalid_alpha_and_inputs_rejected` |
| C6 | Grille limitée à un modèle | Périmètre affiché; cas robuste vérifié analytiquement | T03 analytique; **reste** à étendre la grille à deux modèles |
| C7 | Rejeu seulement bootstrap, exclusions silencieuses | `scenario_fn` (bootstrap, facteurs, robuste), journal des exclusions, libellés « reconstruits » | `test_walk_forward_only_sees_the_past_and_logs_exclusions` |
| C8/A4 | « tout fixe le plus sûr » figé | `min_feasible_budget(return_w=True)`, texte calculé | `test_min_budget_can_be_a_mix` |
| E1 | État initial du modèle à facteurs périmé | `engines.with_initial_state` | `test_factor_model_initial_state_...` |
| E2 | « Cible long terme » = translation immédiate | l'état de départ reste la courbe actuelle, convergence vers la cible | `test_anchor_shift_keeps_time_zero_state_...` |
| E3 | Innovations AR(1) non centrées | centrage | `test_factor_innovations_are_centered` |
| E4 | Historique constant: phi non fini | rejet avec message | `test_constant_history_rejected_with_message` |
| A2 | Moteur factoriel exigé même en bootstrap; listes vides | moteur factoriel optionnel; garde sur le rejeu | tests AppTest |
| A3 | « Plafond supportable » ambigu | « Budget de risque: CVaR du maximum annuel des intérêts » | interface |
| A7 | Export sans manifeste | rapport HTML avec manifeste (MD5, paramètres, versions) | onglet Données |

**Non traité (honnêtement)**: comparaison réelle avec une IA (le groupe doit exécuter le prompt de `AI_COMPARISON.md` et conserver la réponse); validation hors échantillon sur plus de trajectoires et plusieurs graines; allocation simplifiée à 2-3 tranches avec surcoût; certification du mapping des codes BNS 40/60/80/9 sur le portail (les séries 4, 6, 8, 9 ans sont déduites par ordre); grille exhaustive à deux modèles; graphiques HTML du rapport qui utilisent un CDN (connexion nécessaire).

**Divergence avec l'audit**: l'audit lit « robustesse universelle »; nous revendiquons seulement un budget tenu dans deux modèles choisis (objectif: moyenne des coûts). Le point A5 « prix de la prudence » garde son nom exact (écart à des optima propres à chaque modèle).
