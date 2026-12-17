"""
Version 2 du modèle: courbe de taux complète, tranches de toutes les échéances, risque de queue (CVaR).

Chaîne de calcul
  1. Données BNS: Saron + taux fixes publiés de 1 à 10 ans              -> curve_table
  2. Scénarios: variations mensuelles de TOUTE la courbe rééchantillonnées
     ensemble (corrélations réelles conservées)                           -> simulate_curve
  3. Taux annuel payé par chaque tranche, refinancement à l'échéance
     au taux simulé de la même échéance                                   -> tranche_rates
  4. Optimisation: min coût moyen sous contrainte de CVaR du paiement
     annuel maximal du mix (programme linéaire de Rockafellar-Uryasev)    -> solve_cvar
  5. Vérification indépendante (grille + formule directe du CVaR)         -> brute_force_grid, cvar_direct
  6. Rejeu historique hors échantillon                                    -> replay

CVaR_a(L): moyenne des (1-a) pires pertes. Avec 2000 scénarios et a = 95 %, c'est la moyenne des 100 pires.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

MATURITIES = list(range(1, 11))
TRANCHE_NAMES = ["SARON"] + [f"Fixed {m} year" + ("s" if m > 1 else "") for m in MATURITIES]
SARON_COL = "SARON (zimoma)"


def fixed_col(m: int) -> str:
    return f"Mortgage fixed {m} year" + ("s" if m > 1 else "") + " (zikrepro)"


# ------------------------------------------------------------------------------ données
def curve_table(df: pd.DataFrame) -> pd.DataFrame:
    """Tableau mensuel [Saron, 1..10 ans] (colonnes 0..10), lignes complètes seulement. Erreur claire si une série manque."""
    needed = [SARON_COL] + [fixed_col(m) for m in MATURITIES]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError("Missing series: " + ", ".join(missing) + ". Load both SNB files (zikrepro and zimoma).")
    out = df[needed].dropna()
    out.columns = TRANCHE_NAMES
    if not np.isfinite(out.to_numpy(float)).all():
        raise ValueError("Non-finite values in the rate series.")
    out = out.sort_index()
    if out.index.has_duplicates:
        raise ValueError("Duplicate dates in the series: ambiguous file, fix it before loading.")
    months = out.index.to_period("M")
    gaps = int((np.diff(months.asi8) != 1).sum()) if len(months) > 1 else 0
    if gaps:
        raise ValueError(f"{gaps} missing month(s) in the common series: monthly changes and replay years would be distorted. "
                         "Complete the data or shorten the period.")
    if len(out) < 60:
        raise ValueError(f"Only {len(out)} months common to the series: at least 60 are needed.")
    return out


def monthly_changes(curve: pd.DataFrame, start=None, end=None, center: bool = True) -> np.ndarray:
    """Variations mensuelles de toute la courbe (points de %), forme (T, 11). `center` retire la tendance moyenne."""
    sub = curve
    if start is not None:
        sub = sub[sub.index >= pd.Timestamp(start)]
    if end is not None:
        sub = sub[sub.index <= pd.Timestamp(end)]
    d = sub.sort_index().diff().dropna().to_numpy()
    if len(d) < 24:
        raise ValueError(f"Only {len(d)} monthly changes in the chosen period: at least 24 are needed.")
    return d - d.mean(axis=0) if center else d


# ------------------------------------------------------------------- convention de paiement
def saron_paid(saron, margin: float):
    """Taux payé sur la tranche Saron = max(Saron de marché, 0) + marge.

    Convention de produit unique, utilisée par la simulation, le choc déterministe et le rejeu: le paiement ne descend
    pas sous la marge quand le Saron est négatif (plancher contractuel, hypothèse du groupe). Les données étant
    mensuelles, c'est une approximation du Compounded SARON quotidien, appliquée mois par mois avant la moyenne annuelle."""
    return np.maximum(np.asarray(saron, float), 0.0) + margin


# ---------------------------------------------------------------------------- simulation
def simulate_curve(chg: np.ndarray, r0: np.ndarray, horizon_years: int = 10, n_paths: int = 2000, seed: int = 42,
                   floor_saron: float = 0.0, floor_fixed: float = 0.5) -> np.ndarray:
    """Niveaux simulés de la courbe, forme (n_paths, 12*horizon, 11), en % par an. Même mois historique pour toutes les séries."""
    if not 1 <= horizon_years <= 10:
        raise ValueError("The horizon must be between 1 and 10 years.")
    r0 = np.asarray(r0, float)
    rng = np.random.default_rng(seed)
    months = 12 * horizon_years
    idx = rng.integers(0, len(chg), size=(n_paths, months))
    floors = np.array([floor_saron] + [floor_fixed] * 10)
    lev = np.empty((n_paths, months, 11))
    cur = np.tile(r0, (n_paths, 1))
    for t in range(months):
        cur = np.maximum(floors, cur + chg[idx[:, t]])
        lev[:, t, :] = cur
    return lev


def tranche_rates(levels: np.ndarray, r0: np.ndarray, margin: float) -> np.ndarray:
    """Taux annuel payé par chaque tranche, forme (n_paths, horizon, 11) dans l'ordre [Saron, fixe 1..10 ans].

    Saron: moyenne sur l'année du Saron simulé + marge. Fixe m ans: taux publié à la date de départ, puis, tous les m ans,
    refinancement au taux simulé de la même échéance à cette date (sans marge ajoutée: ce sont des taux publiés).
    """
    n, months, _ = levels.shape
    H = months // 12
    P = np.empty((n, H, 11))
    P[:, :, 0] = saron_paid(levels[:, :, 0], margin).reshape(n, H, 12).mean(axis=2)
    for m in MATURITIES:
        for y in range(H):
            b = y // m
            P[:, y, m] = r0[m] if b == 0 else levels[:, 12 * b * m - 1, m]
    return P


def scenarios(chg, r0, margin, horizon_years=10, n_paths=2000, seed=42, floor_fixed=0.5) -> np.ndarray:
    return tranche_rates(simulate_curve(chg, r0, horizon_years, n_paths, seed, floor_fixed=floor_fixed), r0, margin)


def apply_shock(P: np.ndarray, r0: np.ndarray, shock: float, margin: float) -> np.ndarray:
    """Scénario déterministe d'hypothèse: tous les taux de marché montent de `shock` points dès le départ et y restent.
    Les taux fixes en cours ne bougent pas avant leur refinancement. Forme (H, 11)."""
    H = P.shape[1]
    out = np.empty((H, 11))
    out[:, 0] = saron_paid(r0[0] + shock, margin)
    for m in MATURITIES:
        for y in range(H):
            out[y, m] = r0[m] if y // m == 0 else r0[m] + shock
    return out


# ------------------------------------------------------------------------------ risque
def cvar_direct(z: np.ndarray, alpha: float = 0.95) -> float:
    """CVaR par la définition de Rockafellar-Uryasev: min_t { t + E[(z-t)+]/(1-alpha) }, évalué en chaque point z_i."""
    z = np.sort(np.asarray(z, float))
    s = len(z)
    if not 0 <= alpha < 1:
        raise ValueError("alpha must satisfy 0 <= alpha < 1.")
    if s == 0 or not np.isfinite(z).all():
        raise ValueError("Pertes vides ou non finies.")
    # E[(z-t)+] en t = z_i: somme des écarts au-dessus de z_i
    tail = np.cumsum(z[::-1])[::-1]                    # somme des z_j, j >= i
    above = tail - (s - np.arange(s)) * z              # somme des (z_j - z_i) pour j >= i
    return float(np.min(z + above / (s * (1 - alpha))))


def peak_payment(P: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Taux annuel maximal payé sur l'horizon, un chiffre par trajectoire."""
    return (P @ np.asarray(w)).max(axis=1)


def portfolio_cvar(P, w, alpha=0.95) -> float:
    return cvar_direct(peak_payment(P, w), alpha)


def expected_rate(P, w) -> float:
    return float((P @ np.asarray(w)).mean())


# ----------------------------------------------------------------------- optimisation
@dataclass
class CVaRSolution:
    w: np.ndarray        # parts par tranche
    cost: float          # taux annuel moyen attendu du mix (% par an), moyenne sur les modèles
    cvar: float          # CVaR du taux annuel maximal du mix (% par an), le plus élevé des modèles
    lam: float           # prix fantôme: baisse du coût attendu par point de budget en plus
    binding: bool        # budget saturé ?
    reduced: np.ndarray | None = None   # coûts réduits par tranche (>= 0, nuls si la tranche est utilisée)
    mu: float = 0.0                      # multiplicateur de la contrainte Σ w = 1
    cvars: tuple = ()                    # CVaR du mix dans chaque modèle
    lams: tuple = ()                     # multiplicateur du budget de chaque modèle (λ_m ≥ 0), valeurs brutes
    diag: dict | None = None             # résidus KKT calculés sur les valeurs brutes du solveur (voir solve_cvar)


class SolverError(RuntimeError):
    """Le solveur a échoué pour une raison autre que l'infaisabilité (limite d'itérations, problème numérique)."""


def _as_list(P):
    return list(P) if isinstance(P, (list, tuple)) else [P]


def _build_multi(Ps: list, alpha: float, cols: list[int], with_z: bool = False):
    """Variables: w (k), t_m (M), u_{m,s}, [z]. Lignes de risque d'abord (une par modèle), puis P[s,y]·w - t_m - u_ms <= 0."""
    k, M = len(cols), len(Ps)
    sizes = [P.shape[0] for P in Ps]
    n_u = sum(sizes)
    n_var = k + M + n_u + (1 if with_z else 0)
    risk_rows, blocks = [], []
    off = 0
    for m_i, P in enumerate(Ps):
        n, H = P.shape[0], P.shape[1]
        Pa = P[:, :, cols].reshape(n * H, k)
        t_col = sparse.csr_matrix((n * H, M)); t_col = t_col.tolil(); t_col[:, m_i] = -1; t_col = t_col.tocsr()
        u_blk = sparse.kron(-sparse.identity(n), np.ones((H, 1)), format="csr")
        left = sparse.csr_matrix((n * H, off)); right = sparse.csr_matrix((n * H, n_u - off - n))
        blocks.append(sparse.hstack([sparse.csr_matrix(Pa), t_col, left, u_blk, right] + ([sparse.csr_matrix((n * H, 1))] if with_z else []), format="csr"))
        row = np.zeros(n_var)
        row[k + m_i] = 1.0
        row[k + M + off: k + M + off + n] = 1.0 / ((1 - alpha) * n)
        if with_z:
            row[-1] = -1.0
        risk_rows.append(row)
        off += n
    R = sparse.csr_matrix(np.array(risk_rows))
    A = sparse.vstack(blocks, format="csr")
    bounds = [(0, None)] * k + [(None, None)] * M + [(0, None)] * n_u + ([(None, None)] if with_z else [])
    eq_row = np.zeros(n_var); eq_row[:k] = 1.0
    return R, A, bounds, sparse.csr_matrix(eq_row[None, :]), n_var


def min_feasible_budget(P, alpha: float = 0.95, active=None, return_w: bool = False):
    """Plus petit budget (CVaR, % par an) atteignable par un mix dans TOUS les modèles: en dessous, aucun mix n'est faisable."""
    Ps = _as_list(P)
    if not 0 <= alpha < 1:
        raise ValueError("alpha must satisfy 0 <= alpha < 1.")
    K = Ps[0].shape[2]
    cols = list(range(K)) if active is None else list(active)
    R, A, bounds, E, n_var = _build_multi(Ps, alpha, cols, with_z=True)
    c = np.zeros(n_var); c[-1] = 1.0
    A_ub = sparse.vstack([R, A], format="csr")
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(A_ub.shape[0]), A_eq=E, b_eq=[1.0], bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError("The minimum budget computation failed: " + res.message)
    if return_w:
        K = Ps[0].shape[2]
        w = np.zeros(K)
        w[cols] = np.clip(res.x[:len(cols)], 0, None)
        return float(res.fun), w / w.sum()
    return float(res.fun)


def solve_cvar(P, b: float, alpha: float = 0.95, active=None) -> CVaRSolution | None:
    """min  E[taux du mix]   s.c.  CVaR_alpha(taux annuel maximal du mix) <= b  (dans chaque modèle),  sum(w)=1,  w>=0.

    `P`: un tableau de scénarios (n, H, 11) ou une liste de tableaux (un par modèle: optimisation robuste, le budget doit tenir
    dans tous les modèles; l'objectif est le coût attendu moyen). Programme linéaire de Rockafellar-Uryasev:
    variables w, t_m, u_{m,s};  u_{m,s} >= P_m[s,y]·w - t_m;  u >= 0;  t_m + sum_s u_{m,s}/((1-alpha) S_m) <= b.
    Le prix fantôme est la somme des multiplicateurs des contraintes de budget. None si le budget est infaisable.
    """
    Ps = _as_list(P)
    if not 0 <= alpha < 1:
        raise ValueError("alpha must satisfy 0 <= alpha < 1.")
    K = Ps[0].shape[2]
    cols = list(range(K)) if active is None else list(active)
    if not cols:
        raise ValueError("No tranche allowed.")
    k, M = len(cols), len(Ps)
    R, A, bounds, E, n_var = _build_multi(Ps, alpha, cols)
    c = np.zeros(n_var)
    c[:k] = np.mean([Pm[:, :, cols].reshape(-1, k).mean(axis=0) for Pm in Ps], axis=0)
    A_ub = sparse.vstack([R, A], format="csr")
    b_ub = np.concatenate([np.full(M, b), np.zeros(A.shape[0])])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=E, b_eq=[1.0], bounds=bounds, method="highs")
    if res.status == 2:                       # infaisable: aucun mix ne respecte le budget
        return None
    if not res.success:                       # limite d'itérations, problème numérique...: ce n'est PAS de l'infaisabilité
        raise SolverError(f"The solver failed (status {res.status}): {res.message}")
    x = res.x
    w_raw = x[:k]
    w = np.zeros(K)
    w[cols] = np.clip(w_raw, 0, None)
    w /= w.sum()
    ineq = np.asarray(res.ineqlin.marginals)              # d(obj)/d(second membre), <= 0
    z = float(res.eqlin.marginals[0])                      # multiplicateur de sum(w) = 1 (convention: d obj / d b_eq)
    low = np.asarray(res.lower.marginals)                  # coûts réduits des variables bornées (>= 0)
    lams = tuple(float(-v) for v in ineq[:M])
    lam = float(sum(lams))
    reduced = np.full(K, np.nan)
    reduced[cols] = low[:k]
    cvars = tuple(portfolio_cvar(Pm, w, alpha) for Pm in Ps)
    # Résidus KKT sur les valeurs BRUTES (rien n'est tronqué avant le test).
    # Lagrangien: c·x + Σ η_i (A_i x - b_i) + ζ (e·x - 1) - Σ ν_j x_j, avec η = -ineq >= 0, ζ = -z, ν = low >= 0 (bornes inférieures).
    stat = c - A_ub.T @ ineq - z * np.asarray(E.todense()).ravel() - low           # stationnarité: doit être nulle
    slack = b_ub - A_ub @ x
    lower_idx = [i for i, bd in enumerate(bounds) if bd[0] == 0]
    diag = {
        "primal feasibility": float(max(0.0, np.max(A_ub @ x - b_ub), abs(x[:k].sum() - 1), -min(x[i] for i in lower_idx))),
        "dual feasibility": float(max(0.0, np.max(ineq), -np.min(low[lower_idx]))),
        "stationarity": float(np.max(np.abs(stat))),
        "complementarity": float(max(np.max(np.abs(ineq * slack)), np.max(np.abs(low[lower_idx] * x[lower_idx])))),
        "primal-dual gap": float(abs(float(c @ x) - (z + float(b_ub @ ineq)))),
        "weight truncation": float(np.max(np.abs(w_raw - w[cols]))),
    }
    return CVaRSolution(w=w, cost=float(res.fun), cvar=max(cvars), lam=lam, binding=max(cvars) > b - 1e-6, reduced=reduced,
                        mu=z, cvars=cvars, lams=lams, diag=diag)


def brute_force_grid(P: np.ndarray, b: float, alpha: float = 0.95, step: float = 0.05, active=None):
    """Vérification indépendante: teste toutes les répartitions sur une grille (pas `step`) avec la formule directe du CVaR,
    SANS programme linéaire. Retourne (meilleur coût, meilleures parts) parmi les répartitions qui respectent le budget."""
    K = P.shape[2]
    cols = list(range(K)) if active is None else list(active)
    k = len(cols)
    steps = int(round(1 / step))
    best, best_w = np.inf, None

    def compositions(total, parts):
        if parts == 1:
            yield (total,)
            return
        for i in range(total + 1):
            for rest in compositions(total - i, parts - 1):
                yield (i,) + rest

    mean_rate = P.mean(axis=(0, 1))
    for comp in compositions(steps, k):
        w = np.zeros(K)
        w[cols] = np.array(comp) / steps
        cost = float(mean_rate @ w)
        if cost >= best:
            continue
        if portfolio_cvar(P, w, alpha) <= b + 1e-9:
            best, best_w = cost, w
    return best, best_w


def frontier(P: np.ndarray, budgets, alpha: float = 0.95, active=None) -> list[tuple[float, float, np.ndarray]]:
    out = []
    for b in budgets:
        s = solve_cvar(P, b, alpha, active)
        if s is not None:
            out.append((float(b), s.cost, s.w))
    return out


# --------------------------------------------------------------------------- rejeu hors échantillon
def replay(curve: pd.DataFrame, start, w: np.ndarray, loan: float, margin: float, years: int | None = None):
    """Coût réel observé d'un mix choisi au mois `start`, avec les taux réellement observés ensuite.

    Retourne un tableau (année, paiement annuel en % pour chaque tranche et pour le mix, en CHF pour le mix), ou lève une
    erreur si les données observées ne couvrent pas l'horizon. Les refinancements prévus après la fin des données sont ignorés
    (l'horizon est coupé à la dernière année complète observée).
    """
    start = pd.Timestamp(start).to_period("M").to_timestamp()
    after = curve[curve.index >= start]
    if len(after) < 13:
        raise ValueError("Not enough observations after the start date (at least 12 months are needed).")
    H = (len(after) - 1) // 12 if years is None else years
    if len(after) - 1 < 12 * H or H < 1:
        raise ValueError("Insufficient data for this horizon.")
    r0 = after.iloc[0].to_numpy()
    rows = []
    for y in range(H):
        row = np.empty(11)
        block = after.iloc[12 * y + 1: 12 * y + 13]          # 12 mois observés après la date de départ
        row[0] = saron_paid(block.iloc[:, 0].to_numpy(), margin).mean()
        for m in MATURITIES:
            b = y // m
            row[m] = r0[m] if b == 0 else after.iloc[12 * b * m, m]
        rows.append(row)
    R = np.array(rows)                                         # (H, 11)
    mix = R @ np.asarray(w)
    df = pd.DataFrame(R, columns=TRANCHE_NAMES, index=[f"Year {y+1}" for y in range(H)])
    df["Mix"] = mix
    df["Mix (CHF)"] = mix / 100 * loan
    return df


# ------------------------------------------------------------------ rejeu systématique (walk-forward)
def walk_forward(curve: pd.DataFrame, starts, loan: float, budget_chf: float, margin: float, years: int,
                 alpha: float = 0.95, center: bool = True, floor_fixed: float = 0.5, n_paths: int = 1000,
                 seed: int = 42, active=None, strategies: dict | None = None, scenario_fn=None) -> pd.DataFrame:
    """Pour chaque date de départ: le mix optimal est calculé avec les seules données jusqu'à cette date, puis on mesure
    ce qui s'est réellement passé pendant `years` ans. Une ligne par date et par stratégie (y compris "Optimal mix").

    Columns: Start, Strategy, Interest (CHF, observed total), Max yearly payment (CHF), Exceeds budget (bool).
    Les dates exclues sont listées avec leur motif dans `df.attrs["exclusions"]`.
    `scenario_fn(hist, margin, years, n_paths, seed, floor_fixed)` -> scénarios (ou liste de modèles) calculés avec l'historique `hist`
    seulement; par défaut, le bootstrap. Seules les observations <= date de départ servent à calibrer.
    """
    b = budget_chf / loan * 100
    rows, excluded = [], []
    for start in starts:
        hist = curve[curve.index <= pd.Timestamp(start)]
        try:
            if scenario_fn is None:
                chg = monthly_changes(hist, None, None, center)
                P = scenarios(chg, hist.iloc[-1].to_numpy(), margin, years, n_paths, seed, floor_fixed)
            else:
                P = scenario_fn(hist, margin, years, n_paths, seed, floor_fixed)
            sol = solve_cvar(P, b, alpha, active)
            if sol is None:
                excluded.append((pd.Timestamp(start), "infeasible budget at this date"))
                continue
            strat = dict(strategies or {})
            strat["Optimal mix"] = sol.w
            for name, w in strat.items():
                res = replay(curve, start, w, loan, margin, years)
                pay = res["Mix (CHF)"] if name == "Optimal mix" else (res.iloc[:, :11].to_numpy() @ np.asarray(w)) / 100 * loan
                pay = np.asarray(pay, float)
                rows.append({"Start": pd.Timestamp(start), "Strategy": name, "Interest (CHF)": float(pay.sum()),
                             "Max yearly payment (CHF)": float(pay.max()), "Exceeds budget": bool(pay.max() > budget_chf + 1e-6)})
        except ValueError as e:
            excluded.append((pd.Timestamp(start), f"insufficient data: {e}"))
        except SolverError as e:
            excluded.append((pd.Timestamp(start), f"numerical failure: {e}"))
    out = pd.DataFrame(rows)
    out.attrs["exclusions"] = excluded
    return out
