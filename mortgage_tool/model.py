"""
Modèle: répartition optimale d'une hypothèque entre Saron, fixe 5 ans et fixe 10 ans.

Chaîne de calcul
  1. Données BNS (taux mensuels, en % par an)            -> read_snb_csv / monthly_changes
  2. Scénarios de taux par rééchantillonnage historique  -> simulate_rates
  3. Deux chiffres par tranche: taux moyen c_j et taux de stress q_j -> tranche_stats
  4. Optimisation sous contrainte (Kuhn-Tucker)           -> solve_allocation
  5. Vérification indépendante (énumération de sommets)   -> solve_by_enumeration
  6. Rétrospective sur observations réelles               -> backtest

Hypothèses de modélisation (à rappeler dans la vidéo et dans la partie "limites"):
  - prêt non amorti: les intérêts annuels sont taux x montant;
  - le fixe 5 ans est refinancé après 5 ans au taux fixe 5 ans simulé à ce moment-là;
  - le Saron suit sa marche historique rééchantillonnée, plancher à `floor_saron`;
  - le paiement en stress d'un mix = moyenne pondérée des taux de stress des tranches
    (approximation conservatrice, comparée au vrai percentile du mix dans l'app).
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog

TRANCHES = ["SARON", "Fixed 5 years", "Fixed 10 years"]


# --------------------------------------------------------------------------- données
def read_snb_csv(file, name: str = "serie") -> pd.DataFrame:
    """Lit un export CSV du portail de données de la BNS (data.snb.ch).

    Format attendu: quelques lignes de métadonnées, puis un en-tête
    `Date;D0;D1;...;Value` (séparateur ; ou ,). Retourne un tableau mensuel
    (index = premier jour du mois), une colonne par série: "<name>|<D0>|<D1>...".
    """
    raw = file.read() if hasattr(file, "read") else open(file, "rb").read()
    text = raw.decode("utf-8-sig", errors="replace") if isinstance(raw, bytes) else raw
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        low = line.replace('"', "").strip().lower()
        if low.startswith("date") and "value" in low:
            start = i
            break
    if start is None:
        raise ValueError("Header 'Date ... Value' not found: this file is not an SNB CSV export.")
    header = lines[start]
    sep = ";" if header.count(";") >= header.count(",") else ","
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])), sep=sep)
    df.columns = [c.strip() for c in df.columns]
    dims = [c for c in df.columns if c not in ("Date", "Value")]
    df["Date"] = pd.to_datetime(df["Date"].astype(str).str.strip(), errors="coerce")
    df["Value"] = pd.to_numeric(df["Value"].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    df = df.dropna(subset=["Date", "Value"])
    if df.empty:
        raise ValueError("Aucune observation exploitable dans ce fichier.")
    df["Date"] = df["Date"].dt.to_period("M").dt.to_timestamp()
    label = df[dims].astype(str).agg("|".join, axis=1) if dims else pd.Series("valeur", index=df.index)
    df["label"] = name + "|" + label if dims else name
    wide = df.pivot_table(index="Date", columns="label", values="Value", aggfunc="mean").sort_index()
    return wide


# Séries du cube zikrepro (taux hypothécaires publiés, moyenne non pondérée = D0 "M"), codes lus en
# comparant le CSV au tableau du portail (voir DATA_PROVENANCE.md).
SNB_MORTGAGE_CODES = {"MV": "variable", "11": "fixed 1 year", "20": "fixed 2 years", "30": "fixed 3 years", "40": "fixed 4 years",
                      "50": "fixed 5 years", "60": "fixed 6 years", "70": "fixed 7 years", "80": "fixed 8 years", "9": "fixed 9 years",
                      "10": "fixed 10 years"}


def friendly_snb_columns(wide: pd.DataFrame) -> pd.DataFrame:
    """Garde les séries utiles de zikrepro / zimoma et leur donne un nom lisible. Autres colonnes inchangées
    si aucun code connu n'est trouvé (autre type de fichier)."""
    rename = {}
    for c in wide.columns:
        parts = c.split("|")
        if parts[0] == "zikrepro" and len(parts) == 3 and parts[1] == "M" and parts[2] in SNB_MORTGAGE_CODES:
            rename[c] = f"Mortgage {SNB_MORTGAGE_CODES[parts[2]]} (zikrepro)"
        elif parts[0] == "zimoma" and parts[1:] == ["SARON"]:
            rename[c] = "SARON (zimoma)"
    if not rename:
        return wide
    return wide[list(rename)].rename(columns=rename)


def monthly_changes(df: pd.DataFrame, cols: list[str], start=None, end=None) -> np.ndarray:
    """Variations mensuelles (points de pourcentage) des colonnes choisies, lignes complètes seulement."""
    sub = df[cols]
    if start is not None:
        sub = sub[sub.index >= pd.Timestamp(start)]
    if end is not None:
        sub = sub[sub.index <= pd.Timestamp(end)]
    d = sub.sort_index().diff().dropna()
    if len(d) < 24:
        raise ValueError(f"Only {len(d)} monthly changes in the chosen period: at least 24 are needed.")
    return d.to_numpy()


def center_changes(chg: np.ndarray) -> np.ndarray:
    """Retire la tendance moyenne des variations mensuelles (volatilité et corrélation inchangées).

    Sans cela, le rééchantillonnage reprend la dérive de l'échantillon: sur 2008-2026 les taux ont
    surtout baissé, et les scénarios supposeraient qu'ils continuent de baisser.
    """
    return chg - chg.mean(axis=0)


def synthetic_demo(seed: int = 7) -> pd.DataFrame:
    """DONNÉES SYNTHÉTIQUES pour tester l'interface. Ce ne sont PAS des observations."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2008-01-01", "2026-10-01", freq="MS")
    n = len(idx)
    t = 2008 + np.arange(n) / 12.0

    def ar1(sd, phi=0.9):
        e, x = rng.normal(0, sd, n), np.zeros(n)
        for i in range(1, n):
            x[i] = phi * x[i - 1] + e[i]
        return x

    # régimes inventés: baisse, taux nuls ou négatifs, remontée, nouvelle détente
    saron = np.interp(t, [2008, 2009.5, 2015, 2022, 2023.7, 2026.8], [2.5, 0.2, -0.75, -0.7, 1.7, 0.0]) + ar1(0.04)
    r5 = np.interp(t, [2008, 2012, 2020, 2022, 2023.5, 2026.8], [3.8, 1.6, 0.9, 1.5, 2.8, 1.7]) + ar1(0.04)
    r10 = r5 + 0.28 + ar1(0.02)
    saron, r5, r10 = saron - saron[-1], r5 - r5[-1] + 1.70, r10 - r10[-1] + 1.98   # dernier point: 0 %, 1.70 %, 1.98 %
    return pd.DataFrame({"SYNTH|SARON": saron, "SYNTH|Fixed 5 years": r5, "SYNTH|Fixed 10 years": r10}, index=idx)


# ------------------------------------------------------------------------ simulation
def simulate_rates(
    chg_saron: np.ndarray,
    chg_r5: np.ndarray,
    saron0: float,
    r5_0: float,
    r10_0: float,
    margin: float,
    horizon_years: int = 10,
    n_paths: int = 2000,
    seed: int = 42,
    floor_saron: float = 0.0,
    floor_fixed: float = 0.5,
) -> np.ndarray:
    """Taux annuels par tranche et par trajectoire, forme (n_paths, horizon, 3) en % par an.

    Chaque mois simulé reprend la variation d'un mois historique tiré au hasard; le Saron et le
    taux fixe 5 ans reçoivent la MÊME date historique, ce qui conserve leur corrélation.
    """
    if not 1 <= horizon_years <= 10:
        raise ValueError("The horizon must be between 1 and 10 years (the fixed 10-year covers 10 years).")
    if len(chg_saron) != len(chg_r5):
        raise ValueError("The two series of changes must have the same length.")
    rng = np.random.default_rng(seed)
    months = 12 * horizon_years
    idx = rng.integers(0, len(chg_saron), size=(n_paths, months))
    d_s, d_r = chg_saron[idx], chg_r5[idx]
    s = np.full(n_paths, float(saron0))
    r = np.full(n_paths, float(r5_0))
    S = np.empty((n_paths, months))
    R = np.empty((n_paths, months))
    for t in range(months):
        s = np.maximum(floor_saron, s + d_s[:, t])
        r = np.maximum(floor_fixed, r + d_r[:, t])
        S[:, t], R[:, t] = s, r
    saron_annual = (S + margin).reshape(n_paths, horizon_years, 12).mean(axis=2)
    fixed5 = np.full((n_paths, horizon_years), float(r5_0))
    if horizon_years > 5:
        fixed5[:, 5:] = R[:, 59][:, None]  # refinancement à 5 ans au taux fixe 5 ans simulé
    fixed10 = np.full((n_paths, horizon_years), float(r10_0))
    return np.stack([saron_annual, fixed5, fixed10], axis=2)


def tranche_stats(paths: np.ndarray, stress_pct: float = 95.0) -> tuple[np.ndarray, np.ndarray]:
    """c_j: taux annuel moyen attendu; q_j: percentile `stress_pct` du taux annuel maximal (stress)."""
    c = paths.mean(axis=(0, 1))
    q = np.percentile(paths.max(axis=1), stress_pct, axis=0)
    return c, q


def total_cost_chf(paths: np.ndarray, w: np.ndarray, loan: float) -> np.ndarray:
    """Intérêts totaux sur l'horizon (CHF), un chiffre par trajectoire. Prêt non amorti."""
    return loan / 100.0 * (paths @ np.asarray(w)).sum(axis=1)


def mix_stress_rate(paths: np.ndarray, w: np.ndarray, stress_pct: float = 95.0) -> float:
    """Vrai percentile du taux annuel maximal du mix (pour comparer à l'approximation q·w)."""
    return float(np.percentile((paths @ np.asarray(w)).max(axis=1), stress_pct))


# ------------------------------------------------------------------------ optimisation
@dataclass
class Solution:
    w: np.ndarray       # parts par tranche
    cost: float         # taux moyen attendu du mix, en % par an
    lam: float          # multiplicateur du budget: baisse du coût par unité de budget en plus
    binding: bool       # la contrainte de budget est-elle active ?


def solve_allocation(c, q, b: float) -> Solution | None:
    """min c.w  s.c.  q.w <= b,  sum(w) = 1,  w >= 0   (c, q, b en % par an).

    Programme linéaire résolu avec HiGHS; le multiplicateur de la contrainte de budget
    est lu dans les marginales duales (condition de complémentarité: lam > 0 => contrainte active).
    None si le budget est inférieur au minimum faisable min(q).
    """
    c, q = np.asarray(c, float), np.asarray(q, float)
    res = linprog(
        c, A_ub=[q], b_ub=[b], A_eq=[np.ones_like(c)], b_eq=[1.0],
        bounds=[(0, None)] * len(c), method="highs",
    )
    if not res.success:
        return None
    lam = max(0.0, float(-res.ineqlin.marginals[0]))
    w = np.clip(res.x, 0, None)
    return Solution(w=w / w.sum(), cost=float(res.fun), lam=lam, binding=abs(float(q @ w) - b) < 1e-7)


def solve_by_enumeration(c, q, b: float, eps: float = 1e-4) -> Solution | None:
    """Même problème, résolu SANS solveur: le minimum d'un PL est en un sommet, donc on teste
    les sommets (une tranche seule, ou un mélange de deux tranches qui sature le budget).
    Sert de vérification indépendante de `solve_allocation`.
    """
    c, q = np.asarray(c, float), np.asarray(q, float)
    n = len(c)

    def best(bb):
        cands = []
        for j in range(n):
            if q[j] <= bb + 1e-12:
                w = np.zeros(n); w[j] = 1.0
                cands.append((c @ w, w))
        for i in range(n):
            for j in range(n):
                if i != j and abs(q[i] - q[j]) > 1e-12:
                    wi = (bb - q[j]) / (q[i] - q[j])
                    if 0.0 <= wi <= 1.0:
                        w = np.zeros(n); w[i] = wi; w[j] = 1.0 - wi
                        cands.append((c @ w, w))
        return min(cands, key=lambda t: t[0]) if cands else None

    s0 = best(b)
    if s0 is None:
        return None
    s1 = best(b + eps)
    lam = max(0.0, (s0[0] - s1[0]) / eps) if s1 else 0.0
    return Solution(w=s0[1], cost=float(s0[0]), lam=lam, binding=abs(float(q @ s0[1]) - b) < 1e-7)


def frontier(c, q, b_grid) -> list[tuple[float, float]]:
    """Coût attendu optimal pour une grille de budgets (les budgets infaisables sont ignorés)."""
    out = []
    for b in b_grid:
        s = solve_allocation(c, q, b)
        if s is not None:
            out.append((float(b), s.cost))
    return out


# -------------------------------------------------------------------- rétrospective
def backtest(df: pd.DataFrame, cols: dict, start, loan: float, margin: float, horizon_years: int):
    """Coût réel d'un prêt pris au mois `start`, avec les taux observés (traçable mois par mois).

    cols = {"saron": colonne, "r5": colonne, "r10": colonne}.
    Retourne (coûts en CHF par stratégie, tableau des observations utilisées).
    """
    months = 12 * horizon_years
    start = pd.Timestamp(start).to_period("M").to_timestamp()
    window = pd.date_range(start, periods=months, freq="MS")
    sub = df[[cols["saron"], cols["r5"], cols["r10"]]].reindex(window)
    if sub.isna().any().any():
        raise ValueError("Missing data over the requested window: choose an earlier start date or a shorter horizon.")
    sub.columns = ["saron", "r5", "r10"]
    saron_cost = float(((sub["saron"] + margin) / 100 * loan / 12).sum())
    r5_start = float(sub["r5"].iloc[0])
    if horizon_years > 5:
        r5_refi = float(sub["r5"].iloc[59])
        fixed5_cost = loan / 100 * (5 * r5_start + (horizon_years - 5) * r5_refi)
    else:
        fixed5_cost = loan / 100 * horizon_years * r5_start
    fixed10_cost = loan / 100 * horizon_years * float(sub["r10"].iloc[0])
    return {"SARON": saron_cost, "Fixed 5 years": fixed5_cost, "Fixed 10 years": fixed10_cost}, sub


def backtest_table(df, cols, loan, margin, horizon_years) -> pd.DataFrame:
    """Coût réel de chaque stratégie pour toutes les dates de début faisables."""
    rows = []
    for start in df.index:
        try:
            costs, _ = backtest(df, cols, start, loan, margin, horizon_years)
        except ValueError:
            continue
        rows.append({"Start": start, **costs})
    return pd.DataFrame(rows).set_index("Start") if rows else pd.DataFrame(columns=["SARON", "Fixed 5 years", "Fixed 10 years"])
