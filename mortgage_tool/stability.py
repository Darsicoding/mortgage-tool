"""Stabilité de l'allocation optimale: l'optimum est une quantité estimée, donc elle bouge quand les données ou le hasard changent.

Deux expériences, sur le même problème (même budget, même marge, même moteur de scénarios):
  - "graines": on garde tout l'historique et on change seulement le tirage aléatoire (bruit Monte-Carlo);
  - "histoire": on ne garde qu'une fenêtre aléatoire de l'historique (par exemple 12 ans sur 19), on recalibre le modèle et on
    réoptimise (incertitude sur ce que le passé nous apprend). Le point de départ des taux reste la courbe actuelle.
Pour chaque répétition on note l'allocation optimale, et le paiement de stress (CVaR) que subirait l'allocation de référence.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import curve as cv
import engines as en


@dataclass
class StabilityResult:
    W: np.ndarray            # (n_ok, 11) allocations optimales des répétitions faisables
    costs: np.ndarray        # coût attendu de chaque répétition (% du prêt par an)
    ref_cvar: np.ndarray     # CVaR de l'allocation de référence dans les scénarios de chaque répétition (% du prêt), pire des modèles
    n_total: int
    n_infeasible: int
    windows: list            # (début, fin) de chaque répétition faisable ("histoire") ou None
    mode: str


def _models(engine: str) -> list[str]:
    return ["bootstrap", "facteurs"] if engine == "robuste" else [engine]


def allocation_stability(curve: pd.DataFrame, engine: str, b_pct: float, alpha: float, active, *, mode: str = "histoire",
                         n_rep: int = 30, base_seed: int = 42, window_months: int = 150, center: bool = True,
                         margin: float = 1.0, horizon: int = 10, n_paths: int = 1000, floor_fixed: float = 0.5,
                         anchor_shift: float = 0.0, w_ref: np.ndarray | None = None, start=None, end=None) -> StabilityResult:
    """Répète l'optimisation `n_rep` fois. `b_pct`: budget en % du prêt. Les répétitions infaisables sont comptées à part."""
    if mode not in ("graines", "histoire"):
        raise ValueError("mode doit valoir 'graines' ou 'histoire'.")
    if n_rep < 2:
        raise ValueError("At least 2 repetitions are needed.")
    sub = curve
    if start is not None:
        sub = sub[sub.index >= pd.Timestamp(start)]
    if end is not None:
        sub = sub[sub.index <= pd.Timestamp(end)]
    T = len(sub)
    if mode == "histoire" and not 60 <= window_months <= T:
        raise ValueError(f"The window must be between 60 months and {T} months (the chosen period).")
    rng = np.random.default_rng(base_seed)
    names = _models(engine)
    Ws, costs, refs, wins, bad = [], [], [], [], 0
    for r in range(n_rep):
        seed = base_seed + 1 + r
        if mode == "histoire":
            i0 = int(rng.integers(0, T - window_months + 1))
            s_d, e_d = sub.index[i0], sub.index[i0 + window_months - 1]
        else:
            s_d, e_d = sub.index[0], sub.index[-1]
        try:
            Ps = [en.scenarios_by_engine(n, curve, s_d, e_d, center, margin, horizon, n_paths, seed, floor_fixed, anchor_shift) for n in names]
        except ValueError:
            bad += 1
            continue
        sol = cv.solve_cvar(Ps, b_pct, alpha, list(active))
        if sol is None:
            bad += 1
            continue
        Ws.append(sol.w)
        costs.append(sol.cost)
        if w_ref is not None:
            refs.append(max(cv.portfolio_cvar(P, w_ref, alpha) for P in Ps))
        wins.append((s_d, e_d) if mode == "histoire" else None)
    W = np.array(Ws) if Ws else np.empty((0, 11))
    return StabilityResult(W, np.array(costs), np.array(refs), n_rep, bad, wins, mode)


def summarize(res: StabilityResult, w_ref: np.ndarray | None = None) -> dict:
    """Résumé chiffré: fourchette par tranche, part des répétitions où la tranche dominante est la même, écart moyen à la référence."""
    if len(res.W) == 0:
        return {"n_ok": 0}
    W = res.W
    out = {"n_ok": len(W), "p10": np.percentile(W, 10, axis=0), "p50": np.percentile(W, 50, axis=0), "p90": np.percentile(W, 90, axis=0),
           "min": W.min(axis=0), "max": W.max(axis=0), "used": (W > 0.01).mean(axis=0)}
    if w_ref is not None:
        out["same_dominant"] = float((W.argmax(axis=1) == int(np.argmax(w_ref))).mean())
        out["l1_to_ref"] = float(0.5 * np.abs(W - w_ref).sum(axis=1).mean())      # part du prêt à déplacer en moyenne
        out["fixed_share"] = (W[:, 1:].sum(axis=1))
    return out
