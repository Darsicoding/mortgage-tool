"""
Générateurs de scénarios de la courbe des taux (Saron + fixes de 1 à 10 ans).

Deux moteurs, pour mesurer le risque de modèle:
  1. "bootstrap": marche aléatoire. On rééchantillonne des mois entiers de variations passées (curve.simulate_curve).
  2. "facteurs": modèle à facteurs avec retour à la moyenne.
       - ACP des niveaux de la courbe: 3 facteurs (niveau, pente, courbure) expliquent plus de 99 % de la variance;
       - chaque facteur suit un AR(1) estimé par moindres carrés: f[t+1] = phi f[t] + eps[t+1];
       - les chocs eps sont rééchantillonnés ENSEMBLE (simulation historique filtrée): queues épaisses et corrélations conservées;
       - niveaux = mu + B' f (+ écart idiosyncratique initial qui s'éteint), plancher appliqué après coup.
     mu est la moyenne historique des taux (ancre de long terme, hypothèse: décalage `anchor_shift` modifiable).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

import curve as cv


@dataclass
class FactorModel:
    mu: np.ndarray        # (11,) moyenne historique
    B: np.ndarray         # (k, 11) chargements
    phi: np.ndarray       # (k,) coefficients AR(1) mensuels
    eps: np.ndarray       # (T-1, k) chocs historiques des facteurs
    explained: np.ndarray  # (k,) part de variance expliquée
    resid_std: np.ndarray  # (11,) écart-type des résidus idiosyncratiques
    f0: np.ndarray        # (k,) facteurs à la dernière date
    e0: np.ndarray        # (11,) écart idiosyncratique à la dernière date

    def half_life_months(self) -> np.ndarray:
        with np.errstate(all="ignore"):
            return np.where((self.phi > 0) & (self.phi < 1), np.log(0.5) / np.log(self.phi), np.inf)


def fit_factor_model(curve: pd.DataFrame, k: int = 3, phi_cap: float = 0.995) -> FactorModel:
    X = curve.to_numpy(float)
    if len(X) < 60:
        raise ValueError("At least 60 months are needed to calibrate the factor model.")
    if not np.isfinite(X).all():
        raise ValueError("Valeurs non finies dans la courbe.")
    mu = X.mean(axis=0)
    Z = X - mu
    if np.linalg.matrix_rank(Z, tol=1e-9) < k or Z.std(axis=0).min() < 1e-9:
        raise ValueError("Constant or too low-rank history to estimate the factor model: widen the period.")
    _, S, Vt = np.linalg.svd(Z, full_matrices=False)
    B = Vt[:k]
    F = Z @ B.T                                           # (T, k)
    if (F[:-1] ** 2).sum(axis=0).min() < 1e-12:
        raise ValueError("Constant factor: factor model not identifiable over this period.")
    phi = np.array([(F[:-1, j] @ F[1:, j]) / (F[:-1, j] @ F[:-1, j]) for j in range(k)])
    phi = np.clip(phi, -phi_cap, phi_cap)                  # on interdit la racine unitaire (explosion ou marche aléatoire exacte)
    eps = F[1:] - F[:-1] * phi
    eps = eps - eps.mean(axis=0)                           # innovations centrées: l'ancre stationnaire reste exactement mu
    R = Z - F @ B
    return FactorModel(mu=mu, B=B, phi=phi, eps=eps, explained=(S ** 2 / np.sum(S ** 2))[:k], resid_std=R.std(axis=0),
                       f0=F[-1], e0=R[-1])


def with_initial_state(model: FactorModel, r0: np.ndarray, anchor_shift: float = 0.0) -> FactorModel:
    """Sépare calibration et condition initiale: les paramètres viennent de la fenêtre choisie, mais la simulation part de la
    courbe r0 (dernière date disponible, ou date de départ du rejeu). Avec un décalage de cible, l'état initial est recalculé
    par rapport à la cible décalée: la courbe de départ reste r0 et converge ensuite vers la nouvelle cible."""
    mu = model.mu + anchor_shift
    f0 = (np.asarray(r0, float) - mu) @ model.B.T
    e0 = (np.asarray(r0, float) - mu) - f0 @ model.B
    return replace(model, f0=f0, e0=e0)


def simulate_factor_levels(model: FactorModel, horizon_years: int = 10, n_paths: int = 2000, seed: int = 42,
                           floor_saron: float = 0.0, floor_fixed: float = 0.5, anchor_shift: float = 0.0,
                           idio_decay: float = 0.9) -> np.ndarray:
    """Niveaux simulés (n_paths, 12*horizon, 11), en % par an."""
    if not 1 <= horizon_years <= 10:
        raise ValueError("The horizon must be between 1 and 10 years.")
    rng = np.random.default_rng(seed)
    months, k = 12 * horizon_years, len(model.phi)
    idx = rng.integers(0, len(model.eps), size=(n_paths, months))
    f = np.tile(model.f0, (n_paths, 1))
    lev = np.empty((n_paths, months, 11))
    floors = np.array([floor_saron] + [floor_fixed] * 10)
    mu = model.mu + anchor_shift
    for t in range(months):
        f = f * model.phi + model.eps[idx[:, t]]
        idio = model.e0 * idio_decay ** (t + 1)
        lev[:, t, :] = np.maximum(floors, mu + f @ model.B + idio)
    return lev


ENGINES = {
    "bootstrap": "Random walk (resampling of rate changes)",
    "facteurs": "Mean-reverting factors (level, slope, curvature)",
}


def scenarios_by_engine(engine: str, curve: pd.DataFrame, start, end, center: bool, margin: float, horizon: int, n_paths: int,
                        seed: int, floor_fixed: float, anchor_shift: float = 0.0) -> np.ndarray:
    """Taux annuels payés par tranche, (n_paths, horizon, 11), pour le moteur choisi."""
    sub = curve
    if start is not None:
        sub = sub[sub.index >= pd.Timestamp(start)]
    if end is not None:
        sub = sub[sub.index <= pd.Timestamp(end)]
    r0 = curve.iloc[-1].to_numpy()                      # courbe de départ: dernière date disponible
    if engine == "bootstrap":
        return cv.scenarios(cv.monthly_changes(curve, start, end, center), r0, margin, horizon, n_paths, seed, floor_fixed)
    if engine == "facteurs":
        model = with_initial_state(fit_factor_model(sub), r0, anchor_shift)
        lev = simulate_factor_levels(model, horizon, n_paths, seed, floor_fixed=floor_fixed, anchor_shift=anchor_shift)
        return cv.tranche_rates(lev, r0, margin)
    raise ValueError(f"Moteur inconnu: {engine}")


def replay_scenario_fn(engine: str, center: bool = True, anchor_shift: float = 0.0):
    """Générateur pour cv.walk_forward: ne voit que l'historique `hist` (<= date de départ). engine: bootstrap | facteurs | robuste."""
    def fn(hist, margin, years, n_paths, seed, floor_fixed):
        names = ["bootstrap", "facteurs"] if engine == "robuste" else [engine]
        out = [scenarios_by_engine(n, hist, None, None, center, margin, years, n_paths, seed, floor_fixed, anchor_shift) for n in names]
        return out if len(out) > 1 else out[0]
    return fn
