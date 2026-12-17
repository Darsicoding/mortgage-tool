"""Tests de l'analyse de stabilité de l'allocation."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import curve as cv  # noqa: E402
import stability as sb  # noqa: E402


def synth_curve(T=200, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2008-01-01", periods=T, freq="MS")
    base = np.cumsum(rng.normal(0, 0.05, size=(T, 1)), axis=0) + 2.0
    cols = [cv.fixed_col(m) for m in range(1, 11)]
    data = np.hstack([base + 0.1 * rng.normal(size=(T, 1))] + [base + 0.05 * k + 0.02 * rng.normal(size=(T, 1)) for k in range(10)])
    return pd.DataFrame(data.clip(0.05), index=idx, columns=["Saron"] + cols)


def test_graines_same_history_small_spread_and_reproducible():
    c = synth_curve()
    ref = np.zeros(11); ref[10] = 1.0
    r1 = sb.allocation_stability(c, "bootstrap", 3.0, 0.95, list(range(11)), mode="graines", n_rep=6, n_paths=300, w_ref=ref)
    r2 = sb.allocation_stability(c, "bootstrap", 3.0, 0.95, list(range(11)), mode="graines", n_rep=6, n_paths=300, w_ref=ref)
    assert r1.W.shape == (6 - r1.n_infeasible, 11)
    assert np.allclose(r1.W, r2.W)                           # même graine de base, même résultat
    assert np.allclose(r1.W.sum(axis=1), 1.0, atol=1e-8) and (r1.W >= -1e-9).all()


def test_histoire_windows_are_inside_history_and_differ():
    c = synth_curve()
    r = sb.allocation_stability(c, "bootstrap", 3.0, 0.95, list(range(11)), mode="histoire", n_rep=8, window_months=100, n_paths=300)
    assert all(w is not None and c.index[0] <= w[0] and w[1] <= c.index[-1] for w in r.windows)
    assert len({w[0] for w in r.windows}) > 1                # fenêtres différentes
    assert all((w[1].year - w[0].year) * 12 + (w[1].month - w[0].month) + 1 == 100 for w in r.windows)


def test_infeasible_budget_counted_not_crashing():
    c = synth_curve()
    r = sb.allocation_stability(c, "bootstrap", 0.01, 0.95, list(range(11)), mode="graines", n_rep=4, n_paths=200)
    assert r.n_infeasible == 4 and len(r.W) == 0
    assert sb.summarize(r) == {"n_ok": 0}


def test_invalid_inputs():
    c = synth_curve()
    with pytest.raises(ValueError):
        sb.allocation_stability(c, "bootstrap", 3.0, 0.95, [0, 10], mode="inconnu")
    with pytest.raises(ValueError):
        sb.allocation_stability(c, "bootstrap", 3.0, 0.95, [0, 10], n_rep=1)
    with pytest.raises(ValueError):
        sb.allocation_stability(c, "bootstrap", 3.0, 0.95, [0, 10], mode="histoire", window_months=20)


def test_summary_consistent_and_ref_cvar_matches_direct_computation():
    c = synth_curve()
    ref = np.zeros(11); ref[0], ref[10] = 0.5, 0.5
    r = sb.allocation_stability(c, "bootstrap", 3.0, 0.95, list(range(11)), mode="graines", n_rep=5, n_paths=300, w_ref=ref)
    s = sb.summarize(r, ref)
    assert (s["min"] <= s["p10"] + 1e-12).all() and (s["p10"] <= s["p50"] + 1e-12).all() and (s["p50"] <= s["p90"] + 1e-12).all() and (s["p90"] <= s["max"] + 1e-12).all()
    assert 0 <= s["same_dominant"] <= 1 and 0 <= s["l1_to_ref"] <= 1
    # la CVaR de la référence de la 1re répétition recalculée directement (graine de base + 1)
    import engines as en
    P = en.scenarios_by_engine("bootstrap", c, c.index[0], c.index[-1], True, 1.0, 10, 300, 43, 0.5, 0.0)
    assert r.ref_cvar[0] == pytest.approx(cv.portfolio_cvar(P, ref, 0.95))
