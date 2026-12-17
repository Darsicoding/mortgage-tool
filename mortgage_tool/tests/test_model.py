import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model as m  # noqa: E402


# ---- cas de référence à la main: prêt de CHF 800 000, 2 tranches (voir roadmap) -------------
LOAN, BUDGET = 800_000, 20_000
C2, Q2 = [1.75, 1.98], [3.00, 1.98]          # taux moyen et taux de stress (Saron, fixe 10 ans), en %
B2 = BUDGET / LOAN * 100                     # 2.5 % par an


def test_two_tranche_closed_form():
    w_saron = (B2 - Q2[1]) / (Q2[0] - Q2[1])         # 0.5098: la contrainte sature
    cost = w_saron * C2[0] + (1 - w_saron) * C2[1]
    lam = (C2[1] - C2[0]) / (Q2[0] - Q2[1])          # 0.2255
    assert w_saron == pytest.approx(0.5098, abs=1e-4)
    assert cost * LOAN / 100 == pytest.approx(14_902, abs=2)
    assert lam == pytest.approx(0.2255, abs=1e-4)

    for sol in (m.solve_allocation(C2, Q2, B2), m.solve_by_enumeration(C2, Q2, B2)):
        assert sol.w[0] == pytest.approx(w_saron, abs=1e-6)
        assert sol.cost == pytest.approx(cost, abs=1e-6)
        assert sol.lam == pytest.approx(lam, abs=1e-3)
        assert sol.binding


def test_complementary_slackness_when_budget_slack():
    sol = m.solve_allocation(C2, Q2, 10.0)           # budget énorme: contrainte inactive
    assert sol.lam == pytest.approx(0.0, abs=1e-9)
    assert not sol.binding
    assert sol.w[0] == pytest.approx(1.0)            # tout en Saron (taux moyen le plus bas)


def test_budget_below_minimum_is_infeasible():
    assert m.solve_allocation(C2, Q2, 1.50) is None
    assert m.solve_by_enumeration(C2, Q2, 1.50) is None


def test_budget_at_minimum_forces_safest_tranche():
    sol = m.solve_allocation(C2, Q2, 1.98)
    assert sol.w[1] == pytest.approx(1.0, abs=1e-6)


def test_lp_matches_independent_enumeration_on_random_problems():
    rng = np.random.default_rng(0)
    for _ in range(200):
        c = rng.uniform(0.5, 3.0, 3)
        q = c + rng.uniform(0.0, 2.0, 3)
        b = rng.uniform(q.min(), q.max() + 0.5)
        a, e = m.solve_allocation(c, q, b), m.solve_by_enumeration(c, q, b)
        assert a.cost == pytest.approx(e.cost, abs=1e-7)


def test_frontier_is_non_increasing_in_budget():
    pts = m.frontier([1.5, 1.8, 2.0], [3.5, 2.6, 2.0], np.linspace(2.0, 3.6, 30))
    costs = [c for _, c in pts]
    assert all(x >= y - 1e-9 for x, y in zip(costs, costs[1:]))


# ---- simulation ------------------------------------------------------------------------------
def test_zero_volatility_gives_deterministic_rates():
    z = np.zeros(120)
    p = m.simulate_rates(z, z, saron0=0.0, r5_0=1.7, r10_0=1.98, margin=1.0, horizon_years=10, n_paths=50, seed=1)
    assert p.shape == (50, 10, 3)
    assert np.allclose(p[:, :, 0], 1.0)              # Saron 0 % + marge 1 %
    assert np.allclose(p[:, :, 1], 1.7)
    assert np.allclose(p[:, :, 2], 1.98)


def test_center_changes_removes_drift_but_keeps_volatility_and_correlation():
    rng = np.random.default_rng(2)
    x = rng.normal(-0.05, 0.1, (300, 2))
    x[:, 1] += 0.5 * x[:, 0]
    y = m.center_changes(x)
    assert np.allclose(y.mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(y.std(axis=0), x.std(axis=0))
    assert np.corrcoef(y.T)[0, 1] == pytest.approx(np.corrcoef(x.T)[0, 1])


def test_saron_never_below_floor():
    rng = np.random.default_rng(3)
    chg = rng.normal(-0.2, 0.3, 240)
    p = m.simulate_rates(chg, chg, saron0=0.5, r5_0=1.7, r10_0=1.98, margin=0.9, n_paths=300, floor_saron=0.0)
    assert p[:, :, 0].min() >= 0.9 - 1e-12           # plancher 0 % + marge


def test_simulation_is_reproducible_and_validates_horizon():
    chg = np.random.default_rng(1).normal(0, 0.1, 100)
    a = m.simulate_rates(chg, chg, 0.5, 1.7, 1.98, 1.0, 10, 100, seed=5)
    b = m.simulate_rates(chg, chg, 0.5, 1.7, 1.98, 1.0, 10, 100, seed=5)
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        m.simulate_rates(chg, chg, 0.5, 1.7, 1.98, 1.0, 11, 10)


def test_total_cost_matches_hand_calculation():
    p = np.full((4, 10, 3), [1.0, 1.7, 1.98])
    cost = m.total_cost_chf(p, np.array([0.0, 0.0, 1.0]), 800_000)
    assert np.allclose(cost, 800_000 * 0.0198 * 10)   # 158 400 CHF


# ---- données et rétrospective -----------------------------------------------------------------
SAMPLE = '''"CubeId";"zikrepro"
"PublishingDate";"2026-11-01 09:00"
"Date";"D0";"Value"
"2008-01";"5J";"3.84"
"2008-02";"5J";"3.80"
"2008-01";"10J";"4.25"
"2008-02";"10J";"4.20"
'''


def test_read_snb_csv_parses_series_and_dates():
    df = m.read_snb_csv(io.StringIO(SAMPLE), name="zikrepro")
    assert list(df.columns) == ["zikrepro|10J", "zikrepro|5J"]
    assert df.index[0] == pd.Timestamp("2008-01-01")
    assert df.loc["2008-02-01", "zikrepro|5J"] == pytest.approx(3.80)


def test_read_snb_csv_rejects_other_files():
    with pytest.raises(ValueError):
        m.read_snb_csv(io.StringIO("a,b\n1,2\n"))


def test_backtest_hand_calculation_and_missing_data():
    idx = pd.date_range("2010-01-01", periods=60, freq="MS")
    df = pd.DataFrame({"s": 1.0, "r5": 2.0, "r10": 3.0}, index=idx)
    cols = {"saron": "s", "r5": "r5", "r10": "r10"}
    costs, used = m.backtest(df, cols, "2010-01-01", 100_000, margin=0.5, horizon_years=5)
    assert costs["SARON"] == pytest.approx(100_000 * 0.015 * 5)      # (1.0 + 0.5) % pendant 5 ans
    assert costs["Fixed 5 years"] == pytest.approx(100_000 * 0.02 * 5)
    assert costs["Fixed 10 years"] == pytest.approx(100_000 * 0.03 * 5)
    assert len(used) == 60
    with pytest.raises(ValueError):
        m.backtest(df, cols, "2012-01-01", 100_000, 0.5, 5)           # la fenêtre dépasse les données


def test_real_snb_files_if_present():
    d = Path(__file__).resolve().parents[1] / "data"
    z, s = d / "snb-data-zikrepro-en-all-20261201_1430.csv", d / "snb-data-zimoma-en-all-20261201_1430.csv"
    if not (z.exists() and s.exists()):
        pytest.skip("fichiers BNS absents")
    df = m.friendly_snb_columns(m.read_snb_csv(z, "zikrepro")).join(m.friendly_snb_columns(m.read_snb_csv(s, "zimoma")), how="inner")
    assert df.loc["2026-10-01", "Mortgage fixed 5 years (zikrepro)"] == pytest.approx(1.909, abs=1e-3)
    assert df.loc["2026-10-01", "Mortgage fixed 10 years (zikrepro)"] == pytest.approx(2.089, abs=1e-3)
    assert df.loc["2026-10-01", "SARON (zimoma)"] == pytest.approx(-0.0572, abs=1e-4)
    assert df.loc["2025-10-01", "Mortgage fixed 2 years (zikrepro)"] == pytest.approx(1.279, abs=1e-3)
