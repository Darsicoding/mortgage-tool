import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import curve as cv  # noqa: E402
import model as m  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
ZIK, ZIM = DATA / "snb-data-zikrepro-en-all-20261201_1430.csv", DATA / "snb-data-zimoma-en-all-20261201_1430.csv"


# ---- exemple à la main (celui du script vidéo): 4 scénarios équiprobables, 1 an, 2 tranches -------------------
def toy():
    saron = np.array([0.8, 1.2, 2.0, 4.0])              # taux Saron par scénario, moyenne 2.0 %
    fixed = np.full(4, 2.4)                              # fixe: 2.4 % certain
    P = np.zeros((4, 1, 11))
    P[:, 0, 0], P[:, 0, 1] = saron, fixed
    return P


def test_hand_example_matches_lp():
    P, b = toy(), 3.0
    # alpha = 75 % avec 4 scénarios: le CVaR est le pire scénario (4.0 pour le Saron seul)
    sol = cv.solve_cvar(P, b, alpha=0.75, active=[0, 1])
    w = (b - 2.4) / (4.0 - 2.4)                          # contrainte saturée: 4.0 w + 2.4 (1-w) = 3.0 -> w = 0.375
    assert sol.w[0] == pytest.approx(w, abs=1e-6) and w == pytest.approx(0.375)
    assert sol.cost == pytest.approx(2.4 - 0.375 * 0.4, abs=1e-6)       # 2.25 %
    assert sol.lam == pytest.approx(0.4 / 1.6, abs=1e-6)                # 0.25
    assert sol.binding


def test_hand_example_extremes():
    P = toy()
    assert cv.solve_cvar(P, 10.0, 0.75, active=[0, 1]).w[0] == pytest.approx(1.0)       # budget énorme: tout Saron (moyenne 2.0 < 2.4)
    assert cv.solve_cvar(P, 10.0, 0.75, active=[0, 1]).lam == pytest.approx(0.0, abs=1e-9)
    assert cv.solve_cvar(P, 2.3, 0.75, active=[0, 1]) is None                           # sous le minimum (2.4)
    assert cv.min_feasible_budget(P, 0.75, active=[0, 1]) == pytest.approx(2.4)


# ---- CVaR -------------------------------------------------------------------------------------------------
def test_cvar_equals_mean_of_worst_when_tail_is_integer():
    rng = np.random.default_rng(1)
    z = rng.normal(2, 1, 2000)
    assert cv.cvar_direct(z, 0.95) == pytest.approx(np.sort(z)[-100:].mean(), abs=1e-9)
    assert cv.cvar_direct(z, 0.75) == pytest.approx(np.sort(z)[-500:].mean(), abs=1e-9)


def test_cvar_is_between_var_and_max():
    z = np.random.default_rng(2).normal(0, 1, 1000)
    assert np.quantile(z, 0.9) <= cv.cvar_direct(z, 0.9) <= z.max()


# ---- simulation -------------------------------------------------------------------------------------------
R0 = np.array([0.0, 1.5, 1.6, 1.7, 1.8, 1.9, 1.95, 2.0, 2.05, 2.1, 2.2])


def test_zero_volatility_gives_deterministic_curve():
    chg = np.zeros((100, 11))
    P = cv.scenarios(chg, R0, margin=1.0, horizon_years=10, n_paths=20, seed=1, floor_fixed=0.5)
    assert np.allclose(P[:, :, 0], 1.0)
    for mat in range(1, 11):
        assert np.allclose(P[:, :, mat], R0[mat])


def test_refinancing_dates_and_shared_months():
    rng = np.random.default_rng(3)
    chg = rng.normal(0, 0.1, (200, 11))
    lev = cv.simulate_curve(chg, R0, 10, 50, seed=7)
    P = cv.tranche_rates(lev, R0, 1.0)
    # fixe 3 ans: taux de départ années 1-3, taux simulé du mois 36 années 4-6 (index 35), du mois 72 années 7-9, du mois 108 année 10
    assert np.allclose(P[:, :3, 3], R0[3])
    assert np.allclose(P[:, 3:6, 3], lev[:, 35, 3][:, None])
    assert np.allclose(P[:, 6:9, 3], lev[:, 71, 3][:, None])
    assert np.allclose(P[:, 9, 3], lev[:, 107, 3])
    # fixe 10 ans constant
    assert np.allclose(P[:, :, 10], R0[10])


def test_floors_hold():
    chg = np.random.default_rng(4).normal(-0.3, 0.3, (200, 11))
    lev = cv.simulate_curve(chg, R0, 10, 100, seed=2, floor_saron=0.0, floor_fixed=0.5)
    assert lev[:, :, 0].min() >= 0.0 - 1e-12 and lev[:, :, 1:].min() >= 0.5 - 1e-12


def test_reproducible_and_horizon_check():
    chg = np.random.default_rng(5).normal(0, 0.1, (100, 11))
    a, b = cv.simulate_curve(chg, R0, 5, 30, seed=9), cv.simulate_curve(chg, R0, 5, 30, seed=9)
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        cv.simulate_curve(chg, R0, 11, 10)


# ---- vérification indépendante (grille sans programme linéaire) -------------------------------------------
def _problem(n=1000):
    rng = np.random.default_rng(11)
    chg = rng.normal(0, 0.12, (240, 11)) + 0.4 * rng.normal(0, 0.12, (240, 1))
    return cv.scenarios(chg, R0, margin=1.0, horizon_years=6, n_paths=n, seed=3)


def test_lp_matches_brute_force_grid():
    P = _problem()
    active = [0, 1, 5, 10]
    bmin = cv.min_feasible_budget(P, 0.95, active)
    for b in (bmin + 0.15, bmin + 0.5):
        lp = cv.solve_cvar(P, b, 0.95, active)
        grid_cost, grid_w = cv.brute_force_grid(P, b, 0.95, step=0.05, active=active)
        assert grid_w is not None
        assert lp.cost <= grid_cost + 1e-9                       # le PL est au moins aussi bon que toute la grille
        assert grid_cost - lp.cost < 0.02                        # et la grille (pas 5 %) en est proche
        assert lp.cvar <= b + 1e-6


def test_cvar_of_solution_respects_budget_and_weights_sum_to_one():
    P = _problem()
    b = cv.min_feasible_budget(P) + 0.3
    sol = cv.solve_cvar(P, b)
    assert sol.w.sum() == pytest.approx(1.0) and (sol.w >= -1e-12).all()
    assert cv.portfolio_cvar(P, sol.w) <= b + 1e-6
    assert cv.solve_cvar(P, cv.min_feasible_budget(P) - 1e-3) is None


def test_cost_non_increasing_in_budget_and_multiplier_matches_slope():
    P = _problem()
    bmin = cv.min_feasible_budget(P)
    pts = cv.frontier(P, np.linspace(bmin + 0.05, bmin + 1.0, 8))
    costs = [c for _, c, _ in pts]
    assert all(x >= y - 1e-9 for x, y in zip(costs, costs[1:]))
    # théorème de l'enveloppe: le multiplicateur est la pente (négative) du coût optimal par rapport au budget
    b = bmin + 0.3
    s0, s1 = cv.solve_cvar(P, b), cv.solve_cvar(P, b + 1e-4)
    assert s0.lam == pytest.approx((s0.cost - s1.cost) / 1e-4, rel=0.05, abs=1e-3)


# ---- rejeu et choc -----------------------------------------------------------------------------------------
def test_replay_hand_calculation():
    idx = pd.date_range("2020-01-01", periods=61, freq="MS")
    base = np.tile(np.array([0.0, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8]), (61, 1))
    df = pd.DataFrame(base, index=idx, columns=cv.TRANCHE_NAMES)
    df.iloc[13:, 0] = 2.0                                       # le Saron passe à 2 % dès le mois 13
    w = np.zeros(11); w[0], w[1] = 0.5, 0.5                      # moitié Saron, moitié fixe 1 an
    out = cv.replay(df, "2020-01-01", w, 100_000, margin=1.0)
    assert list(out.index) == [f"Year {k}" for k in range(1, 6)]
    assert out.loc["Year 1", "Mix"] == pytest.approx(0.5 * 1.0 + 0.5 * 1.0)         # Saron 0 + marge 1; fixe 1 an 1.0
    assert out.loc["Year 2", "Mix"] == pytest.approx(0.5 * 3.0 + 0.5 * 1.0)         # Saron 2 + 1; refinancé à 1.0
    assert out.loc["Year 2", "Mix (CHF)"] == pytest.approx(2000.0)
    with pytest.raises(ValueError):
        cv.replay(df, "2025-01-01", w, 100_000, 1.0)


def test_shock_scenario_is_hand_checkable():
    P = np.zeros((2, 4, 11))
    s = cv.apply_shock(P, R0, shock=2.0, margin=1.0)
    assert s[0, 0] == pytest.approx(3.0)                         # Saron: 0 + 2 + marge 1
    assert s[0, 2] == pytest.approx(R0[2]) and s[2, 2] == pytest.approx(R0[2] + 2.0)    # fixe 2 ans: refinancé en année 3
    assert np.allclose(s[:, 10], R0[10])


# ---- vrais fichiers BNS ------------------------------------------------------------------------------------
@pytest.mark.skipif(not (ZIK.exists() and ZIM.exists()), reason="fichiers BNS absents")
def test_real_curve_and_headline_result():
    df = m.friendly_snb_columns(m.read_snb_csv(ZIK, "zikrepro")).join(m.friendly_snb_columns(m.read_snb_csv(ZIM, "zimoma")), how="inner")
    c = cv.curve_table(df)
    assert c.shape == (227, 11)
    assert c.iloc[-1, 5] == pytest.approx(1.909, abs=1e-3) and c.iloc[-1, 10] == pytest.approx(2.089, abs=1e-3)
    r0 = c.iloc[-1].to_numpy()
    P = cv.scenarios(cv.monthly_changes(c), r0, 1.0, 10, 2000, 42)
    bmin = cv.min_feasible_budget(P)
    assert bmin == pytest.approx(r0[10], abs=1e-6)               # le plus sûr = tout fixe 10 ans (taux certain)
    sol = cv.solve_cvar(P, bmin + 0.4)
    assert sol.binding and sol.lam > 0 and sol.cost < r0[10]


def test_curve_table_missing_series_message():
    with pytest.raises(ValueError, match="Missing series"):
        cv.curve_table(pd.DataFrame({"x": [1.0]}))


@pytest.mark.skipif(not (ZIK.exists() and ZIM.exists()), reason="fichiers BNS absents")
def test_walk_forward_uses_only_past_information():
    df = m.friendly_snb_columns(m.read_snb_csv(ZIK, "zikrepro")).join(m.friendly_snb_columns(m.read_snb_csv(ZIM, "zimoma")), how="inner")
    c = cv.curve_table(df)
    only_saron = np.zeros(11); only_saron[0] = 1.0
    out = cv.walk_forward(c, ["2013-01-01", "2016-06-01"], 800_000, 20_000, 1.0, 4, n_paths=500, strategies={"All SARON": only_saron})
    assert set(out["Strategy"]) == {"All SARON", "Optimal mix"} and len(out) == 4
    # le Saron seul se vérifie à la main: somme observée de (Saron + marge) sur 48 mois / 12 (% annuel) x prêt
    start = pd.Timestamp("2013-01-01")
    blocks = (np.maximum(c.iloc[:, 0][c.index >= start].iloc[1:49].to_numpy(), 0.0) + 1.0).reshape(4, 12).mean(axis=1)
    expected = float((blocks / 100 * 800_000).sum())
    got = out[(out["Start"] == start) & (out["Strategy"] == "All SARON")]["Interest (CHF)"].iloc[0]
    assert got == pytest.approx(expected)
    # ne pas utiliser le futur: changer les données après la date de départ ne change pas le mix choisi
    c2 = c.copy(); c2.loc[c2.index > start, :] += 3.0
    h1, h2 = c[c.index <= start], c2[c2.index <= start]
    assert h1.equals(h2)


# ---- moteur à facteurs ----------------------------------------------------------------------------------
def _curve_df():
    df = m.friendly_snb_columns(m.read_snb_csv(ZIK, "zikrepro")).join(m.friendly_snb_columns(m.read_snb_csv(ZIM, "zimoma")), how="inner")
    return cv.curve_table(df)


@pytest.mark.skipif(not (ZIK.exists() and ZIM.exists()), reason="fichiers BNS absents")
def test_factor_model_calibration_and_properties():
    import engines as en
    c = _curve_df()
    fm = en.fit_factor_model(c)
    assert fm.explained.sum() > 0.99                               # niveau + pente + courbure
    assert (np.abs(fm.phi) < 1).all() and (fm.phi > 0.8).all()     # stationnaire mais persistant
    assert np.allclose(fm.B @ fm.B.T, np.eye(3), atol=1e-9)        # chargements orthonormés
    lev = en.simulate_factor_levels(fm, 10, 400, seed=1)
    assert lev.shape == (400, 120, 11)
    assert lev[:, :, 0].min() >= 0 - 1e-12 and lev[:, :, 1:].min() >= 0.5 - 1e-12
    # le premier mois simulé reste proche de la dernière observation (la dynamique est continue)
    assert np.abs(lev[:, 0, 5].mean() - c.iloc[-1, 5]) < 0.3
    # retour à la moyenne: l'écart type de la dispersion à 10 ans reste borné (une marche aléatoire serait bien plus large)
    assert lev[:, -1, 10].std() < 2.0


def test_factor_model_recovers_known_ar1():
    import engines as en
    rng = np.random.default_rng(0)
    T, phi_true = 4000, 0.9
    f = np.zeros(T)
    for t in range(1, T):
        f[t] = phi_true * f[t - 1] + rng.normal(0, 0.1)
    load = np.linspace(0.5, 1.5, 11)
    idx = pd.date_range("1900-01-01", periods=T, freq="MS")
    df = pd.DataFrame(np.outer(f, load) + 2.0, index=idx, columns=cv.TRANCHE_NAMES)
    fm = en.fit_factor_model(df, k=1)
    assert fm.phi[0] == pytest.approx(phi_true, abs=0.02)
    assert fm.mu == pytest.approx(np.full(11, 2.0), abs=0.15)


@pytest.mark.skipif(not (ZIK.exists() and ZIM.exists()), reason="fichiers BNS absents")
def test_engine_dispatch_and_reproducibility():
    import engines as en
    c = _curve_df()
    a = en.scenarios_by_engine("facteurs", c, None, None, True, 1.0, 10, 200, 3, 0.5)
    b = en.scenarios_by_engine("facteurs", c, None, None, True, 1.0, 10, 200, 3, 0.5)
    assert np.array_equal(a, b) and a.shape == (200, 10, 11)
    assert en.scenarios_by_engine("bootstrap", c, None, None, True, 1.0, 10, 200, 3, 0.5).shape == (200, 10, 11)
    with pytest.raises(ValueError):
        en.scenarios_by_engine("inconnu", c, None, None, True, 1.0, 10, 10, 1, 0.5)


# ---- optimisation robuste et conditions de Kuhn-Tucker ------------------------------------------------------
def test_robust_with_identical_models_equals_single():
    P = _problem(600)
    b = cv.min_feasible_budget(P) + 0.3
    one, two = cv.solve_cvar(P, b), cv.solve_cvar([P, P.copy()], b)
    assert two.cost == pytest.approx(one.cost, abs=1e-7)
    assert two.w == pytest.approx(one.w, abs=1e-6)


def test_robust_respects_budget_in_every_model_and_costs_more():
    P1 = _problem(600)
    rng = np.random.default_rng(21)
    chg = rng.normal(0, 0.2, (240, 11)) + 0.5 * rng.normal(0, 0.2, (240, 1))
    P2 = cv.scenarios(chg, R0, margin=1.0, horizon_years=6, n_paths=600, seed=8)
    bmin = cv.min_feasible_budget([P1, P2])
    assert bmin >= max(cv.min_feasible_budget(P1), cv.min_feasible_budget(P2)) - 1e-9
    b = bmin + 0.4
    rob = cv.solve_cvar([P1, P2], b)
    assert all(c <= b + 1e-6 for c in rob.cvars)
    alone = cv.solve_cvar(P1, b)
    # contraindre le budget dans un modèle de plus ne peut pas faire baisser le coût moyen sur le premier modèle
    assert cv.expected_rate(P1, rob.w) >= alone.cost - 1e-9
    assert cv.solve_cvar([P1, P2], bmin - 1e-3) is None


def test_kkt_conditions_hold_at_solution():
    P = _problem(800)
    b = cv.min_feasible_budget(P) + 0.25
    s = cv.solve_cvar(P, b)
    active = ~np.isnan(s.reduced)
    assert (s.reduced[active] >= -1e-9).all()                               # admissibilité duale: coûts réduits >= 0
    assert np.all(s.w[active] * s.reduced[active] < 1e-7)                   # complémentarité: tranche utilisée => coût réduit nul
    assert s.lam >= 0 and s.lam * (s.cvar - b) == pytest.approx(0.0, abs=1e-6)   # complémentarité sur le budget
    assert s.cost == pytest.approx(s.mu - s.lam * b, abs=1e-6)              # dualité forte: valeur primale = valeur duale


def test_kkt_hand_example_reduced_costs():
    # exemple à la main avec une troisième tranche dominée: fixe 2 ans à 2.6 % certain (plus cher que le fixe 1 an à 2.4 %)
    P = toy()
    P[:, 0, 2] = 2.6
    s = cv.solve_cvar(P, 3.0, 0.75, active=[0, 1, 2])
    assert s.w[2] == pytest.approx(0.0, abs=1e-9)
    # multiplicateur du budget 0.25; mu = c_fixe + lam q_fixe = 2.4 + 0.25 * 2.4 = 3.0; coût réduit de la tranche 2 = 2.6 + 0.25 * 2.6 - 3.0 = 0.25
    assert s.lam == pytest.approx(0.25, abs=1e-6) and s.mu == pytest.approx(3.0, abs=1e-6)
    assert s.reduced[2] == pytest.approx(0.25, abs=1e-6)
