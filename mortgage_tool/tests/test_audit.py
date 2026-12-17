"""Tests de non-régression issus de l'audit externe (dossier ChatGPT, 3 déc. 2026). Cas synthétiques et analytiques:
ils valident les mathématiques et le logiciel, pas les résultats sur les données BNS."""
import numpy as np
import pandas as pd
import pytest

import curve as cv
import engines as en


def toy(saron, fixed=2.4):
    P = np.zeros((len(saron), 1, 11)); P[:, 0, 0] = saron; P[:, 0, 1] = fixed
    return P


def flat_curve(n=80, saron=-0.75, fixed=1.0, start="2015-01-01"):
    idx = pd.date_range(start, periods=n, freq="MS")
    X = np.tile([saron] + [fixed + 0.1 * m for m in range(1, 11)], (n, 1))
    X = X + np.random.default_rng(0).normal(0, 0.01, X.shape)
    return pd.DataFrame(X, index=idx, columns=cv.TRANCHE_NAMES)


def test_hand_example_has_zero_kkt_residuals():
    s = cv.solve_cvar(toy([0.8, 1.2, 2.0, 4.0]), 3.0, 0.75, [0, 1])
    assert s.w[0] == pytest.approx(0.375) and s.cost == pytest.approx(2.25) and s.lam == pytest.approx(0.25)
    assert all(v < 1e-9 for v in s.diag.values())


def test_two_model_robust_closed_form():
    s = cv.solve_cvar([toy([0.8, 1.2, 2, 4]), toy([1, 1, 2, 5])], 3.0, 0.75, [0, 1])
    assert s.w[0] == pytest.approx(3 / 13) and s.cost == pytest.approx(243 / 104) and sum(s.lams) == pytest.approx(11 / 104)
    assert all(v < 1e-9 for v in s.diag.values())
    # pente locale du coût optimal = -somme des multiplicateurs (théorème de l'enveloppe)
    h = 1e-5
    c1 = cv.solve_cvar([toy([0.8, 1.2, 2, 4]), toy([1, 1, 2, 5])], 3.0 + h, 0.75, [0, 1]).cost
    c0 = cv.solve_cvar([toy([0.8, 1.2, 2, 4]), toy([1, 1, 2, 5])], 3.0 - h, 0.75, [0, 1]).cost
    assert (c1 - c0) / (2 * h) == pytest.approx(-s.lam, abs=1e-6)


def test_min_budget_can_be_a_mix():
    P = np.zeros((2, 1, 11)); P[:, 0, 0] = [0, 4]; P[:, 0, 1] = [4, 0]
    b, w = cv.min_feasible_budget(P, 0.5, [0, 1], return_w=True)
    assert b == pytest.approx(2.0) and w[0] == pytest.approx(0.5)


def test_infeasible_returns_none_not_error():
    assert cv.solve_cvar(toy([0.8, 1.2, 2, 4]), 2.39, 0.75, [0, 1]) is None


def test_invalid_alpha_and_inputs_rejected():
    for a in (1.0, 1.1, -0.1):
        with pytest.raises(ValueError):
            cv.cvar_direct(np.array([1.0, 2.0, 3.0]), a)
    with pytest.raises(ValueError):
        cv.solve_cvar(toy([1, 2]), 3.0, 1.2)
    with pytest.raises(ValueError):
        cv.cvar_direct(np.array([]), 0.9)


def test_saron_convention_is_common_to_simulation_replay_and_shock():
    c = flat_curve(saron=-0.75)
    r0 = c.iloc[-1].to_numpy()
    w = np.zeros(11); w[0] = 1.0
    margin, loan = 1.0, 800_000
    # simulation: Saron latent plancher 0 => paiement = marge ; rejeu et choc nul : marge aussi (plancher contractuel)
    P = cv.scenarios(cv.monthly_changes(c), r0, margin, 2, 50, 1)
    sim = (P @ w).mean() / 100 * loan
    rep = cv.replay(c, c.index[10], w, loan, margin, 2)["Mix (CHF)"].mean()
    shock = (cv.apply_shock(P, r0, 0.0, margin) @ w).mean() / 100 * loan
    assert rep == pytest.approx(8_000, rel=0.02) and shock == pytest.approx(8_000, rel=1e-6)
    assert sim == pytest.approx(8_000, rel=0.15)        # le Saron simulé reste ~0 (plancher): même ordre de grandeur, jamais 2 000


def test_saron_paid_crosses_zero():
    s = cv.saron_paid([-1.0, -0.2, 0.0, 0.5], 1.0)
    assert np.allclose(s, [1.0, 1.0, 1.0, 1.5])


def test_calendar_gaps_duplicates_and_nan_rejected():
    c = flat_curve(80)
    raw = c.copy(); raw.columns = [cv.SARON_COL] + [cv.fixed_col(m) for m in cv.MATURITIES]
    assert len(cv.curve_table(raw)) == 80
    with pytest.raises(ValueError, match="missing month"):
        cv.curve_table(raw.drop(raw.index[30]))
    with pytest.raises(ValueError, match="Duplicate"):
        cv.curve_table(pd.concat([raw, raw.iloc[[5]]]))
    bad = raw.copy(); bad.iloc[3, 2] = np.inf
    with pytest.raises(ValueError, match="Non-finite"):
        cv.curve_table(bad)


def test_factor_model_initial_state_comes_from_start_curve_not_window_end():
    c = flat_curve(100, saron=1.0)
    c = c + np.random.default_rng(1).normal(0, 0.2, c.shape).cumsum(axis=0) * 0.05
    window = c.iloc[:70]
    cur = c.iloc[-1].to_numpy() + 2.0                  # courbe actuelle bien différente de la fin de la fenêtre
    model = en.with_initial_state(en.fit_factor_model(window), cur)
    recon = model.mu + model.f0 @ model.B + model.e0
    assert np.allclose(recon, cur)                     # reconstruction exacte au temps zéro
    old = en.fit_factor_model(window)
    assert not np.allclose(old.mu + old.f0 @ old.B + old.e0, cur)


def test_anchor_shift_keeps_time_zero_state_and_moves_target():
    c = flat_curve(100, saron=1.0) + np.random.default_rng(2).normal(0, 0.2, (100, 11)).cumsum(axis=0) * 0.05
    r0 = c.iloc[-1].to_numpy()
    m0 = en.with_initial_state(en.fit_factor_model(c), r0, 0.0)
    m1 = en.with_initial_state(en.fit_factor_model(c), r0, 1.0)
    for mod, sh in ((m0, 0.0), (m1, 1.0)):
        assert np.allclose(mod.mu + sh + mod.f0 @ mod.B + mod.e0, r0)
    lev1 = en.simulate_factor_levels(m1, 10, 200, 3, floor_saron=-9, floor_fixed=-9, anchor_shift=1.0)
    lev0 = en.simulate_factor_levels(m0, 10, 200, 3, floor_saron=-9, floor_fixed=-9, anchor_shift=0.0)
    assert abs((lev1[:, 0, 5] - lev0[:, 0, 5]).mean()) < 0.5          # premier mois: presque identique
    assert (lev1[:, -1, 5] - lev0[:, -1, 5]).mean() > 0.5            # long terme: converge vers la cible décalée


def test_factor_innovations_are_centered():
    c = flat_curve(100) + np.random.default_rng(4).normal(0, 0.2, (100, 11)).cumsum(axis=0) * 0.05
    assert np.allclose(en.fit_factor_model(c).eps.mean(axis=0), 0, atol=1e-12)


def test_constant_history_rejected_with_message():
    idx = pd.date_range("2015-01-01", periods=80, freq="MS")
    const = pd.DataFrame(np.ones((80, 11)), index=idx, columns=cv.TRANCHE_NAMES)
    with pytest.raises(ValueError, match="[Cc]onstant|low-rank"):
        en.fit_factor_model(const)


def test_walk_forward_only_sees_the_past_and_logs_exclusions():
    c = flat_curve(140, saron=1.0) + np.random.default_rng(5).normal(0, 0.2, (140, 11)).cumsum(axis=0) * 0.03
    seen = []
    start = c.index[70]

    def fn(hist, margin, years, n_paths, seed, floor_fixed):
        seen.append(hist.copy())
        chg = cv.monthly_changes(hist, None, None, True)
        return cv.scenarios(chg, hist.iloc[-1].to_numpy(), margin, years, n_paths, seed, floor_fixed)

    out = cv.walk_forward(c, [start, c.index[2]], 800_000, 40_000, 1.0, 3, n_paths=200, scenario_fn=fn)
    assert all(h.index.max() <= start for h in seen)
    assert len(out.attrs["exclusions"]) == 1 and "insufficient data" in out.attrs["exclusions"][0][1]
    # modifier le futur ne change pas ce que le moteur voit à la date de départ
    c2 = c.copy(); c2.loc[c2.index > start, :] += 3.0
    seen2 = []
    cv.walk_forward(c2, [start], 800_000, 40_000, 1.0, 3, n_paths=200, scenario_fn=lambda h, *a: (seen2.append(h.copy()), fn(h, *a))[1])
    assert seen2[0].equals(seen[0])
