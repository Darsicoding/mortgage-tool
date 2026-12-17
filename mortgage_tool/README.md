# Optimizing Mortgage Duration and Interest Rate Risk in Switzerland

Interactive tool (version 3, corrected after an external audit; compatible with Python 3.9 and newer) for the project "Mathematics for Economics and Finance". The whole interface is in English.

**For** a Swiss household financing or renewing a mortgage, **the tool helps decide** how to split the loan between
SARON and fixed rates from 1 to 10 years, **using** historical SNB rates and constrained optimisation (Kuhn-Tucker).
Headline result: the **shadow price** of the budget, i.e. what each franc of extra risk room saves.

## Run the tool

```bash
cd mortgage_tool
pip3 install -r requirements.txt
python3 -m streamlit run app.py
```

The SNB data of 2 December 2026 is included in `data/`: the app loads it automatically. New CSV exports can also be uploaded in the left sidebar.
Tests: `python3 -m pytest -q` (63 tests).

## What the model does

1. **Full curve.** SARON and published fixed rates from 1 to 10 years (SNB, monthly, Dec 2007 - Oct 2026). Each simulated month reuses the
   changes of the same historical month for **the whole curve**: real correlations are preserved. The average trend is removed by default.
2. **Tranches.** SARON + 10 fixed maturities. A fixed tranche of m years pays its starting rate, then is refinanced every m years at the
   simulated rate of the same maturity. SARON pays the yearly average of simulated SARON + a margin (assumption).
3. **Optimisation under tail risk (CVaR).** Let `P[s,y,j]` be the rate paid by tranche j in year y of scenario s, `w` the shares:

   min Σ w_j c_j  with  c_j = mean of P[·,·,j]
   s.t.  CVaR_95( max_y P[s,y,·]·w ) ≤ b,  Σ w_j = 1,  w_j ≥ 0

   CVaR is the average of the worst 5% of scenarios of the maximum yearly payment **of the whole mix** (not a tranche-by-tranche approximation).
   Rockafellar-Uryasev linear reformulation, solved by HiGHS. The multiplier of the budget constraint is the **shadow price**.
4. **Checks.** Hand-worked example (4 scenarios), exhaustive grid without a solver, direct CVaR formula, extreme cases, out-of-sample
   historical replay, systematic replay.

## Hand-worked example (also in the Replay and validation tab)

4 equiprobable scenarios, 1 year. SARON: 0.8 / 1.2 / 2.0 / 4.0% (mean 2.0, worst case 4.0). Fixed: 2.4% certain. Budget 3.0%.
Binding constraint: 4.0 w + 2.4 (1 − w) = 3.0, hence **w = 0.375**; cost 2.4 − 0.375 × 0.4 = **2.25%**; shadow price λ = 0.4 / 1.6 = **0.25**.

## Result with real data (loan 800,000, risk budget CHF 20,000, alpha 95%, SARON margin 1%, 2,000 paths, seed 42, trend removed)

| Engine | Allocation | Expected interest / year | CVaR (bootstrap / factors) | Shadow price |
| --- | --- | --- | --- | --- |
| Random walk only | 76% fixed 10-year, 12% fixed 1-year, 12% SARON | CHF 15,907 | 20,000 / 17,393 | 0.245 |
| Factors only | 100% SARON | CHF 9,418 | 33,750 / 17,940 | 0 |
| **Robust (default)** | **77% fixed 10-year, 15% SARON, 6% fixed 1-year, 2% fixed 2-year** | **CHF 15,618** (average of the two models) | **20,000 / 17,149** | **0.333** |

Minimum feasible budget CHF 16,713 (100% fixed 10-year). Without removing the historical trend, the robust mix becomes 51% fixed 10-year, 29% fixed 1-year,
19% SARON and the shadow price 0.84: **the result depends on this assumption**. The factor-only mix exceeds the budget in the other model:
this is model risk. The budget is a **CVaR** constraint (average of the tail of the maximum yearly interest), not a guaranteed cap.

Out-of-sample replay, 18 semi-annual starts 2013-2021, 5 observed years, budget 20,000 (interest **reconstructed** with our assumptions, overlapping periods):
robust mix CHF 46,476 on average, 0 breaches; all SARON 47,903, 6 breaches; all fixed 10-year 70,455, 2; 50/50 59,179, 0; factor model alone: 6 breaches.

## Conventions and corrections after the audit (3 Dec 2026)

- **SARON paid** = max(market SARON, 0) + margin, in the simulation, the shock and the replay (monthly approximation of Compounded SARON). These are assumptions, not a bank's offer.
- **Factor model**: parameters estimated on the chosen window, initial condition computed on the starting curve; the target shift keeps the starting curve and converges to the new target; centred innovations.
- **Kuhn-Tucker**: full Lagrangian (one λ per model, η per scenario, ρ for u), residuals computed on the raw solver values, nothing is truncated before the test.
- Monthly calendar checked (gaps, duplicates, non-finite values rejected); infeasibility distinguished from a solver failure; alpha validated; replay configurable by engine with a log of exclusions.
- Finding-by-finding detail: `AUDIT_REPONSE.md`.

## Stated limits

- Non-amortising loan, no fees, no taxation (rental value, interest deduction).
- SARON margin, floor on fixed rates, rate shock: **assumptions**. Fixed rates are **published** rates (unweighted average,
  new business), not a bank's offer.
- Swiss rates changed regime (negative, then rising): scenarios drawn from the past may underestimate risk.
- A single observed past: the historical replay does not prove that a strategy always wins.

## Structure

| File | Role |
| --- | --- |
| `app.py` | Streamlit application (9 tabs: decision, context and alternatives, market and model, risk and shocks, Kuhn-Tucker optimality, model risk, allocation stability, replay and validation, data and export) |
| `curve.py` | Curve, scenarios, CVaR, optimisation, KKT diagnostics, verification, replay |
| `engines.py` | Two scenario engines: random walk (bootstrap) and factor model (PCA + AR(1)) |
| `model.py` | SNB CSV reader and first version of the model (3 tranches, kept for comparison) |
| `data/` | SNB exports (zikrepro, zimoma) of 2 Dec 2026 |
| `stability.py` | Allocation stability: re-optimisation over several seeds or history windows (`allocation_stability`, `summarize`) |
| `tests/` | 63 tests (including `test_audit.py`: analytical and non-regression cases from the audit) |
| `DATA_PROVENANCE.md`, `SOURCES.md` | Data provenance, justification log |
| `VIDEO_SCRIPT.md`, `PRESENTATION_PLAN.md` | 3-minute video script, 4-minute presentation plan |
| `AI_COMPARISON.md`, `AI_USAGE.md` | Comparison with a general-purpose AI, AI-use declaration |


## Allocation stability (tab "Allocation stability")

An optimal allocation is an estimated number. The tab redoes the whole optimisation 10 to 60 times, either changing only the random
draw ("seeds") or keeping only a random window of the observed history ("history", with the model recalibrated each
time; starting rates remain today's). It shows the range of each tranche's share, the share of cases where the dominant tranche
stays the same, the share of the loan to move on average to reach the allocation of a repetition, and the stress payment that the
reference allocation would suffer in each repetition.

Results with default settings (robust, budget CHF 20,000, margin 1%, 40 repetitions, 1,000 paths, base seed 42):

| What we vary | Dominant tranche unchanged | Share of loan to move (average) | Share in fixed rates (min / median / max) |
| --- | --- | --- | --- |
| Random draw only | 100% | 3% | 81% / 84% / 87% |
| 150-month window (12.5 years) out of 227 | 90% | 17% | 0% / 82% / 89% |
| 90-month window (7.5 years) out of 227 | 45% | 47% | 0% / 30% / 90% |

Reading: simulation noise barely changes anything. However, the allocation depends on the observed rate regime: on some history windows
(low or negative rates only), the optimum is 100% SARON. The shorter the window, the less reliable the allocation. This test
measures the sensitivity of the estimate, not the quality of a forecast.
