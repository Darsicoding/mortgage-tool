"""
Swiss mortgage: how to split the loan between SARON and fixed rates from 1 to 10 years?
Streamlit app (version 3). Run with:  python3 -m streamlit run app.py
"""
from __future__ import annotations

import hashlib
import io
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import curve as cv
import engines as en
import model as m
import stability as sb

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
BUNDLED = {"zikrepro": DATA_DIR / "snb-data-zikrepro-en-all-20261201_1430.csv",
           "zimoma": DATA_DIR / "snb-data-zimoma-en-all-20261201_1430.csv"}

st.set_page_config(page_title="Swiss mortgage optimiser", page_icon="🏠", layout="wide")

NAMES = cv.TRANCHE_NAMES
COLORS = ["#2563eb", "#86efac", "#4ade80", "#22c55e", "#a3b836", "#eab308", "#f59e0b", "#f97316", "#ea580c", "#dc2626", "#9f1239"]
MIX_COLOR = "#4f46e5"
MODEL_LABELS = {"robuste": "Robust: the budget must hold in both models (recommended)",
                "bootstrap": "Random walk (resampling of rate changes)",
                "facteurs": "Mean-reverting factors (level, slope, curvature)"}

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1300px;}
      h1 {font-weight: 780; letter-spacing: -0.025em; margin-bottom: .1rem; font-size: 2.1rem;}
      h5 {margin-top: 1.4rem;}
      .sub {color:#5b5f73; font-size:1.0rem; margin-bottom:1rem;}
      .hero {background: linear-gradient(135deg,#312e81 0%,#4f46e5 60%,#6366f1 100%); color:#fff; border-radius:18px; padding:22px 26px;
             margin:6px 0 16px 0; box-shadow:0 6px 24px rgba(79,70,229,.25);}
      .hero .k {font-size:.74rem; letter-spacing:.12em; text-transform:uppercase; opacity:.8; font-weight:650;}
      .hero .t {font-size:1.45rem; font-weight:720; line-height:1.3; margin:4px 0 6px 0;}
      .hero .s {font-size:.95rem; opacity:.92;}
      .card {background:#fff; border:1px solid #e6e8f2; border-radius:16px; padding:15px 17px; height:100%;
             box-shadow:0 1px 2px rgba(20,20,60,.04);}
      .card .lab {font-size:.74rem; text-transform:uppercase; letter-spacing:.07em; color:#7a7e93; font-weight:650;}
      .card .val {font-size:1.7rem; font-weight:770; color:#1b1d2a; margin-top:2px;}
      .card .hint {font-size:.8rem; color:#6b6f84; margin-top:2px;}
      .note {background:#f5f6ff; border-left:4px solid #4f46e5; border-radius:8px; padding:10px 14px; font-size:.92rem; color:#33364a;}
      .warnbox {background:#fff7ed; border-left:4px solid #f97316; border-radius:8px; padding:10px 14px; font-size:.92rem; color:#7c2d12;}
      .stTabs [data-baseweb="tab"] {font-weight:620; font-size:.95rem;}
      .stTabs [aria-selected="true"] {color:#4f46e5;}
      .chip {display:inline-block; background:#eef0ff; color:#3730a3; border-radius:999px; padding:3px 11px; font-size:.82rem; font-weight:600; margin:2px 6px 2px 0;}
      .chip.g {background:#ecfdf5; color:#047857;} .chip.o {background:#fff7ed; color:#c2410c;} .chip.r {background:#fef2f2; color:#b91c1c;}
      .panel {background:#fff; border:1px solid #e6e8f2; border-radius:16px; padding:16px 20px; box-shadow:0 1px 2px rgba(20,20,60,.04); height:100%;}
      .panel h4 {margin:0 0 6px 0; font-size:1.02rem;}
      .panel p {margin:0; font-size:.9rem; color:#40445a; line-height:1.5;}
      .panel .ico {font-size:1.35rem;}
      .vs {display:flex; align-items:center; justify-content:center; font-weight:800; color:#9aa0b8; font-size:1.1rem;}
      .delta {font-size:1.05rem; font-weight:700;}
      .sentence {background:#fff; border:1px solid #c7d2fe; border-left:6px solid #4f46e5; border-radius:14px; padding:18px 22px; font-size:1.08rem; line-height:1.65; color:#1b1d2a;}
      .sentence b {color:#4338ca;}
      .legend-row {display:flex; gap:18px; flex-wrap:wrap; font-size:.88rem; color:#40445a; margin:-4px 0 6px 2px;}
      .dot {display:inline-block; width:11px; height:11px; border-radius:3px; margin-right:6px; vertical-align:-1px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------------------------- helpers
def chf(x: float) -> str:
    return "CHF " + f"{x:,.0f}".replace(",", "'")


def pct(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}%"


_NEW_API = tuple(int(x) for x in st.__version__.split(".")[:2] if x.isdigit()) >= (1, 49)   # width="stretch" exists from 1.49
FIGS: dict[str, go.Figure] = {}                    # figures kept for the exported report


def show(fig: go.Figure, key: str, report: bool = False):
    fig.update_layout(template="plotly_white", font=dict(family="Inter, system-ui, sans-serif", size=13),
                      margin=dict(l=10, r=10, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)")
    if report:
        FIGS[key] = fig
    if _NEW_API:
        st.plotly_chart(fig, width="stretch", key=key)
    else:
        st.plotly_chart(fig, use_container_width=True, key=key)


def df_show(obj, **kw):
    if _NEW_API:
        st.dataframe(obj, width="stretch", **kw)
    else:
        st.dataframe(obj, use_container_width=True, **kw)


def card(label: str, value: str, hint: str = ""):
    st.markdown(f'<div class="card"><div class="lab">{label}</div><div class="val">{value}</div>'
                f'<div class="hint">{hint}</div></div>', unsafe_allow_html=True)


def mix_label(w: np.ndarray, thr: float = 0.005) -> str:
    return " + ".join(f"{w[i]*100:.0f}% {NAMES[i]}" for i in np.argsort(-w) if w[i] > thr)


@st.cache_data(show_spinner=False)
def load_curve(files: tuple) -> pd.DataFrame:
    frames = []
    for name, content in files:
        wide = m.read_snb_csv(io.BytesIO(content), name=name.rsplit(".", 1)[0])
        cube = next((k for k in ("zikrepro", "zimoma") if k in name), None)
        if cube:
            wide.columns = [cube + c[c.index("|"):] for c in wide.columns]
            wide = m.friendly_snb_columns(wide)
        frames.append(wide)
    return cv.curve_table(pd.concat(frames, axis=1).sort_index())


@st.cache_data(show_spinner="Simulating rate scenarios…")
def make_scenarios(engine, curve, start, end, center, margin, horizon, n_paths, seed, floor_fixed, anchor_shift):
    return en.scenarios_by_engine(engine, curve, start, end, center, margin, horizon, n_paths, seed, floor_fixed, anchor_shift)


@st.cache_data(show_spinner="Optimising…")
def solve(P, b, alpha, active):
    return cv.solve_cvar(P, b, alpha, list(active))


@st.cache_data(show_spinner=False)
def min_budget(P, alpha, active):
    return cv.min_feasible_budget(P, alpha, list(active))


@st.cache_data(show_spinner="Computing the frontier…")
def frontier(P, budgets, alpha, active):
    return cv.frontier(P, budgets, alpha, list(active))


@st.cache_data(show_spinner="Computing the sensitivity map…")
def sensitivity(P, budgets_pct, margins, base_margin, alpha, active):
    out = {}
    for mg in margins:
        Pm = [p.copy() for p in P]
        for p in Pm:
            p[:, :, 0] += mg - base_margin
        for bp in budgets_pct:
            s = cv.solve_cvar(Pm, bp, alpha, list(active))
            out[(bp, mg)] = None if s is None else (s.cost, float(s.w[5:].sum()), float(s.w[0]))
    return out


@st.cache_data(show_spinner=False)
def factor_model(curve, start, end):
    sub = curve[(curve.index >= pd.Timestamp(start)) & (curve.index <= pd.Timestamp(end))]
    return en.fit_factor_model(sub)


def strategies(sol_w: np.ndarray) -> dict[str, np.ndarray]:
    def one(i):
        w = np.zeros(11); w[i] = 1.0; return w
    half = np.zeros(11); half[0], half[10] = 0.5, 0.5
    ladder = np.zeros(11); ladder[1:] = 0.1
    return {"All SARON": one(0), "All fixed 5-year": one(5), "All fixed 10-year": one(10),
            "50% SARON / 50% fixed 10-year": half, "Ladder 1 to 10 years (10% each)": ladder, "Optimal mix (tool)": sol_w}


# ----------------------------------------------------------------------------------------------- header
st.title("Swiss mortgage: SARON, fixed, and for how many years?")
st.markdown('<div class="sub">Mortgage structure optimiser under a risk constraint (CVaR), calibrated on the rates published by the '
            'Swiss National Bank. Master in Finance, Mathematics for Economics and Finance.</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------------------------------------ data
st.sidebar.markdown("### 1. Data")
bundled_ok = all(p.exists() for p in BUNDLED.values())
options = (["SNB data included (retrieved 2 Dec 2026)"] if bundled_ok else []) + ["Upload my SNB CSV files"]
source = st.sidebar.radio("Source", options, label_visibility="collapsed")
try:
    if source.startswith("SNB data included"):
        curve = load_curve(tuple((p.name, p.read_bytes()) for p in BUNDLED.values()))
        sources_used = [p.name for p in BUNDLED.values()]
        source_md5 = {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in BUNDLED.values()}
    else:
        files = st.sidebar.file_uploader("CSV exports from data.snb.ch (zikrepro and zimoma)", type="csv", accept_multiple_files=True)
        if not files:
            st.info("Upload the two CSV files from the SNB data portal (data.snb.ch): cube **zikrepro** (published mortgage rates) "
                    "and cube **zimoma** (SARON). See the README, section “Data”.")
            st.stop()
        curve = load_curve(tuple((f.name, f.getvalue()) for f in files))
        sources_used = [f.name for f in files]
        source_md5 = {f.name: hashlib.md5(f.getvalue()).hexdigest() for f in files}
except ValueError as e:
    st.error(f"Unusable data: {e}")
    st.stop()

y_min, y_max = int(curve.index.min().year), int(curve.index.max().year)
y_lo, y_hi = st.sidebar.slider("History used for calibration", y_min, y_max, (y_min, y_max))

st.sidebar.markdown("### 2. Your loan")
loan = st.sidebar.number_input("Loan amount (CHF)", 100_000, 5_000_000, 800_000, 50_000)
budget_chf = st.sidebar.number_input("Risk budget: CVaR of the maximum yearly interest (CHF)", 1_000, 500_000, 20_000, 1_000,
                                     help="Maximum yearly interest you can bear. Respected on average in the worst scenarios (CVaR).")
horizon = st.sidebar.slider("Horizon (years)", 3, 10, 10)
alpha = st.sidebar.select_slider("Stress severity (CVaR)", options=[0.90, 0.95, 0.99], value=0.95,
                                 format_func=lambda a: f"average of the worst {round((1-a)*100)}% of scenarios")

st.sidebar.markdown("### 3. Rate model")
engine_choice = st.sidebar.radio("Scenario generator", list(MODEL_LABELS), format_func=lambda k: MODEL_LABELS.get(k, k),
                                 help="The factor model assumes rates revert to their historical mean; the random walk does not.")
engine_choice = {v: k for k, v in MODEL_LABELS.items()}.get(engine_choice, engine_choice)   # robust to versions that return the label
anchor_shift = st.sidebar.slider("Long-term target of the factor model: shift (points)", -1.0, 2.0, 0.0, 0.1,
                                 help="Assumption: 0 = historical mean 2007-2026. A positive shift assumes higher long-term rates.")
margin = st.sidebar.slider("SARON margin (% per year)", 0.5, 2.0, 1.0, 0.05,
                           help="Assumption: PostFinance advertises a margin from 1.00%, Comparis a SARON at 0.8-1.2%.")
center = st.sidebar.checkbox("Remove the historical trend (random walk)", True)
floor_fixed = st.sidebar.slider("Floor on simulated fixed rates (%)", 0.0, 1.5, 0.5, 0.1, help="Modelling assumption.")
n_paths = st.sidebar.select_slider("Simulated paths", [500, 1000, 2000, 4000], 2000)
seed = st.sidebar.number_input("Random seed", 0, 10_000, 42)
allowed = st.sidebar.multiselect("Allowed tranches", NAMES, default=NAMES)

st.sidebar.markdown("### 4. Alternative scenario")
alt_on = st.sidebar.checkbox("Compare with another scenario", True)
alt_budget = st.sidebar.number_input("Alternative budget (CHF)", 1_000, 500_000, 30_000, 1_000, disabled=not alt_on)
alt_margin = st.sidebar.slider("Alternative SARON margin (%)", 0.5, 2.0, 1.0, 0.05, disabled=not alt_on)

# ------------------------------------------------------------------------------------------------ computation
active = tuple(i for i, n in enumerate(NAMES) if n in allowed)
if not active:
    st.error("Allow at least one tranche in the left menu.")
    st.stop()
start_s, end_s = f"{y_lo}-01-01", f"{y_hi}-12-31"
try:
    P_boot = make_scenarios("bootstrap", curve, start_s, end_s, center, margin, horizon, n_paths, int(seed), floor_fixed, 0.0)
except ValueError as e:
    st.error(f"Unusable history period: {e}")
    st.stop()
try:
    P_fact = make_scenarios("facteurs", curve, start_s, end_s, center, margin, horizon, n_paths, int(seed), floor_fixed, anchor_shift)
    fact_msg = ""
except ValueError as e:
    P_fact, fact_msg = None, f"The factor model is not available over this period: {e}"
if P_fact is None and engine_choice != "bootstrap":
    st.error(fact_msg + " Choose “Random walk” or widen the period.")
    st.stop()
MODELS = {"bootstrap": P_boot} | ({"facteurs": P_fact} if P_fact is not None else {})
Plist = [P_boot, P_fact] if engine_choice == "robuste" else [MODELS[engine_choice]]
Pref = Plist[0] if len(Plist) == 1 else P_boot                    # reference array for the scenario charts
r0 = curve.iloc[-1].to_numpy()
b = budget_chf / loan * 100
bmin, bmin_w = cv.min_feasible_budget(Plist, alpha, list(active), return_w=True)
bmin_chf = bmin / 100 * loan
sol = solve(Plist, b, alpha, active)

tabs = st.tabs(["Decision", "Context and alternatives", "Market and model", "Risk and shocks", "Optimality (Kuhn-Tucker)", "Model risk", "Allocation stability", "Replay and validation", "Data and export"])
t_dec, t_ctx, t_mkt, t_risk, t_kkt, t_mod, t_stab, t_val, t_data = tabs

if sol is None:
    with t_dec:
        st.error(f"**Budget too low.** Even the safest choice costs at least {chf(bmin_chf)} per year under stress "
                 f"({pct(bmin)} of the loan). Raise the budget above {chf(bmin_chf)} or allow more tranches.")
    st.stop()
exp_chf = sol.cost / 100 * loan
pctl = round((1 - alpha) * 100)


def cross_eval(w):
    """CVaR (CHF) and expected interest (CHF/year) of an allocation in each model."""
    return {k: (cv.portfolio_cvar(P, w, alpha) / 100 * loan, cv.expected_rate(P, w) / 100 * loan) for k, P in MODELS.items()}


# =========================================================================================== 1. Decision
with t_dec:
    lam_txt = (f"Each additional CHF 1'000 of budget would save about CHF {sol.lam*1000:,.0f} of interest per year (local effect)."
               if sol.binding else "Your budget is not binding: more room would not save anything.")
    st.markdown(
        f'<div class="hero"><div class="k">Recommendation for a {chf(loan)} loan over {horizon} years</div>'
        f'<div class="t">{mix_label(sol.w)}</div>'
        f'<div class="s">Expected interest: {chf(exp_chf)} per year ({pct(sol.cost)} of the loan). In the worst {pctl}% of scenarios, the average '
        f'maximum yearly payment is {chf(sol.cvar/100*loan)}, within your budget of {chf(budget_chf)}. {lam_txt}</div></div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        card("Expected interest per year", chf(exp_chf), f"i.e. {pct(sol.cost)} of the loan")
    with c2:
        card("Payment under stress", chf(sol.cvar / 100 * loan), f"average of the worst {pctl}% of scenarios")
    with c3:
        card("Shadow price of the budget", f"{sol.lam:.2f}" if sol.binding else "0",
             "CHF of interest saved per extra CHF of budget" if sol.binding else "budget not binding")
    with c4:
        card("Minimum feasible budget", chf(bmin_chf), "least risky mix: " + mix_label(bmin_w))

    st.markdown("##### Recommended split")
    fig = go.Figure()
    for i in np.argsort(-sol.w):
        if sol.w[i] > 0.005:
            fig.add_bar(y=["Mix"], x=[sol.w[i] * 100], orientation="h", name=NAMES[i], marker_color=COLORS[i],
                        text=f"{NAMES[i]}<br>{sol.w[i]*100:.0f}%", textposition="inside", insidetextanchor="middle",
                        hovertemplate=NAMES[i] + ": %{x:.1f}% = %{customdata}<extra></extra>", customdata=[chf(sol.w[i] * loan)])
    fig.update_layout(barmode="stack", height=110, showlegend=False, xaxis=dict(range=[0, 100], visible=False),
                      yaxis=dict(visible=False), margin=dict(l=0, r=0, t=8, b=8), bargap=0.05)
    show(fig, "alloc", report=True)
    st.markdown('<div class="legend-row">' + "".join(
        f'<span><span class="dot" style="background:{COLORS[i]}"></span><b>{NAMES[i]}</b>: {chf(sol.w[i] * loan)} ({sol.w[i]*100:.0f}%)</span>'
        for i in np.argsort(-sol.w) if sol.w[i] > 0.005) + "</div>", unsafe_allow_html=True)

    st.markdown("##### Comparison with simpler strategies")
    rows = []
    for name, w in strategies(sol.w).items():
        stress = max(cv.portfolio_cvar(P, w, alpha) for P in Plist) / 100 * loan
        rows.append({"Strategy": name, "Expected interest / year": float(np.mean([cv.expected_rate(P, w) for P in Plist])) / 100 * loan,
                     "Payment under stress": stress, "Within budget": "✅" if stress <= budget_chf + 1 else "❌ exceeds"})
    tbl = pd.DataFrame(rows)
    df_show(tbl.style.format({"Expected interest / year": chf, "Payment under stress": chf}).apply(
        lambda r: ["font-weight:700;background:#eef0ff" if r["Strategy"].startswith("Optimal mix") else "" for _ in r], axis=1),
        hide_index=True)
    st.caption(f"“Stress” = average of the worst {pctl}% of scenarios of the maximum yearly payment over the horizon"
               + (" (the higher of the two models)." if len(Plist) > 1 else ".") + " Non-amortising loan, no fees or taxes.")

    st.markdown("##### What safety costs (efficient frontier)")
    grid = tuple(np.round(np.linspace(bmin * 1.0005, max(b, bmin) * 1.9 + 0.3, 14), 4))
    fr = frontier(Plist, grid, alpha, active)
    if fr:
        fig = go.Figure()
        fig.add_scatter(x=[x[0] / 100 * loan for x in fr], y=[x[1] / 100 * loan for x in fr], mode="lines+markers",
                        line=dict(color=MIX_COLOR, width=3), name="Optimal mix",
                        hovertext=[mix_label(x[2]) for x in fr], hovertemplate="Budget %{x:,.0f}<br>Interest %{y:,.0f}<br>%{hovertext}<extra></extra>")
        fig.add_scatter(x=[budget_chf], y=[exp_chf], mode="markers", marker=dict(size=14, color="#dc2626", line=dict(color="#fff", width=2)),
                        name="Your budget")
        fig.update_layout(height=340, xaxis_title="Risk budget: CVaR of the maximum yearly interest (CHF)",
                          yaxis_title="Expected interest per year (CHF)", legend=dict(orientation="h", y=1.14))
        show(fig, "frontier", report=True)
        st.caption("Each point is an optimal split for a given budget. On the left: the minimum budget, the least risky split. "
                   "On the right, when the budget no longer binds, the cheapest split. The (signed) slope of the curve is −λ, the opposite of the shadow price.")

    if alt_on:
        st.markdown("##### Alternative scenario")
        Pa = [p.copy() for p in Plist]
        for p in Pa:
            p[:, :, 0] += alt_margin - margin
        ba = alt_budget / loan * 100
        sa = solve(Pa, ba, alpha, active)
        def _panel(title, budget_v, margin_v, sol_v, tag):
            if sol_v is None:
                return f'<div class="panel"><span class="chip r">{tag}</span><h4>Budget too low</h4><p>No split respects this budget with this margin.</p></div>'
            return (f'<div class="panel"><span class="chip">{tag}</span>'
                    f'<h4>{mix_label(sol_v.w)}</h4>'
                    f'<p>Budget <b>{chf(budget_v)}</b> · SARON margin <b>{pct(margin_v)}</b></p>'
                    f'<p style="margin-top:8px">Expected interest <b>{chf(sol_v.cost/100*loan)}</b> per year · shadow price <b>{sol_v.lam:.2f}</b></p></div>')
        a1, a2, a3 = st.columns([5, 5, 3])
        a1.markdown(_panel("Base", budget_chf, margin, sol, "Base"), unsafe_allow_html=True)
        a2.markdown(_panel("Alternative", alt_budget, alt_margin, sa, "Alternative"), unsafe_allow_html=True)
        if sa is not None:
            d = sa.cost / 100 * loan - exp_chf
            col = "#047857" if d <= 0 else "#b91c1c"
            a3.markdown(f'<div class="panel"><span class="chip {"g" if d <= 0 else "r"}">Difference</span>'
                        f'<div class="delta" style="color:{col};margin-top:8px">{"+" if d > 0 else "−"}{chf(abs(d))}</div>'
                        f'<p>per year compared with the base case</p></div>', unsafe_allow_html=True)

# ============================================================================ Context and alternatives
with t_ctx:
    st.markdown("##### The decision in one sentence")
    st.markdown('<div class="sentence">For <b>a Swiss homeowner taking out or renewing a mortgage</b>, this tool helps decide '
                '<b>how much to place in SARON and in fixed rates, and for which maturities</b>, using <b>the rates published by the SNB (2007-2026), '
                'simulated rate scenarios and an optimisation under a risk constraint (Kuhn-Tucker)</b>. '
                'Compared with <b>the “all SARON”, “all fixed” or “half-half” rule of comparison sites and banks</b>, it contributes '
                '<b>a split that respects a quantified stress budget, the price of that budget (the multiplier λ) and a robustness check</b>.</div>',
                unsafe_allow_html=True)

    st.markdown("##### A concrete situation")
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="panel"><div class="ico">📥</div><h4>What you provide</h4><p>Loan amount (CHF 800,000), '
                'risk budget (CVaR of the maximum yearly interest, CHF 20,000), horizon (10 years), SARON margin offered by your bank.</p></div>', unsafe_allow_html=True)
    c2.markdown('<div class="panel"><div class="ico">⚙️</div><h4>What the tool computes</h4><p>Thousands of rate paths, the expected cost of each tranche, '
                'then the cheapest split whose yearly payment in the worst scenarios stays within your budget.</p></div>', unsafe_allow_html=True)
    c3.markdown('<div class="panel"><div class="ico">✅</div><h4>What you get</h4><p>A split (default settings example: 77% fixed 10-year, 15% SARON, …), '
                'its cost, the price of one more franc of budget and the cases where it does not hold. You can then discuss it with your bank.</p></div>', unsafe_allow_html=True)

    st.markdown("##### Existing alternatives: what they do well, what the tool adds")
    alt = pd.DataFrame([
        {"Alternative": "Comparis comparison (SARON vs fixed page)", "Type": "Web comparison site",
         "Fait bien": "Explains the differences: SARON adjusted every 3 months, lower exit penalty, fixed = budget security; suggests splitting into tranches.",
         "Limite": "No quantification of the split and no household-specific risk budget.",
         "Apport": "A quantified split under a budget constraint."},
        {"Alternative": "UBS guide “SARON or fixed rate”", "Type": "Published method",
         "Fait bien": "Compares cumulated 10-year costs for CHF 1 million under 3 rate scenarios (base: fixed 155 k, SARON 168 k; high rates: SARON 258 k) and advises combining.",
         "Limite": "Three fixed scenarios chosen by the bank; no optimisation of the split.",
         "Apport": "Scenarios drawn from the data, stress budget chosen by the user, price of the budget."},
        {"Alternative": "PostFinance SARON offer", "Type": "Bank product",
         "Fait bien": "3-month compounded SARON plus individual margin (from 1.00%), option to fix.",
         "Limite": "One product, not a decision tool on the structure.",
         "Apport": "Compares the product with other maturities; the 1.00% margin is our base assumption, adjustable."},
        {"Alternative": "Simple 50/50 rule", "Type": "Common heuristic",
         "Fait bien": "Easy to understand; recommended in the form “combine” by the sources above.",
         "Limite": "Does not say whether the budget is respected under stress.",
         "Apport": "In the Decision tab, the 50/50 is compared with the optimal mix under the same budget, with the chosen configuration."},
    ])
    _ac = st.columns(2)
    for k, r in alt.iterrows():
        _ac[k % 2].markdown(
            f'<div class="panel" style="margin-bottom:14px"><span class="chip">{r["Type"]}</span><h4 style="margin-top:6px">{r["Alternative"]}</h4>'
            f'<p><span class="chip g">Does well</span> {r["Fait bien"]}</p>'
            f'<p style="margin-top:6px"><span class="chip o">Limit</span> {r["Limite"]}</p>'
            f'<p style="margin-top:6px"><span class="chip">Our tool</span> {r["Apport"]}</p></div>', unsafe_allow_html=True)

    st.markdown("##### Status of the claims")
    st.markdown('<span class="chip g">Researched fact</span> SNB rates, descriptions of the offers, UBS scenarios (not guaranteed)<br>'
                '<span class="chip o">Assumption</span> SARON margin 1.00%, floor on fixed rates, non-amortising loan, no fees or taxes<br>'
                '<span class="chip r">Untested</span> adoption by real households: no user interview was conducted', unsafe_allow_html=True)

    st.markdown("##### Sources")
    st.markdown(
        "- SNB, data portal: [zikrepro](https://data.snb.ch/en/topics/ziredev/cube/zikrepro) and [zimoma](https://data.snb.ch/en/topics/ziredev/cube/zimoma), retrieved 2 Dec 2026.\n"
        "- Comparis, [SARON or fixed mortgage](https://www.comparis.ch/hypotheken/hypothekarzinsen/vergleich-saronhypothek-festhypothek), 15 Oct 2026.\n"
        "- UBS, [SARON or fixed rate](https://www.ubs.com/ch/de/services/guide/mortgages-and-financing/articles/saron-or-fixed-rate-mortgage.html), 3 Nov 2026.\n"
        "- PostFinance, [SARON mortgage](https://www.postfinance.ch/de/privat/finanzieren/hypotheken/saron-hypothek.html), 2 Dec 2026.\n"
        "- SNB, Financial Stability Report 2026 (2 July 2026).\n"
        "- N. Schürhoff, *Mathematics for Economics and Finance* (course textbook), University of Lausanne, 16 Aug 2025: Kuhn-Tucker conditions (§6.7), "
        "Lagrange multiplier as shadow price (§6.6.6), envelope theorem (§6.9.3).")

# ===================================================================================== 2. Market and model
with t_mkt:
    st.markdown("##### The Swiss rate curve (published rates for new mortgages)")
    mats = ["SARON"] + [f"{k} year" + ("s" if k > 1 else "") for k in range(1, 11)]
    hist = curve[(curve.index >= pd.Timestamp(start_s)) & (curve.index <= pd.Timestamp(end_s))]
    q10, q50, q90 = (np.percentile(hist.to_numpy(), q, axis=0) for q in (10, 50, 90))
    fig = go.Figure()
    fig.add_scatter(x=mats, y=q90, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=mats, y=q10, mode="lines", fill="tonexty", fillcolor="rgba(79,70,229,.12)", line=dict(width=0), name=f"80% of months since {start_s[:4]}")
    fig.add_scatter(x=mats, y=q50, mode="lines", line=dict(color="#9ca3af", dash="dot"), name="Historical median")
    fig.add_scatter(x=mats, y=r0, mode="lines+markers", line=dict(color=MIX_COLOR, width=3), name=f"Latest observation ({curve.index[-1]:%b %Y})")
    fig.update_layout(height=340, yaxis_title="Rate (% per year)", legend=dict(orientation="h", y=1.14))
    show(fig, "curve", report=True)
    st.caption("SARON is a short rate; it is below all fixed rates today (steep curve), hence the appeal of SARON.")

    if P_fact is None:
        st.info(fact_msg)
    else:
        st.markdown("##### Factor model: three factors explain almost the whole curve")
        fm = factor_model(curve, start_s, end_s)
        hl = fm.half_life_months()
        names_f = ["Level", "Slope", "Curvature"]
        fig = go.Figure()
        for j in range(3):
            sgn = np.sign(fm.B[j].sum()) if j == 0 else np.sign(fm.B[j][-1] - fm.B[j][0]) if j == 1 else 1.0
            fig.add_scatter(x=mats, y=fm.B[j] * (sgn or 1.0), mode="lines+markers", name=f"{names_f[j]} ({fm.explained[j]*100:.1f}%)")
        fig.update_layout(height=300, yaxis_title="Loading by maturity", legend=dict(orientation="h", y=1.14))
        show(fig, "loadings")
        f1, f2, f3 = st.columns(3)
        for col, j in zip((f1, f2, f3), range(3)):
            with col:
                card(f"{names_f[j]} factor", f"{fm.explained[j]*100:.1f}%", f"variance explained; AR(1) φ = {fm.phi[j]:.3f}, half-life {hl[j]:.0f} months")
        st.markdown(
            '<div class="note"><b>Dynamics.</b> f<sub>t+1</sub> = φ f<sub>t</sub> + ε<sub>t+1</sub>, with φ estimated by least squares for each factor; '
            'the shocks ε are drawn jointly from history (fat tails and correlations preserved). Rates revert to their historical mean '
            '(anchoring assumption, adjustable in the left sidebar).</div>', unsafe_allow_html=True)

        st.markdown("##### Simulated SARON under the two models")
        yrs = np.arange(1, horizon + 1)
        fig = go.Figure()
        for key, P, color in (("bootstrap", P_boot, "#2563eb"), ("facteurs", P_fact, "#f97316")):
            sa_ = P[:, :, 0] - margin
            lo, md, hi = np.percentile(sa_, [5, 50, 95], axis=0)
            fig.add_scatter(x=yrs, y=hi, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
            fig.add_scatter(x=yrs, y=lo, mode="lines", fill="tonexty", fillcolor=("rgba(37,99,235,.15)" if key == "bootstrap" else "rgba(249,115,22,.15)"),
                            line=dict(width=0), name=("Random walk: 90%" if key == "bootstrap" else "Factors: 90%"))
            fig.add_scatter(x=yrs, y=md, mode="lines", line=dict(color=color, width=3), name=("Random walk: median" if key == "bootstrap" else "Factors: median"))
        fig.update_layout(height=340, xaxis_title="Year", yaxis_title="Average SARON of the year (%, excluding margin)", legend=dict(orientation="h", y=1.18))
        show(fig, "saron_models", report=True)
        st.caption("The random walk lets SARON drift far away; the factor model pulls it back to its historical mean, close to zero. "
                   "This disagreement is the model risk: see the dedicated tab.")

# ======================================================================================= 3. Risk and shocks
with t_risk:
    st.markdown("##### What would you pay each year?")
    choice = st.radio("Strategy to look at", list(strategies(sol.w).keys())[::-1], horizontal=True)
    model_choice = st.radio("Model", list(MODELS), format_func=lambda k: MODEL_LABELS.get(k, k), horizontal=True)
    model_choice = {v: k for k, v in MODEL_LABELS.items()}.get(model_choice, model_choice)
    w_sel = strategies(sol.w)[choice]
    Z = (MODELS[model_choice] @ w_sel) / 100 * loan
    yrs = np.arange(1, horizon + 1)
    q5, q50, q95 = np.percentile(Z, [5, 50, 95], axis=0)
    fig = go.Figure()
    fig.add_scatter(x=yrs, y=q95, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=yrs, y=q5, mode="lines", fill="tonexty", fillcolor="rgba(79,70,229,.18)", line=dict(width=0), name="90% of scenarios")
    fig.add_scatter(x=yrs, y=q50, mode="lines", line=dict(color=MIX_COLOR, width=3), name="Median")
    fig.add_scatter(x=yrs, y=q95, mode="lines", line=dict(color=MIX_COLOR, width=1, dash="dot"), name="Adverse scenario (95th percentile)")
    fig.add_hline(y=budget_chf, line=dict(color="#dc2626", dash="dash"), annotation_text="Your budget")
    fig.update_layout(height=360, xaxis_title="Year", yaxis_title="Interest paid in the year (CHF)", legend=dict(orientation="h", y=1.14))
    show(fig, "fan")

    st.markdown("##### Distribution of the worst yearly payment")
    peak = cv.peak_payment(MODELS[model_choice], w_sel) / 100 * loan
    cvar_chf = cv.cvar_direct(peak, alpha)
    fig = go.Figure()
    fig.add_histogram(x=peak, nbinsx=50, marker_color=MIX_COLOR, opacity=.8, name="Worst yearly payment")
    fig.add_vline(x=cvar_chf, line=dict(color="#dc2626", width=2), annotation_text=f"CVaR {chf(cvar_chf)}")
    fig.add_vline(x=budget_chf, line=dict(color="#16a34a", dash="dash"), annotation_text="Budget", annotation_position="bottom right")
    fig.update_layout(height=300, xaxis_title="Worst yearly payment over the horizon (CHF)", yaxis_title="Number of paths", showlegend=False)
    show(fig, "hist")

    st.markdown("##### What if rates jumped at once?")
    shock = st.slider("Rate shock (percentage points, assumption)", 0.0, 4.0, 2.0, 0.25)
    S = cv.apply_shock(Pref, r0, shock, margin)
    fig = go.Figure()
    for name, w in strategies(sol.w).items():
        if name.startswith(("All fixed 5", "Ladder")):
            continue
        fig.add_scatter(x=yrs, y=(S @ w) / 100 * loan, mode="lines+markers", name=name,
                        line=dict(width=4 if name.startswith("Optimal") else 2, color=MIX_COLOR if name.startswith("Optimal") else None))
    fig.add_hline(y=budget_chf, line=dict(color="#dc2626", dash="dash"), annotation_text="Your budget")
    fig.update_layout(height=360, xaxis_title="Year", yaxis_title="Interest paid in the year (CHF)", legend=dict(orientation="h", y=1.16))
    show(fig, "shock", report=True)
    st.caption(f"Assumed scenario (not observed): all market rates rise by {shock:.2f} points from the start. "
               "Existing fixed rates only move when refinanced; SARON follows immediately.")

# ============================================================================ 4. Optimality (Kuhn-Tucker)
with t_kkt:
    st.markdown("##### The problem")
    st.latex(r"\min_{w}\ \sum_j c_j w_j \quad\text{s.t.}\quad \mathrm{CVaR}_{\alpha}\!\Big(\max_y P_{y}\cdot w\Big)\le b,\quad \sum_j w_j = 1,\quad w_j\ge 0")
    st.markdown("Linear form (Rockafellar-Uryasev). For each model $m$, auxiliary variables $t_m$ (free) and $u_{ms}\\ge0$; "
                r"multipliers $\lambda_m\ge0$ (budget of model $m$), $\eta_{msy}\ge0$ (scenarios), $q$ (sum of shares, free), "
                r"$\nu_j\ge0$ (non-negativity of $w$), $\rho_{ms}\ge0$ (non-negativity of $u$):")
    st.latex(r"\mathcal L=c^\top w+\sum_m\lambda_m\Big(t_m+k_m\textstyle\sum_s u_{ms}-b\Big)+\sum_{m,s,y}\eta_{msy}\big(P_{msy}^\top w-t_m-u_{ms}\big)"
             r"+q\,(1-\mathbf 1^\top w)-\nu^\top w-\sum_{m,s}\rho_{ms}u_{ms}")
    st.markdown(r"with $k_m=\frac{1}{(1-\alpha)S_m}$ ($S_m$ = number of scenarios of model $m$). Stationarity conditions:")
    st.latex(r"c+\sum_{m,s,y}\eta_{msy}P_{msy}-q\mathbf 1-\nu=0,\qquad \lambda_m=\sum_{s,y}\eta_{msy},\qquad \lambda_m k_m=\sum_y\eta_{msy}+\rho_{ms}")
    st.markdown("Dual: optimal cost $=q-b\\sum_m\\lambda_m$. Convention: $q$ is the “marginal” of the equality constraint returned by the solver "
                "(HiGHS), $\\lambda_m$ the opposite of the marginals of the budget constraints. The residuals below are computed on the raw values of the "
                "solver, with no prior truncation.")
    st.markdown("Kuhn-Tucker conditions on the current solution (models used: "
                + ("both, budget respected in each" if len(Plist) > 1 else MODEL_LABELS[engine_choice]) + ").")
    kk = pd.DataFrame({"Tranche": NAMES, "Share w": sol.w, "Reduced cost ν": sol.reduced})
    kk["w × ν"] = kk["Share w"] * kk["Reduced cost ν"]
    kk["Status"] = np.where(kk["Share w"] > 0.005, "used (ν ≈ 0)", np.where(kk["Reduced cost ν"].isna(), "not allowed",
                            np.where(kk["Reduced cost ν"] > 1e-7, "excluded (ν > 0)", "at zero weight (ν ≈ 0: possible degeneracy)")))
    df_show(kk.style.format({"Share w": "{:.1%}", "Reduced cost ν": "{:.4f}", "w × ν": "{:.1e}"}, na_rep="-"), hide_index=True)
    d = sol.diag
    tol = {"primal feasibility": 1e-7, "dual feasibility": 1e-7, "stationarity": 1e-7, "complementarity": 1e-6, "primal-dual gap": 1e-6, "weight truncation": 1e-7}
    lam_txt = " + ".join(f"{x:.4f}" for x in sol.lams)
    chk = pd.DataFrame([{"Condition": k_, "Residual (raw values)": v_, "Tolerance": tol[k_], "Satisfied": "✅" if v_ <= tol[k_] else "❌"} for k_, v_ in d.items()])
    df_show(chk.style.format({"Residual (raw values)": "{:.1e}", "Tolerance": "{:.0e}"}), hide_index=True)
    st.caption(f"Budget multipliers per model: λ = {lam_txt} = {sol.lam:.4f} in total (budget {'binding' if sol.binding else 'not binding'}). "
               f"Duality: cost {sol.cost:.4f}% and q − b·Σλ = {sol.mu - sol.lam * b:.4f}%. Residuals are in rate points; "
               "tolerances were fixed before the computations, not adjusted to obtain a tick.")
    st.markdown(
        f'<div class="note"><b>Reading.</b> A reduced cost ν > 0 means that an extra share in this tranche costs ν rate points per unit of weight '
        f'more than what the budget allows to gain elsewhere (local effect, valid around this optimum: 1% of weight ≈ 0.01·ν point). '
        f'A zero weight with ν = 0 is possible (multiple optima). Shadow price λ = {sol.lam:.3f}: by the envelope theorem, the derivative of the optimal cost with respect to the budget is −λ '
        f'as long as the solution stays on the same segment of the frontier (piecewise affine). A budget increase of CHF 1\'000 therefore saves about CHF {sol.lam*1000:,.0f} '
        f'per year <i>locally</i>; the frontier on the Decision page gives the exact effect.</div>',
        unsafe_allow_html=True)

    st.markdown("##### Sensitivity: allocation and cost by budget and SARON margin")
    bud_grid = tuple(np.round(np.linspace(bmin * 1.03, bmin * 1.03 + (max(b, bmin * 1.4) - bmin) * 1.6, 5), 4))
    mar_grid = tuple(np.round(np.linspace(0.6, 1.6, 5), 2))
    Psub = [p[:1000] for p in Plist]
    sens = sensitivity(Psub, bud_grid, mar_grid, margin, alpha, active)
    which = st.radio("Display", ["Expected interest per year (CHF)", "Share in SARON (%)", "Share in fixed rates of 5 years or more (%)"], horizontal=True)
    zi = {"Expected interest per year (CHF)": 0, "Share in SARON (%)": 2, "Share in fixed rates of 5 years or more (%)": 1}[which]
    Zm, txt = [], []
    for mg in mar_grid:
        row, trow = [], []
        for bp in bud_grid:
            v = sens[(bp, mg)]
            val = np.nan if v is None else (v[0] / 100 * loan if zi == 0 else v[zi] * 100)
            row.append(val); trow.append("" if v is None else (f"{val:,.0f}".replace(",", "'") if zi == 0 else f"{val:.0f}"))
        Zm.append(row); txt.append(trow)
    fig = go.Figure(go.Heatmap(z=Zm, x=[chf(bp / 100 * loan) for bp in bud_grid], y=[f"{mg:.2f}%" for mg in mar_grid], text=txt, texttemplate="%{text}",
                               colorscale="Purples", showscale=False))
    fig.update_layout(height=340, xaxis_title="Budget (CHF per year)", yaxis_title="SARON margin")
    show(fig, "heatmap", report=True)
    st.caption("First 1,000 paths of each model. A lower margin makes SARON more attractive; a wider budget allows more SARON.")

# ============================================================================ 5. Model risk
with t_mod:
    if P_fact is None:
        st.info(fact_msg)
    else:
        st.markdown("##### What if the rate model were wrong?")
        st.write("Each model has its own optimal allocation. We test each allocation in the other model: if it exceeds the budget there, "
                 "it is not robust.")
        s_b, s_f = solve(P_boot, b, alpha, active), solve(P_fact, b, alpha, active)
        s_r = solve([P_boot, P_fact], b, alpha, active)
        rows = []
        for label, s_ in (("Optimal with the random walk", s_b), ("Optimal with the factor model", s_f), ("Robust (budget held in both)", s_r)):
            if s_ is None:
                rows.append({"Allocation": label, "Mix": "budget infeasible in this model"})
                continue
            ev = cross_eval(s_.w)
            rows.append({"Allocation": label, "Mix": mix_label(s_.w),
                         "CVaR random walk": ev["bootstrap"][0], "CVaR factors": ev["facteurs"][0],
                         "Expected interest (random walk)": ev["bootstrap"][1], "Expected interest (factors)": ev["facteurs"][1],
                         "Budget held everywhere": "✅" if max(ev["bootstrap"][0], ev["facteurs"][0]) <= budget_chf + 1 else "❌"})
        mt = pd.DataFrame(rows)
        fmt = {c: chf for c in mt.columns if c.startswith(("CVaR", "Expected interest"))}
        df_show(mt.style.format(fmt, na_rep="-"), hide_index=True)
        if s_b is not None and s_f is not None and s_r is not None:
            ev_f_in_b = cross_eval(s_f.w)["bootstrap"][0]
            st.markdown(
                f'<div class="warnbox"><b>Takeaway.</b> The factor model recommends “{mix_label(s_f.w)}”; in the random walk, this allocation has a '
                f'stress payment of {chf(ev_f_in_b)}, i.e. {"above" if ev_f_in_b > budget_chf + 1 else "below"} your budget of {chf(budget_chf)}. '
                f'The robust allocation costs {chf(s_r.cost/100*loan - (s_b.cost + s_f.cost)/2/100*loan)} more per year than the average of the two optima '
                f'(the price of caution against model risk).</div>', unsafe_allow_html=True)
        st.caption("Robust optimisation: the CVaR budget is imposed in each model; the objective is the average expected cost across models. "
                   "It remains a linear program (one budget constraint per model).")

# ============================================================================= 5b. Allocation stability
@st.cache_data(show_spinner=False)
def stability_run(curve, engine, b_pct, alpha, active, mode, n_rep, base_seed, window_months, center, margin, horizon, n_paths,
                  floor_fixed, anchor_shift, w_ref, start, end):
    return sb.allocation_stability(curve, engine, b_pct, alpha, list(active), mode=mode, n_rep=n_rep, base_seed=base_seed,
                                   window_months=window_months, center=center, margin=margin, horizon=horizon, n_paths=n_paths,
                                   floor_fixed=floor_fixed, anchor_shift=anchor_shift, w_ref=np.array(w_ref), start=start, end=end)


with t_stab:
    st.markdown("##### Is the recommended split solid?")
    st.write("An optimal allocation is an **estimated** number: it depends on the random draw and on the history period used. "
             "Here we redo the whole optimisation several times, changing one or the other, and look at how much the split moves. "
             "The starting rates remain today’s, and so do the budget and the margin.")
    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        st_mode = st.radio("What we vary", ["histoire", "graines"], horizontal=False,
                           format_func=lambda k: {"histoire": "The observed history period (recalibrated each time)",
                                                  "graines": "Only the random draw (same history)"}[k])
    n_hist = len(curve[(curve.index >= pd.Timestamp(start_s)) & (curve.index <= pd.Timestamp(end_s))])
    with sc2:
        st_rep = st.slider("Number of repetitions", 10, 60, 30, 5)
    with sc3:
        if st_mode == "histoire" and n_hist >= 80:
            st_win = st.slider("History window size (months)", 60, n_hist, min(150, n_hist), 6,
                               help="Each repetition uses a random window of this length within the period chosen on the left.")
        else:
            st_win = min(150, n_hist)
            if st_mode == "histoire":
                st.info("History too short for sub-windows: use “random draw only”.")
    if st_mode == "histoire" and n_hist < 80:
        st_mode = "graines"
    run = st.button("Run the stability analysis")
    if run:
        with st.spinner("Re-optimising…"):
            try:
                res = stability_run(curve, engine_choice, b, alpha, active, st_mode, st_rep, int(seed), int(st_win), center, margin, horizon,
                                    min(n_paths, 1000), floor_fixed, anchor_shift, tuple(sol.w), start_s, end_s)
                st.session_state["stab"] = (res, tuple(np.round(sol.w, 6)), budget_chf, engine_choice)
            except ValueError as e:
                st.session_state.pop("stab", None)
                st.error(f"Analysis impossible with these settings: {e}")
    saved = st.session_state.get("stab")
    if saved is not None and saved[1] == tuple(np.round(sol.w, 6)):
        res = saved[0]
        sm = sb.summarize(res, sol.w)
        if sm["n_ok"] == 0:
            st.error("No feasible repetition: the budget is too low for all tested periods.")
        else:
            stable = sm["same_dominant"] >= 0.8 and sm["l1_to_ref"] <= 0.10
            verdict = ("stable" if stable else "sensitive to the data")
            dom = NAMES[int(np.argmax(sol.w))]
            fx = sm["fixed_share"]
            st.markdown(
                f'<div class="{"hero" if stable else "warnbox"}"><div class="k">Verdict over {sm["n_ok"]} repetitions</div>'
                f'<div class="t">Allocation {verdict}</div>'
                f'<div class="s">The dominant tranche remains “{dom}” in {sm["same_dominant"]*100:.0f}% of cases. On average, {sm["l1_to_ref"]*100:.0f}% of the loan '
                f'must be moved to go from your allocation to that of a repetition. The total share in fixed rates ranges from '
                f'{fx.min()*100:.0f}% to {fx.max()*100:.0f}% (median {np.median(fx)*100:.0f}%).</div></div>', unsafe_allow_html=True)
            if res.n_infeasible:
                st.caption(f"{res.n_infeasible} repetition(s) out of {res.n_total} discarded: infeasible budget or unusable period.")
            keep = [i for i in range(11) if sm["max"][i] > 0.01 or sol.w[i] > 0.005]
            tab = pd.DataFrame({
                "Tranche": [NAMES[i] for i in keep],
                "Your allocation": [f"{sol.w[i]*100:.0f}%" for i in keep],
                "Minimum": [f"{sm['min'][i]*100:.0f}%" for i in keep],
                "10th percentile": [f"{sm['p10'][i]*100:.0f}%" for i in keep],
                "Median": [f"{sm['p50'][i]*100:.0f}%" for i in keep],
                "90th percentile": [f"{sm['p90'][i]*100:.0f}%" for i in keep],
                "Maximum": [f"{sm['max'][i]*100:.0f}%" for i in keep],
                "Used (> 1%)": [f"{sm['used'][i]*100:.0f}% of cases" for i in keep]})
            df_show(tab, hide_index=True)
            figs = go.Figure()
            for i in keep:
                figs.add_trace(go.Box(y=res.W[:, i] * 100, name=NAMES[i], boxpoints="all", jitter=0.4, pointpos=0, marker_size=4,
                                      line_width=1.2, showlegend=False))
                figs.add_trace(go.Scatter(x=[NAMES[i]], y=[sol.w[i] * 100], mode="markers", marker=dict(symbol="diamond", size=11, color="#d1495b"),
                                          showlegend=False, hovertemplate="Your allocation: %{y:.0f}%<extra></extra>"))
            figs.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Share of the loan (%)",
                               title="Optimal shares across repetitions (◆ = your current allocation)")
            st.plotly_chart(figs, use_container_width=True)
            rc = res.ref_cvar / 100 * loan
            cc1, cc2, cc3 = st.columns(3)
            with cc1:
                card("Median stress of your allocation", chf(float(np.median(rc))), f"over the {len(rc)} repetitions, budget {chf(budget_chf)}")
            with cc2:
                card("Worst stress encountered", chf(float(rc.max())), "with your allocation kept as is")
            with cc3:
                card("Repetitions above the budget", f"{(rc > budget_chf * 1.005).mean()*100:.0f}%", "exceeding by more than 0.5%")
            st.caption("Reading: if your allocation kept the same stress payment everywhere, it would be “robust to the data”. "
                       "The historical replay (next tab) tests a real past without looking ahead. Here we test the sensitivity of the "
                       "**estimate**, not the quality of a forecast. Short history periods represent only a single rate regime.")
    else:
        st.caption("Click “Run the stability analysis”. It takes a few seconds to about a minute depending on the number of repetitions.")

# ============================================================================= 6. Replay and validation
with t_val:
    st.markdown("##### Hand-worked example (4 scenarios, 1 year, 2 tranches)")
    toy = np.zeros((4, 1, 11)); toy[:, 0, 0] = [0.8, 1.2, 2.0, 4.0]; toy[:, 0, 1] = 2.4
    ts = cv.solve_cvar(toy, 3.0, 0.75, [0, 1])
    st.markdown(
        "SARON: 0.8 / 1.2 / 2.0 / 4.0% depending on the scenario (mean 2.0%, worst case 4.0%). Fixed 1 year: 2.4% certain. Budget 3.0%.  \n"
        "Binding constraint: 4.0·w + 2.4·(1−w) = 3.0, hence **w = 0.375** in SARON. Expected cost: 2.4 − 0.375·0.4 = **2.25%**. "
        "Shadow price: λ = 0.4 / 1.6 = **0.25**.  \n"
        f"The tool gives: w = **{ts.w[0]:.3f}**, cost **{ts.cost:.2f}%**, λ = **{ts.lam:.2f}** ✅")

    st.markdown("##### Independent check on your data")
    st.write("The linear program is compared with an exhaustive grid search (5% step) that computes the CVaR with the direct "
             "formula, without a solver. Four tranches (SARON, 1 year, 5 years, 10 years), 1,000 random-walk scenarios.")
    if st.button("Run the check"):
        with st.spinner("Exhaustive search running…"):
            Pv = P_boot[:1000]
            act4 = [0, 1, 5, 10]
            bmin4 = cv.min_feasible_budget(Pv, alpha, act4)
            out = []
            for extra in (0.15, 0.4):
                bb = bmin4 + extra
                lp = cv.solve_cvar(Pv, bb, alpha, act4)
                gc, gw = cv.brute_force_grid(Pv, bb, alpha, 0.05, act4)
                out.append({"Budget (% of loan)": round(bb, 3), "LP cost": round(lp.cost, 4), "Grid cost": round(gc, 4),
                            "Gap": round(gc - lp.cost, 4), "Verdict": "✅ the LP is at least as good" if lp.cost <= gc + 1e-9 else "❌"})
        df_show(pd.DataFrame(out), hide_index=True)

    st.markdown("##### Extreme cases")
    ex = []
    huge = solve(Plist, 100.0, alpha, active)
    ex.append({"Case": "Huge budget (100% of the loan)", "Result": mix_label(huge.w), "Expected": "tranche with the lowest average rate"})
    at_min = solve(Plist, bmin * 1.0005, alpha, active)
    ex.append({"Case": f"Budget at the feasible minimum ({chf(bmin_chf)})", "Result": mix_label(at_min.w), "Expected": "everything in the safest tranche"})
    ex.append({"Case": "Budget below the minimum", "Result": "rejected with a message" if solve(Plist, bmin * 0.99, alpha, active) is None else "ERROR", "Expected": "clear rejection"})
    df_show(pd.DataFrame(ex), hide_index=True)

    st.markdown("---")
    st.markdown("##### Historical replay: what would the tool have done in the past? (out of sample, real observations)")
    st.write(f"We place ourselves at a past date with the chosen model ({MODEL_LABELS[engine_choice].split(':')[0]}), calibrated on observations up to that date only, "
             "compute the optimal mix, then reconstruct what it would have cost with the rates published afterwards, following our product convention "
             "(monthly SARON floored at zero plus margin) and our assumed margin. These are not the interest of real contracts.")
    dates = [d for d in curve.index if d >= curve.index[0] + pd.DateOffset(months=60) and d <= curve.index[-1] - pd.DateOffset(months=24)]
    if not dates:
        st.info("History too short for the replay (at least 60 months before the start date and 24 observed months after are needed).")
        st.stop()
    default = min(dates, key=lambda d: abs((d - pd.Timestamp("2021-12-01")).days))
    start = st.select_slider("Loan start date", options=dates, value=default, format_func=lambda d: d.strftime("%b %Y"))
    hist_r = curve[curve.index <= start]
    try:
        yrs_obs = min(horizon, (len(curve[curve.index >= start]) - 1) // 12)
        P_h = en.replay_scenario_fn(engine_choice, center, anchor_shift)(hist_r, margin, yrs_obs, 1000, int(seed), floor_fixed)
        bmin_h = cv.min_feasible_budget(P_h, alpha, list(active))
        sol_h = cv.solve_cvar(P_h, b, alpha, list(active))
        if sol_h is None:
            st.warning(f"At this date, the budget of {chf(budget_chf)} is too low (feasible minimum: {chf(bmin_h/100*loan)}).")
        else:
            res = cv.replay(curve, start, sol_h.w, loan, margin, yrs_obs)
            st.markdown(f"**Mix chosen in {start.strftime('%b %Y')}** (information of the time only): {mix_label(sol_h.w)}.")
            fig = go.Figure()
            for name, w in strategies(sol_h.w).items():
                if name.startswith(("All fixed 5", "Ladder")):
                    continue
                y = np.array([(res.iloc[k, :11].to_numpy() @ w) / 100 * loan for k in range(len(res))])
                fig.add_scatter(x=list(res.index), y=y, mode="lines+markers", name=name.replace("(tool)", "(tool, at the time)"),
                                line=dict(width=4 if name.startswith("Optimal") else 2, color=MIX_COLOR if name.startswith("Optimal") else None))
            fig.add_hline(y=budget_chf, line=dict(color="#dc2626", dash="dash"), annotation_text="Budget")
            fig.update_layout(height=340, yaxis_title="Interest actually paid in the year (CHF)", legend=dict(orientation="h", y=1.15))
            show(fig, "replay")
            tot = {n: float(sum((res.iloc[k, :11].to_numpy() @ w) / 100 * loan for k in range(len(res)))) for n, w in strategies(sol_h.w).items()}
            df_show(pd.DataFrame({"Strategy": list(tot), f"Interest paid over {yrs_obs} years": list(tot.values())}).style.format(
                {f"Interest paid over {yrs_obs} years": chf}), hide_index=True)
    except ValueError as e:
        st.warning(f"Replay impossible for this date: {e}")

    st.markdown("##### Several starts at once: would the tool have done better on average?")
    wf_years = st.select_slider("Observed duration for each start", [3, 4, 5], 5)
    last_ok = curve.index[-1] - pd.DateOffset(months=12 * wf_years)
    wf_starts = tuple(d for d in curve.index if pd.Timestamp("2012-01-01") <= d <= last_ok and d.month in (1, 7))
    if st.button("Run the replay on all starts"):
        with st.spinner("Replay running…"):
            strat_ = strategies(sol.w)
            wf = cv.walk_forward(curve, wf_starts, loan, budget_chf, margin, wf_years, alpha, center, floor_fixed, 1000, int(seed),
                                 list(active), {k: strat_[k] for k in ("All SARON", "All fixed 10-year", "50% SARON / 50% fixed 10-year")},
                                 scenario_fn=en.replay_scenario_fn(engine_choice, center, anchor_shift))
        if wf.empty:
            st.warning("No usable start with this budget.")
        else:
            agg = wf.groupby("Strategy").agg(dates=("Start", "nunique"), interets=("Interest (CHF)", "mean"),
                                              pire=("Max yearly payment (CHF)", "max"), depasse=("Exceeds budget", "mean")).reset_index()
            agg.columns = ["Strategy", "Starts tested", "Average interest (CHF)", "Worst observed yearly payment (CHF)", "Share of starts exceeding the budget"]
            df_show(agg.style.format({"Average interest (CHF)": chf, "Worst observed yearly payment (CHF)": chf,
                                      "Share of starts exceeding the budget": "{:.0%}"}), hide_index=True)
            fig = go.Figure()
            for name, g in wf.groupby("Strategy"):
                fig.add_scatter(x=g["Start"], y=g["Max yearly payment (CHF)"], mode="lines+markers", name=name,
                                line=dict(width=4 if name == "Optimal mix" else 2, color=MIX_COLOR if name == "Optimal mix" else None))
            fig.add_hline(y=budget_chf, line=dict(color="#dc2626", dash="dash"), annotation_text="Budget")
            fig.update_layout(height=340, yaxis_title="Worst observed yearly payment (CHF)", xaxis_title="Loan start date", legend=dict(orientation="h", y=1.15))
            show(fig, "wf")
            by = agg.set_index("Strategy")
            cheapest = by["Average interest (CHF)"].idxmin()
            st.caption(
                f"Model used: {MODEL_LABELS[engine_choice].split(':')[0]}. For each date, the mix is computed with observations up to that date only, "
                f"then evaluated on the rates published afterwards (reconstructed interest, not paid). Semi-annual starts: overlapping periods, not independent experiments. "
                f"Excluded starts: {len(wf.attrs.get('exclusions', []))} (see details below). "
                f"Cheapest strategy on average: **{cheapest}** ({chf(by.loc[cheapest, 'Average interest (CHF)'])}). "
                f"Share of starts exceeding the budget: Optimal mix {by.loc['Optimal mix', 'Share of starts exceeding the budget']:.0%}, "
                f"All SARON {by.loc['All SARON', 'Share of starts exceeding the budget']:.0%}, "
                f"All fixed 10-year {by.loc['All fixed 10-year', 'Share of starts exceeding the budget']:.0%}. "
                "The goal is to hold the budget at the best cost, not to beat SARON every time. A single past: this is not proof.")
            exc = wf.attrs.get("exclusions", [])
            if exc:
                with st.expander(f"Excluded starts ({len(exc)})"):
                    df_show(pd.DataFrame({"Start": [d.strftime("%b %Y") for d, _ in exc], "Reason": [r for _, r in exc]}), hide_index=True)

    st.markdown("##### When NOT to use this tool")
    _w = [("🔮", "To predict rates", "It tests the robustness of a loan structure; it forecasts nothing."),
          ("🏠", "Amortising loan, rental value, taxes", "These are ignored: non-amortising loan, no taxation."),
          ("🏦", "Your bank’s actual offer", "Margin, fees, exit penalties and forward starts may differ from the rates published by the SNB."),
          ("🌪️", "Never-seen regimes", "Simulations do not guarantee to represent a new future regime correctly (for example a sudden and persistent rise): the deterministic shock in the Risk tab complements the models."),
          ("📊", "Published rates, not your offer", "Simulated fixed rates are rates published for new business (unweighted average)."),
          ("🕰️", "A single observed past", "The replay rests on a single history (2007-2026), dominated by very low rates: this is not statistical proof.")]
    _cols = st.columns(3)
    for k, (ic, t, d) in enumerate(_w):
        _cols[k % 3].markdown(f'<div class="panel" style="margin-bottom:12px"><div class="ico">{ic}</div><h4>{t}</h4><p>{d}</p></div>', unsafe_allow_html=True)

# ============================================================================== 7. Data and export
with t_data:
    st.markdown("##### Data provenance")
    prov = pd.DataFrame([
        {"Provider": "Swiss National Bank (data.snb.ch)", "Dataset": "zikrepro, rates published for new business",
         "Fields": "fixed mortgage 1 to 10 years (unweighted average)", "Frequency / unit": "monthly, end of month, % per year",
         "Period": f"{curve.index.min():%b %Y} to {curve.index.max():%b %Y}", "Retrieved on": "2 Dec 2026",
         "Link": "https://data.snb.ch/en/topics/ziredev/cube/zikrepro"},
        {"Provider": "Swiss National Bank (data.snb.ch)", "Dataset": "zimoma, money-market rates",
         "Fields": "SARON, close", "Frequency / unit": "monthly, end of month, % per year",
         "Period": f"{curve.index.min():%b %Y} to {curve.index.max():%b %Y} (used)", "Retrieved on": "2 Dec 2026",
         "Link": "https://data.snb.ch/en/topics/ziredev/cube/zimoma"}])
    df_show(prov, hide_index=True)
    st.caption("Files used: " + ", ".join(sources_used) + ". MD5 fingerprints and cleaning in DATA_PROVENANCE.md.")

    st.markdown("##### Observed, computed or assumed?")
    df_show(pd.DataFrame([
        {"Item": "Past SARON and 1- to 10-year fixed rates", "Nature": "Observed (SNB)"},
        {"Item": "Monthly changes, factors, AR(1), expected average rates, CVaR, allocation, shadow price", "Nature": "Computed"},
        {"Item": "Future rate paths", "Nature": "Simulated (two models)"},
        {"Item": "SARON margin, floor on fixed rates, long-term anchor, rate shock, removed trend", "Nature": "Assumption (adjustable)"},
        {"Item": "Historical replay", "Nature": "Observed (real rates) + margin assumption"}]), hide_index=True)

    st.markdown("##### Tracing a result back to the observations")
    cs = curve.iloc[-1]
    st.write(f"Latest observations ({curve.index[-1]:%b %Y}): SARON {cs.iloc[0]:.3f}%, fixed 5-year {cs.iloc[5]:.3f}%, fixed 10-year {cs.iloc[10]:.3f}%. "
             "The fixed 10-year therefore costs exactly this rate over the whole horizon: this is the starting point of the minimum budget computation.")
    df_show(curve.tail(6).round(3).style.format("{:.3f}"))

    st.markdown("##### Export")
    alloc = pd.DataFrame({"Tranche": NAMES, "Share": sol.w, "Amount (CHF)": sol.w * loan})
    st.download_button("Download the allocation (CSV)", alloc.to_csv(index=False).encode("utf-8"), "allocation.csv", "text/csv")

    def build_report() -> str:
        parts = [f"<h1>Mortgage structure optimisation</h1><p>Generated on {date.today():%d.%m.%Y}. Loan {chf(loan)}, horizon {horizon} years, budget {chf(budget_chf)}, "
                 f"SARON margin {pct(margin)}, stress: average of the worst {pctl}% of scenarios, model: {MODEL_LABELS[engine_choice]}.</p>",
                 f"<h2>Recommendation</h2><p><b>{mix_label(sol.w)}</b>. Expected interest {chf(exp_chf)} per year; payment under stress {chf(sol.cvar/100*loan)}; "
                 f"shadow price {sol.lam:.3f}; minimum feasible budget {chf(bmin_chf)}.</p>",
                 "<h2>Comparison</h2>" + tbl.to_html(index=False, float_format=lambda x: f"{x:,.0f}"),
                 "<h2>Kuhn-Tucker conditions (raw residuals)</h2>" + kk.to_html(index=False, float_format=lambda x: f"{x:.4f}") + chk.to_html(index=False),
                 "<h2>Reproduction manifest</h2>" + pd.DataFrame({"Parameter": [
                     "Files and MD5", "Available period", "Calibration period", "Engine", "alpha (CVaR)", "Loan (CHF)", "Risk budget (CHF)",
                     "Horizon (years)", "SARON margin (%)", "Floor on fixed rates (%)", "Anchor shift (points)", "Trend removed", "Paths", "Seed",
                     "Allowed tranches", "Versions"],
                     "Value": ["; ".join(f"{k}: {v}" for k, v in source_md5.items()), f"{curve.index.min():%m.%Y} to {curve.index.max():%m.%Y}", f"{start_s} to {end_s}",
                                MODEL_LABELS[engine_choice], alpha, loan, budget_chf, horizon, margin, floor_fixed, anchor_shift, center, n_paths, int(seed),
                                ", ".join(NAMES[i] for i in active), f"streamlit {st.__version__}, numpy {np.__version__}, pandas {pd.__version__}"]}).astype(str).to_html(index=False)]
        first = True
        for key, fg in FIGS.items():
            parts.append(fg.to_html(full_html=False, include_plotlyjs="cdn" if first else False)); first = False
        parts.append("<h2>Data</h2><p>SNB, data.snb.ch, cubes zikrepro (rates published for new business) and zimoma (SARON), retrieved on 2 December 2026. "
                     "Assumptions: SARON margin, floor on fixed rates, long-term anchor. Non-amortising loan, no fees or taxes. Not financial advice.</p>")
        return "<html><head><meta charset='utf-8'><style>body{font-family:system-ui;max-width:1000px;margin:30px auto;padding:0 16px}table{border-collapse:collapse}" \
               "td,th{border:1px solid #ddd;padding:6px 10px}</style></head><body>" + "".join(parts) + "</body></html>"

    st.download_button("Download the report (HTML)", build_report().encode("utf-8"), "mortgage_report.html", "text/html")
    st.caption("External sources on the problem: Comparis (15.10.2026), UBS (3.11.2026), PostFinance (2.12.2026), SNB Financial Stability Report 2026. Details in SOURCES.md.")
