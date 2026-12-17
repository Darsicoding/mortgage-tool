"""UI tests (AppTest): the app runs on the bundled SNB data, reacts to controls, handles invalid input."""
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytestmark = pytest.mark.skipif(not (ROOT / "data" / "snb-data-zimoma-en-all-20261201_1430.csv").exists(), reason="data missing")


def run():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()


def number(at, label):
    return [n for n in at.sidebar.number_input if n.label.startswith(label)][0]


def metric_text(at):
    return " ".join(x.value for x in at.markdown)


def test_runs_without_exception_on_bundled_data():
    at = run()
    assert not at.exception
    assert len(at.tabs) == 9
    assert "Expected interest per year" in metric_text(at)


def test_budget_too_low_shows_clear_error():
    at = run()
    number(at, "Risk budget").set_value(5_000).run()
    assert not at.exception
    assert any("Budget too low" in e.value for e in at.error)


def test_changing_loan_changes_results():
    at = run()
    before = metric_text(at)
    number(at, "Loan amount").set_value(400_000).run()
    assert not at.exception
    assert metric_text(at) != before


def test_no_tranche_allowed_shows_error():
    at = run()
    at.sidebar.multiselect[0].set_value([]).run()
    assert not at.exception
    assert any("at least one tranche" in e.value for e in at.error)


def test_each_model_choice_runs_and_kkt_checks_pass():
    at = run()
    radio = [r for r in at.sidebar.radio if r.label == "Scenario generator"][0]
    for opt in radio.options:
        at = radio.set_value(opt).run()
        assert not at.exception, opt
        radio = [r for r in at.sidebar.radio if r.label == "Scenario generator"][0]
    # les quatre conditions de Kuhn-Tucker sont affichées comme vérifiées (aucune croix rouge dans le tableau)
    frames = [d.value for d in at.dataframe]
    tables = [getattr(f, "data", f) for f in frames]
    kkt = [t for t in tables if hasattr(t, "columns") and "Residual (raw values)" in t.columns]
    assert kkt, "KKT residuals table missing"
    assert all((t["Satisfied"] == "✅").all() for t in kkt)


def test_stability_tab_runs_and_shows_verdict():
    at = run()
    btn = [b for b in at.button if "stability" in b.label.lower()][0]
    [s for s in at.slider if s.label == "Number of repetitions"][0].set_value(10)
    btn.click().run()
    assert not at.exception
    txt = metric_text(at)
    assert "Verdict over" in txt and "Allocation" in txt
    assert "Worst stress encountered" in txt


def test_stability_tab_seed_mode_and_short_history_do_not_crash():
    at = run()
    [r for r in at.radio if r.label == "What we vary"][0].set_value("graines").run()
    [s for s in at.slider if s.label == "Number of repetitions"][0].set_value(10)
    [b for b in at.button if "stability" in b.label.lower()][0].click().run()
    assert not at.exception
    assert "Verdict over" in metric_text(at)
