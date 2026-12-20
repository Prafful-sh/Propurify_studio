"""Tests for tabs/_develop_a.py (Method development: Scouting & LSS fit, Resolution map, Auto-optimise).

Run:  cd rphplc_studio && PYTHONPATH=. python -m pytest tests/test_tab_develop_a.py -q

Pure helpers are tested directly; the three sections are exercised through ``streamlit.testing.v1.AppTest`` on the
full app (peptides, proteins, small molecules, edge cases).  About 27 AppTest runs in total.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from rplc import engine, method_dev as md, phases, smallmol
from rplc import compounds as cmp
from rplc.phases import Conditions
from tabs import _develop_a as da
from ui.context import Ctx
from ui.sidebar import KIND_DEFAULTS, _libs, _pick_column

APP = str(ROOT / "app.py")
SECTION = "develop_section"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _ctx(kind="peptide", names=None, column_key=None) -> Ctx:
    d = KIND_DEFAULTS[kind]
    ck = column_key or _pick_column(kind)
    spec = phases.COLUMNS[ck]
    inst = spec.get("instrument", "HPLC")
    lib, mixes, make = _libs(kind)
    names = names or (list(next(iter(mixes.values()))) if mixes else list(lib)[:6])
    comps = [make(n) for n in names]
    grad = engine.Gradient.linear(d["b0"], d["b1"], d["tg"], initial_hold=0.0, final_hold=3.0)
    method = phases.make_method(ck, inst, gradient=grad, flow_mL_min=spec.get("default_flow_mL_min", 1.0), temp_C=d["temp"],
                                organic="ACN", additive=d["additive"], detect_nm=214.0)
    method = method.replace(dwell_mL=phases.INSTRUMENTS[inst].get("dwell_mL", 0.6))
    cond = Conditions(ligand=spec["column"].get("ligand", "C18"), organic="ACN", additive=d["additive"], temp_C=d["temp"])
    cmp.assign_colors(comps)
    builder = cmp.make_builder(comps, cond, 214.0)
    an = builder(method)
    return Ctx(sample_kind=kind, compounds=comps, cond=cond, method=method, detect_nm=214.0, analytes=an,
               sim=engine.simulate(method, an), column_key=ck, instrument_key=inst, builder=builder)


def _new_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception and not _tab(at).error
    return at


def _tab(at: AppTest):
    """The 'Method development' tab: errors raised by *other* tabs (owned by other developers) are not ours."""
    return next(t for t in at.tabs if "Method development" in t.label)


def _text(at: AppTest) -> str:
    return "\n".join(m.value for m in _tab(at).markdown)


def _infos(at: AppTest) -> str:
    return "\n".join(i.value for i in _tab(at).info)


def _chart_keys(at: AppTest):
    return [getattr(p, "key", None) for p in at.get("plotly_chart")]


def _clean(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not _tab(at).error, [e.value for e in _tab(at).error]


def _frame(at: AppTest, col: str) -> pd.DataFrame:
    for d in at.dataframe:
        if col in d.value.columns:
            return d.value
    raise AssertionError(f"no dataframe with column {col!r}")


# --------------------------------------------------------------------------- #
# pure helpers
# --------------------------------------------------------------------------- #
def test_table_escapes_user_text_and_keeps_raw():
    html_out = da._table(["<h>"], [["<script>alert(1)</script>"], [da._Raw('<span class="pill green">yes</span>')]])
    assert "<script>" not in html_out and "&lt;script&gt;" in html_out and "&lt;h&gt;" in html_out
    assert '<span class="pill green">yes</span>' in html_out


def test_sig_changes_with_method_and_is_stable():
    c1, c2 = _ctx(), _ctx()
    assert da._sig(c1) == da._sig(c2)
    c3 = Ctx(**{**c1.__dict__, "method": c1.method.replace(temp_C=c1.method.temp_C + 5)})
    assert da._sig(c3) != da._sig(c1)


def test_ramp_defaults_follow_method_and_fall_back_for_isocratic():
    c = _ctx()
    b0, b1, tg, h0, h1, lin = da._ramp_defaults(c)
    assert (b0, b1, tg, h0, h1, lin) == (5.0, 65.0, 30.0, 0.0, 3.0, True)
    iso = Ctx(**{**c.__dict__, "method": c.method.replace(gradient=engine.Gradient.isocratic(30, 20))})
    assert da._ramp_defaults(iso)[:3] == (5.0, 95.0, 30.0) and da._ramp_defaults(iso)[5] is False


def test_pick_best_respects_pressure_and_run_time_limits():
    c = _ctx()
    r = md.sweep_2d(c.builder, c.method, dict(name="t_gradient", values=[10, 20, 40]), dict(name="flow_mL_min", values=[0.5, 1.0, 1.5]),
                    "min_rs", also=da._MAP_ALSO)
    best, excl = da._pick_best(r, None, None)
    assert best is not None and not excl.any()
    P = np.array(r["extra"]["pressure_max"])
    plim = float(np.median(P))
    best2, excl2 = da._pick_best(r, plim, None)
    assert excl2.any() and best2 is not None and best2["pressure"] <= plim
    best3, _ = da._pick_best(r, 1.0, None)           # nothing respects a 1 bar limit
    assert best3 is None
    best4, excl4 = da._pick_best(r, None, 25.0)
    assert best4 is None or best4["run_time"] <= 25.0
    assert excl4.any()


def test_fig_map_categorical_axis_and_blank_cells():
    c = _ctx()
    r = md.sweep_2d(c.builder, c.method, dict(name="t_gradient", values=[10, 20, 40]), dict(name="organic", values=["ACN", "MeOH"]),
                    "min_rs", also=da._MAP_ALSO)
    best, excl = da._pick_best(r, 400.0, None)
    fig = da._fig_map(r, best, excl)
    assert len(fig.data) >= 1
    P = np.array(r["extra"]["pressure_max"])
    best_x, excl_x = da._pick_best(r, float(np.median(P)), None)        # some cells are greyed out
    assert excl_x.any()
    fig_x = da._fig_map(r, best_x, excl_x)
    assert fig_x.data[1].hoverinfo == "skip" and len(fig_x.data) > len(fig.data)
    r2 = md.sweep_2d(c.builder, c.method, dict(name="t_gradient", values=[10, 20, 40]), dict(name="b_end", values=[10, 12, 15]),
                     "min_rs", also=da._MAP_ALSO)                 # nothing elutes: all NaN
    assert not np.isfinite(np.array(r2["Z"])).any()
    b2, e2 = da._pick_best(r2, None, None)
    assert b2 is None
    da._fig_map(r2, b2, e2)


def test_fig_map_numeric_axes_with_grey_cells_and_marker():
    c = _ctx()
    r = md.sweep_2d(c.builder, c.method, dict(name="t_gradient", values=[10, 20, 30, 45]), dict(name="temp_C", values=[30, 40, 50]),
                    "min_rs", also=da._MAP_ALSO)
    P = np.array(r["extra"]["pressure_max"])
    best, excl = da._pick_best(r, float(np.median(P)), 30.0)
    fig = da._fig_map(r, best, excl)
    kinds = [type(t).__name__ for t in fig.data]
    assert kinds[0] == "Heatmap" and kinds[1] == "Heatmap" and "Contour" in kinds       # colour map, grey overlay, Rs = 1.5 contour
    assert any(a.text == "current method" for a in fig.layout.annotations)


def test_map_sweep_with_40_compounds_and_void_marker():
    names = list(smallmol.LIBRARY_SMALL)
    assert len(names) >= 40 or len(names) > 25
    c = _ctx("small", names=names[:40])
    r = da._cached_sweep(da._sig(c), "t_gradient", (10.0, 30.0, 60.0), "temp_C", (30.0, 40.0), "min_rs", c.builder, c.method)
    assert len(r["Z"]) == 2 and len(r["Z"][0]) == 3
    assert r["n_total"] == sum(1 for a in c.analytes if not da._is_void(a))


def test_violations_and_running_best():
    store = {"max_rt": 30.0, "max_p": 300.0}
    met = dict(run_time=35.0, pressure_max=350.0, n_total=5, n_eluted=4, n_cut_off=1)
    v = da._violations(met, store)
    assert len(v) == 3 and "cut off" in v[2]
    assert da._violations(dict(run_time=20.0, pressure_max=100.0, n_total=5, n_eluted=5), store) == []
    hist = [dict(valid=True, key=(1, 0.0, 0, 1, 1.0, 0.0), min_rs=1.0, run_time=30.0),
            dict(valid=False, key=(-1, 0.0, 0, 0, 0.0, 0.0), min_rs=float("nan"), run_time=float("nan")),
            dict(valid=True, key=(1, 0.0, 1, 1, -20.0, 1.6), min_rs=1.6, run_time=20.0)]
    rs, rt = da._running_best(hist)
    assert rs == [1.0, 1.0, 1.6] and rt == [30.0, 30.0, 20.0]


def test_pred_vs_true_figure_has_diagonal_and_residual_panel():
    t = np.array([5.0, 8.0, 12.0])
    fig = da._fig_pred_vs_true(["a", "b", "c"], ["#000", "#111", "#222"], t, t + np.array([0.0, 0.01, -0.02]), "x")
    assert len(fig.data) == 3
    assert fig.layout.yaxis2.range[0] <= -1.0                     # residual axis never collapses below +/-1 s


def test_fit_table_marks_degenerate_proteins_and_void_markers():
    for kind, names in (("protein", None), ("small", None)):
        c = _ctx(kind)
        sc = md.scouting_runs(c.method, c.analytes, (10, 30))
        fit = md.fit_lss(sc, None, c.method)
        df = da._fit_table(c, fit, truth=True, sigma=False, resid=False)
        assert len(df) == len(c.analytes) and {"Status", "S (fit)", "S error (%)"} <= set(df.columns)
        if kind == "small":
            assert any("void marker" in a for a in df["Analyte"])
            assert "unretained" in set(df["Status"])
        else:
            assert set(df["Status"]) <= {"ok", "extrapolated", "not determined", "before gradient", "unretained"}


def test_opt_bounds_respect_column_temperature_limit():
    c = _ctx("protein")
    b = da._opt_bounds_defaults(c, 40.0)
    tmax = phases.COLUMNS[c.column_key]["max_temp_C"]
    assert b["temp_C"][1] <= max(tmax, c.method.temp_C) and b["t_gradient"][0] < b["t_gradient"][1]


# --------------------------------------------------------------------------- #
# AppTest: scouting (peptides, then proteins and small molecules)
# --------------------------------------------------------------------------- #
def test_scouting_all_sample_kinds_and_own_data():
    at = _new_app()
    at.radio(key=SECTION).set_value("Scouting & LSS fit").run()
    _clean(at)
    txt = _text(at)
    assert "Gradient-time ratio" in txt and "Fits determined" in txt and "Median S error" in txt
    df = _frame(at, "S (fit)")
    assert len(df) == 6 and (df["Status"] == "ok").all()
    assert df["S error (%)"].abs().max() < 1e-3                     # noise-free two-run fit is exact
    keys = _chart_keys(at)
    assert "dva_sc_trtg" in keys and "dva_sc_pred" in keys

    # noise + 3-point fit
    at.slider(key="dva_sc_noise").set_value(4.0)
    at.checkbox(key="dva_sc_fit3").check()
    at.run()
    _clean(at)
    df = _frame(at, "S (fit)")
    assert df["S error (%)"].abs().max() > 1e-3
    assert {"S s.e.", "RMS resid (s)"} <= set(df.columns)

    # own data: pre-filled example, then blanks, a non-eluted analyte and a missing run
    at.radio(key="dva_sc_mode").set_value("Enter my own data").run()
    _clean(at)
    assert len(at.data_editor) >= 1 and "dva_pr_fit" in _chart_keys(at) and "From your scouting fit" in _text(at)
    base = at.session_state["dva_own_base"].copy()
    base.iloc[1, 2] = np.nan                                         # run 2 of analyte 2 missing -> fitted from the remaining runs
    base.iloc[3, 1:4] = np.nan                                       # analyte 4 never observed
    at.session_state["dva_own_base"] = base
    at.session_state["dva_own_ver"] = at.session_state["dva_own_ver"] + 1
    at.run()
    _clean(at)
    df = _frame(at, "log kw (app model)")
    assert "not determined" in set(df["Status"]) and len(df) == 6
    assert "From your scouting fit" in _text(at)                    # the prediction still renders without the undetermined analyte

    # proteins and small molecules (BSA is degenerate, uracil is a void marker): no crash, content present
    at.radio(key="dva_sc_mode").set_value("Simulate the experiment")
    at.radio(key="kind_label").set_value("Proteins").run()
    _clean(at)
    df = _frame(at, "S error (%)")
    assert len(df) == 5 and "Status" in df.columns
    at.radio(key="kind_label").set_value("Small molecules").run()
    _clean(at)
    df = _frame(at, "S error (%)")
    assert any("void marker" in a for a in df["Analyte"])


# --------------------------------------------------------------------------- #
# AppTest: resolution map
# --------------------------------------------------------------------------- #
def test_resolution_map_workflow_apply_categorical_and_unelutable():
    at = _new_app()
    at.radio(key=SECTION).set_value("Resolution map").run()
    _clean(at)
    assert "dva_map_fig" in _chart_keys(at) and "dva_map_prev" in _chart_keys(at)      # cheap default map runs by itself
    assert "Best Rs" in _text(at)
    store = at.session_state["dva_map"]
    best, _ = da._pick_best(store["res"], phases.pressure_limit_bar(at.session_state["column_key"], at.session_state["instrument_key"]), None)
    assert best is not None and np.isfinite(best["z"])
    at.button(key="dva_map_apply").click().run()                     # apply best to sidebar via _pending
    _clean(at)
    assert at.number_input(key="tg").value == pytest.approx(best["x"]) and at.number_input(key="temp_C").value == pytest.approx(best["y"])
    assert "Applied to the sidebar" in _text(at)

    # different variables, categorical axis, other metric
    at.selectbox(key="dva_map_y").set_value("organic")
    at.selectbox(key="dva_map_metric").set_value("peak_capacity")
    at.run()
    at.button(key="dva_map_run").click().run()
    _clean(at)
    res = at.session_state["dva_map"]["res"]
    assert res["y_categorical"] and res["metric"] == "peak_capacity" and np.isfinite(np.array(res["Z"])).all()

    # nothing elutes (end %B far too low): friendly explanation, no crash
    at.selectbox(key="dva_map_y").set_value("temp_C")
    at.selectbox(key="dva_map_metric").set_value("min_rs")
    at.number_input(key="b1").set_value(12.0)
    at.button(key="dva_map_run").click()
    at.run()
    _clean(at)
    assert "No usable cell" in _text(at)


# --------------------------------------------------------------------------- #
# AppTest: auto-optimise
# --------------------------------------------------------------------------- #
def test_optimise_peptides_before_after_and_apply():
    at = _new_app()
    at.radio(key=SECTION).set_value("Auto-optimise").run()
    _clean(at)
    assert "press **Run the optimiser**" in _infos(at)
    at.button(key="dva_opt_run").click().run()
    _clean(at)
    txt = _text(at)
    assert "Before (current method)" in txt and "Minimum Rs" in txt and "Feasible under your limits" in txt
    assert {"dva_opt_before", "dva_opt_after", "dva_opt_hist", "dva_opt_land"} <= set(_chart_keys(at))
    res = at.session_state["dva_opt"]["res"]
    assert res["feasible"] and res["reached_target"] and res["best_metrics"]["min_rs"] >= 1.5
    assert res["best_metrics"]["run_time"] < res["start_metrics"]["run_time"]
    at.button(key="dva_opt_apply").click().run()
    _clean(at)
    assert at.number_input(key="b0").value == pytest.approx(res["best_params"]["b_start"])
    assert at.number_input(key="tg").value == pytest.approx(res["best_params"]["t_gradient"])
    assert at.number_input(key="temp_C").value == pytest.approx(res["best_params"]["temp_C"])
    assert "already holds the optimised method" in _text(at)


# --------------------------------------------------------------------------- #
# AppTest: edge cases
# --------------------------------------------------------------------------- #
def test_edge_isocratic_and_single_analyte_are_friendly():
    at = _new_app()
    at.radio(key="grad_mode").set_value("Isocratic")
    at.multiselect(key="sel_peptide").set_value(["Bradykinin"])
    at.radio(key=SECTION).set_value("Resolution map").run()
    _clean(at)
    assert "Linear" in _infos(at)
    at.radio(key=SECTION).set_value("Auto-optimise").run()
    _clean(at)
    assert "Linear" in _infos(at) or "two non-void" in _infos(at)
    at.radio(key=SECTION).set_value("Scouting & LSS fit").run()      # one analyte, no linear gradient: defaults 5->95 %B
    _clean(at)
    assert "Fits determined" in _text(at)


def test_many_compounds_and_uhplc_column():
    at = _new_app()
    at.radio(key="kind_label").set_value("Small molecules")
    at.radio(key=SECTION).set_value("Auto-optimise").run()
    _clean(at)
    names = list(smallmol.LIBRARY_SMALL)[:40]
    at.multiselect(key="sel_small").set_value(names).run()
    at.button(key="dva_opt_run").click().run()
    _clean(at)
    res = at.session_state["dva_opt"]["res"]
    assert res["best_metrics"]["n_total"] >= 30 and "dva_opt_after" in _chart_keys(at)
    uhplc = next(k for k, v in phases.COLUMNS.items() if v.get("instrument") == "UHPLC" and "small" in v.get("sample_kinds", []))
    at.selectbox(key="column_key").set_value(uhplc).run()
    at.button(key="dva_opt_run").click().run()
    _clean(at)
    res = at.session_state["dva_opt"]["res"]
    assert at.session_state["dva_opt"]["max_p"] == phases.pressure_limit_bar(uhplc, "UHPLC") and res["best_metrics"]["pressure_max"] > 0
