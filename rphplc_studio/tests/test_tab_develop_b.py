"""Tests for tabs/_develop_b.py (Method development: Focused gradient, Scale-up, Calibrate to my column).

Run:  python -m pytest tests/test_tab_develop_b.py -q          (about 40 s, ~20 full-app AppTest sessions)

Layers
  * pure helpers (cut purity, neighbours, default prep column, error texts) against independent calculations;
  * the whole app under ``streamlit.testing.v1.AppTest`` for peptides, proteins and small molecules, with the
    ``develop_section`` radio on each of the three sections: no exception, no st.error, concrete content
    (KPI tiles, tables, figures), the buttons (Apply / Restore / Fit / Apply calibration / Reset) and their effect
    on the sidebar state;
  * numbers are checked against independent library calls (flow ~ d^2, injection ~ column volume, calibration
    recovering a known (alpha, beta), calibrated elution window == engine result).
"""
from __future__ import annotations

import html as htmllib
import math
import os
import re
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from streamlit.testing.v1 import AppTest  # noqa: E402

from rplc import compounds as cmp  # noqa: E402
from rplc import engine, peptides, phases  # noqa: E402
from tabs import _develop_b as dev  # noqa: E402

APP = os.path.join(ROOT, "app.py")
FOCUS, SCALE, CAL = "Focused gradient (prep)", "Scale-up", "Calibrate to my column"


# --------------------------------------------------------------------------- #
# AppTest helpers
# --------------------------------------------------------------------------- #
def _open(section: str, kind: str | None = None, setup=None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    if kind:
        at.radio(key="kind_label").set_value(kind).run()
    if setup is not None:
        setup(at)
    at.radio(key="develop_section").set_value(section).run()
    return at


def _dev_tab(at: AppTest):
    return [t for t in at.tabs if "Method development" in t.label][0]


def _html(at: AppTest) -> str:
    return "\n".join(m.value for m in _dev_tab(at).markdown)


def _text(at: AppTest) -> str:
    """Visible text of the tab: markdown (tags stripped, entities decoded) plus captions."""
    parts = [_html(at)] + [c.value for c in _dev_tab(at).caption]
    return re.sub(r"\s+", " ", htmllib.unescape(re.sub(r"<[^>]+>", " ", "\n".join(parts))))


def _clean(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def _kpi(at: AppTest, title: str, source: str | None = None) -> dict:
    """Value / sub text of a kpi_grid tile in the method-development tab (or in ``source`` HTML)."""
    html = source if source is not None else _html(at)
    m = re.search(rf'<div class="kpi-title">{re.escape(title)}</div><div class="kpi-value">([^<]*?)(?: <span class="kpi-unit">[^<]*</span>)?'
                  rf'</div><div class="kpi-sub">(.*?)</div></div>', html)
    assert m, f"KPI tile {title!r} not found"
    return {"val": m.group(1).strip(), "sub": re.sub(r"<[^>]+>", "", m.group(2))}


def _chart_keys(at: AppTest) -> str:
    return " ".join(w.proto.id for w in at.get("plotly_chart"))


def _main_kpi(at: AppTest, title: str) -> str:
    """Tile of the app-level KPI row (above the tabs), e.g. 'Elution window'."""
    html = "\n".join(m.value for m in at.markdown)
    return _kpi(at, title, source=html)["val"]


def _table_row(html: str, label: str) -> list[str]:
    m = re.search(rf"<tr><td>{re.escape(label)}</td>(.*?)</tr>", html)
    assert m, f"table row {label!r} not found"
    return re.findall(r"<td>(.*?)</td>", m.group(1))


def _method_from_state(at: AppTest) -> engine.Method:
    """Rebuild the sidebar method independently of the app (same recipe as ui/build.py)."""
    ss = at.session_state
    grad = engine.Gradient.linear(ss["b0"], ss["b1"], ss["tg"], initial_hold=ss["hold0"], final_hold=ss["hold1"])
    m = phases.make_method(ss["column_key"], ss["instrument_key"], gradient=grad, flow_mL_min=ss["flow"], temp_C=ss["temp_C"],
                           organic=ss["organic"], additive=ss["additive"], detect_nm=ss["detect_nm"], inj_uL=ss["inj_uL"])
    return m.replace(dwell_mL=ss["dwell_mL"], phi_A=0.0)


def _tR_library(at: AppTest, names: list[str], cal: tuple[float, float]) -> np.ndarray:
    ss = at.session_state
    m = _method_from_state(at)
    cond = phases.Conditions(ligand=phases.COLUMNS[ss["column_key"]]["column"]["ligand"], organic=ss["organic"],
                             additive=ss["additive"], temp_C=ss["temp_C"], cal=cal)
    an = [cmp.to_analyte(peptides.library_compound(n), cond, float(ss["detect_nm"])) for n in names]
    return engine.retention_times(m, [a.log_kw for a in an], [a.S for a in an])


def _enter_observed(at: AppTest, values: dict) -> AppTest:
    """Type observed retention times into the calibration data editor (editor state, as the front end would send)."""
    ek = [k for k in at.session_state.keys() if k.startswith("calib_editor_")][0]
    sk = [k for k in at.session_state.keys() if k.startswith("calib_seed_")][0]
    names = list(at.session_state[sk]["Compound"])
    edits = {names.index(n): {"Observed tR (min)": float(v)} for n, v in values.items()}
    at.session_state[ek] = {"edited_rows": edits, "added_rows": [], "deleted_rows": []}
    return at.run()


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
def _two_peak_sim(gap_min: float = 0.5):
    col = engine.Column(length_mm=150.0, id_mm=4.6, dp_um=5.0, pore_A=300.0, eps_t=0.65, flow_resistance=1000.0)
    m = engine.Method(column=col, gradient=engine.Gradient.linear(5, 65, 30), flow_mL_min=1.0, dwell_mL=0.6)
    a = engine.Analyte("A", 2.3, 12.0, amount_nmol=1.0)
    b = engine.Analyte("B", 2.3 + gap_min * 0.08, 12.0, amount_nmol=2.0)
    return engine.simulate(m, [a, b])


def test_cut_purity_matches_gaussian_overlap():
    sim = _two_peak_sim(0.5)
    ia, ib = 0, 1
    lo, hi = float(sim.t_R[ia] - 2 * sim.sigma_t[ia]), float(sim.t_R[ia] + 2 * sim.sigma_t[ia])
    cdf = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))  # noqa: E731
    fa = cdf((hi - sim.t_R[ia]) / sim.sigma_t[ia]) - cdf((lo - sim.t_R[ia]) / sim.sigma_t[ia])
    fb = cdf((hi - sim.t_R[ib]) / sim.sigma_t[ib]) - cdf((lo - sim.t_R[ib]) / sim.sigma_t[ib])
    expect = sim.area_mAU_min[ia] * fa / (sim.area_mAU_min[ia] * fa + sim.area_mAU_min[ib] * fb)
    assert fa == pytest.approx(0.9545, abs=2e-4)
    assert dev._cut_purity(sim, ia, lo, hi) == pytest.approx(expect, rel=1e-9)
    # a wider window collects more of the neighbour -> lower purity of the target cut
    assert dev._cut_purity(sim, ia, lo, hi + 3 * float(sim.sigma_t[ib])) < dev._cut_purity(sim, ia, lo, hi)


def test_cut_purity_single_peak_is_one_and_neighbours():
    col = engine.Column()
    m = engine.Method(column=col, gradient=engine.Gradient.linear(5, 65, 30))
    sim1 = engine.simulate(m, [engine.Analyte("only", 2.0, 10.0)])
    assert dev._cut_purity(sim1, 0, float(sim1.t_R[0] - 0.1), float(sim1.t_R[0] + 0.1)) == pytest.approx(1.0)
    assert dev._neighbours(sim1, 0) == []
    assert math.isnan(dev._nearest_rs([])[0])
    sim = _two_peak_sim(2.0)
    nb = dev._neighbours(sim, 0)
    assert [x[0] for x in nb] == ["next"] and nb[0][1] == "B"
    assert nb[0][2] == pytest.approx(sim.resolution(0, 1))
    assert dev._nearest_rs(nb) == (pytest.approx(sim.resolution(0, 1)), "B")


def test_default_prep_column_and_error_texts():
    c = phases.make_column("C18WP_4.6x250_5um_300A")
    assert dev._default_prep(c) == "C18WP_10x250_5um_300A"            # smallest semi-prep with matching ligand and pore
    assert dev._default_prep(phases.make_column("C18WP_10x250_5um_300A")) == "C18WP_21.2x250_10um_300A"
    assert dev._default_prep(phases.make_column("C18WP_21.2x250_10um_300A")) == "custom"
    t, h = dev._friendly_focus_error("wash_to must be above the target's elution %B and <= 100", 41.2)
    assert "Wash" in t and "41.2" in h
    t, h = dev._friendly_focus_error("scouting method has no gradient ramp; run a gradient first", None)
    assert "no gradient ramp" in t.lower() and "Linear" in h
    assert dev._f(float("nan")) == "n/a" and dev._f(1.234, 1, " s") == "1.2 s"
    assert "&lt;b&gt;" in dev._table(["h"], [["<b>x</b>"]])           # user-derived names are escaped


# --------------------------------------------------------------------------- #
# Section 1: focused gradient
# --------------------------------------------------------------------------- #
def test_focused_peptides_default_content_and_controls():
    at = _open(FOCUS)
    _clean(at)
    html, text = _html(at), _text(at)
    assert "Focused gradient for preparative purification" in text and "What to notice" in text
    n_comp = len(at.multiselect(key="sel_peptide").value)
    opts = list(at.selectbox(key="focus_target").options)
    assert len(opts) == n_comp >= 2
    keys = _chart_keys(at)
    for k in ("focus_fig_program", "focus_fig_before", "focus_fig_after"):
        assert k in keys
    # numbers: slope at the target = slope factor x scouting slope (5 -> 65 %B in 30 min = 2 %B/min)
    ss = at.session_state
    scouting = (ss["b1"] - ss["b0"]) / ss["tg"]
    k_slope = _kpi(at, "Slope at the target")
    assert float(k_slope["val"]) == pytest.approx(0.25 * scouting, abs=0.006)
    assert f"scouting {scouting:.2f}" in k_slope["sub"]
    for row in ("Target retention time tR (min)", "%B at elution (pump)", "k at elution (k_e)", "Rs to nearest neighbour",
                "Collection window tR ± 2σ (min)", "UV-area purity of the cut (model)", "Cycle time incl. re-equilibration (min)"):
        cells = _table_row(html, row)
        assert len(cells) == 2 and all(c for c in cells), row
    assert "Fraction collection" in text and "detector and fraction collector" in text
    # the target elutes inside the collection window, which has positive width
    lo, hi = [float(x) for x in re.split("–", _kpi(at, "Collect (tR ± 2σ)")["val"])]
    assert 0 < lo < hi
    # shallower slope factor -> slope tile follows
    at.slider(key="focus_steep").set_value(0.5).run()
    _clean(at)
    assert float(_kpi(at, "Slope at the target")["val"]) == pytest.approx(0.5 * scouting, abs=0.006)
    # larger k at elution when the slope falls (table row k_e, before vs after), default factor
    at.slider(key="focus_steep").set_value(0.1).run()
    k_before, k_after = [float(x) for x in _table_row(_html(at), "k at elution (k_e)")]
    assert k_after > k_before


def test_focused_every_target_consistent_and_warns_when_pair_gets_worse():
    at = _open(FOCUS)
    names = list(at.selectbox(key="focus_target").options)
    seen_worse = 0
    for nm in names:
        at.selectbox(key="focus_target").select(nm).run()
        _clean(at)
        html = _html(at)
        after = _kpi(at, "Rs to nearest neighbour")
        rs_after = float(after["val"])
        rs_before = float(re.search(r"was ([\d.]+)", after["sub"]).group(1))
        assert float(_kpi(at, "Target retention time")["val"]) > 0
        if rs_after < rs_before - 0.05:
            seen_worse += 1
            assert "Focusing did not help every pair" in html, nm     # honest reporting of a worse pair
        cut = _kpi(at, "Collect (tR ± 2σ)")
        assert "purity of the cut" in cut["sub"]
    assert seen_worse >= 1      # default sample: Leu-enkephalin / Bradykinin pull together at factor 0.25 (their S differ)


def test_focused_apply_to_sidebar_and_restore():
    at = _open(FOCUS)
    before = _main_kpi(at, "Elution window")
    ss0 = (at.session_state["b0"], at.session_state["b1"], at.session_state["tg"], at.session_state["hold0"], at.session_state["hold1"])
    at.button(key="focus_apply").click().run()
    _clean(at)
    ss = at.session_state
    assert ss["grad_mode"] == "Multi-step table"
    tab = ss["grad_table"]
    assert isinstance(tab, pd.DataFrame) and list(tab.columns) == ["time_min", "pct_B"]
    assert tab["time_min"].iloc[0] == 0.0 and tab["pct_B"].iloc[0] == pytest.approx(ss0[0])
    assert (np.diff(tab["time_min"].to_numpy()) >= 0).all()
    assert tab["pct_B"].max() == pytest.approx(95.0)                      # wash %B
    assert tab["pct_B"].iloc[-1] == pytest.approx(ss0[0])                 # back to the start composition
    assert _main_kpi(at, "Elution window") != before                       # the chromatogram really changed
    assert "Restore the previous gradient" in " ".join(b.label for b in at.button)
    at.button(key="focus_restore").click().run()
    _clean(at)
    ss = at.session_state
    assert ss["grad_mode"] == "Linear"
    assert (ss["b0"], ss["b1"], ss["tg"], ss["hold0"], ss["hold1"]) == ss0
    assert _main_kpi(at, "Elution window") == before


def test_focused_without_reequilibration_is_shorter():
    at = _open(FOCUS)
    at.button(key="focus_apply").click().run()
    full = at.session_state["grad_table"]
    at2 = _open(FOCUS)
    at2.checkbox(key="focus_include_equil").set_value(False).run()
    at2.button(key="focus_apply").click().run()
    short = at2.session_state["grad_table"]
    assert len(short) == len(full) - 2 and short["time_min"].max() < full["time_min"].max()
    assert short["pct_B"].iloc[-1] == pytest.approx(95.0)


@pytest.mark.parametrize("kind", ["Proteins", "Small molecules"])
def test_focused_other_sample_kinds(kind):
    at = _open(FOCUS, kind=kind)
    _clean(at)
    assert "Target retention time" in _html(at)
    assert float(_kpi(at, "Target retention time")["val"]) > 0
    assert "focus_fig_after" in _chart_keys(at)


def test_focused_unsuitable_methods_give_friendly_messages():
    at = _open(FOCUS, setup=lambda a: a.radio(key="grad_mode").set_value("Isocratic").run())
    _clean(at)
    assert "needs an increasing gradient" in _text(at)
    assert not [s for s in at.selectbox if s.key == "focus_target"]
    # a falling "gradient" (End %B < Start %B)
    at = _open(FOCUS, setup=lambda a: a.number_input(key="b1").set_value(3.0).run())
    _clean(at)
    txt = _text(at)
    assert "needs an increasing gradient" in txt or "Nothing to focus on yet" in txt


def test_focused_one_analyte_many_analytes_and_custom_sequence():
    at = _open(FOCUS, setup=lambda a: a.multiselect(key="sel_peptide").set_value(["Bradykinin"]).run())
    _clean(at)
    k = _kpi(at, "Rs to nearest neighbour")
    assert k["val"] == "n/a" and "single peak" in k["sub"]
    assert _kpi(at, "Collect (tR ± 2σ)")["sub"].count("100 %") == 2          # a lone peak is 100 % pure

    def many(a):
        a.multiselect(key="sel_peptide").set_value(list(peptides.LIBRARY_PEPTIDES)).run()
        a.text_area(key="custom_seq_peptide").set_value(">binder_1\nMKTAYIAKQRQISFVK").run()

    at = _open(FOCUS, setup=many)
    _clean(at)
    opts = list(at.selectbox(key="focus_target").options)
    assert len(opts) >= 20
    if "binder_1" in opts:
        at.selectbox(key="focus_target").select("binder_1").run()
        _clean(at)
        assert any("Highlighted: binder_1" in c.value for c in _dev_tab(at).caption)


# --------------------------------------------------------------------------- #
# Section 2: scale-up
# --------------------------------------------------------------------------- #
def test_scaleup_default_prep_column_numbers_and_content():
    at = _open(SCALE)
    _clean(at)
    html, text = _html(at), _text(at)
    assert at.selectbox(key="scale_col").value == "C18WP_10x250_5um_300A"
    assert "Loading is the real limit and it is not modelled" in text and "linear isotherm" in text
    assert "What is NOT modelled" in text and "Mass overload" in text and "Heat" in text
    keys = _chart_keys(at)
    assert "scale_fig_an" in keys and "scale_fig_prep" in keys
    ss = at.session_state
    m = _method_from_state(at)
    flow_exp = ss["flow"] * (10.0 / m.column.id_mm) ** 2
    assert float(_kpi(at, "Preparative flow")["val"]) == pytest.approx(flow_exp, abs=0.06)
    prep_col = phases.make_column("C18WP_10x250_5um_300A")
    vr = (10.0 ** 2 * prep_col.length_mm) / (m.column.id_mm ** 2 * m.column.length_mm)
    inj = float(_kpi(at, "Injection volume")["val"])
    assert inj == pytest.approx(ss["inj_uL"] * vr, abs=0.6)
    # table: two columns, gradient kept constant in column volumes, flow row consistent with the KPI tile
    gcv = _table_row(html, "Gradient length (column volumes)")
    assert float(gcv[0]) == pytest.approx(float(gcv[1]), abs=0.01)
    assert float(_table_row(html, "Flow (mL/min)")[1]) == pytest.approx(flow_exp, abs=0.006)
    u0 = _table_row(html, "Linear velocity u0 (mm/s)")
    assert u0[0] == u0[1]
    assert len(_table_row(html, "Dwell volume (mL)")) == 2
    assert "Prep dwell" in text and "Assumed identical packing" in text      # warnings returned by scale_up are shown
    # loading factor 4: injection volume x4 and the overload warning appears
    at.slider(key="scale_load").set_value(4.0).run()
    _clean(at)
    assert float(_kpi(at, "Injection volume")["val"]) == pytest.approx(4 * ss["inj_uL"] * vr, abs=1.0)
    assert "no mass-overload model" in _text(at)


def test_scaleup_custom_geometry_and_prep_system_choices():
    at = _open(SCALE)
    at.selectbox(key="scale_col").select("custom").run()
    at.number_input(key="scale_id").set_value(21.2)
    at.number_input(key="scale_len").set_value(250.0)
    at.number_input(key="scale_dp").set_value(10.0).run()
    _clean(at)
    m = _method_from_state(at)
    assert float(_kpi(at, "Preparative flow")["val"]) == pytest.approx(at.session_state["flow"] * (21.2 / m.column.id_mm) ** 2, abs=0.06)
    text = _text(at)
    assert "Particle size changes" in text                                   # 5 -> 10 um warning from scale_up
    # "same as analytical" keeps the analytical dwell: the library's 'NOT scaled' warning appears, the preset one does not
    at.selectbox(key="scale_sys").select("same").run()
    _clean(at)
    assert "Dwell volume was NOT scaled" in _text(at)
    assert _table_row(_html(at), "Dwell volume (mL)")[0] == _table_row(_html(at), "Dwell volume (mL)")[1]


@pytest.mark.parametrize("setup,kind", [
    (None, "Proteins"),
    (None, "Small molecules"),
    (lambda a: a.selectbox(key="column_key").set_value("C18_2.1x150_1.7um_130A_peptide").run(), None),
    (lambda a: a.selectbox(key="column_key").set_value("C18WP_21.2x250_10um_300A").run(), None),
    (lambda a: a.radio(key="grad_mode").set_value("Isocratic").run(), None),
])
def test_scaleup_other_columns_kinds_and_programs(setup, kind):
    at = _open(SCALE, kind=kind, setup=setup)
    _clean(at)
    assert float(_kpi(at, "Preparative flow")["val"]) > 0
    assert "scale_fig_prep" in _chart_keys(at)
    assert len(_table_row(_html(at), "Max pressure, model (bar)")) == 2


def test_scaleup_uhplc_to_prep_changes_particle_and_warns():
    at = _open(SCALE, setup=lambda a: a.selectbox(key="column_key").set_value("C18_2.1x150_1.7um_130A_peptide").run())
    _clean(at)
    text = _text(at)
    assert at.selectbox(key="scale_col").value.startswith("C18WP_10x250")
    assert "Particle size changes" in text and "equal reduced velocity" in text
    flow = float(_kpi(at, "Preparative flow")["val"])
    assert flow == pytest.approx(at.session_state["flow"] * (10.0 / 2.1) ** 2, abs=0.06)


# --------------------------------------------------------------------------- #
# Section 3: calibration
# --------------------------------------------------------------------------- #
def test_calibrate_small_molecules_explains_and_points_to_scouting():
    at = _open(CAL, kind="Small molecules")
    _clean(at)
    text = _text(at)
    assert "Calibration is not offered for small molecules" in text and "Scouting & LSS fit" in text
    assert not [b for b in at.button if b.key == "calib_fit_btn"]


def test_calibrate_recovers_known_alpha_beta_and_changes_the_chromatogram():
    at = _open(CAL)
    _clean(at)
    assert "Applied calibration: none" in _text(at)
    names = list(at.multiselect(key="sel_peptide").value)
    true_cal = (1.12, 0.015)
    t_true = _tR_library(at, names, true_cal)
    std = {names[i]: t_true[i] for i in (0, 2, 5)}
    window_before = _main_kpi(at, "Elution window")
    at = _enter_observed(at, std)
    _clean(at)
    assert "3 of 6 compounds have an observed retention time" in _text(at)
    at.button(key="calib_fit_btn").click().run()
    _clean(at)
    html, text = _html(at), _text(at)
    a_tile, b_tile = _kpi(at, "alpha (scale)"), _kpi(at, "beta (offset)")
    assert float(a_tile["val"]) == pytest.approx(true_cal[0], abs=2e-3)
    assert float(b_tile["val"]) == pytest.approx(true_cal[1], abs=2e-3)
    assert float(_kpi(at, "RMSE")["val"]) < 0.02                                   # noise-free standards fit exactly
    assert "calib_fig_parity" in _chart_keys(at)
    for nm in (names[0], names[2], names[5]):
        row = _table_row(html, nm)
        assert len(row) == 5                                                       # observed, uncal, err, cal, err
        assert abs(float(row[4])) < 0.03                                          # calibrated error ~ 0
    assert "Extrapolation outside your standards" in text or "Effect on every peptide" in text
    assert "Not benchmarked" in text                                               # ACCURACY_STATEMENT restated
    # Apply: stored for the whole app, chromatogram changes and equals the engine's calibrated window
    assert at.session_state.get("cal", (1.0, 0.0)) == (1.0, 0.0)
    at.button(key="calib_apply_btn").click().run()
    _clean(at)
    cal = tuple(at.session_state["cal"])
    assert cal[0] == pytest.approx(true_cal[0], abs=2e-3) and cal[1] == pytest.approx(true_cal[1], abs=2e-3)
    window_after = _main_kpi(at, "Elution window")
    assert window_after != window_before
    t_cal = _tR_library(at, names, cal)
    assert window_after == f"{t_cal.min():.1f}–{t_cal.max():.1f}"
    assert "Applied calibration: alpha" in _text(at)
    assert [b for b in at.button if b.key == "calib_apply_btn"][0].disabled           # this fit is already applied
    # Reset
    at.button(key="calib_reset_btn").click().run()
    _clean(at)
    assert tuple(at.session_state["cal"]) == (1.0, 0.0)
    assert _main_kpi(at, "Elution window") == window_before
    assert "Applied calibration: none" in _text(at)


def test_calibrate_error_messages_two_standards_and_applying_via_state():
    at = _open(CAL)
    names = list(at.multiselect(key="sel_peptide").value)
    t0 = _method_from_state(at).t0_min
    # one standard only -> the library's ValueError text is shown, nothing crashes
    at = _enter_observed(at, {names[0]: 12.0})
    at.button(key="calib_fit_btn").click().run()
    _clean(at)
    assert "Could not fit a calibration" in _text(at) and "at least 2 standards" in _text(at)
    # an impossible time (below the void time)
    at = _enter_observed(at, {names[0]: 12.0, names[1]: t0 * 0.5})
    at.button(key="calib_fit_btn").click().run()
    _clean(at)
    assert "Could not fit a calibration" in _text(at) and "void time" in _text(at)
    # two valid standards: exact fit, with the explicit overfitting warning
    t = _tR_library(at, names, (0.95, 0.02))
    at = _enter_observed(at, {names[1]: t[1], names[4]: t[4]})
    at.button(key="calib_fit_btn").click().run()
    _clean(at)
    text = _text(at)
    assert "Two standards: no check on the fit" in text
    assert _kpi(at, "Standards")["val"] == "2"
    # changing the inputs invalidates the displayed fit (no stale numbers)
    at = _enter_observed(at, {names[1]: t[1] + 0.3, names[4]: t[4]})
    _clean(at)
    assert "press Fit calibration again" in _text(at)
    assert "alpha (scale)" not in _html(at)


def test_calibration_state_set_directly_changes_sim_and_proteins_share_it():
    at = _open(CAL)
    before = _main_kpi(at, "Elution window")
    at.session_state["cal"] = (1.2, 0.0)
    at.run()
    _clean(at)
    assert _main_kpi(at, "Elution window") != before
    assert "alpha = 1.200" in _text(at)
    at.radio(key="kind_label").set_value("Proteins").run()
    at.radio(key="develop_section").set_value(CAL).run()
    _clean(at)
    assert "alpha = 1.200" in _text(at)                       # the same (alpha, beta) applies to proteins
    assert "calib_editor" in " ".join(at.session_state.keys())
