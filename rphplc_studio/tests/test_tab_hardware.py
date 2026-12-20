"""
Tests for tabs/hardware.py ("Column & hardware"): helper physics against independent checks, plus headless
``streamlit.testing.v1.AppTest`` runs of the whole app for peptides, proteins and small molecules, every section,
the buttons/sliders, and the awkward cases (nothing elutes, single analyte, void marker only, UHPLC, semi-prep,
isocratic, 40 compounds).

Run:  python tests/test_tab_hardware.py      or      python -m pytest tests/test_tab_hardware.py -q
"""
from __future__ import annotations

import html
import json
import math
import os
import random
import re
import sys
import time

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from streamlit.testing.v1 import AppTest  # noqa: E402

from rplc import compounds as cmp  # noqa: E402
from rplc import engine, peptides, phases, smallmol  # noqa: E402
from rplc import physics as ph  # noqa: E402
from tabs import hardware as hw  # noqa: E402
from ui import sidebar as sb  # noqa: E402
from ui.context import Ctx  # noqa: E402

APP = os.path.join(ROOT, "app.py")
SECTIONS = [s[0] for s in hw.SECTIONS]


# --------------------------------------------------------------------------- #
# A ctx built like ui.build.build_ctx but without Streamlit session state
# --------------------------------------------------------------------------- #
def make_ctx(kind: str = "peptide", column_key: str | None = None, instrument: str | None = None, compounds=None) -> Ctx:
    if compounds is None:
        if kind == "peptide":
            lib, mixes, mk = peptides.LIBRARY_PEPTIDES, peptides.STARTER_MIXES, peptides.library_compound
            mixes = {k: v for k, v in mixes.items() if all(n in lib for n in v)}
        elif kind == "protein":
            lib, mixes, mk = peptides.LIBRARY_PROTEINS, peptides.STARTER_MIXES, peptides.library_compound
            mixes = {k: v for k, v in mixes.items() if all(n in lib for n in v)}
        else:
            lib, mixes, mk = smallmol.LIBRARY_SMALL, smallmol.MIXES, smallmol.library_compound
        compounds = [mk(n) for n in next(iter(mixes.values()))]
    d = sb.KIND_DEFAULTS[kind]
    ck = column_key or sb._pick_column(kind)
    spec = phases.COLUMNS[ck]
    inst = instrument or spec["instrument"]
    cond = phases.Conditions(ligand=spec["column"]["ligand"], organic="ACN", additive=d["additive"], temp_C=d["temp"])
    grad = engine.Gradient.linear(d["b0"], d["b1"], d["tg"], 0.0, 3.0)
    m = phases.make_method(ck, inst, gradient=grad, flow_mL_min=spec["default_flow_mL_min"], temp_C=d["temp"], organic="ACN",
                           additive=d["additive"], detect_nm=214.0)
    cmp.assign_colors(compounds)
    builder = cmp.make_builder(compounds, cond, 214.0)
    an = builder(m)
    return Ctx(sample_kind=kind, compounds=compounds, cond=cond, method=m, detect_nm=214.0, analytes=an, sim=engine.simulate(m, an),
               column_key=ck, instrument_key=inst, builder=builder)


# --------------------------------------------------------------------------- #
# helpers for AppTest
# --------------------------------------------------------------------------- #
def open_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception and not at.error
    return at


def tab_of(at: AppTest):
    return next(t for t in at.tabs if "Column & hardware" in t.label)


def goto(at: AppTest, section: str):
    at.radio(key="hardware_section").set_value(section).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    return tab_of(at)


def strip(h: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", " ", h))


def first_float(s: str) -> float:
    return float(re.search(r"-?\d+(?:\.\d+)?", s.replace(",", "")).group(0))


def kpis(tab) -> dict:
    out = {}
    for md in tab.markdown:
        if 'class="kpi-grid"' in md.value:
            for t, v, sub in re.findall(r'kpi-title">(.*?)</div><div class="kpi-value">(.*?)</div><div class="kpi-sub">(.*?)</div>', md.value):
                out[html.unescape(t)] = (strip(v).strip(), strip(sub).strip())
    return out


def fig_specs(tab) -> list:
    return [json.loads(e.proto.spec) for e in tab.get("plotly_chart")]


def fig_titles(tab) -> list:
    return [((s.get("layout", {}).get("title") or {}).get("text") or "") for s in fig_specs(tab)]


def trace_names(tab) -> list:
    return [t.get("name") for s in fig_specs(tab) for t in s["data"] if t.get("name")]


def frames(tab) -> list:
    return [d.value for d in tab.dataframe]


def frame_with(tab, *cols):
    for df in frames(tab):
        if all(c in df.columns for c in cols):
            return df
    raise AssertionError(f"no dataframe with columns {cols}; have {[list(d.columns) for d in frames(tab)]}")


def text_of(tab) -> str:
    return " ".join(strip(m.value) for m in tab.markdown)


def widget(tab, kind: str, suffix: str):
    found = [w for w in getattr(tab, kind) if w.key.endswith(suffix)]
    assert found, f"no {kind} ending with {suffix}: {[w.key for w in getattr(tab, kind)]}"
    return found[0]


# =========================================================================== #
# 1. helper physics, no Streamlit session
# =========================================================================== #
def test_variant_does_not_mutate_ctx_and_keeps_column_volumes():
    ctx = make_ctx("peptide")
    before = repr(ctx.method)
    r0 = ctx.method.gradient.ramp_time() / ctx.method.t0_min
    m2, an2, s2 = hw._variant(ctx, flow_mL_min=0.5, cv_scale=True)
    assert repr(ctx.method) == before
    assert abs(m2.t0_min / ctx.method.t0_min - 2.0) < 1e-9
    assert abs(m2.gradient.ramp_time() / m2.t0_min - r0) < 1e-9              # same gradient in column volumes
    assert abs(s2.t_R[0] / ctx.sim.t_R[0] - 2.0) < 0.01 or s2.t_R[0] > ctx.sim.t_R[0]      # whole run is stretched
    # column / detector replacements are copies
    m3, _, _ = hw._variant(ctx, column=dict(pore_A=100.0))
    assert m3.column.pore_A == 100.0 and ctx.method.column.pore_A != 100.0
    m4, _, _ = hw._variant(ctx, detector=ctx.method.detector.__class__(**{**ctx.method.detector.__dict__, "tau_s": 0.0}))
    assert m4.detector.tau_s == 0.0 and ctx.method.detector.tau_s > 0.0


@pytest.mark.parametrize("kind", ["peptide", "protein", "small"])
def test_knox_rows_optimum_is_the_minimum(kind):
    ctx = make_ctx(kind)
    rows = hw._knox_rows(ctx)
    assert rows and rows[0]["kind"] == kind
    r = rows[0]
    assert r["ho"] <= r["h0"] + 1e-9 and r["ho"] <= r["h2"] + 1e-9
    assert 2.0 < r["nuo"] < 4.5                                              # Knox minimum near nu ~ 3 in this model
    # independent evaluation of h at the optimum flow
    m, col = ctx.method, ctx.method.column
    nu = m.u0_cm_s * r["Fo"] / m.flow_mL_min * col.dp_um * 1e-4 / r["D"]
    assert abs(nu - r["nuo"]) < 1e-9
    h = float(ph.reduced_plate_height(nu, r["k"], kind, r["kd"]))
    assert abs(h - r["ho"]) < 1e-9
    df = hw._knox_df(rows, col)
    n_now, n_opt = df["N"].tolist()
    assert abs(n_now - col.length_mm * 1e3 / (r["h0"] * col.dp_um)) < 1e-6 and n_opt >= n_now


def test_protein_sits_further_right_of_its_optimum_than_a_small_molecule():
    far = {}
    for kind in ("small", "protein"):
        r = hw._knox_rows(make_ctx(kind))[0]
        far[kind] = r["nu0"] / r["nuo"]
    assert far["protein"] > 2.0 * far["small"]


def test_particle_sweep_scaling_laws():
    ctx = make_ctx("peptide")
    col = ctx.method.column
    dps = [1.7, 2.5, 3.5, 5.0, 10.0]
    df = hw._dp_sweep(ctx, dps, col.length_mm, col.id_mm, ctx.method.flow_mL_min)
    assert list(df["dp"]) == dps
    assert (df["Pdp2"].max() - df["Pdp2"].min()) / df["Pdp2"].mean() < 0.01      # dP ~ 1/dp^2 at constant u0
    assert np.all(np.diff(df["N"].to_numpy()) < 0)                              # N falls with dp
    ratio = df["N"].iloc[0] / df["N"].iloc[-1]
    assert ratio > 10.0 / 1.7                                                   # peptides gain MORE than 1/dp (nu falls too)
    assert np.all(np.diff(df["P"].to_numpy()) < 0)
    # constant column volumes -> same run time for every dp (same L, same linear velocity)
    assert np.allclose(df["run"], df["run"].iloc[0], rtol=1e-6)


def test_narrow_bore_demonstration():
    ctx = make_ctx("peptide", column_key="C18_2.1x150_1.7um_130A_peptide", instrument="UHPLC")
    df = hw._narrow_bore(ctx)
    assert len(df) == 4
    g = {(r["Column ID (mm)"], r["System"].split()[0]): r for _, r in df.iterrows()}
    hplc46, hplc21 = g[(4.6, "Conventional")], g[(2.1, "Conventional")]
    uh46, uh21 = g[(4.6, "Low-dispersion")], g[(2.1, "Low-dispersion")]
    scale = (4.6 / 2.1) ** 2
    assert abs(hplc21["t_D (min)"] / hplc46["t_D (min)"] - scale) < 0.01       # t_D = V_D/F with F ~ ID^2
    assert abs(hplc21["σ_ec (s)"] / hplc46["σ_ec (s)"] - scale) < 0.01
    assert abs(hplc21["t₀ (min)"] - hplc46["t₀ (min)"]) < 1e-9                  # same linear velocity -> same t0
    assert hplc21["Peak capacity"] < uh21["Peak capacity"]                      # the system matters on the narrow column
    assert (uh46["Peak capacity"] - hplc46["Peak capacity"]) < (uh21["Peak capacity"] - hplc21["Peak capacity"])
    assert hplc21["Extra-column share (%)"] > 3 * hplc46["Extra-column share (%)"]


def test_dwell_shift_never_exceeds_t_d_in_a_linear_gradient():
    ctx = make_ctx("small")
    ideal = hw._variant(ctx, dwell_mL=0.0, sigma_ec_uL=0.0)
    new = hw._variant(ctx, dwell_mL=1.2, sigma_ec_uL=ctx.method.sigma_ec_uL)
    df = hw._delay_table(ideal, new)
    tD = 1.2 / ctx.method.flow_mL_min
    assert (df["Δ t_R (min)"] <= tD + 1e-9).all() and (df["Δ t_R (min)"] >= -1e-9).all()
    void = df[df["Analyte"] == "Uracil"].iloc[0]
    assert abs(void["Δ t_R (min)"]) < 1e-6                                       # unretained marker never feels the gradient
    assert df["Δ t_R (min)"].iloc[-1] > 0.9 * tD                                 # strongly retained peaks shift by ~t_D


def test_pore_compare_orders_efficiency():
    ctx = make_ctx("protein")
    summ, per = hw._pore_compare(ctx, [100.0, 300.0, 1000.0])
    assert list(summ["Pore (Å)"]) == [100.0, 300.0, 1000.0]
    assert summ["Mean h"].is_monotonic_decreasing and summ["Mean K_d"].is_monotonic_increasing
    assert summ["Peak capacity"].is_monotonic_increasing
    for _, r in per.iterrows():
        assert r["h 100 Å"] >= r["h 300 Å"] >= r["h 1000 Å"] - 1e-9
        assert abs(r["K_d 300 Å"] - float(ph.pore_diffusion_hindrance(r["MW (Da)"], 300.0))) < 1e-9


def test_budget_scenarios_are_monotone():
    ctx = make_ctx("peptide")
    df = hw._budget_rows(ctx)
    assert df["Short"].tolist()[0] == "Current" and df["Short"].tolist()[-1] == "Column only"
    cur = df["σ mean (s)"].iloc[0]
    assert (df["σ mean (s)"].iloc[1:] <= cur + 1e-12).all()
    assert df["σ mean (s)"].iloc[-1] <= df["σ mean (s)"].iloc[1:-1].min() + 1e-12
    assert df["Critical Rs"].iloc[-1] >= df["Critical Rs"].iloc[0]
    # with a tail the extra scenario appears and removing it narrows the peaks
    comps = [peptides.library_compound(n) for n in list(peptides.LIBRARY_PEPTIDES)[:4]]
    comps[0].tailing_s = 4.0
    df2 = hw._budget_rows(make_ctx("peptide", compounds=comps))
    assert "No tailing" in df2["Short"].tolist()
    assert df2.loc[df2["Short"] == "No tailing", "σ mean (s)"].iloc[0] < df2["σ mean (s)"].iloc[0]


def test_metrics_handle_nothing_eluted_and_single_peak():
    ctx = make_ctx("peptide")
    m = ctx.method.replace(gradient=engine.Gradient.linear(5, 8, 5, 0.0, 1.0))
    an = ctx.builder(m)
    sim = engine.simulate(m, an)
    met = hw._metrics(m, an, sim)
    assert met["n"] == 0 and math.isnan(met["sig_mean"]) and met["first"] == -1
    assert hw._num(met["sig_mean"]) == "n/a"
    one = make_ctx("peptide", compounds=[peptides.library_compound("Bradykinin")])
    met1 = hw._metrics(one.method, one.analytes, one.sim)
    assert met1["n"] == 1 and math.isnan(met1["min_rs"]) and met1["sig_first"] == met1["sig_mean"]


# =========================================================================== #
# 2. AppTest: every sample kind, every section
# =========================================================================== #
def test_peptides_all_sections():
    at = open_app()
    ctx = make_ctx("peptide")
    assert tab_of(at).radio[0].key == "hardware_section" and list(tab_of(at).radio[0].options) == SECTIONS

    # --- 1 Efficiency
    tab = goto(at, "Efficiency (van Deemter)")
    assert any("Van Deemter" in t for t in fig_titles(tab)) and any("Peak width (4σ" in t for t in fig_titles(tab))
    knox = frame_with(tab, "ν", "H (µm)", "N")
    assert knox["State"].tolist() == ["current flow", "at optimum"] and knox["Class"].iloc[0] == "peptide"
    assert knox["N"].iloc[1] > knox["N"].iloc[0] and knox["h"].iloc[1] < knox["h"].iloc[0]
    star = hw._knox_rows(ctx)[0]
    assert abs(knox["Flow (mL/min)"].iloc[1] - star["Fo"]) < 1e-9
    k = kpis(tab)
    assert {"Dead time t₀", "Max pressure", "Peak capacity", "Critical Rs"} <= set(k)
    assert abs(first_float(k["Dead time t₀"][0]) - ctx.method.t0_min) < 0.006
    lev = frame_with(tab, "Change", "N")
    assert lev["Change"].iloc[0] == "Current method" and lev["N"].iloc[1] > lev["N"].iloc[0]       # half flow -> more plates
    assert lev["Change"].iloc[2].startswith("Temperature 40") and lev["N"].iloc[2] > lev["N"].iloc[0]  # heating raises N
    assert "Why large solutes" in text_of(tab) and "Try this" in text_of(tab) and "Model note" in text_of(tab)

    # --- 2 Particle size & pressure
    tab = goto(at, "Particle size & pressure")
    assert {"Simulated N", "Simulated ΔP"} <= set(trace_names(tab))
    sweep = frame_with(tab, "d_p (µm)", "ΔP·d_p² (bar·µm²)")
    assert len(sweep) == 9 and (sweep["Selected"] == "●").sum() == 1
    assert sweep["ΔP·d_p² (bar·µm²)"].std() / sweep["ΔP·d_p² (bar·µm²)"].mean() < 0.01
    k = kpis(tab)
    assert {"Back-pressure", "Plate number N", "Peak capacity", "Run time"} <= set(k)
    assert "Checking the scaling laws" in text_of(tab)

    # --- 3 Dwell & extra-column
    tab = goto(at, "Dwell & extra-column")
    k = kpis(tab)
    assert abs(first_float(k["Gradient delay t_D"][0]) - ctx.method.t_dwell_min) < 0.006
    assert "HPLC system flow diagram" in text_of(tab)
    assert any("Gradient program" in t for t in fig_titles(tab)) and any("First retained peaks" in t for t in fig_titles(tab))
    delay = frame_with(tab, "Analyte", "Δ t_R (min)")
    assert (delay["Δ t_R (min)"] <= ctx.method.t_dwell_min + 1e-6).all()
    nb = frame_with(tab, "Column ID (mm)", "System")
    assert len(nb) == 4 and set(nb["Column ID (mm)"]) == {4.6, 2.1}

    # --- 4 Pore size
    tab = goto(at, "Pore size")
    assert any("Hindrance of diffusion" in t for t in fig_titles(tab))
    summ = frame_with(tab, "Pore (Å)", "Mean h")
    assert summ["Pore (Å)"].tolist() == [100.0, 300.0] and summ["Mean h"].iloc[0] > summ["Mean h"].iloc[1]
    assert "What is and is not modelled" in text_of(tab) and "favours" in text_of(tab)

    # --- 5 Viscosity & pressure
    tab = goto(at, "Viscosity & pressure")
    assert any("Viscosity of organic/water mixtures" in t for t in fig_titles(tab)) and any("Column pressure during the run" in t for t in fig_titles(tab))
    k = kpis(tab)
    assert first_float(k["Peak ΔP"][0]) >= first_float(k["ΔP at start"][0])
    assert abs(first_float(k["Peak ΔP"][0]) - float(np.max(ctx.sim.pressure_trace(n=400)[1]))) < 1.0
    body = text_of(tab)
    assert "Acetonitrile (ACN)" in body and "Methanol (MeOH)" in body and "2-Propanol (IPA)" in body and "MeOH and IPA penalty" in body

    # --- 6 Peak width budget
    tab = goto(at, "Peak width budget")
    assert any("Peak width budget" in t for t in fig_titles(tab))
    bud = frame_with(tab, "Scenario", "σ mean (s)")
    assert bud["Scenario"].iloc[0] == "Current method" and bud["σ mean (s)"].iloc[-1] < bud["σ mean (s)"].iloc[0]
    assert "Variance share of the first retained peak" in text_of(tab)


def test_proteins_all_sections():
    at = open_app()
    at.radio(key="kind_label").set_value("Proteins").run()
    assert not at.exception and not at.error
    ctx = make_ctx("protein")
    tab = goto(at, "Efficiency (van Deemter)")
    knox = frame_with(tab, "ν", "N")
    assert knox["Class"].iloc[0] == "protein" and knox["ν"].iloc[0] > 15 and knox["ν"].iloc[1] < 4.5
    assert knox["N"].iloc[1] > 2.0 * knox["N"].iloc[0]                          # proteins run far from their optimum
    lev = frame_with(tab, "Change", "N")
    assert "Bovine serum albumin" in text_of(tab)
    # the protein default (60 C) is already at the column's temperature rating, so no heating lever is offered
    assert phases.COLUMNS[ctx.column_key]["max_temp_C"] <= ctx.method.temp_C + 1
    assert not any("Temperature" in c for c in lev["Change"]) and lev["N"].iloc[1] > lev["N"].iloc[0]
    tab = goto(at, "Particle size & pressure")
    assert frame_with(tab, "d_p (µm)")["N (column)"].iloc[0] > frame_with(tab, "d_p (µm)")["N (column)"].iloc[-1]
    tab = goto(at, "Dwell & extra-column")
    assert "Extra-column share" in kpis(tab)
    tab = goto(at, "Pore size")
    summ = frame_with(tab, "Pore (Å)", "Mean h")
    assert summ["Mean h"].iloc[0] > 1.8 * summ["Mean h"].iloc[1]                # 100 A vs 300 A is dramatic for proteins
    tab = goto(at, "Viscosity & pressure")
    assert abs(first_float(kpis(tab)["ΔP at start"][0]) - float(ctx.sim.pressure_trace(n=400)[1][0])) < 1.0
    tab = goto(at, "Peak width budget")
    assert len(frame_with(tab, "Scenario")) == 5


def test_small_molecules_all_sections():
    at = open_app()
    at.radio(key="kind_label").set_value("Small molecules").run()
    assert not at.exception and not at.error
    tab = goto(at, "Efficiency (van Deemter)")
    knox = frame_with(tab, "ν", "N")
    assert knox["Class"].iloc[0] == "small molecule" and knox["h"].iloc[1] < 2.5       # h_min ~ 2 for small molecules
    assert 9000 < knox["N"].iloc[0] < 14000                                              # 150 x 4.6, 5 um: N of ~10-15k (learn.py)
    tab = goto(at, "Particle size & pressure")
    assert len(frame_with(tab, "d_p (µm)")) == 9
    tab = goto(at, "Dwell & extra-column")
    delay = frame_with(tab, "Analyte", "Δ t_R (min)")
    void = delay[delay["Analyte"] == "Uracil"].iloc[0]
    assert abs(void["Δ t_R (min)"]) < 1e-6 and delay["Δ t_R (min)"].max() > 0.5
    tab = goto(at, "Pore size")
    assert len(frame_with(tab, "Pore (Å)", "Mean h")) == 2
    tab = goto(at, "Viscosity & pressure")
    assert "Acetonitrile (ACN)" in text_of(tab)
    tab = goto(at, "Peak width budget")
    assert "Variance share of the first retained peak" in text_of(tab)


# =========================================================================== #
# 3. AppTest: buttons, sliders, fragments
# =========================================================================== #
def test_interactions_peptides():
    at = open_app()
    ctx = make_ctx("peptide")

    # flow slider: half the flow with the gradient kept in column volumes -> t0 and run time double, pressure halves
    tab = goto(at, "Efficiency (van Deemter)")
    before = kpis(tab)
    widget(tab, "slider", "_F").set_value(0.5).run()
    assert not at.exception and not at.error
    k = kpis(tab_of(at))
    assert abs(first_float(k["Dead time t₀"][0]) - 2 * first_float(before["Dead time t₀"][0])) < 0.02
    assert abs(first_float(k["Run time"][0]) - 2 * first_float(before["Run time"][0])) < 0.2
    assert abs(first_float(k["Max pressure"][0]) - 0.5 * first_float(before["Max pressure"][0])) < 1.5
    assert any("Peak width" in t for t in fig_titles(tab_of(at)))
    # temperature slider
    widget(tab_of(at), "slider", "_T").set_value(55.0).run()
    assert first_float(kpis(tab_of(at))["Max pressure"][0]) < first_float(k["Max pressure"][0])
    # unticking the box leaves t_G alone: run time no longer doubles
    widget(tab_of(at), "checkbox", "_cv").set_value(False).run()
    assert "Gradient time left unchanged" in text_of(tab_of(at))
    # apply to the sidebar
    widget(tab_of(at), "button", "_apply").click().run()
    assert not at.exception and not at.error
    assert abs(at.number_input(key="flow").value - 0.5) < 1e-6 and abs(at.number_input(key="temp_C").value - 55.0) < 1e-6
    assert "_pending" not in at.session_state

    # particle size: 1.7 um at the same length / linear velocity -> ~8.6x the pressure, over the 400 bar HPLC limit
    at2 = open_app()
    tab = goto(at2, "Particle size & pressure")
    p0 = first_float(kpis(tab)["Back-pressure"][0])
    widget(tab, "select_slider", "_dp").set_value(1.7).run()
    assert not at2.exception and not at2.error
    tab = tab_of(at2)
    p1 = first_float(kpis(tab)["Back-pressure"][0])
    assert 7.5 < p1 / p0 < 9.5 and "Above the 400 bar limit" in text_of(tab)
    assert (frame_with(tab, "d_p (µm)")["Selected"] == "●").tolist().index(True) == 0
    widget(tab, "select_slider", "_ID").set_value(2.1).run()                   # narrower column, same linear velocity
    tab = tab_of(at2)
    assert "0.208" in text_of(tab) or "0.21" in text_of(tab)
    widget(tab, "checkbox", "_cu").set_value(False).run()                       # free flow input appears
    assert not at2.exception and widget(tab_of(at2), "number_input", "_F").value > 0

    # dwell: UHPLC preset values, then apply the dwell volume to the sidebar
    at3 = open_app()
    tab = goto(at3, "Dwell & extra-column")
    widget(tab, "radio", "_start").set_value("Low-dispersion UHPLC preset").run()
    tab = tab_of(at3)
    assert abs(widget(tab, "slider", "_vd").value - 0.3) < 1e-9 and abs(widget(tab, "slider", "_sec").value - 2.5) < 1e-9
    assert abs(first_float(kpis(tab)["Gradient delay t_D"][0]) - 0.30) < 0.006
    widget(tab, "slider", "_vd").set_value(2.0).run()
    tab = tab_of(at3)
    assert abs(first_float(kpis(tab)["Gradient delay t_D"][0]) - 2.0 / ctx.method.flow_mL_min) < 0.006
    delay = frame_with(tab, "Analyte", "Δ t_R (min)")
    assert delay["Δ t_R (min)"].max() > 1.2
    widget(tab, "button", "_apply").click().run()
    assert abs(at3.number_input(key="dwell_mL").value - 2.0) < 1e-9 and not at3.exception

    # pore multiselect
    at4 = open_app()
    tab = goto(at4, "Pore size")
    at4.multiselect(key="hardware_pore_sel").set_value([100.0, 130.0, 300.0, 1000.0]).run()
    assert not at4.exception and not at4.error
    summ = frame_with(tab_of(at4), "Pore (Å)", "Mean h")
    assert summ["Pore (Å)"].tolist() == [100.0, 130.0, 300.0, 1000.0] and summ["Mean h"].is_monotonic_decreasing


# =========================================================================== #
# 4. AppTest: awkward cases must degrade gracefully
# =========================================================================== #
def _all_sections_ok(at: AppTest, only=None) -> dict:
    seen = {}
    for s in (only or SECTIONS):
        tab = goto(at, s)
        seen[s] = text_of(tab)
    return seen


def test_nothing_elutes_gives_friendly_message():
    at = open_app()
    at.number_input(key="b1").set_value(8.0).run()
    at.number_input(key="tg").set_value(5.0).run()
    assert not at.exception
    seen = _all_sections_ok(at)
    assert "Nothing elutes in this run" in seen["Peak width budget"]
    assert "Nothing elutes in this run" in seen["Dwell & extra-column"]
    assert "Nothing elutes in this run" in seen["Pore size"]


def test_single_analyte_and_void_marker_only():
    at = open_app()
    at.multiselect(key="sel_peptide").set_value(["Bradykinin"]).run()
    seen = _all_sections_ok(at)
    assert "Variance share of the first retained peak" in seen["Peak width budget"]
    tab = goto(at, "Pore size")
    assert len(frame_with(tab, "Pore (Å)", "Mean h")) == 2
    # a sample made only of the void marker
    at2 = open_app()
    at2.radio(key="kind_label").set_value("Small molecules").run()
    at2.multiselect(key="sel_small").set_value(["Uracil"]).run()
    assert not at2.exception
    _all_sections_ok(at2)


def test_uhplc_semiprep_isocratic_and_run_time_override():
    at = open_app()
    at.selectbox(key="column_key").set_value("C18_2.1x100_1.7um_UHPLC").run()
    _all_sections_ok(at)
    tab = goto(at, "Particle size & pressure")
    k = kpis(tab)
    assert abs(first_float(k["Linear velocity u₀"][0]) - first_float(k["Linear velocity u₀"][1])) < 0.006      # same u0 as current
    assert "1.00× current" in k["Back-pressure"][1]
    at = open_app()
    at.selectbox(key="column_key").set_value("C18WP_21.2x250_10um_300A").run()
    _all_sections_ok(at)
    tab = goto(at, "Dwell & extra-column")
    flow, dwell = at.number_input(key="flow").value, at.number_input(key="dwell_mL").value
    assert dwell >= 4.0 and flow >= 8.0                                           # semi-prep preset: big dwell volume, big flow
    assert abs(first_float(kpis(tab)["Gradient delay t_D"][0]) - dwell / flow) < 0.006
    at = open_app()
    at.radio(key="grad_mode").set_value("Isocratic").run()
    _all_sections_ok(at, only=["Efficiency (van Deemter)", "Particle size & pressure", "Viscosity & pressure", "Peak width budget"])
    at = open_app()
    at.number_input(key="runtime_override").set_value(12.0).run()
    _all_sections_ok(at, only=["Efficiency (van Deemter)", "Particle size & pressure", "Dwell & extra-column"])


def test_forty_compounds_stay_fast_and_correct():
    random.seed(3)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    txt = "\n".join(f">pep{i}\n" + "".join(random.choice(aa) for _ in range(random.randint(6, 25))) for i in range(30))
    at = open_app()
    at.text_area(key="custom_seq_peptide").set_value(txt).run()
    at.multiselect(key="sel_peptide").set_value(list(peptides.LIBRARY_PEPTIDES)[:10]).run()
    assert not at.exception
    t0 = time.time()
    seen = _all_sections_ok(at)
    assert time.time() - t0 < 25.0
    tab = goto(at, "Peak width budget")
    assert len(frame_with(tab, "Scenario")) == 5
    tab = goto(at, "Efficiency (van Deemter)")
    assert frame_with(tab, "ν")["Class"].iloc[0] == "peptide" and len(seen) == 6


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-x"]))
