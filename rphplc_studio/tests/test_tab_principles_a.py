"""
Tests for tabs/_principles_a.py (How RP-HPLC works, sections 1-4) with Streamlit's AppTest.

Run:  python -m pytest tests/test_tab_principles_a.py -q        (or  python tests/test_tab_principles_a.py)

* Full-app runs (``AppTest.from_file("app.py")``) for peptides, proteins and small molecules; each section is selected
  with the radio ``principles_section`` and the interactive widgets (retention calculator, isocratic %B slider,
  gradient-time slider, "use in sidebar" button) are driven.  Numbers shown by the app are compared with values
  computed independently here from the library (LSS equation, ``engine.analytic_linear_tR``, ``method_dev.snyder_steepness``).
* Edge cases (isocratic / multi-step sidebar program, one analyte, 40 compounds on a UHPLC column, semi-prep + run-time
  override) run the four section functions directly on hand-built contexts via ``AppTest.from_function``.
About 29 AppTest runs, ~25 s.
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
TESTS = os.path.dirname(os.path.abspath(__file__))
for _p in (ROOT, TESTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from streamlit.testing.v1 import AppTest  # noqa: E402

from rplc import compounds as cmp  # noqa: E402
from rplc import engine, method_dev, peptides, phases, smallmol  # noqa: E402
from ui.sidebar import KIND_DEFAULTS, _libs, _pick_column  # noqa: E402
from ui.style import fmt_k  # noqa: E402

APP = os.path.join(ROOT, "app.py")
SECTIONS = ["Retention mechanism", "Solvent strength: k vs %B", "Gradient vs isocratic", "Gradient steepness"]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def reference(kind: str, names=None, column_key=None, grad=None, n_random: int = 0, run_time=None, html_name: bool = False):
    """(Ctx-like namespace) rebuilt from the library the way ui.build does for the default sidebar of ``kind``."""
    from ui.context import Ctx
    d = KIND_DEFAULTS[kind]
    ck = column_key or _pick_column(kind)
    spec = phases.COLUMNS[ck]
    inst = spec.get("instrument", "HPLC")
    lo, hi = spec.get("flow_range", (0.1, 2.0))
    flow = float(min(max(spec.get("default_flow_mL_min", 1.0), lo), hi))
    lib, mixes, make = _libs(kind)
    names = list(next(iter(mixes.values()))) if names is None else names
    comps = [make(n) for n in names]
    rng = np.random.default_rng(5)
    for i in range(n_random):
        if kind == "small":
            comps.append(smallmol.small_molecule_compound(f"mol{i}", logP=float(rng.uniform(-1, 6)), mw=float(rng.uniform(100, 500))))
        elif kind == "peptide":
            seq = "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), size=int(rng.integers(8, 30))))
            comps.append(peptides.peptide_compound(seq, f"pep{i}"))
        else:
            seq = "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), size=int(rng.integers(8, 30)))) * 8
            comps.append(peptides.protein_compound(seq, f"prot{i}"))
    if html_name:
        comps.append(smallmol.small_molecule_compound("<i>Evil</i> & Co", logP=2.0, mw=200.0))
    g = grad or engine.Gradient.linear(d["b0"], d["b1"], d["tg"], 0.0, 3.0)
    cond = phases.Conditions(ligand=spec["column"].get("ligand", "C18"), organic="ACN", additive=d["additive"], temp_C=d["temp"])
    m = phases.make_method(ck, inst, gradient=g, flow_mL_min=flow, temp_C=d["temp"], organic="ACN", additive=d["additive"], detect_nm=214,
                           inj_uL=phases.INSTRUMENTS[inst].get("inj_uL_default", 10.0), run_time_min=run_time)
    cmp.assign_colors(comps)
    builder = cmp.make_builder(comps, cond, 214.0)
    an = builder(m)
    return Ctx(sample_kind=kind, compounds=comps, cond=cond, method=m, detect_nm=214.0, analytes=an, sim=engine.simulate(m, an),
               column_key=ck, instrument_key=inst, builder=builder)


def goto(at: AppTest, section: str) -> AppTest:
    at.radio(key="principles_section").set_value(section).run()
    return at


def clean(at: AppTest, where: str = "") -> None:
    assert not at.exception, f"{where}: {[e.value for e in at.exception]}"
    assert not at.error, f"{where}: {[e.value for e in at.error]}"


def mine(at: AppTest):
    """Plotly charts of this module (keys start with pa_), keyed by name."""
    return {p.key: p for p in at.get("plotly_chart") if p.key and p.key.startswith("pa_")}


def text(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def plain(markup: str) -> str:
    return re.sub(r"<[^>]+>", " ", markup)


def dataframe_with(at: AppTest, column: str):
    for d in at.dataframe:
        v = d.value
        if hasattr(v, "columns") and column in list(v.columns):
            return v
    raise AssertionError(f"no dataframe with column {column!r}")


def spec(fig_elem) -> dict:
    return json.loads(fig_elem.proto.spec)


def kpi_values(at: AppTest) -> dict:
    """title -> value text for every kpi cell on the page."""
    out = {}
    for m in at.markdown:
        for t, v in re.findall(r'kpi-title">([^<]+)</div><div class="kpi-value">(.*?)</div>', m.value):
            out[t.replace("&amp;", "&")] = plain(v).strip()
    return out


# --------------------------------------------------------------------------- #
# peptides (default sample): every section + the interactive blocks
# --------------------------------------------------------------------------- #
def test_peptides_sections_and_interaction():
    ref = reference("peptide")
    m, an = ref.method, ref.analytes
    at = AppTest.from_file(APP, default_timeout=120).run()
    clean(at, "initial")

    # ---- 1. Retention mechanism (default section) -------------------------------------------------
    assert at.radio(key="principles_section").value == "Retention mechanism"
    assert "<svg" in text(at) and "Reversed-phase retention" in text(at)
    assert len(at.get("latex")) >= 2
    kp = kpi_values(at)
    assert {"Retention factor k", "Isocratic retention time", "Verdict"} <= set(kp)
    # drive the calculator: Angiotensin II at 30 %B (independent LSS calculation)
    a = next(x for x in an if x.name == "Angiotensin II")
    at.selectbox(key="pa_mech_analyte").set_value("Angiotensin II")
    at.slider(key="pa_mech_pct_peptide").set_value(30.0)
    at.run()
    clean(at, "calculator")
    k = 10.0 ** (a.log_kw - a.S * 0.30)
    kp = kpi_values(at)
    assert kp["Retention factor k"] == fmt_k(k), (kp, k)
    assert kp["Isocratic retention time"].startswith(f"{m.t0_min * (1 + k):.2f}")
    assert kp["Verdict"] == "Weakly retained" and k < 1.0
    # "set to the %B where it elutes in my gradient" (button callback writes the slider's session state)
    at.button(key="pa_mech_setpct").click()
    at.run()
    clean(at, "set pct button")
    i_a = [x.name for x in an].index("Angiotensin II")
    assert abs(at.slider(key="pa_mech_pct_peptide").value - round(float(ref.sim.pct_b_e[i_a]), 1)) < 1e-9      # 24.4 %B
    at.slider(key="pa_mech_pct_peptide").set_value(5.0)
    at.run()
    k10 = 10.0 ** (a.log_kw - a.S * 0.05)
    assert kpi_values(at)["Verdict"] == "Very long retention" and k10 > 30, k10

    # ---- 2. Solvent strength ----------------------------------------------------------------------
    goto(at, SECTIONS[1])
    clean(at, "solvent strength")
    figs = mine(at)
    assert {"pa_ss_lines", "pa_ss_explorer"} <= set(figs)
    assert len(spec(figs["pa_ss_explorer"])["data"]) >= 2
    df = dataframe_with(at, "k falls by ×")
    assert len(df) == len(an) and list(df["Analyte"]) == [x.name for x in an]
    d = (m.phi_B - m.phi_A) / 100.0
    for row, x in zip(df.itertuples(index=False), an):
        assert abs(row[2] - x.S) < 1e-6                                  # S
        assert abs(row[3] - 10.0 ** (x.S * d)) < 1e-6                   # k divided by this per +1 %B
        p10, p1 = (x.log_kw - 1.0) / x.S * 100, x.log_kw / x.S * 100
        assert abs(row[4] - p10) < 1e-6 and abs(row[5] - p1) < 1e-6      # %B at k = 10 and k = 1
        assert abs(row[6] - (p1 - p10)) < 1e-6 and abs(row[6] - 100.0 / x.S) < 1e-6   # window width = 100/S
    assert "LSS explorer" in text(at)
    # explorer: defaults S = 4 (A) and S = 40 (B) -> windows 25 and 2.5 %B wide, factors x1.10 and x2.51
    txt = plain(text(at))
    assert "25.0 %B wide" in txt and "2.5 %B wide" in txt and "×1.10" in txt and "×2.51" in txt
    at.slider(key="pa_ss_s_a").set_value(40.0)
    at.run()
    clean(at, "explorer")
    txt = plain(text(at))
    assert txt.count("2.5 %B wide") >= 2 and "×2.51" in txt
    at.button(key="pa_ss_reset").click()                                  # reset callback restores S = 4 for A
    at.run()
    assert at.slider(key="pa_ss_s_a").value == 4.0 and "25.0 %B wide" in plain(text(at))

    # ---- 3. Gradient vs isocratic -------------------------------------------------------------------
    goto(at, SECTIONS[2])
    clean(at, "gradient vs isocratic")
    figs = mine(at)
    assert {"pa_gvi_grad", "pa_gvi_iso", "pa_gvi_windows"} <= set(figs)
    assert "general elution problem" in plain(text(at)).lower()
    at.slider(key="pa_gvi_pct_peptide").set_value(13.0)
    at.run()
    clean(at, "isocratic slider")
    df = dataframe_with(at, "Isocratic verdict")
    assert len(df) == len(an)
    t0 = m.t0_min
    leu = an[0]
    k13 = 10.0 ** (leu.log_kw - leu.S * 0.13)
    assert abs(float(df.loc[0, "tR isocratic (min)"]) - t0 * (1 + k13)) < 0.01        # exact isocratic tR = t0 (1 + k)
    assert df["tR isocratic (min)"].str.startswith("not eluted").sum() >= 2           # Angiotensin I / Substance P are beyond the cap
    assert "do not elute" in plain(text(at)) and "best single" in plain(text(at))
    # the best single composition covers fewer analytes than the sample has (the general elution problem)
    mt = re.search(r"keeps only (\d+) of (\d+) analytes", plain(text(at)))
    assert mt and int(mt.group(1)) < int(mt.group(2)) == len(an)

    # ---- 4. Gradient steepness ----------------------------------------------------------------------
    goto(at, SECTIONS[3])
    clean(at, "gradient steepness")
    assert {"pa_gs_chrom", "pa_gs_trg", "pa_gs_ke", "pa_gs_rs", "pa_gs_comp"} <= set(mine(at))
    assert "b = " in text(at) or len(at.get("latex")) >= 1
    sl = next(s for s in at.select_slider if s.key.startswith("pa_gs_tg_"))
    sl.set_value(60.0)
    at.run()
    clean(at, "gradient time slider")
    df = dataframe_with(at, "k at elution (k_e)")
    m60 = m.replace(gradient=engine.Gradient.linear(5, 65, 60, 0.0, 3.0), run_time_min=None)
    an60 = ref.builder(m60)
    sn = method_dev.snyder_steepness(m60, an60)["rows"]
    for _, row in df.iterrows():
        i = [x.name for x in an60].index(row["Analyte"])
        a_ = an60[i]
        closed = engine.analytic_linear_tR(a_.log_kw, a_.S, m60.t0_min, m60.t_dwell_min, 0.05, 0.65, 60.0)
        assert abs(row["tR (min)"] - closed) < 1e-6, (row["Analyte"], row["tR (min)"], closed)      # exact LSS closed form
        assert abs(row["k at elution (k_e)"] - sn[i]["k_e_exact"]) < 1e-6                           # == snyder_steepness exact k_e
        assert abs(row["b"] - sn[i]["b"]) < 1e-9
        assert row["Elutes in"] == "ramp"
    kp = kpi_values(at)
    assert kp["Gradient time"].startswith("60")
    assert "Steeper" not in plain(text(at)) and "Shallower" in plain(text(at))             # 60 min is shallower than the sidebar's 30 min
    # tG increases k_e roughly in proportion (k0 >> 1): doubling 30 -> 60 min raises k_e by a factor of about 2
    ke30 = method_dev.snyder_steepness(m, an)["k_e_exact"]
    ke60 = [r["k_e_exact"] for r in sn]
    assert all(1.7 < b / a < 2.3 for a, b in zip(ke30, ke60))
    # "use these settings in the sidebar" -> sidebar number inputs follow after the rerun
    at.button(key="pa_gs_apply").click()
    at.run()
    clean(at, "apply to sidebar")
    assert abs(at.number_input(key="tg").value - 60.0) < 1e-9
    assert at.radio(key="grad_mode").value == "Linear"
    assert at.radio(key="principles_section").value == "Gradient steepness"


# --------------------------------------------------------------------------- #
# proteins: astronomically large k, narrow windows, S of tens
# --------------------------------------------------------------------------- #
def test_proteins_sections():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.radio(key="kind_label").set_value("Proteins").run()
    clean(at, "protein switch")
    ref = reference("protein")
    an = ref.analytes

    bsa = next(x for x in an if x.name.startswith("Bovine serum albumin"))
    at.selectbox(key="pa_mech_analyte").set_value(bsa.name)
    at.slider(key="pa_mech_pct_protein").set_value(20.0)
    at.run()
    clean(at, "calculator")
    kp = kpi_values(at)
    assert "10⁶" in kp["Retention factor k"] and kp["Verdict"] == "Very long retention"
    assert kp["Isocratic retention time"].startswith("> 10⁵")                    # formatted bound, not 1e+20

    goto(at, SECTIONS[1])
    clean(at, "solvent strength")
    df = dataframe_with(at, "k falls by ×")
    assert df["S"].min() > 25 and df["S"].max() > 55                       # proteins: S of tens
    assert df["Window width (%B)"].max() < 4.0                               # ... hence a window of only a few %B
    assert not any("Uracil" in n for n in df["Analyte"])

    goto(at, SECTIONS[2])
    clean(at, "gradient vs isocratic")
    df = dataframe_with(at, "Isocratic verdict")
    assert any(v.startswith("not eluted") for v in df["tR isocratic (min)"])
    assert any("10⁶" in v for v in df["k isocratic"]) or any(float(v.replace(",", "")) > 100 for v in df["k isocratic"] if v[0].isdigit())

    goto(at, SECTIONS[3])
    clean(at, "gradient steepness")
    df = dataframe_with(at, "k at elution (k_e)")
    assert len(df) == len(an) and (df["k at elution (k_e)"] < 1.0).all()             # proteins elute 'steeply' at 30 min / 5-95 %B
    assert (df["tG for k_e = 1 (min)"] > 100).all()                                    # ... and would need a long gradient to reach k_e = 1
    t = plain(text(at))
    assert "Proteins (S of tens) therefore elute at almost the same %B" in t


# --------------------------------------------------------------------------- #
# small molecules: void marker, S of a few units
# --------------------------------------------------------------------------- #
def test_small_molecule_sections():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.radio(key="kind_label").set_value("Small molecules").run()
    clean(at, "small switch")
    ref = reference("small")
    an = ref.analytes
    assert an[0].meta.get("void_marker")

    goto(at, SECTIONS[1])
    clean(at, "solvent strength")
    df = dataframe_with(at, "k falls by ×")
    assert len(df) == len(an) - 1 and "Uracil" not in list(df["Analyte"])     # void marker is not listed
    assert df["S"].max() < 8 and df["Window width (%B)"].min() > 10            # small molecules: wide windows

    goto(at, SECTIONS[2])
    clean(at, "gradient vs isocratic")
    assert len(dataframe_with(at, "Isocratic verdict")) == len(an) - 1

    goto(at, SECTIONS[3])
    clean(at, "gradient steepness")
    df = dataframe_with(at, "k at elution (k_e)")
    assert len(df) == len(an) - 1 and "Uracil" not in list(df["Analyte"])
    assert {"pa_gs_trg", "pa_gs_ke", "pa_gs_rs", "pa_gs_comp"} <= set(mine(at))


# --------------------------------------------------------------------------- #
# edge cases: direct section calls on hand-built contexts
# --------------------------------------------------------------------------- #
def _edge_script(case: str):
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(os.environ["PA_TEST_FILE"])))
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(os.environ["PA_TEST_FILE"]))))
    import test_tab_principles_a as T
    from rplc import engine
    from tabs import _principles_a as pa
    cases = {
        "isocratic_sidebar": dict(kind="peptide", column_key="C18WP_4.6x250_5um_300A", grad=engine.Gradient.isocratic(25, 30)),
        "multistep": dict(kind="peptide", column_key="C18WP_4.6x250_5um_300A",
                          grad=engine.Gradient([(0, 5), (30, 65), (32, 95), (36, 95), (37, 5), (45, 5)])),
        "one_analyte": dict(kind="peptide", column_key="C18WP_4.6x250_5um_300A", names=["Angiotensin II"]),
        "forty_small_uhplc": dict(kind="small", column_key="C18_2.1x100_1.7um_UHPLC", n_random=34),
        "protein_semiprep_runtime": dict(kind="protein", column_key="C18WP_21.2x250_10um_300A", run_time=12.0),
        "html_name": dict(kind="small", column_key="C18_4.6x150_5um_100A", names=["Uracil"], html_name=True),
    }
    ctx = T.reference(**cases[case])
    for fn in (pa.mechanism, pa.solvent_strength, pa.gradient_vs_isocratic, pa.gradient_steepness):
        fn(ctx)


def _run_edge(case: str) -> AppTest:
    os.environ["PA_TEST_FILE"] = os.path.abspath(__file__)
    at = AppTest.from_function(_edge_script, args=(case,), default_timeout=120).run()
    clean(at, case)
    return at


def test_edge_isocratic_and_multistep_sidebar():
    at = _run_edge("isocratic_sidebar")
    assert any("isocratic" in i.value and "no gradient time" in i.value for i in at.info)       # friendly message, no crash
    assert "isocratic 25 %B" in spec(mine(at)["pa_gvi_grad"])["layout"]["title"]["text"]       # the comparison names the sidebar program
    assert not [k for k in mine(at) if k.startswith("pa_gs_")]
    at = _run_edge("multistep")
    assert "not a single ramp" in plain(text(at)) and "5 → 95 %B over 32 min" in plain(text(at))
    assert {"pa_gs_chrom", "pa_gs_trg", "pa_gs_ke", "pa_gs_rs", "pa_gs_comp"} <= set(mine(at))


def test_edge_one_analyte():
    at = _run_edge("one_analyte")
    assert "One analyte only" in plain(text(at))
    assert kpi_values(at)["Minimum Rs"] == "n/a"
    assert len(dataframe_with(at, "k at elution (k_e)")) == 1


def test_edge_forty_compounds_uhplc():
    at = _run_edge("forty_small_uhplc")
    df = dataframe_with(at, "k falls by ×")
    assert len(df) >= 39                                                # 5 library analytes (void marker excluded) + 34 random
    assert len(dataframe_with(at, "Isocratic verdict")) == len(df)
    assert len(dataframe_with(at, "k at elution (k_e)")) == len(df)


def test_edge_semiprep_runtime_override_protein():
    at = _run_edge("protein_semiprep_runtime")
    assert "tG/t0" in text(at)
    # what-if ignores the sidebar run-time override (it would cut the run): the section still reports a run time and a pressure
    kp = kpi_values(at)
    assert "Max pressure" in kp and "Gradient time" in kp


def test_edge_user_derived_names_are_escaped():
    at = _run_edge("html_name")
    md = text(at)
    assert "<i>Evil</i>" not in md and "&lt;i&gt;Evil&lt;/i&gt; &amp; Co" in md           # compound names are html-escaped in trusted HTML
    assert "One analyte only" in plain(md)


if __name__ == "__main__":           # pragma: no cover
    import time
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            t = time.time()
            fn()
            print(f"{name}: ok ({time.time() - t:.1f} s)")
