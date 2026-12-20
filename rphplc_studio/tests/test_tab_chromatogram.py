"""
Tests for the "Chromatogram" and "Inside the column" tabs (tabs/chromatogram.py, tabs/studio.py).

Run:  python -m pytest tests/test_tab_chromatogram.py -q

Two layers:
  * pure-function tests on a hand-built ``Ctx`` (peak table ordering and masking, CSV export, the three-sentence width
    story, the what-if experiments, cache-key determinism);
  * full-app ``AppTest`` runs (peptides, proteins, small molecules and the awkward cases: one analyte, nothing elutes,
    isocratic, 40 compounds, UHPLC, semi-prep, run-time override, strong sample solvent) asserting that nothing raises and that
    concrete content is on the page (peak-table rows, KPI text, figures, download buttons, studio iframe, Apply/Undo).
"""
from __future__ import annotations

import io
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from streamlit.testing.v1 import AppTest  # noqa: E402

from rplc import compounds as cmp  # noqa: E402
from rplc import engine, learn, phases, smallmol  # noqa: E402
from rplc.phases import Conditions  # noqa: E402
from tabs import chromatogram as chrom  # noqa: E402
from tabs import studio  # noqa: E402
from ui import sidebar as sb  # noqa: E402
from ui.context import Ctx  # noqa: E402

APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app.py")
TAB_CHROM, TAB_STUDIO = 0, 1


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def make_ctx(kind="peptide", names=None, grad=None, extra=None) -> Ctx:
    """Ctx for default sidebar settings of one sample kind, built without Streamlit (mirrors ui.build.build_ctx)."""
    d = sb.KIND_DEFAULTS[kind]
    ck = sb._pick_column(kind)
    spec = phases.COLUMNS[ck]
    ik = spec.get("instrument", "HPLC")
    inst = phases.INSTRUMENTS[ik]
    _, mixes, make = sb._libs(kind)
    comps = [make(n) for n in (names or list(next(iter(mixes.values()))))] + list(extra or [])
    g = grad or engine.Gradient.linear(d["b0"], d["b1"], d["tg"], final_hold=3.0)
    m = phases.make_method(ck, ik, gradient=g, flow_mL_min=float(spec.get("default_flow_mL_min", 1.0)), temp_C=d["temp"], organic="ACN",
                           additive=d["additive"], detect_nm=214.0, inj_uL=float(inst.get("inj_uL_default", 10.0)))
    m = m.replace(dwell_mL=float(inst.get("dwell_mL", 0.6)), phi_A=0.0)
    cond = Conditions(ligand=spec["column"].get("ligand", "C18"), organic="ACN", additive=d["additive"], temp_C=d["temp"])
    cmp.assign_colors(comps)
    builder = cmp.make_builder(comps, cond, 214.0)
    an = builder(m)
    sim = engine.simulate(m, an)
    ctx = Ctx(sample_kind=kind, compounds=comps, cond=cond, method=m, detect_nm=214.0, analytes=an, sim=sim, column_key=ck,
              instrument_key=ik, builder=builder)
    ctx.advisories = learn.advise(m, sim, cond, comps, 214.0, column_key=ck, instrument_key=ik)
    ctx.notes.update(noise=False, amount_scale=1.0, autoscale=True)
    return ctx


def run_app(*steps) -> AppTest:
    """Fresh app run; every step (a callable taking the AppTest) is applied and followed by a rerun, so a widget that only
    appears after an earlier step (e.g. the isocratic %B box) can be set in the next one."""
    at = AppTest.from_file(APP, default_timeout=120).run()
    for step in steps:
        step(at)
        at.run()
    return at


def tab_text(at: AppTest, i: int) -> str:
    """All markdown of tab i with the HTML tags stripped (what a reader sees)."""
    parts = [m.value for m in at.tabs[i].markdown] + [c.value for c in at.tabs[i].caption]
    return re.sub(r"\s+", " ", re.sub(r"</?[a-zA-Z][^>]*>", " ", " ".join(parts)))


def assert_clean(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.tabs[TAB_CHROM].error, [e.value for e in at.tabs[TAB_CHROM].error]
    assert not at.tabs[TAB_STUDIO].error, [e.value for e in at.tabs[TAB_STUDIO].error]


def peak_table(at: AppTest) -> pd.DataFrame:
    return at.tabs[TAB_CHROM].dataframe[0].value


def widget(tab, kind: str, prefix: str):
    return next(w for w in getattr(tab, kind) if str(w.key).startswith(prefix))


# --------------------------------------------------------------------------- #
# pure functions
# --------------------------------------------------------------------------- #
def test_sim_key_is_deterministic_and_sensitive():
    a, b = make_ctx(), make_ctx()
    assert chrom.sim_key(a.sim) == chrom.sim_key(b.sim)
    assert chrom.sim_key(a.sim) == studio._sim_key(a.sim)
    m2 = a.method.replace(temp_C=a.method.temp_C + 10)
    s2 = engine.simulate(m2, a.builder(m2))
    assert chrom.sim_key(s2) != chrom.sim_key(a.sim)
    assert chrom._names_sig(["a", "b"]) == chrom._names_sig(["a", "b"]) != chrom._names_sig(["a", "c"])


def test_peak_frame_is_in_elution_order_and_masks_meaningless_cells():
    ctx = make_ctx("small")                                    # contains the void marker uracil
    disp, raw = chrom._peak_frame(ctx)
    t = disp["tR (min)"].to_numpy(float)
    assert np.all(np.diff(t[np.isfinite(t)]) >= 0)
    assert list(disp["#"]) == list(range(1, len(disp) + 1)) and list(raw["Order"]) == list(disp["#"])
    void = disp[disp["Status"].str.startswith("void")].iloc[0]
    assert np.isnan(void["%B at elution"]) and np.isnan(void["k at start"]) and np.isnan(void["Rs to next"])
    last = disp.iloc[-1]
    assert np.isnan(last["Rs to next"])                         # nothing after the last peak
    assert (disp["Status"] == "eluted").sum() == len(disp) - 1
    assert "Eluted in run" not in raw.columns and len(raw) == len(ctx.analytes)


def test_peak_frame_marks_analytes_that_do_not_elute():
    ctx = make_ctx("peptide", grad=engine.Gradient.isocratic(2, 20))     # 2 %B: nothing leaves the column
    disp, raw = chrom._peak_frame(ctx)
    assert disp["Status"].str.startswith("not eluted").all()
    assert disp[["tR (min)", "%B at elution", "k at elution", "Height (mAU)", "Rs to next"]].isna().all().all()
    assert np.isfinite(disp["k at start"]).all()
    styler = chrom._style_table(disp)                             # must render without a crash
    assert "–" in styler.to_html()


def test_trace_csv_columns_and_length():
    ctx = make_ctx()
    df = pd.read_csv(io.StringIO(chrom._trace_csv(ctx)))
    assert len(df) == 4000 and df["time_min"].iloc[0] == 0.0
    assert {"signal_mAU", "pump_pct_B", "column_outlet_pct_B"} <= set(df.columns)
    assert "signal_with_noise_mAU" in df.columns                 # the instrument preset has noise
    assert df["signal_mAU"].max() > 100 and df["pump_pct_B"].between(0, 100).all()


def test_width_story_is_three_sentences_computed_from_numbers():
    for kind in ("peptide", "protein", "small"):
        ctx = make_ctx(kind)
        story = chrom._width_story(ctx)
        assert len(re.findall(r"[.!?](?:\s|$)", story)) == 3, story
        assert "σ" in story and "%" in story and re.search(r"G = \d\.\d\d", story)
    none = chrom._width_story(make_ctx("peptide", grad=engine.Gradient.isocratic(2, 20)))
    assert "No analyte elutes" in none


def test_experiments_report_model_numbers_for_the_current_sample():
    ctx = make_ctx("peptide")
    exps = studio._experiments(ctx)
    assert [e.title.split(" ")[0] for e in exps] == ["1", "2", "3", "4"]
    assert exps[0].apply["tg"] == 15.0 and exps[0].apply["b0"] == 5.0 and "Last peak" in exps[0].result
    assert exps[1].apply == {"additive": "FA_0.1"} and "0.1 % TFA → 0.1 % formic acid" in exps[1].result
    assert exps[2].apply["temp_C"] == 60.0 and "pressure" in exps[2].result            # 40 -> 60 C (column limit 60)
    assert exps[3].apply["b0"] > 5.0 and exps[3].apply["tg"] < 30.0
    for e in exps:
        assert e.control and e.watch and e.result


def test_experiments_degrade_gracefully_without_a_linear_gradient():
    ctx = make_ctx("peptide", grad=engine.Gradient.isocratic(20, 20))
    exps = studio._experiments(ctx)
    assert exps[0].apply is None and exps[3].apply is None
    assert "linear gradient" in exps[0].result.lower()
    assert exps[1].apply is not None                                  # additive and temperature still work


def test_protein_temperature_experiment_lowers_when_column_is_at_its_limit():
    ctx = make_ctx("protein")                                          # default 60 C = the column rating
    e = studio._experiments(ctx)[2]
    assert e.title.startswith("3 · Lower") and e.apply["temp_C"] == 40.0


# --------------------------------------------------------------------------- #
# full app: three sample kinds
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def default_app() -> AppTest:
    t = time.time()
    at = run_app()
    at.elapsed = time.time() - t
    return at


def test_peptides_default_chromatogram_tab(default_app):
    at = default_app
    assert_clean(at)
    tab = at.tabs[TAB_CHROM]
    df = peak_table(at)
    assert len(df) == 6 and list(df["Status"]) == ["eluted"] * 6
    assert list(df["Analyte"])[0] == "Met-enkephalin" and list(df["Analyte"])[-1] == "Substance P"
    assert [float(x) for x in df["tR (min)"]] == sorted(float(x) for x in df["tR (min)"])
    assert df["Rs to next"].iloc[-1] == "–"
    text = tab_text(at, TAB_CHROM)
    for needle in ("Peak table", "Why does this peak elute here?", "k at start", "%B at elution", "Mobile phase needed", "k* (mid-column)",
                   "What the sequence model says", "Reference elution", "Elutes just before", "Amounts were auto-scaled"):
        assert needle.lower() in text.lower(), needle
    # main figure + gradient + LSS + 2 width charts + pressure + residue chart
    assert len(tab.get("plotly_chart")) >= 7
    assert [b.label for b in tab.get("download_button")] == ["Download peak table (CSV)", "Download trace (CSV)"]
    # the five expanders
    labels = [e.label for e in tab.get("expander")]
    for want in ("Gradient program and what the column sees", "Retention vs %B (LSS lines)", "Why are my peaks this wide?", "Pressure",
                 "Resolution & what to change"):
        assert want in labels, labels
    assert "Critical pair" in text and "Adjacent pair" in text


def test_peptide_default_rerun_is_fast_enough(default_app):
    t = time.time()
    default_app.run()                                              # warm: every figure comes from the cache
    assert time.time() - t < 6.0                                   # whole app, generous bound for slow CI machines
    assert_clean(default_app)


def test_studio_tab_default(default_app):
    at = default_app
    tab = at.tabs[TAB_STUDIO]
    text = tab_text(at, TAB_STUDIO)
    for needle in ("How to read it", "Colour = organic fraction", "Band = where the molecules are", "Trace = what the detector sees",
                   "Try this: four experiments", "Make the gradient steeper", "Swap the ion-pairing additive", "Move the starting %B",
                   "Model: gradient time 30 → 15 min"):
        assert needle in text, needle
    assert len(tab.get("iframe")) == 1                             # the studio itself
    assert [b.key for b in tab.button] == ["studio_apply_1", "studio_apply_2", "studio_apply_3", "studio_apply_4"]
    labels = [e.label for e in tab.get("expander")]
    assert labels == ["What the column and system volumes do", "The retention mechanism in one picture", "How the animation is computed"]
    html_text = " ".join(m.value for m in tab.markdown)
    assert "<svg" in html_text and "dx/dt = 1/(t₀ (1 + k))" in html_text


def test_studio_html_is_self_contained_and_cached():
    ctx = make_ctx()
    key = studio._sim_key(ctx.sim)
    page = studio._studio_html(key, 700, ctx.sim)
    assert page.lstrip().lower().startswith("<!doctype html") and "studio-data" in page and "http://" not in page and "https://" not in page
    assert studio._studio_html(key, 700, ctx.sim) is not None


def test_proteins_tab_content():
    at = run_app(lambda a: a.radio(key="kind_label").set_value("Proteins"))
    assert_clean(at)
    df = peak_table(at)
    assert len(df) == 5
    assert any("10⁶" in str(v) for v in df["k at start"])           # astronomically large k formatted, not printed
    text = tab_text(at, TAB_CHROM)
    assert "Per-residue bars are not shown" in text and "Caveats of this prediction" in " ".join(e.label for e in at.tabs[0].get("expander"))
    assert "protein" in text.lower() and "coarse protein model" in text.lower()
    assert "Lower the temperature" in tab_text(at, TAB_STUDIO) or "Raise the temperature" in tab_text(at, TAB_STUDIO)


def test_small_molecules_void_marker_and_model_warning():
    names = [n for n in ("Uracil", "Caffeine", "Theophylline", "Paracetamol") if n in smallmol.LIBRARY_SMALL]
    assert len(names) >= 3
    at = run_app(lambda a: a.radio(key="kind_label").set_value("Small molecules"))
    assert_clean(at)
    df = peak_table(at)
    assert list(df["Status"])[0] == "void marker (t0)" and df["k at start"].iloc[0] == "–" and df["%B at elution"].iloc[0] == "–"
    text = tab_text(at, TAB_CHROM)
    for needle in ("What the logP / pKa model says", "logP (neutral)", "Eluent pH", "logD at that pH"):
        assert needle in text, needle
    # a polar compound that smallmol.model_warnings flags: its card carries the model limitation
    ctx = make_ctx("small", names=names)
    flagged = [c.name for c in ctx.compounds if smallmol.model_warnings(c, ctx.cond)]
    assert flagged, "expected the polar xanthines/paracetamol to be flagged under the default small-molecule conditions"
    at.multiselect(key="sel_small").set_value(names).run()
    sel = widget(at.tabs[TAB_CHROM], "selectbox", "chrom_why_")
    sel.select(next(o for o in sel.options if o.startswith(flagged[0]))).run()
    assert_clean(at)
    assert "Model limitation" in tab_text(at, TAB_CHROM)
    # and the void marker gets its own explanation
    sel = widget(at.tabs[TAB_CHROM], "selectbox", "chrom_why_")
    sel.select(next(o for o in sel.options if "void marker" in o)).run()
    assert_clean(at)
    assert "is the void marker" in tab_text(at, TAB_CHROM)


# --------------------------------------------------------------------------- #
# interactions
# --------------------------------------------------------------------------- #
def test_local_controls_and_why_selector():
    at = run_app()
    tab = at.tabs[TAB_CHROM]
    tab.checkbox(key="chrom_comp").check()
    widget(tab, "checkbox", "chrom_noise_").check()
    widget(tab, "selectbox", "chrom_hl_").select_index(2)
    sl = widget(tab, "slider", "chrom_x_")
    sl.set_range(5.0, 20.0)
    at.run()
    assert_clean(at)
    assert len(at.tabs[TAB_CHROM].get("plotly_chart")) >= 6
    why = widget(at.tabs[TAB_CHROM], "selectbox", "chrom_why_")
    target = next(o for o in why.options if o.startswith("Substance P"))
    why.select(target).run()
    assert_clean(at)
    text = tab_text(at, TAB_CHROM)
    assert "Substance P has k = 611" in text.replace("  ", " ") or "Substance P has k =" in text
    assert "Elutes just after" in text and "nothing: this is the last peak" in text


def test_apply_undo_and_additive_experiments():
    at = run_app()
    assert at.number_input(key="tg").value == 30.0
    at.tabs[TAB_STUDIO].button(key="studio_apply_1").click().run()
    assert_clean(at)
    assert at.number_input(key="tg").value == 15.0
    at.tabs[TAB_STUDIO].button(key="studio_undo_btn").click().run()
    assert at.number_input(key="tg").value == 30.0
    assert not [b for b in at.tabs[TAB_STUDIO].button if b.key == "studio_undo_btn"]
    assert at.selectbox(key="additive").value == "TFA_0.1"
    at.tabs[TAB_STUDIO].button(key="studio_apply_2").click().run()
    assert_clean(at)
    assert at.selectbox(key="additive").value == "FA_0.1"
    assert "0.1 % formic acid → 0.1 % TFA" in tab_text(at, TAB_STUDIO)               # the experiment now proposes the way back


# --------------------------------------------------------------------------- #
# robustness
# --------------------------------------------------------------------------- #
def test_single_analyte():
    at = run_app(lambda a: a.multiselect(key="sel_peptide").set_value(["Bradykinin"]))
    assert_clean(at)
    assert len(peak_table(at)) == 1
    text = tab_text(at, TAB_CHROM)
    assert "nothing: this is the first peak" in text and "nothing: this is the last peak" in text
    assert any("Fewer than two peaks elute" in i.value for i in at.tabs[TAB_CHROM].info)


def test_isocratic_runs_and_nothing_elutes():
    at = run_app(lambda a: a.radio(key="grad_mode").set_value("Isocratic"), lambda a: a.number_input(key="iso_b").set_value(25.0))
    assert_clean(at)
    assert len(peak_table(at)) == 6
    assert [b.label for b in at.tabs[TAB_STUDIO].button][:2] == ["Apply 1", "Apply 2"]
    assert [b for b in at.tabs[TAB_STUDIO].button if b.key == "studio_apply_1"][0].disabled           # needs a linear gradient
    # 2 %B: nothing leaves the column in any tab
    at.number_input(key="iso_b").set_value(2.0).run()
    assert_clean(at)
    df = peak_table(at)
    assert df["Status"].str.startswith("not eluted").all() and (df["tR (min)"] == "–").all()
    assert "Nothing elutes within this run" in tab_text(at, TAB_STUDIO)
    text = tab_text(at, TAB_CHROM)
    assert "is still in the column when the run ends" in text and "No analyte elutes" in text
    assert "Read this trace with care" in text                       # the advisor's warnings are summarised at the top
    assert len(at.tabs[TAB_STUDIO].get("iframe")) == 1               # the studio still renders (bands stay at the head)


def test_forty_compounds():
    seqs = "\n".join(f">pep{i}\n" + "".join("ACDEFGHIKLMNPQRSTVWY"[(i * 3 + j * 7) % 20] for j in range(6 + i % 9)) for i in range(34))
    t = time.time()
    at = run_app(lambda a: a.text_area(key="custom_seq_peptide").set_value(seqs))
    assert time.time() - t < 60
    assert_clean(at)
    assert len(peak_table(at)) == 40
    assert any(c.key.startswith("chrom_labels_1") for c in at.tabs[TAB_CHROM].checkbox)      # labels default off above 20 analytes
    assert "With 40 analytes the list on the right scrolls" in tab_text(at, TAB_STUDIO)


def test_uhplc_and_semiprep_columns():
    at = run_app()
    for column_key in ("C18_2.1x100_1.7um_UHPLC", "C18WP_21.2x250_10um_300A"):
        at.selectbox(key="column_key").set_value(column_key).run()
        assert_clean(at)
        assert len(peak_table(at)) == 6
        assert len(at.tabs[TAB_CHROM].get("plotly_chart")) >= 6 and len(at.tabs[TAB_STUDIO].get("iframe")) == 1


def test_multi_step_gradient_run_time_override_and_strong_sample_solvent():
    at = run_app(lambda a: a.radio(key="grad_mode").set_value("Multi-step table"))
    assert_clean(at)
    assert len(peak_table(at)) == 6 and len(at.tabs[TAB_STUDIO].get("iframe")) == 1
    at.number_input(key="runtime_override").set_value(12.0)
    at.number_input(key="sample_org").set_value(90.0)
    at.run()
    assert_clean(at)
    assert "Read this trace with care" in tab_text(at, TAB_CHROM)
    assert len(peak_table(at)) == 6
    assert abs(widget(at.tabs[TAB_CHROM], "slider", "chrom_x_").max - 12.0) < 0.11             # the time-window slider follows the run time


def test_embed_prefers_st_iframe_and_falls_back_to_components_html(monkeypatch):
    calls = []
    monkeypatch.setattr(studio.st, "iframe", lambda src, **kw: calls.append(("iframe", src, kw)), raising=False)
    monkeypatch.setattr(studio.components, "html", lambda src, **kw: calls.append(("html", src, kw)))
    page = "<style>#app{height:min(100vh,740px)}</style>"
    monkeypatch.delenv("RPLC_STUDIO_LEGACY_IFRAME", raising=False)
    studio._embed(page, 740)
    assert calls[-1][0] == "iframe" and "min(100vh" not in calls[-1][1] and "height:740px" in calls[-1][1] and calls[-1][2] == {"height": "content"}
    monkeypatch.setenv("RPLC_STUDIO_LEGACY_IFRAME", "1")
    studio._embed(page, 740)
    assert calls[-1] == ("html", page, {"height": 740, "scrolling": False})
