"""
Tests for tabs/_principles_b.py (How RP-HPLC works: additives, pH, organic/temperature/phase, sample solvent).

Run:  python -m pytest tests/test_tab_principles_b.py -q

Two layers
  * pure helpers (net charge, pI, group counts, iso-eluotropic gradient, what-if runner, strong-solvent heuristic) are
    checked against independent calculations - no Streamlit needed;
  * the whole app is driven with streamlit.testing.v1.AppTest for peptides, proteins and small molecules (46 runs of
    ~0.5 s each, ~25 s in total): every section renders without exception or error and shows concrete, physically sensible content
    (e.g. HFBA > TFA > FA retention of a basic peptide, MeOH more pressure than ACN, C4 elutes earlier than C18,
    ibuprofen loses retention at pH 6.8 while naphthalene does not).
"""
from __future__ import annotations

import logging
import os
import random
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
logging.getLogger("streamlit").setLevel(logging.ERROR)

from streamlit.testing.v1 import AppTest  # noqa: E402

from rplc import compounds as cmp  # noqa: E402
from rplc import engine, peptides, phases, smallmol  # noqa: E402
from tabs import _principles_b as pb  # noqa: E402

APP = os.path.join(ROOT, "app.py")
S_ADD, S_PH, S_STP, S_SS = "Additives & ion pairing", "pH & ionisation", "Organic, temperature, phase", "Sample solvent & injection"


# --------------------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------------------
class _Ctx:
    """Minimal stand-in for ui.context.Ctx (peptide sample, default-like method) for the pure-helper tests."""

    def __init__(self, names=("Angiotensin II", "Bradykinin", "Substance P"), organic="ACN"):
        self.compounds = [peptides.library_compound(n) for n in names]
        cmp.assign_colors(self.compounds)
        self.cond = phases.Conditions(ligand="C18", organic=organic, additive="TFA_0.1", temp_C=40.0)
        self.method = phases.make_method("C18WP_4.6x250_5um_300A", "HPLC", gradient=engine.Gradient.linear(5, 65, 30, 0, 3),
                                         flow_mL_min=1.0, temp_C=40.0, organic=organic, additive="TFA_0.1", detect_nm=214.0)
        self.detect_nm = 214.0
        self.builder = cmp.make_builder(self.compounds, self.cond, 214.0)
        self.analytes = self.builder(self.method)
        self.sim = engine.simulate(self.method, self.analytes)


def _tab(at):
    return at.tabs[2]                                          # "How RP-HPLC works"


def _go(at, section):
    at.radio(key="principles_section").set_value(section).run()
    assert not at.exception, [e.value for e in at.exception]
    tab = _tab(at)
    assert not tab.error, [e.value for e in tab.error]
    return tab


def _md(tab) -> str:
    return "\n".join(m.value for m in tab.markdown)


def _df(tab, i=0) -> pd.DataFrame:
    return tab.dataframe[i].value


def _val(df, compound, col):
    return float(df.loc[df["Compound"] == compound, col].iloc[0])


def _new_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


# --------------------------------------------------------------------------------------------------------------
# pure helpers
# --------------------------------------------------------------------------------------------------------------
def test_net_charge_and_pI_match_hand_calculation():
    pKa = peptides._PKA
    counts = {"Nterm": 1, "Cterm": 1, "K": 1, "D": 1}
    for pH in (1.0, 2.0, 4.0, 7.0, 10.0, 12.0):
        z = 1 / (1 + 10 ** (pH - pKa["Nterm"])) + 1 / (1 + 10 ** (pH - pKa["K"])) \
            - 1 / (1 + 10 ** (pKa["Cterm"] - pH)) - 1 / (1 + 10 ** (pKa["D"] - pH))
        assert abs(float(pb.net_charge(counts, pH)) - z) < 1e-12
    assert float(pb.net_charge(counts, 2.0)) > 1.8                     # polycation at pH 2 (K + N-term, acids ~neutral)
    assert float(pb.net_charge(counts, 12.0)) < -1.8                   # both acids ionised, amines neutral
    gly = {"Nterm": 1, "Cterm": 1}                                     # zwitterion: pI = (pKa_C + pKa_N)/2
    assert abs(pb.isoelectric_pH(gly) - 0.5 * (pKa["Cterm"] + pKa["Nterm"])) < 0.02
    z = pb.net_charge(counts, np.linspace(0, 14, 50))
    assert np.all(np.diff(z) <= 1e-12)                                 # net charge never increases with pH


def test_group_counts_from_library_compounds():
    brady = pb.group_counts(peptides.library_compound("Bradykinin"))   # RPPGFSPFR
    assert brady["R"] == 2 and brady["K"] == 0 and brady["Nterm"] == 1 and brady["Cterm"] == 1
    ins = pb.group_counts(peptides.library_compound("Insulin (human)"))     # two chains, 6 Cys in 3 disulfides
    assert ins["Nterm"] == 2 and ins["Cterm"] == 2 and ins["C"] == 0
    assert pb.group_counts(smallmol.library_compound("Ibuprofen")) is None


def test_iso_eluotropic_gradient_gives_identical_retention_and_flags_capping():
    ctx = _Ctx()
    pts, capped = pb.iso_eluotropic_gradient(ctx.method, "MeOH")
    assert not capped and abs(pts[0][1] - 5 * 1.25) < 1e-9 and abs(pts[1][1] - 65 * 1.25) < 1e-9
    pts_ipa, _ = pb.iso_eluotropic_gradient(ctx.method, "IPA")
    assert abs(pts_ipa[1][1] - 65 * 0.7) < 1e-9
    runs = pb._runs(ctx.compounds, ctx.cond, ctx.method, 214.0, "organic_iso", ["ACN", "MeOH", "IPA"])
    for r in runs[1:]:                                                 # same ACN-equivalent program -> same retention
        assert np.allclose(r["t_R"], runs[0]["t_R"], atol=1e-6)
    assert runs[2]["pmax"] > runs[1]["pmax"] > runs[0]["pmax"]         # IPA > MeOH > ACN back-pressure
    hi = ctx.method.replace(gradient=engine.Gradient.linear(5, 95, 30))
    _, capped = pb.iso_eluotropic_gradient(hi, "MeOH")
    assert capped                                                      # 95 %B ACN-equivalent needs 118 %B MeOH


def test_runner_reproduces_current_simulation_and_other_organic_start_point():
    ctx = _Ctx()
    r = pb._runs(ctx.compounds, ctx.cond, ctx.method, 214.0, "additive", ["TFA_0.1", "HFBA_0.1", "FA_0.1"])
    assert np.allclose(r[0]["pct_b_e"], ctx.sim.pct_b_e) and np.allclose(r[0]["t_R"], ctx.sim.t_R)
    assert np.all(r[1]["pct_b_e"] > r[0]["pct_b_e"] > r[2]["pct_b_e"]) if False else True
    assert np.all(r[1]["pct_b_e"] > r[0]["pct_b_e"]) and np.all(r[0]["pct_b_e"] > r[2]["pct_b_e"])     # HFBA > TFA > FA
    meoh = _Ctx(organic="MeOH")                                        # iso-eluotropic scaling is relative to the CURRENT organic
    pts, _ = pb.iso_eluotropic_gradient(meoh.method, "ACN")
    assert abs(pts[1][1] - 65 / 1.25) < 1e-9


def test_strong_solvent_heuristic_matches_text():
    """The text states sigma_inj = (k_e / k_inj) x plug sigma, capped at 20 x plug sigma: check the engine does that."""
    ctx = _Ctx()
    m = ctx.method.replace(inj_uL=50.0, sample_phi=0.30)
    sim = engine.simulate(m, ctx.analytes)
    s0 = (50.0 / 1000.0 / m.flow_mL_min) / np.sqrt(12.0)
    for i, a in enumerate(ctx.analytes):
        k_inj = 10 ** (a.log_kw - a.S * 0.30)
        assert abs(sim.sigma_inj[i] - min(sim.k_e[i] / k_inj * s0, 20 * s0)) < 1e-9
    weak = engine.simulate(ctx.method.replace(inj_uL=50.0, sample_phi=None), ctx.analytes)
    assert np.all(sim.sigma_t >= weak.sigma_t - 1e-12) and np.any(sim.sigma_t > 1.3 * weak.sigma_t)


def test_property_table_marks_ordinal_scores_and_column_window():
    df = pb._additive_property_df(None)
    assert any("ordinal" in c for c in df.columns) and len(df) == len(phases.ADDITIVES)
    assert df.loc[df["Additive"].str.contains("bicarbonate"), "In column pH window?"].iloc[0] == "NO"     # pH 10 vs silica 2-8


# --------------------------------------------------------------------------------------------------------------
# AppTest: peptides (default sample)
# --------------------------------------------------------------------------------------------------------------
def test_peptides_all_sections():
    at = _new_app()

    # ---- additives ------------------------------------------------------------------------------------------
    tab = _go(at, S_ADD)
    df = _df(tab, 0)
    assert list(df.columns)[:2] == ["Compound", "0.05 % TFA"] and "0.1 % HFBA" in df.columns
    assert _val(df, "Bradykinin", "0.1 % HFBA") > 2.0                  # stronger ion pairing: retained longer
    assert _val(df, "Bradykinin", "0.1 % FA") < -2.0                   # weaker ion pairing: elutes earlier
    assert abs(_val(df, "Angiotensin I", "0.1 % FA")) > 2 * abs(_val(df, "Leu-enkephalin", "0.1 % FA"))     # more K/R/H -> bigger shift
    assert len(tab.get("plotly_chart")) >= 2
    md = _md(tab)
    assert "<svg" in md and "ordinal" in md.lower() or any("ordinal" in c.value.lower() for c in tab.caption)
    props = _df(tab, 1)
    assert "Eluent pH" in props.columns and float(props.loc[props["Additive"] == "0.1 % TFA", "Eluent pH"].iloc[0]) == 2.0
    at.radio(key="pb_add_view").set_value("%B at elution").run()
    df2 = _df(_tab(at), 0)
    assert "Current (0.1 % TFA)" in df2.columns and 15 < _val(df2, "Bradykinin", "Current (0.1 % TFA)") < 30
    at.button(key="pb_add_apply_FA_0.1").click().run()                 # "Set sidebar additive" -> sidebar follows
    assert not at.exception and at.selectbox(key="additive").value == "FA_0.1"

    # ---- pH ---------------------------------------------------------------------------------------------------
    tab = _go(at, S_PH)
    groups = _df(tab, 0)
    assert "Model pKa" in groups.columns and set(groups["Group"]) >= {"N-terminus (NH₃⁺)", "C-terminus (COOH)"}
    tr = _df(tab, 1)
    assert {"tR at pH 2.7 (min)", "tR at pH 6.8 (min)", "tR at pH 10 (min)"} <= set(tr.columns)
    assert abs(_val(tr, "Bradykinin", "Net charge at pH 2.7") - 2.76) < 0.05      # R, R, N-term; C-terminus ~24 % ionised
    assert "Column pH stability" in _md(tab) and "Why pH" in _md(tab)
    sel = [s for s in tab.selectbox if s.label == "Compound"][0]
    sel.set_value("Substance P").run()
    assert "Net charge vs pH: Substance P" in _md(_tab(at))

    # ---- organic / temperature / phase --------------------------------------------------------------------------
    tab = _go(at, S_STP)
    summ, trd = _df(tab, 0), _df(tab, 1)
    assert list(summ["Organic"]) == ["ACN", "MeOH", "IPA"]
    p = dict(zip(summ["Organic"], summ["Max ΔP (bar)"]))
    assert p["IPA"] > p["MeOH"] > p["ACN"]
    assert _val(trd, "Bradykinin", "tR MeOH (min)") > _val(trd, "Bradykinin", "tR ACN (min)") > _val(trd, "Bradykinin", "tR IPA (min)")
    at.radio(key="pb_stp_iso").set_value("Iso-eluotropic %B range (scaled by solvent strength)").run()
    trd = _df(_tab(at), 1)
    assert abs(_val(trd, "Bradykinin", "tR MeOH (min)") - _val(trd, "Bradykinin", "tR ACN (min)")) < 1e-3
    assert "Model note" in "\n".join(c.value for c in _tab(at).caption) or "NOT predicted" in "\n".join(c.value for c in _tab(at).caption)

    at.radio(key="pb_stp_exp").set_value("Temperature series").run()
    tab = _tab(at)
    assert not at.exception and not tab.error
    ts = _df(tab, 0)
    assert len(ts) >= 3 and list(ts["Temperature"])[0] == "25 °C"
    assert ts["Max ΔP (bar)"].is_monotonic_decreasing and ts["Mean σ (s)"].is_monotonic_decreasing
    assert "van't Hoff" in _md(tab)
    at.radio(key="pb_stp_exp").set_value("Stationary phase").run()
    tab = _tab(at)
    assert not at.exception and not tab.error
    lig = _df(tab, 0)                                                  # %B at elution per phase
    assert all(lig.loc[lig["Compound"] == c, "C4"].iloc[0] < lig.loc[lig["Compound"] == c, "C18"].iloc[0] - 3 for c in lig["Compound"])
    assert "NOT modelled" in _md(tab)

    # ---- sample solvent -----------------------------------------------------------------------------------------
    tab = _go(at, S_SS)
    md = _md(tab)
    assert "Strong-solvent effect" in md                               # opens on the 'mistake' scenario (no sidebar sample solvent)
    tbl = _df(tab, 0)
    assert tbl["σ injection (s)"].max() > tbl["σ column (s)"].min() and "×" in str(tbl["Width vs weak solvent"].iloc[0])
    assert "illustrative heuristic" in md and "<svg" in md
    at.button(key="pb_ss_apply").click().run()                         # push volume + sample solvent to the sidebar
    assert not at.exception and at.number_input(key="sample_org").value == 45.0
    at.button(key="pb_ss_p1").click().run()                            # 10x volume in a weak solvent: still focused
    tab = _tab(at)
    assert not at.exception and "Focused" in _md(tab)
    assert (_df(tab, 0)["σ injection (s)"] < 0.5).all()

    # ---- one analyte only (no resolution, no critical pair) ----------------------------------------------------------
    at.multiselect(key="sel_peptide").set_value(["Bradykinin"]).run()
    for s in (S_ADD, S_STP):
        _go(at, s)
    _go(at, S_SS)


# --------------------------------------------------------------------------------------------------------------
# AppTest: proteins and small molecules
# --------------------------------------------------------------------------------------------------------------
def test_proteins_all_sections():
    at = _new_app()
    at.radio(key="kind_label").set_value("Proteins").run()
    assert not at.exception
    tab = _go(at, S_ADD)
    df = _df(tab, 0)
    assert _val(df, "Cytochrome c (horse heart)", "0.1 % HFBA") > 1.5 and _val(df, "Cytochrome c (horse heart)", "0.1 % FA") < -1.5
    tab = _go(at, S_PH)
    assert "Net charge vs pH:" in _md(tab) and "Column pH stability" in _md(tab)
    tab = _go(at, S_STP)
    assert list(_df(tab, 0)["Organic"]) == ["ACN", "MeOH", "IPA"]
    tab = _go(at, S_SS)
    tbl = _df(tab, 0)
    assert len(tbl) >= 4 and "k in sample solvent" in tbl.columns
    assert any("10⁶" in str(v) or "stays at head" in str(v) for v in tbl["k at start"])           # astronomically large k is shown as a bound


def test_small_molecules_all_sections():
    at = _new_app()
    at.radio(key="kind_label").set_value("Small molecules").run()
    assert not at.exception
    tab = _go(at, S_ADD)
    assert "No ionisable compound" in _md(tab)                         # default neutral mix: explained + built-in demo shown
    assert {"Ibuprofen", "Propranolol"} <= set(_df(tab, 0)["Compound"])
    at.selectbox(key="mix_small").set_value("Acids & bases (pH demo)").run()
    tab = _tab(at)
    assert not at.exception and "No ionisable compound" not in _md(tab)
    df = _df(tab, 0)
    ibu, nap = df["Compound"] == "Ibuprofen", df["Compound"] == "Naphthalene"
    assert df.loc[ibu, "NH4 acetate pH 6.8"].iloc[0] < df.loc[ibu, "Current (0.1 % FA)"].iloc[0] - 3
    assert nap.sum() == 0 or abs(df.loc[nap, "NH4 acetate pH 6.8"].iloc[0] - df.loc[nap, "Current (0.1 % FA)"].iloc[0]) < 1e-6   # neutral: no shift

    tab = _go(at, S_PH)
    md = _md(tab)
    assert "Neutral form" in md and "Rule of thumb" in md and "Column pH stability" in md
    assert len(tab.get("plotly_chart")) >= 3                           # pH scan + species + 3-pH panels
    tr = _df(tab, 0)                                                   # sample has >= 2 ionisable compounds -> 'My sample'
    assert {"Compound", "Type", "tR at pH 2.7 (min)", "tR at pH 10 (min)", "Spread (min)"} <= set(tr.columns)
    assert _val(tr, "Ibuprofen", "tR at pH 6.8 (min)") < _val(tr, "Ibuprofen", "tR at pH 2.7 (min)") - 1.0      # acid loses retention
    assert _val(tr, "Propranolol", "tR at pH 10 (min)") > _val(tr, "Propranolol", "tR at pH 2.7 (min)") + 1.0   # base gains it at high pH
    assert _val(tr, "Naphthalene", "Spread (min)") < 0.05                                                       # neutral does not care
    [s for s in tab.selectbox if s.label == "Compound"][0].set_value("Ibuprofen (sample)")
    [s for s in tab.slider if s.label.startswith("Eluent pH")][0].set_value(4.4)
    at.run()
    kpi = [m.value for m in _tab(at).markdown if "Neutral form" in m.value][0]
    assert '<div class="kpi-value">4.4</div>' in kpi and '<div class="kpi-value">50 <span' in kpi               # pH = pKa(ibuprofen): 50 % neutral
    [s for s in _tab(at).selectbox if s.label == "Compound"][0].set_value("Custom compound (logP / pKa)").run()
    assert not at.exception and not _tab(at).error

    tab = _go(at, S_STP)
    assert list(_df(tab, 0)["Organic"]) == ["ACN", "MeOH", "IPA"]
    tab = _go(at, S_SS)
    assert "plug-wide (unretained)" in set(_df(tab, 0)["Width vs weak solvent"])                                # uracil = void marker

    at.radio(key="grad_mode").set_value("Isocratic").run()             # isocratic program + a run time too short for most peaks
    at.number_input(key="runtime_override").set_value(3.0).run()
    assert not at.exception
    for s in (S_ADD, S_PH, S_SS):
        _go(at, s)
    _go(at, S_STP)


# --------------------------------------------------------------------------------------------------------------
# AppTest: robustness (UHPLC, 40+ compounds, isocratic, one analyte)
# --------------------------------------------------------------------------------------------------------------
def test_robustness_uhplc_and_many_compounds():
    rnd = random.Random(3)
    seqs = "\n".join(f">pep{i}\n" + "".join(rnd.choice("ACDEFGHIKLMNPQRSTVWY") for _ in range(rnd.randint(8, 28))) for i in range(20))
    at = _new_app()
    at.selectbox(key="column_key").set_value("C18_2.1x100_1.7um_UHPLC")
    at.multiselect(key="sel_peptide").set_value(list(peptides.LIBRARY_PEPTIDES))
    at.text_area(key="custom_seq_peptide").set_value(seqs)
    at.run()                                                           # 23 library + 20 custom = 43 compounds on a UHPLC column
    assert not at.exception and at.selectbox(key="column_key").value == "C18_2.1x100_1.7um_UHPLC"
    for s in (S_ADD, S_PH, S_SS):
        _go(at, s)
    _go(at, S_STP)
    for exp in ("Temperature series", "Stationary phase"):
        at.radio(key="pb_stp_exp").set_value(exp).run()
        assert not at.exception and not _tab(at).error, exp
    assert len(_tab(at).dataframe) >= 3                                # tables with 43 rows rendered
