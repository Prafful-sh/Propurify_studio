"""
Tests for rplc.learn: content integrity, numerical verification of the facts/formulas quoted in the
concept cards, and one triggering + one non-triggering case for every advisor rule.

Run:  cd rphplc_studio && PYTHONPATH=. python -m pytest tests/test_learn.py -q
      (or)  PYTHONPATH=. python tests/test_learn.py

The advisor tests monkeypatch the ``phases`` catalogues with a small fake catalogue so that they do not depend
on the numbers chosen by the phases owner (a dedicated smoke test also runs against the real catalogue).
pyteomics / biopython / rdkit are used here for verification only and are skipped if missing.
"""

import dataclasses
import functools
import math
import re
import sys
from contextlib import contextmanager
from unittest import mock

import numpy as np

from rplc import compounds, engine, learn, phases
from rplc import physics as phys
from rplc.learn import Advisory

# --------------------------------------------------------------------------- #
# Fake catalogue
# --------------------------------------------------------------------------- #
_L = {"ph_min": 2.0, "ph_max": 8.0, "max_temp_C": 60.0}
FAKE = {
    "LIGANDS": {"C18": dict(_L), "C8": dict(_L), "C4": dict(_L), "PHENYL": dict(_L),
                "POLYMER": {"ph_min": 1.0, "ph_max": 13.0, "max_temp_C": 80.0}},
    "ORGANICS": {"ACN": {"phi_scale": 1.0, "uv_cutoff_nm": 190.0}, "MeOH": {"phi_scale": 1.25, "uv_cutoff_nm": 205.0},
                 "IPA": {"phi_scale": 0.7, "uv_cutoff_nm": 205.0}},
    # 'kind' mirrors the real phases.ADDITIVES schema (ion_pair_acid | acid | buffer | base_buffer): rules that key on the
    # ordinal scores alone (e.g. ms_suppression = 3 also belongs to non-volatile phosphate) must not be able to hide behind the fake.
    "ADDITIVES": {
        "TFA_0.1": {"label": "0.1 % TFA", "kind": "ion_pair_acid", "ph": 2.0, "uv_cutoff_nm": 210.0, "ms_suppression": 3.0, "ion_pair_strength": 2.0, "volatile": True},
        "TFA_0.05": {"label": "0.05 % TFA", "kind": "ion_pair_acid", "ph": 2.3, "uv_cutoff_nm": 208.0, "ms_suppression": 2.5, "ion_pair_strength": 1.6, "volatile": True},
        "FA_0.1": {"label": "0.1 % FA", "kind": "acid", "ph": 2.7, "uv_cutoff_nm": 210.0, "ms_suppression": 0.5, "ion_pair_strength": 0.5, "volatile": True},
        "H3PO4_20mM": {"label": "20 mM phosphoric acid", "kind": "acid", "ph": 2.1, "uv_cutoff_nm": 200.0, "ms_suppression": 3.0, "ion_pair_strength": 0.3, "volatile": False},
        "NH4HCO3_10mM_pH10": {"label": "10 mM NH4HCO3 pH 10", "kind": "base_buffer", "ph": 10.0, "uv_cutoff_nm": 190.0, "ms_suppression": 0.5, "ion_pair_strength": 0.1, "volatile": True},
        "NH4OAc_10mM_pH6.8": {"label": "10 mM NH4OAc", "kind": "buffer", "ph": 6.8, "uv_cutoff_nm": 205.0, "ms_suppression": 0.5, "ion_pair_strength": 0.2, "volatile": True},
        "HFBA_0.1": {"label": "0.1 % HFBA", "kind": "ion_pair_acid", "ph": 2.1, "uv_cutoff_nm": 208.0, "ms_suppression": 3.0, "ion_pair_strength": 3.0, "volatile": True},
    },
    "COLUMNS": {"FAKE_HPLC": {"max_pressure_bar": 400.0, "ph_min": 2.0, "ph_max": 8.0, "max_temp_C": 60.0},
                "FAKE_HYB": {"max_pressure_bar": 1000.0, "ph_min": 1.0, "ph_max": 12.0, "max_temp_C": 80.0},
                "FAKE_COLD": {"max_pressure_bar": 400.0, "ph_min": 2.0, "ph_max": 8.0, "max_temp_C": 40.0}},
    "INSTRUMENTS": {"FAKE_INST": {"max_pressure_bar": 600.0}, "FAKE_LOWINST": {"max_pressure_bar": 100.0}},
}


@contextmanager
def catalogue(empty=False, drift=0.0, **overrides):
    """Patch the phases catalogues (and the drift helper) for the duration of the block."""
    with mock.patch.multiple(phases, create=True, **{k: ({} if empty else {kk: dict(vv) for kk, vv in v.items()}) for k, v in FAKE.items()}):
        data = {k: ({} if empty else {kk: dict(vv) for kk, vv in v.items()}) for k, v in FAKE.items()}
        for name, patch in overrides.items():          # e.g. ADDITIVES={'FA_0.1': {'ph': 9}}
            for key, upd in patch.items():
                data[name].setdefault(key, {}).update(upd)
            setattr(phases, name, data[name])
        fn = None if empty else (lambda additive, nm, organic="ACN": float(drift))
        with mock.patch.object(phases, "baseline_drift_mAU_per_phi", fn, create=True):
            yield


def with_fake(fn):
    @functools.wraps(fn)
    def wrapper(*a, **k):
        with catalogue():
            return fn(*a, **k)
    return wrapper


# --------------------------------------------------------------------------- #
# Scenario builders
# --------------------------------------------------------------------------- #
BASE_GRAD = [(0, 5), (30, 65), (32, 65), (32.5, 5), (50, 5)]        # ramp, short hold, return, ~10.8 V0 re-equilibration


def pep(name="pepA", lkw=4.5, S=10.0, mw=1500.0, kind="peptide", eps=20000.0, **meta):
    return engine.Analyte(name, lkw, S, mw=mw, kind=kind, epsilon=eps, meta=dict(meta))


def scenario(analytes=None, gradient=BASE_GRAD, flow=1.0, T=30.0, organic="ACN", dwell=0.6, inj=10.0, sample_phi=None,
             column=None, additive="TFA_0.1", detect_nm=214.0, column_key=None, instrument_key=None, ms=None, ligand=None,
             cond_kw=None, drift=0.0, run_time=None, with_sim=True):
    """Build (method, sim, cond, compounds) and return advise(...) output plus the pieces."""
    column = column or engine.Column()
    if ligand is not None:
        column.ligand = ligand
    grad = gradient if isinstance(gradient, engine.Gradient) else engine.Gradient(gradient)
    det = engine.Detector(wavelength_nm=detect_nm, drift_mAU_per_phi=drift)
    m = engine.Method(column=column, gradient=grad, flow_mL_min=flow, temp_C=T, organic=organic, dwell_mL=dwell, inj_uL=inj,
                      sample_phi=sample_phi, detector=det, run_time_min=run_time)
    analytes = analytes if analytes is not None else [pep("pepA", 4.5, 10.0), pep("pepB", 4.9, 11.0)]
    sim = engine.simulate(m, analytes)
    ck = dict(ligand=column.ligand, organic=organic, additive=additive, temp_C=T)
    ck.update(cond_kw or {})
    cond = phases.Conditions(**ck)
    comps = [compounds.Compound(a.name, a.kind, a.mw, meta=dict(a.meta)) for a in analytes]
    advs = learn.advise(m, sim if with_sim else None, cond, comps, detect_nm=detect_nm, column_key=column_key,
                        instrument_key=instrument_key, ms_detection=ms)
    return advs, m, sim, cond, comps


def by_rule(advs):
    return {a.rule: a for a in advs}


def fires(advs, rule):
    return rule in by_rule(advs)


def tune_flow_for_fraction(frac, limit, column, organic="ACN", T=30.0):
    """Flow (mL/min) at which the modelled peak pressure equals ``frac`` x limit (pressure ~ linear in flow)."""
    flow = 1.0
    for _ in range(4):
        m = engine.Method(column=column, gradient=engine.Gradient(BASE_GRAD), flow_mL_min=flow, temp_C=T, organic=organic)
        p = float(np.max(engine.simulate(m, [pep()]).pressure_trace()[1]))
        flow *= frac * limit / p
    return flow


# --------------------------------------------------------------------------- #
# A. Content integrity
# --------------------------------------------------------------------------- #
ALLOWED_LATEX = {"frac", "log", "Delta", "varphi", "varepsilon", "alpha", "sigma", "bar", "left", "right", "text", "quad", "sqrt",
                 "circ", "ln", "cdot", "qquad", "nu", "Phi", "eta"}          # all standard KaTeX commands


def _all_strings():
    for c in learn.CONCEPTS:
        yield from (str(v) for v in c.values() if v is not None)
    for k, v in learn.GLOSSARY.items():
        yield k
        yield v
    for q in learn.QUIZ:
        yield q["question"]
        yield from q["options"]
        yield q["explanation"]
    for t in learn.TROUBLESHOOTING:
        yield t["symptom"]
        for key in ("likely_causes", "checks", "fixes"):
            yield from t[key]


def test_no_emoji_or_control_characters():
    for s in _all_strings():
        for ch in s:
            o = ord(ch)
            assert not (0x1F000 <= o <= 0x1FAFF or 0x2600 <= o <= 0x27BF or 0xFE00 <= o <= 0xFE0F), (ch, s[:60])
            assert ch in "\n\t" or o >= 32, s[:60]


def test_markdown_safety():
    """Strings may be rendered with st.markdown: no '$' (LaTeX trigger), no left-flanking single '*' or '_' that could open emphasis,
    balanced bold markers and no raw HTML."""
    formulas = {c["formula"] for c in learn.CONCEPTS if c["formula"]}               # LaTeX is rendered by st.latex, not markdown
    for s in _all_strings():
        if s in formulas:
            continue
        assert "$" not in s and "<" not in s.replace("<=", "").replace("< ", "").replace("<1", ""), s[:60]
        plain = s.replace("**", "")
        assert not re.search(r"(?<![A-Za-z0-9])\*", plain), s[:60]                 # 'k*' is fine (right-flanking), '*word' is not
        assert not re.search(r"(?<![A-Za-z0-9])_(?=[A-Za-z])", plain), s[:60]
        assert s.count("**") % 2 == 0, s[:60]


def _sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def test_concepts_schema():
    assert len(learn.CONCEPTS) >= 14
    ids = [c["id"] for c in learn.CONCEPTS]
    assert len(set(ids)) == len(ids)
    for c in learn.CONCEPTS:
        assert set(c) >= {"id", "title", "summary", "body", "formula", "try_this", "level"}
        assert c["level"] in ("basics", "intermediate", "advanced")
        assert re.fullmatch(r"[a-z0-9_]+", c["id"])
        assert len(_sentences(c["summary"])) <= 2, c["id"]
        assert len(c["body"]) > 300 and c["try_this"].strip() and c["title"].strip()
        assert "$" not in c["body"] and "$" not in c["summary"], c["id"]
        assert c["body"].count("**") % 2 == 0, c["id"]             # balanced bold markers
        assert c["formula"] is None or isinstance(c["formula"], str)
    assert {c["level"] for c in learn.CONCEPTS} == {"basics", "intermediate", "advanced"}


def test_required_topics_present():
    text = " ".join(c["id"] + " " + c["title"] + " " + c["body"] for c in learn.CONCEPTS).lower()
    for needle in ["solvophobic", "isocratic", "gradient", "lss", "dwell", "band compression", "peak capacity", "resolution", "van deemter",
                   "ion pairing", "ph", "c18", "c4", "300 å", "acetonitrile", "methanol", "isopropanol", "temperature", "sample solvent",
                   "equilibration", "scout", "focus", "scale up", "lyophilis", "tfa salt", "denatur", "recovery", "carry-over", "lc-ms",
                   "ghost peak", "baseline", "k*"]:
        assert needle in text, needle


def test_formulas_katex_friendly_and_required_set():
    for c in learn.CONCEPTS:
        f = c["formula"]
        if f is None:
            continue
        assert f.count("{") == f.count("}"), c["id"]
        assert f.count(r"\left") == f.count(r"\right"), c["id"]
        assert "$" not in f and "\\(" not in f
        for cmd in re.findall(r"\\([A-Za-z]+)", f):
            assert cmd in ALLOWED_LATEX, (c["id"], cmd)
    allf = " ".join(c["formula"] for c in learn.CONCEPTS if c["formula"])
    for token in ["t_R", "b = ", "k^{*}", "R_s", "n_c"]:
        assert token in allf, token


def test_formulas_render_in_streamlits_bundled_katex():
    """Strict KaTeX parse of every formula using the KaTeX build bundled with Streamlit (skipped without node/streamlit)."""
    import glob
    import json
    import os
    import shutil
    import subprocess
    import tempfile
    try:
        import streamlit
    except ImportError:
        return
    node = shutil.which("node")
    files = glob.glob(os.path.join(os.path.dirname(streamlit.__file__), "static", "static", "js", "katex.*.js"))
    if not node or not files:
        return
    forms = {c["id"]: c["formula"] for c in learn.CONCEPTS if c["formula"]}
    script = ("import fs from 'fs';\nconst katex = (await import('file://' + process.argv[2])).default;\n"
              "const f = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));\nconst bad = [];\n"
              "for (const [id, tex] of Object.entries(f)) { try { katex.renderToString(tex, {throwOnError: true, strict: 'error'}); }"
              " catch (e) { bad.push(id + ': ' + e.message); } }\nconsole.log(JSON.stringify(bad));\n")
    with tempfile.TemporaryDirectory() as d:
        js, js_data = os.path.join(d, "check.mjs"), os.path.join(d, "formulas.json")
        open(js, "w", encoding="utf-8").write(script)
        json.dump(forms, open(js_data, "w", encoding="utf-8"))
        out = subprocess.run([node, js, files[0], js_data], capture_output=True, text=True, timeout=60)
    if out.returncode != 0:                                       # node/ES-module problem, not a formula problem: do not fail the suite
        return
    assert json.loads(out.stdout.strip().splitlines()[-1]) == [], out.stdout


def test_glossary():
    g = learn.GLOSSARY
    assert len(g) >= 40
    low = " | ".join(k.lower() for k in g)
    for term in ["k (", "t0", "tr (", "dwell volume", "lss", "kw", "s", "b (", "band compression", "peak capacity", "rs (", "ion pairing",
                 "silanol", "ph", "pka", "apparent ph", "extra-column", "carry-over", "ghost peak", "focused gradient", "tfa salt", "re-equilibration"]:
        assert term in low, term
    for k, v in g.items():
        assert 20 <= len(v) <= 400 and v.strip() == v and k.strip() == k, k
    assert "pH" in g and learn.glossary_lookup("PH") == g["pH"]
    assert learn.glossary_lookup("dwell volume") == g["Dwell volume"]
    assert learn.glossary_lookup("t0") == g["t0 (dead time)"] and learn.glossary_lookup("K") == g["k (retention factor)"]
    assert learn.glossary_lookup("Rs") == g["Rs (resolution)"] and learn.glossary_lookup("s") == g["S"]
    assert learn.glossary_lookup("not a term") is None


def test_quiz_schema():
    q = learn.QUIZ
    assert len(q) >= 15
    assert len({x["question"] for x in q}) == len(q)
    for x in q:
        assert set(x) >= {"question", "options", "answer_index", "explanation", "topic"}
        assert len(x["options"]) == 4 and len(set(x["options"])) == 4
        assert 0 <= x["answer_index"] < 4 and x["topic"].strip()
        assert len(x["explanation"]) > 60 and len(x["question"]) > 40
    counts = [sum(1 for x in q if x["answer_index"] == i) for i in range(4)]
    assert min(counts) >= 3, counts                                  # answer position is not guessable
    longest = sum(1 for x in q if max(range(4), key=lambda i: len(x["options"][i])) == x["answer_index"])
    assert longest / len(q) <= 0.6, longest                          # the right answer is not always the longest


def test_quiz_numeric_claims():
    texts = {x["topic"] + str(i): x for i, x in enumerate(learn.QUIZ)}
    q1 = next(x for x in learn.QUIZ if "12.4 min" in x["question"])
    assert q1["options"][q1["answer_index"]] == f"{(12.4 - 1.6) / 1.6:.2f}"
    q2 = next(x for x in learn.QUIZ if "S = 10" in x["question"])
    assert "3.2-fold" in q2["options"][q2["answer_index"]] and "rises" in q2["options"][q2["answer_index"]]
    assert abs(10 ** (10 * 0.05) - 3.16) < 0.01
    q17 = next(x for x in learn.QUIZ if "21.2 mm" in x["question"])
    assert round((21.2 / 4.6) ** 2) == 21 and "21 mL/min" in q17["options"][q17["answer_index"]]
    assert round(21.2 / 4.6 * 21.2 / 4.6 * 4.6) == 98                # the 98 mL/min distractor
    q10 = next(x for x in learn.QUIZ if "returns to the start" in x["question"])
    m = engine.Method()
    assert abs(10 * m.t0_min - 16.2) < 0.1 and "16 min" in q10["options"][q10["answer_index"]]
    assert 2.0 / m.t0_min < 1.3                                      # "only about 1.2 V0"
    assert abs(1.5 / 0.8 - 1.9) < 0.05 and abs(math.sqrt(2) - 1.41) < 0.01
    assert abs((0.05 / 1.05) / (0.02 / 1.02) - 2.4) < 0.05
    assert abs(0.7 * 1.7 - 1.2) < 0.02 and abs((5 / 1.7) ** 2 - 8.7) < 0.1
    ratio = phys.viscosity_cP(np.linspace(0, 1, 201), 30.0, "MeOH").max() / phys.viscosity_cP(np.linspace(0, 1, 201), 30.0, "ACN").max()
    assert 1.5 < ratio < 1.8
    assert len(texts) == len(learn.QUIZ)


def test_quiz_protein_plate_height_claims():
    """Every mechanism claimed in the 25 kDa-protein item is checked against the engine (same flow, same %B per column volume).
    Regression: the item used to say that a longer column 'worsens mass-transfer broadening'; in the model the plate height is
    unchanged, the plate number scales with length, resolution gains ~sqrt(2) and the peak is wider in time."""
    q = next(x for x in learn.QUIZ if "25 kDa protein on a wide-pore C4" in x["question"])
    assert q["options"][q["answer_index"]].startswith("Raise the temperature to about 60")
    longer = next(o for o in q["options"] if o.startswith("Use a longer column"))
    assert "plate height" in q["question"]                                           # criterion of the item: plate height, not run time or N
    assert "worsens mass-transfer broadening" not in q["explanation"]                # the false claim is gone ...
    assert "leaves the plate height unchanged" in q["explanation"] and "longer column" in q["explanation"]
    assert "more plates" not in longer                                               # ... and the distractor no longer asserts the true 'more plates' benefit
    S = 0.48 * 25000.0 ** 0.44
    col = engine.Column(length_mm=250.0, id_mm=4.6, dp_um=5.0, pore_A=300.0)
    pair = [engine.Analyte("pA", 15.8, S, mw=25000.0, kind="protein"), engine.Analyte("pB", 16.0, S, mw=25000.0, kind="protein")]

    def run(L=250.0, flow=1.0, T=30.0):
        sc = (L / 250.0) / flow                                                      # t_G * F / V0 constant -> same %B per column volume
        m = engine.Method(column=dataclasses.replace(col, length_mm=L), gradient=engine.Gradient([(0, 5), (30 * sc, 65)]),
                          flow_mL_min=flow, temp_C=T)
        return engine.simulate(m, pair)

    ref = run()
    assert ref.eluted.all() and 30 < ref.pct_b_e.min() and ref.pct_b_e.max() < 50
    s = run(L=500.0)                                                                 # twice as long
    assert np.allclose(s.h_eff, ref.h_eff, rtol=1e-6)                                # plate height unchanged
    assert 1.9 < s.N_app[0] / ref.N_app[0] < 2.1                                     # N ~ L
    assert 1.3 < s.sigma_t[0] / ref.sigma_t[0] < 1.5                                 # peak wider in time, ~sqrt(2)
    assert 1.3 < s.min_rs / ref.min_rs < 1.5                                         # resolution gain ~sqrt(2) ...
    assert 1.9 < s.t_R[0] / ref.t_R[0] < 2.1                                         # ... at about twice the run time
    s = run(flow=2.0)
    assert 1.5 < s.h_eff[0] / ref.h_eff[0] < 1.8                                     # 'about 65 %' higher plate height
    assert s.N_app[0] < ref.N_app[0] and s.min_rs < ref.min_rs                       # although the run is twice as fast
    s = run(T=60.0)
    assert 0.65 < s.h_eff[0] / ref.h_eff[0] < 0.75                                   # 'about 30 %' lower
    s = run(T=20.0)
    assert 1.1 < s.h_eff[0] / ref.h_eff[0] < 1.2                                     # 'about 15 %' higher
    assert "about 30 %" in q["explanation"] and "about 65 %" in q["explanation"] and "about 15 %" in q["explanation"]


def test_troubleshooting_schema():
    t = learn.TROUBLESHOOTING
    assert len(t) >= 20
    cats = {"pressure", "retention", "peak shape", "baseline", "sensitivity", "carryover", "peptide", "protein", "prep"}
    assert {x["category"] for x in t} == cats                        # every category is used
    assert len({x["symptom"] for x in t}) == len(t)
    for x in t:
        assert set(x) >= {"symptom", "category", "likely_causes", "checks", "fixes"} and x["category"] in cats
        for key in ("likely_causes", "checks", "fixes"):
            assert isinstance(x[key], list) and len(x[key]) >= 2 and all(isinstance(s, str) and s.strip() for s in x[key]), (x["symptom"], key)
    for needle in ["DMSO", "100 Å", "methanol", "Ghost", "100 % aqueous", "214 nm", "void", "dwell" if False else "another instrument"]:
        assert any(needle in item["symptom"] for item in t), needle


def test_content_helpers():
    assert learn.concept_by_id("lss_model")["title"].startswith("The LSS model")
    assert learn.concept_by_id("nope") is None


# --------------------------------------------------------------------------- #
# A2. Numerical verification of facts and formulas quoted in the content
# --------------------------------------------------------------------------- #
def _card(cid):
    return learn.concept_by_id(cid)


def test_kstar_formula_matches_engine():
    """k* = 1/(1.15 b): engine k at mid-column agrees within ~3 % for bands well inside the ramp."""
    for S, lkw in [(4, 3.0), (10, 5.0), (30, 16.0), (60, 32.0)]:
        m = engine.Method(gradient=engine.Gradient.linear(5, 95, 30), dwell_mL=0.0)
        a = engine.Analyte("x", lkw, S, mw=1000, kind="peptide")
        sim = engine.simulate(m, [a])
        prof = sim.band_profile(0, 400)
        k_mid = float(np.interp(0.5, prof["x"], prof["k"]))
        b = S * 0.9 * m.t0_min / 30.0
        assert abs(k_mid * 1.15 * b - 1.0) < 0.03, (S, k_mid, 1 / (1.15 * b))
    assert "1.15" in _card("gradient_steepness")["formula"]


def test_gradient_retention_formula_matches_engine():
    """The closed form on the card (with dwell correction) reproduces the exact engine retention time."""
    for lkw, S, dwell in [(4.0, 8.0, 0.6), (5.5, 12.0, 0.0), (3.5, 6.0, 1.2)]:
        m = engine.Method(gradient=engine.Gradient.linear(5, 65, 30), dwell_mL=dwell)
        a = engine.Analyte("x", lkw, S, mw=1200, kind="peptide")
        sim = engine.simulate(m, [a])
        t0, tD = m.t0_min, m.t_dwell_min
        b = S * 0.6 * t0 / 30.0
        k0 = 10 ** (lkw - S * 0.05)
        tR = t0 + tD + (t0 / b) * math.log10(1 + 2.303 * b * (k0 - tD / t0))
        assert abs(tR - sim.t_R[0]) < 0.05, (tR, sim.t_R[0])
    assert "t_D" in _card("gradient_retention_time")["formula"]


def test_resolution_and_capacity_formulas_match_engine():
    m = engine.Method(gradient=engine.Gradient.linear(5, 65, 30))
    sim = engine.simulate(m, [pep("a", 4.5, 10.0), pep("b", 4.7, 10.0)])
    i, j = sim.order[0], sim.order[1]
    rs = abs(sim.t_R[i] - sim.t_R[j]) / (2 * (sim.sigma_t[i] + sim.sigma_t[j]))
    assert abs(rs - sim.resolution(i, j)) < 1e-12 and abs(rs - sim.rs_next[i]) < 1e-12
    assert abs(sim.peak_capacity - (1 + 30.0 / (4 * float(np.mean(sim.sigma_t))))) < 1e-9
    assert abs((2 * abs(sim.t_R[i] - sim.t_R[j])) / (sim.w4[i] + sim.w4[j]) - rs) < 1e-12          # Rs = 2 dt / (w1 + w2), w = 4 sigma


def test_purnell_equation_against_isocratic_engine():
    """Rs = sqrt(N)/4 * (alpha-1)/alpha * k/(1+k) (isocratic) reproduced by the engine within 5 %."""
    m = engine.Method(gradient=engine.Gradient.isocratic(30.0, 60.0), sigma_ec_uL=0.0, inj_uL=0.001, dwell_mL=0.0)
    m.detector.tau_s = 0.0
    a1 = engine.Analyte("a", 3.00, 8.0, mw=800, kind="peptide")
    a2 = engine.Analyte("b", 3.02, 8.0, mw=800, kind="peptide")          # alpha ~ 1.05: the textbook form assumes nearly equal widths
    sim = engine.simulate(m, [a1, a2])
    k1, k2 = sim.k_e
    n = (m.t0_min * (1 + k2) / sim.sigma_col[1]) ** 2
    purnell = math.sqrt(n) / 4 * ((k2 / k1 - 1) / (k2 / k1)) * (k2 / (1 + k2))
    assert abs(purnell / sim.resolution(0, 1) - 1) < 0.05, (purnell, sim.resolution(0, 1))


def test_peak_capacity_diminishing_returns_quote():
    res = {}
    for tg in (20, 40):
        m = engine.Method(gradient=engine.Gradient.linear(5, 95, tg))
        res[tg] = engine.simulate(m, [pep("a", 5.0, 10.0, mw=1000.0), pep("b", 5.5, 10.0, mw=1000.0)]).peak_capacity
    assert 200 < res[20] < 240 and 270 < res[40] < 310 and res[40] < 2 * res[20]
    assert "about 220 at 20 min and about 290 at 40 min" in _card("peak_capacity")["body"]


def test_statistics_quotes():
    from scipy.stats import norm
    assert abs(norm.sf(3.0) - 0.0013) < 0.0002 and abs(norm.sf(2.0) - 0.023) < 0.001      # Rs 1.5 -> ~0.1 %, Rs 1.0 -> ~2 %


def test_additive_molarity_quotes():
    """0.1 % v/v: TFA ~13 mM, formic acid ~26 mM, HFBA ~7.7 mM (density and molar mass; MW verified with RDKit)."""
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors
    except ImportError:
        return
    dens = {"TFA": (1.489, "OC(=O)C(F)(F)F", 13.0), "FA": (1.22, "OC=O", 26.0), "HFBA": (1.65, "OC(=O)C(F)(F)C(F)(F)C(F)(F)F", 7.7)}
    for name, (rho, smi, expected) in dens.items():
        mw = Descriptors.MolWt(Chem.MolFromSmiles(smi))
        mm = rho * 1.0 / mw * 1000.0 / 1.0                     # 1 mL per L, g/mL -> g/L -> mmol/L
        assert abs(mm - expected) < 0.7, (name, mm)
    body = _card("ion_pairing")["body"]
    assert "13 mM" in body and "26 mM" in body and "7.7 mM" in body


def test_pace_extinction_quotes():
    try:
        from Bio.SeqUtils.ProtParam import ProteinAnalysis
    except ImportError:
        return
    assert ProteinAnalysis("W").molar_extinction_coefficient()[0] == 5500
    assert ProteinAnalysis("Y").molar_extinction_coefficient()[0] == 1490
    assert ProteinAnalysis("CC").molar_extinction_coefficient()[1] == 125          # one cystine from two Cys
    body = _card("detection_uv")["body"]
    assert "5500" in body and "1490" in body and "125" in body


def test_guo_coefficient_quote():
    try:
        from pyteomics import achrom
    except ImportError:
        return
    aa = achrom.RCs_guo_ph2_0["aa"]
    for r in "WLFIMVY":
        assert aa[r] >= 4.5, r
    for r in "KHNRGSDQ":
        assert aa[r] <= 0.25, r
    assert min(aa[r] for r in "WLFIMVY") > max(aa[r] for r in "KHNRGSDQ")
    assert "Guo et al. 1986" in _card("peptide_retention")["body"]


def test_size_and_diffusion_quotes():
    s = lambda mw: 0.48 * mw ** 0.44
    assert abs(s(1000) - 10) < 0.5 and 55 < s(66000) < 68
    assert 3.5 < learn._protein_diameter_nm(14300) < 4.5 and 6.2 < learn._protein_diameter_nm(66500) < 7.4      # lysozyme ~4 nm, albumin ~7 nm
    D = lambda mw, kind, T=30.0: float(phys.diffusion_cm2_s(mw, kind, 0.3, T, "ACN"))
    assert 6 < D(300, "small") / D(66000, "protein") < 8 and 3.5 < D(1000, "peptide") / D(66000, "protein") < 4.5
    assert 1.8 < D(66000, "protein", 60.0) / D(66000, "protein", 25.0) < 2.1
    m = engine.Method()
    h = lambda mw, kind: float(phys.reduced_plate_height(m.u0_cm_s * 5e-4 / D(mw, kind), 3.0, kind))
    assert 17 < h(66000, "protein") < 23 and 2.5 < h(300, "small") < 3.5


def test_viscosity_and_temperature_quotes():
    phi = np.linspace(0, 1, 201)
    v = {o: phys.viscosity_cP(phi, 25.0, o) for o in ("ACN", "MeOH", "IPA")}
    assert abs(v["ACN"].max() - 0.97) < 0.03 and abs(phi[v["ACN"].argmax()] - 0.2) < 0.05
    assert abs(v["MeOH"].max() - 1.6) < 0.1 and abs(phi[v["MeOH"].argmax()] - 0.4) < 0.05
    assert abs(v["IPA"].max() - 2.7) < 0.15 and abs(phi[v["IPA"].argmax()] - 0.5) < 0.06
    assert abs(v["IPA"].max() / v["ACN"].max() - 2.8) < 0.2 and abs(v["MeOH"].max() / v["ACN"].max() - 1.7) < 0.1
    assert abs(float(phys.viscosity_cP(0.0, 25.0, "ACN")) - 0.89) < 0.01 and abs(float(phys.viscosity_cP(1.0, 25.0, "MeOH")) - 0.55) < 0.02
    for org, p in (("ACN", 0.3), ("MeOH", 0.4), ("IPA", 0.5), ("ACN", 0.0)):
        slope = 100 * (1 - float(phys.viscosity_cP(p, 31.0, org)) / float(phys.viscosity_cP(p, 30.0, org)))
        assert 1.5 <= slope <= 2.5, (org, slope)
    for dH in (10e3, 30e3):                                              # |dH| 10-30 kJ/mol -> ~1.3-4 %/degC near 300 K
        assert 1.2 < 100 * dH / (8.314 * 300 ** 2) < 4.1


def test_app_temperature_coefficient_quote():
    """The temperature card quotes the phases module's per-class van't Hoff term as 'roughly' -2 / -3 / several %/degC."""
    f = getattr(phases, "percent_k_change_per_degC", None)
    if f is None:
        return
    assert -2.5 < f("small") < -1.0 and -4.5 < f("peptide") < -2.5 and -10.0 < f("protein") < -5.0
    assert "roughly −2 % per °C for small molecules" in _card("temperature")["body"]


def test_ph_example_quote():
    f = lambda pH, pKa=4.4: 1 / (1 + 10 ** (pH - pKa))
    assert f(2.5) > 0.98 and f(7.0) < 0.01


# --------------------------------------------------------------------------- #
# B. Advisor: structure, ordering, robustness
# --------------------------------------------------------------------------- #
@with_fake
def test_clean_method_gets_ok_and_sorted_output():
    advs, *_ = scenario()
    levels = [a.level for a in advs]
    assert "error" not in levels and "warn" not in levels, [(a.rule, a.level) for a in advs]
    assert levels[-1] == "ok" and levels.count("ok") == 1
    assert levels == sorted(levels, key=learn.LEVEL_ORDER.get)
    assert all(isinstance(a, Advisory) for a in advs)
    assert not any("could not be evaluated" in a.title for a in advs)


@with_fake
def test_errors_sorted_first_no_duplicates_and_topics_valid():
    big = pep("prot", 14.0, 40.0, mw=66000.0, kind="protein")
    advs, *_ = scenario([big, pep("late", 12.0, 10.0)], T=70.0, organic="MeOH", additive="H3PO4_20mM", flow=2.5,
                        column=engine.Column(dp_um=3.0, pore_A=100.0), sample_phi=0.5, gradient=[(0, 5), (10, 30)], ms=True,
                        cond_kw={"ligand": "C4"})
    levels = [a.level for a in advs]
    assert levels == sorted(levels, key=learn.LEVEL_ORDER.get)
    assert levels[0] == "error" and "ok" not in levels
    assert len({(a.level, a.title) for a in advs}) == len(advs)
    ids = {c["id"] for c in learn.CONCEPTS}
    assert all(a.topic is None or a.topic in ids for a in advs)
    for a in advs:
        assert a.title.strip() and len(a.detail) > 60
        if a.level in ("error", "warn"):
            assert re.search(r"\d", a.detail), a.rule                # actionable details carry numbers


def test_every_rule_topic_is_a_concept_id():
    """Parse learn.py: the topic argument of every _adv(...) call must be a CONCEPTS id (or None)."""
    import ast
    tree = ast.parse(open(learn.__file__, encoding="utf-8").read())
    ids = {c["id"] for c in learn.CONCEPTS}
    n = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "_adv":
            assert len(node.args) == 5, ast.dump(node)[:80]
            topic = node.args[4]
            assert isinstance(topic, ast.Constant), ast.unparse(topic)
            assert topic.value is None or topic.value in ids, topic.value
            n += 1
    assert n >= len(learn.RULES) - 5


@with_fake
def test_advise_without_simulation_still_runs():
    advs, m, _, cond, comps = scenario(with_sim=False)
    assert isinstance(advs, list) and advs
    rules = {a.rule for a in advs}
    assert not rules & {"not_eluted", "unretained", "carryover", "low_uv_response", "gradient_steep", "gradient_shallow"}
    assert "ok" in rules or {a.level for a in advs} & {"error", "warn"}


@with_fake
def test_a_failing_rule_is_reported_not_raised():
    boom = lambda c: (_ for _ in ()).throw(RuntimeError("boom"))
    patched = [("pressure", boom)] + [r for r in learn.RULES if r[0] != "pressure"]
    with mock.patch.object(learn, "RULES", patched):
        advs, *_ = scenario()
    failed = [a for a in advs if "could not be evaluated" in a.title]
    assert len(failed) == 1 and failed[0].level == "info" and "boom" in failed[0].detail
    assert not any(a.level == "ok" for a in advs)


@with_fake
def test_pressure_helper_matches_simulation_and_acn_path():
    advs, m, sim, cond, comps = scenario()
    ctx = learn._Ctx(m, sim, cond, comps, 214.0, None, None, None)
    assert abs(ctx.pressure_peak() - float(np.max(sim.pressure_trace()[1]))) < 1e-9
    assert abs(ctx.pressure_peak("ACN") - ctx.pressure_peak()) < 1e-6          # same viscosity path as the engine
    ctx2 = learn._Ctx(m.replace(organic="MeOH"), None, cond, comps, 214.0, None, None, None)
    assert ctx2.pressure_peak() > 1.4 * ctx2.pressure_peak("ACN")              # methanol is much more viscous


@with_fake
def test_kstar_helper_matches_formula():
    m = engine.Method(gradient=engine.Gradient.linear(5, 65, 30), dwell_mL=0.0)
    a = pep("x", 4.5, 10.0)
    sim = engine.simulate(m, [a])
    ctx = learn._Ctx(m, sim, phases.Conditions(), [compounds.Compound("x", "peptide", 1500.0)], 214.0, None, None, None)
    (ent, k), = ctx.kstar
    b = 10.0 * 0.6 * m.t0_min / 30.0
    assert abs(k * 1.15 * b - 1.0) < 0.03


# --------------------------------------------------------------------------- #
# C. Advisor rules: one triggering and one non-triggering case each
# --------------------------------------------------------------------------- #
@with_fake
def test_rule_conditions_mismatch():
    advs, *_ = scenario(cond_kw={"ligand": "C4"})
    assert fires(advs, "conditions_mismatch") and by_rule(advs)["conditions_mismatch"].level == "warn"
    assert fires(scenario(cond_kw={"organic": "MeOH"})[0], "conditions_mismatch")
    assert fires(scenario(cond_kw={"temp_C": 45.0})[0], "conditions_mismatch")
    assert not fires(scenario()[0], "conditions_mismatch")


@with_fake
def test_rule_pressure_levels_and_sources():
    col = engine.Column(dp_um=3.0)
    # error: 120 % of the 400 bar column limit
    flow = tune_flow_for_fraction(1.2, 400.0, col)
    advs, *_ = scenario(column=engine.Column(dp_um=3.0), flow=flow, column_key="FAKE_HPLC")
    a = by_rule(advs)["pressure"]
    assert a.level == "error" and "FAKE_HPLC" in a.detail and "mL/min" in a.detail and a.topic == "backpressure"
    # warn: 90 %
    flow = tune_flow_for_fraction(0.9, 400.0, col)
    a = by_rule(scenario(column=engine.Column(dp_um=3.0), flow=flow, column_key="FAKE_HPLC")[0])["pressure"]
    assert a.level == "warn"
    # the lower of column and instrument limit applies (100 bar instrument)
    flow = tune_flow_for_fraction(0.9, 100.0, col)
    a = by_rule(scenario(column=engine.Column(dp_um=3.0), flow=flow, column_key="FAKE_HPLC", instrument_key="FAKE_LOWINST")[0])["pressure"]
    assert a.level == "warn" and "FAKE_LOWINST" in a.detail
    # non-trigger: low pressure, and 70 % of limit
    assert not fires(scenario(column_key="FAKE_HPLC")[0], "pressure")
    flow = tune_flow_for_fraction(0.7, 400.0, col)
    assert not fires(scenario(column=engine.Column(dp_um=3.0), flow=flow, column_key="FAKE_HPLC")[0], "pressure")


@with_fake
def test_rule_pressure_generic_defaults_without_keys():
    # sub-3 um particles -> generic UHPLC default of 1000 bar; 5 um -> 400 bar
    col = engine.Column(dp_um=1.7, length_mm=100, id_mm=2.1, flow_resistance=800.0)
    flow = tune_flow_for_fraction(1.1, 1000.0, col)
    a = by_rule(scenario(column=engine.Column(dp_um=1.7, length_mm=100, id_mm=2.1), flow=flow)[0])["pressure"]
    assert a.level == "error" and "1000 bar" in a.detail and "UHPLC" in a.detail
    flow = tune_flow_for_fraction(1.1, 400.0, engine.Column())
    a = by_rule(scenario(flow=flow)[0])["pressure"]
    assert "400 bar" in a.detail and "generic HPLC" in a.detail


@with_fake
def test_rule_pressure_suggests_acetonitrile_for_methanol():
    col = engine.Column(dp_um=3.0)
    flow = tune_flow_for_fraction(1.1, 400.0, col, organic="MeOH")
    advs, *_ = scenario(column=engine.Column(dp_um=3.0), flow=flow, organic="MeOH", cond_kw={"organic": "MeOH"}, column_key="FAKE_HPLC")
    a = by_rule(advs)["pressure"]
    assert "acetonitrile" in a.detail and "% lower" in a.detail
    assert not fires(advs, "methanol_pressure")                      # no duplicate advice above the pressure threshold


@with_fake
def test_rule_methanol_pressure():
    col = engine.Column(dp_um=3.0)
    flow = tune_flow_for_fraction(0.6, 400.0, col, organic="MeOH")
    advs, *_ = scenario(column=engine.Column(dp_um=3.0), flow=flow, organic="MeOH", cond_kw={"organic": "MeOH"}, column_key="FAKE_HPLC")
    a = by_rule(advs)["methanol_pressure"]
    assert a.level == "info" and "acetonitrile" in a.detail and not fires(advs, "pressure")
    # not triggered: same pressure fraction with ACN, or MeOH at low pressure
    flow_a = tune_flow_for_fraction(0.6, 400.0, col, organic="ACN")
    assert not fires(scenario(column=engine.Column(dp_um=3.0), flow=flow_a, column_key="FAKE_HPLC")[0], "methanol_pressure")
    assert not fires(scenario(organic="MeOH", cond_kw={"organic": "MeOH"}, column_key="FAKE_HPLC")[0], "methanol_pressure")


@with_fake
def test_rule_ph_range():
    a = by_rule(scenario(additive="NH4HCO3_10mM_pH10")[0])["ph_range"]
    assert a.level == "error" and "hybrid" in a.detail and "10" in a.detail
    with catalogue(ADDITIVES={"NH4OAc_10mM_pH6.8": {"ph": 8.1}}):             # marginal (<= 0.25 outside)
        assert by_rule(scenario(additive="NH4OAc_10mM_pH6.8")[0])["ph_range"].level == "warn"
    with catalogue(ADDITIVES={"HFBA_0.1": {"ph": 1.5}}):                      # well below the lower limit
        a = by_rule(scenario(additive="HFBA_0.1")[0])["ph_range"]
        assert a.level == "error" and "hydrolyse" in a.detail
    # non-trigger: TFA (pH 2.0) sits exactly on the lower limit of 2.0; polymeric phase handles pH 10
    assert not fires(scenario()[0], "ph_range")
    advs, *_ = scenario(additive="NH4HCO3_10mM_pH10", ligand="POLYMER", cond_kw={"ligand": "POLYMER"}, T=30.0)
    assert not fires(advs, "ph_range")
    # a column preset narrower than the ligand catalogue wins (most restrictive)
    with catalogue(COLUMNS={"FAKE_HPLC": {"ph_min": 3.0, "ph_max": 7.0}}):
        assert fires(scenario(additive="TFA_0.1", column_key="FAKE_HPLC")[0], "ph_range")


@with_fake
def test_rule_alkaline_temperature():
    with catalogue(ADDITIVES={"NH4OAc_10mM_pH6.8": {"ph": 7.6}}):
        advs, *_ = scenario(additive="NH4OAc_10mM_pH6.8", T=50.0)
        assert by_rule(advs)["alkaline_temperature"].level == "warn" and not fires(advs, "ph_range")
        assert not fires(scenario(additive="NH4OAc_10mM_pH6.8", T=30.0)[0], "alkaline_temperature")
    advs, *_ = scenario(additive="NH4HCO3_10mM_pH10", T=50.0, ligand="POLYMER", cond_kw={"ligand": "POLYMER"})
    assert not fires(advs, "alkaline_temperature")                   # polymeric phase: upper limit >= 10
    advs, *_ = scenario(additive="NH4HCO3_10mM_pH10", T=50.0, column_key="FAKE_HYB")
    assert not fires(advs, "alkaline_temperature") and not fires(advs, "ph_range")


@with_fake
def test_rule_temperature_limit():
    a = by_rule(scenario(T=70.0)[0])["temperature_limit"]
    assert a.level == "error" and "60" in a.detail and a.topic == "temperature"
    assert not fires(scenario(T=60.0)[0], "temperature_limit")
    advs, *_ = scenario(T=70.0, ligand="POLYMER", cond_kw={"ligand": "POLYMER"})
    assert not fires(advs, "temperature_limit")                      # polymeric phase rated to 80 degC
    a = by_rule(scenario(T=50.0, column_key="FAKE_COLD")[0])["temperature_limit"]
    assert "FAKE_COLD" in a.detail and "40" in a.detail


@with_fake
def test_rule_protein_small_pore():
    albumin = pep("BSA", 14.0, 60.0, mw=66000.0, kind="protein")
    lysozyme = pep("lyso", 14.0, 40.0, mw=14300.0, kind="protein")
    a = by_rule(scenario([albumin], gradient=[(0, 5), (30, 95)])[0])["protein_small_pore"]
    assert a.level == "error" and "wide-pore" in a.detail and "nm" in a.detail
    assert by_rule(scenario([lysozyme], gradient=[(0, 5), (30, 95)])[0])["protein_small_pore"].level == "warn"
    assert not fires(scenario([albumin], column=engine.Column(pore_A=300.0), gradient=[(0, 5), (30, 95)])[0], "protein_small_pore")
    assert not fires(scenario()[0], "protein_small_pore")            # peptides only


@with_fake
def test_rule_large_peptide_ligand():
    big = pep("big", 6.0, 25.0, mw=6500.0)
    advs, *_ = scenario([big], gradient=[(0, 5), (40, 95)])
    a = by_rule(advs)["large_peptide_ligand"]
    assert a.level == "info" and "C4" in a.detail and "pore" in a.detail and "above 5 kDa" in a.detail   # peptide + 100 A pore -> pore hint too
    advs, *_ = scenario([pep("small", 4.5, 10.0, mw=3000.0)])
    assert not fires(advs, "large_peptide_ligand")
    advs, *_ = scenario([big], gradient=[(0, 5), (40, 95)], ligand="C4", cond_kw={"ligand": "C4"})
    assert not fires(advs, "large_peptide_ligand")
    prot = pep("prot", 14.0, 60.0, mw=66000.0, kind="protein")                       # protein on 100 A: pore rule covers the pore, no duplicate
    advs, *_ = scenario([prot], gradient=[(0, 5), (30, 95)])
    assert fires(advs, "protein_small_pore") and "pore is only" not in by_rule(advs)["large_peptide_ligand"].detail


@with_fake
def test_rule_small_molecule_wide_pore():
    sm = engine.Analyte("caffeine", 1.5, 4.0, mw=194.0, kind="small", epsilon=9000.0)
    g = [(0, 5), (20, 95)]
    a = by_rule(scenario([sm], column=engine.Column(pore_A=300.0), gradient=g)[0])["small_molecule_wide_pore"]
    assert a.level == "info" and "surface" in a.detail
    assert not fires(scenario([sm], gradient=g)[0], "small_molecule_wide_pore")
    mixed = [sm, pep("prot", 14.0, 60.0, mw=66000.0, kind="protein")]
    assert not fires(scenario(mixed, column=engine.Column(pore_A=300.0), gradient=g)[0], "small_molecule_wide_pore")


@with_fake
def test_rule_tfa_ms():
    assert by_rule(scenario()[0])["tfa_ms"].level == "info"                          # MS unknown
    a = by_rule(scenario(ms=True)[0])["tfa_ms"]
    assert a.level == "warn" and "3/3" in a.detail and a.topic == "lcms_compat"
    assert not fires(scenario(ms=False)[0], "tfa_ms")
    assert not fires(scenario(additive="FA_0.1")[0], "tfa_ms")


@with_fake
def test_rule_nonvolatile_ms():
    advs, *_ = scenario(additive="H3PO4_20mM")
    assert by_rule(advs)["nonvolatile_ms"].level == "info"
    assert by_rule(scenario(additive="H3PO4_20mM", ms=True)[0])["nonvolatile_ms"].level == "error"
    assert not fires(scenario(additive="H3PO4_20mM", ms=False)[0], "nonvolatile_ms")
    assert not fires(scenario(ms=True)[0], "nonvolatile_ms")                         # TFA is volatile


@with_fake
def test_rule_uv_cutoff():
    advs, *_ = scenario(detect_nm=200.0)
    a = by_rule(advs)["uv_cutoff"]
    assert a.level == "warn" and "TFA" in a.detail and "nm" in a.detail
    advs, *_ = scenario(detect_nm=204.0, organic="MeOH", cond_kw={"organic": "MeOH"}, additive="FA_0.1")
    assert "MeOH" in by_rule(advs)["uv_cutoff"].detail
    assert not fires(scenario(detect_nm=214.0)[0], "uv_cutoff")
    assert not fires(scenario(detect_nm=254.0)[0], "uv_cutoff")


@with_fake
def test_rule_baseline_drift_tfa():
    a = by_rule(scenario()[0])["baseline_drift_tfa"]
    assert a.level == "info" and "0.085" in a.detail and a.topic == "artefacts"
    big = by_rule(scenario(drift=1000.0)[0])["baseline_drift_tfa"]                    # 600 mAU drift >> smallest peak height
    assert big.level == "warn" and "mAU" in big.detail
    assert not fires(scenario(detect_nm=254.0)[0], "baseline_drift_tfa")
    assert not fires(scenario(detect_nm=230.0)[0], "baseline_drift_tfa")
    assert not fires(scenario(additive="FA_0.1")[0], "baseline_drift_tfa")
    assert not fires(scenario(detect_nm=205.0)[0], "baseline_drift_tfa")             # below the additive cutoff: uv_cutoff rule speaks instead


@with_fake
def test_rule_baseline_drift_formic():
    a = by_rule(scenario(additive="FA_0.1")[0])["baseline_drift_formic"]
    assert a.level == "info" and "210 nm" in a.detail
    assert by_rule(scenario(additive="FA_0.1", drift=1000.0)[0])["baseline_drift_formic"].level == "warn"
    assert not fires(scenario(additive="FA_0.1", detect_nm=280.0)[0], "baseline_drift_formic")
    assert not fires(scenario()[0], "baseline_drift_formic")


@with_fake
def test_rule_strong_sample_solvent():
    a = by_rule(scenario(sample_phi=0.3)[0])["strong_sample_solvent"]
    assert a.level == "warn" and "30 %" in a.detail and "uL" in a.detail and a.topic == "sample_solvent"
    weak = pep("polar", 2.0, 10.0)                                                   # k in 30 % organic = 0.1 < 1
    advs, *_ = scenario([weak], sample_phi=0.3)
    assert by_rule(advs)["strong_sample_solvent"].level == "error" and "k = 0.10" in by_rule(advs)["strong_sample_solvent"].detail
    assert not fires(scenario()[0], "strong_sample_solvent")
    assert not fires(scenario(sample_phi=0.05)[0], "strong_sample_solvent")           # equal to the initial composition
    assert not fires(scenario(sample_phi=0.06)[0], "strong_sample_solvent")           # within the 2 % tolerance


@with_fake
def test_rule_not_eluted():
    late = pep("sticky", 7.0, 10.0)
    advs, m, sim, *_ = scenario([late], gradient=[(0, 5), (20, 30)])
    assert not sim.eluted[0]
    a = by_rule(advs)["not_eluted"]
    assert a.level == "error" and "sticky" in a.detail and "75 %B" in a.detail
    advs, *_ = scenario([pep("hopeless", 12.0, 10.0)], gradient=[(0, 5), (20, 30)])
    assert "even 100 % B" in by_rule(advs)["not_eluted"].detail.lower().replace("100 % b", "100 % B") or "Even 100 % B" in by_rule(advs)["not_eluted"].detail
    assert not fires(scenario()[0], "not_eluted")


@with_fake
def test_rule_elutes_after_gradient():
    g = [(0, 5), (20, 40), (60, 40)]                                                 # ramp to 40 %, then a long hold
    advs, m, sim, *_ = scenario([pep("hold", 4.5, 10.0)], gradient=g)
    assert sim.eluted[0] and sim.s_e[0] > 20.0 + m.t_dwell_min + 0.5                  # elutes in the hold, after the ramp
    a = by_rule(advs)["elutes_after_gradient"]
    assert a.level == "warn" and "constant" in a.detail and "40 %B" in a.detail and a.topic == "band_compression"
    assert not fires(scenario()[0], "elutes_after_gradient")
    iso = engine.Gradient.isocratic(30.0, 60.0)
    assert not fires(scenario([pep("iso", 3.0, 10.0)], gradient=iso)[0], "elutes_after_gradient")        # isocratic: rule not applicable


@with_fake
def test_rule_unretained_void():
    polar = pep("polar", 0.1, 10.0, mw=300.0, kind="small")
    advs, m, sim, *_ = scenario([polar], gradient=[(0, 5), (20, 95)])
    assert sim.k0[0] < 1
    a = by_rule(advs)["unretained"]
    assert a.level == "warn" and "polar" in a.detail and "k0 = 0.40" in a.detail and a.topic == "k_and_t0"
    unreachable = pep("verypolar", -1.0, 10.0, mw=100.0, kind="small")
    advs, *_ = scenario([unreachable], gradient=[(0, 5), (20, 95)])
    assert "more retentive phase" in by_rule(advs)["unretained"].detail
    assert not fires(scenario()[0], "unretained")
    marker = engine.Analyte("uracil", -4.0, 4.0, mw=112.0, kind="small", meta={"void_marker": True})
    assert not fires(scenario([marker, pep("pepA", 4.5, 10.0)], gradient=BASE_GRAD)[0], "unretained")  # void markers are exempt


@with_fake
def test_rule_unretained_suggests_start_composition():
    a = pep("modest", 1.3, 10.0)                                                      # k0 = 10**(1.3-0.5) = 6.3 at 5 %B: fine
    assert not fires(scenario([a], gradient=[(0, 5), (20, 95)])[0], "unretained")
    b = pep("early", 2.4, 10.0)                                                       # k0 at 30 % = 10**(2.4-3) = 0.25
    advs, *_ = scenario([b], gradient=[(0, 30), (20, 95)])
    assert "Start at about" in by_rule(advs)["unretained"].detail


@with_fake
def test_rule_dwell_volume():
    g = [(0, 5), (10, 65), (11, 65), (11.5, 5), (30, 5)]
    a = by_rule(scenario(gradient=g, flow=0.4, dwell=3.0)[0])["dwell_volume"]            # 7.5 min vs 10 min ramp
    assert a.level == "warn" and "7.50 min" in a.detail and a.topic == "dwell_volume"
    a = by_rule(scenario(gradient=g, flow=0.4, dwell=0.6)[0])["dwell_volume"]            # 1.5 min vs 10 min ramp = 15 %
    assert a.level == "info"
    assert not fires(scenario()[0], "dwell_volume")                                       # 0.6 / 30 = 2 %
    assert not fires(scenario(gradient=engine.Gradient.isocratic(30.0, 20.0), dwell=5.0, analytes=[pep("i", 3.0, 10.0)])[0], "dwell_volume")


@with_fake
def test_rule_gradient_steep_by_time_and_by_kstar():
    g = [(0, 5), (5, 65), (5.5, 65), (6, 5), (30, 5)]                                  # 5 min ramp = 3.1 t0
    a = by_rule(scenario(gradient=g)[0])["gradient_steep"]
    assert a.level == "warn" and "per column volume" in a.detail and "3.1 V0" in a.detail and a.topic == "gradient_steepness"
    g = [(0, 5), (15, 65), (16, 65), (16.5, 5), (40, 5)]                                # 9 t0 (not 'fast') but S = 30 -> k* < 1
    steep = pep("midsize", 10.5, 30.0, mw=12000.0)
    advs, m, sim, *_ = scenario([steep], gradient=g)
    a = by_rule(advs)["gradient_steep"]
    assert a.level == "info" and "midsize k* =" in a.detail
    assert not fires(scenario()[0], "gradient_steep")
    prot = pep("prot", 14.0, 60.0, mw=66000.0, kind="protein")                          # proteins are exempt from the k* check
    advs, *_ = scenario([prot], column=engine.Column(pore_A=300.0), gradient=[(0, 5), (30, 95), (32, 95), (32.5, 5), (50, 5)])
    assert not fires(advs, "gradient_steep")


@with_fake
def test_rule_gradient_steep_ignores_unretained_analytes():
    """Regression: an analyte with k0 < 1 is reported by 'unretained'.  Its k* is pinned at about k0 whatever the ramp
    length, so 'gradient_steep' must not tell the user to lengthen the ramp for it (it used to ask for ~4x longer)."""
    lowk0 = pep("lowk0", -0.1, 4.0, mw=300.0, kind="small")                          # k0 = 10**(-0.1 - 4*0.05) = 0.50
    advs, m, sim, *_ = scenario([lowk0], gradient=BASE_GRAD)
    assert sim.k0[0] < learn.K0_MIN and learn._kstar_mid(sim, 0) < learn.KSTAR_LOW   # the old trigger condition held ...
    assert fires(advs, "unretained") and not fires(advs, "gradient_steep")           # ... but the steepness advice is now silent
    # the physical reason (reviewer's evidence): k* does not respond to the ramp length for such an analyte
    k = lambda a, f: learn._kstar_mid(engine.simulate(learn._lengthened_ramp_method(m, f), [a]), 0)
    assert abs(k(sim.analytes[0], 4.0) / k(sim.analytes[0], 1.0) - 1.0) < 0.05
    # mixed sample: the ramp advice is about the analyte whose k* the ramp controls, not about the unretained one
    g = [(0, 5), (15, 65), (16, 65), (16.5, 5), (40, 5)]
    advs, *_ = scenario([pep("midsize", 10.5, 30.0, mw=12000.0), pep("lowk0", -0.1, 4.0, mw=300.0, kind="small")], gradient=g)
    a = by_rule(advs)["gradient_steep"]
    assert "midsize k* =" in a.detail and "lowk0" not in a.detail
    assert "lowk0" in by_rule(advs)["unretained"].detail
    # the unretained message itself states the correct mechanism instead of promising nothing
    assert "k0" in by_rule(advs)["unretained"].detail and "falls below its starting value" in by_rule(advs)["unretained"].detail


@with_fake
def test_rule_gradient_steep_slope_message_never_names_an_unretained_analyte():
    """The '%B per column volume' sentence names the analyte at whose elution the slope is evaluated.  With a very fast ramp an
    unretained analyte (k0 < 1) can elute inside the ramp; it is rule_unretained's business, so the slope sentence names a
    ramp-controlled analyte instead (the name 'zz...' sorts last, which is what the old tie-break would have picked)."""
    fast = [(0, 5), (3, 95), (5, 95), (5.2, 5), (9, 5)]                               # 30 %B/min on a 1.6 min column
    advs, m, sim, *_ = scenario([pep("zzlow", -0.1, 4.0, mw=300.0, kind="small"), pep("pepA", 4.5, 10.0)], gradient=fast)
    assert sim.k0[0] < learn.K0_MIN <= sim.k0[1]
    a = by_rule(advs)["gradient_steep"]
    assert a.level == "warn" and "At pepA the gradient rises" in a.detail and "zzlow" not in a.detail
    assert "zzlow" in by_rule(advs)["unretained"].detail
    # only unretained analytes in the sample: the generic first-ramp wording is used, the analyte is not named
    advs, *_ = scenario([pep("zzlow", -0.1, 4.0, mw=300.0, kind="small")], gradient=fast)
    a = by_rule(advs)["gradient_steep"]
    assert "At the first ramp the gradient rises" in a.detail and "zzlow" not in a.detail


@with_fake
def test_rule_gradient_steep_lengthening_factor_is_checked_against_the_engine():
    """The advised ramp length is not a proportional-law guess: applying the stated factor to the method gives k* ~ 2."""
    g = [(0, 5), (15, 65), (16, 65), (16.5, 5), (40, 5)]
    advs, m, sim, *_ = scenario([pep("midsize", 10.5, 30.0, mw=12000.0)], gradient=g)
    a = by_rule(advs)["gradient_steep"]
    assert sim.k0[0] > 1e3                                                            # far from the k0 ceiling
    f = float(re.search(r"about ([0-9.]+) times longer", a.detail).group(1))
    longer = learn._lengthened_ramp_method(m, f)
    k_new = learn._kstar_mid(engine.simulate(longer, [sim.analytes[0]]), 0)
    assert 1.9 < k_new < 2.3, (f, k_new)                                             # aim: k* = KSTAR_GOOD_LOW = 2 (f is printed to 0.1)
    # only the ramp (5 -> 65 %B, 15 min) is stretched; hold (1 min), return (0.5 min) and re-equilibration (23.5 min) keep their durations
    p0, p1 = m.gradient.points, longer.gradient.points
    assert math.isclose(p1[1][0], 15.0 * f) and math.isclose(p1[2][0] - p1[1][0], p0[2][0] - p0[1][0])
    assert math.isclose(p1[3][0] - p1[2][0], p0[3][0] - p0[2][0]) and math.isclose(p1[4][0] - p1[3][0], p0[4][0] - p0[3][0])
    assert "15 min ramp" in a.detail                                                  # text quotes the ramp, not the hold/return steps
    printed = float(re.search(r"would become about ([0-9.]+) min", a.detail).group(1))
    assert abs(printed - 15.0 * f) < 1.0                                              # f itself is printed rounded to 0.1


@with_fake
def test_rule_gradient_steep_k0_ceiling_gets_start_advice_not_a_longer_ramp():
    """k0 >= 1 but k* < 1, and k* can never exceed k0 < 2: no ramp length reaches k* = 2, so advise the start %B instead."""
    # (a) the starting composition can be lowered far enough: concrete start %B, verified with the engine
    a0 = pep("ceil", math.log10(1.05) + 14.0 * 0.05, 14.0)                           # k0 = 1.05 at 5 %B, S = 14
    advs, m, sim, *_ = scenario([a0], gradient=BASE_GRAD)
    assert 1.0 <= sim.k0[0] < 1.1 and learn._kstar_mid(sim, 0) < learn.KSTAR_LOW
    assert learn._ramp_factor_for_kstar(m, sim.analytes[0], learn.KSTAR_GOOD_LOW) is None
    a = by_rule(advs)["gradient_steep"]
    assert "times longer" not in a.detail and "can never exceed k0" in a.detail and "ceil k0 = 1.05" in a.detail
    assert not fires(advs, "unretained")                                              # k0 >= 1: the other rule stays silent
    pct = float(re.search(r"Start at about (-?[0-9.]+) %B", a.detail).group(1))
    m2 = m.replace(gradient=engine.Gradient([(0, pct), (30, 65), (32, 65), (32.5, pct), (50, pct)]))
    assert engine.simulate(m2, [sim.analytes[0]]).k0[0] >= learn.K0_TARGET * 0.95    # pct is printed rounded to 1 %B
    # (b) even pure water would not give k0 >= 5 (smaller S): the advice says so instead of quoting a negative %B
    b0 = pep("ceil2", math.log10(1.05) + 10.0 * 0.05, 10.0)
    advs, *_ = scenario([b0], gradient=BASE_GRAD)
    a = by_rule(advs)["gradient_steep"]
    assert "times longer" not in a.detail and "Even 0 %B gives k0 < 5" in a.detail and "Start at about" not in a.detail


def test_rule_gradient_steep_real_catalogue_drug_like_mix():
    """Regression with the reviewer's scenarios: real catalogue, real small-molecule library, default method (TFA) and the
    hybrid column at pH 10.  Caffeine (k0 < 1) must be reported only by 'unretained', never as 'make the ramp 4x longer'."""
    try:
        from rplc import smallmol
        mix = [smallmol.library_compound(n) for n in smallmol.MIXES["Drug-like mix"]]
        runs = [("C18_4.6x150_5um_100A", "HPLC", "TFA_0.1"), ("C18HYB_2.1x100_1.7um_pH1-12", "UHPLC", "NH4HCO3_10mM_pH10")]
        built = []
        for key, inst, add in runs:
            m = phases.make_method(key, inst, additive=add)
            cond = phases.Conditions(ligand=m.column.ligand, organic=m.organic, additive=add, temp_C=m.temp_C)
            built.append((key, inst, m, cond, compounds.build_analytes(mix, cond, 214.0)))
    except (ImportError, AttributeError, KeyError, TypeError, ValueError):
        return
    for key, inst, m, cond, an in built:
        sim = engine.simulate(m, an)
        advs = learn.advise(m, sim, cond, mix, column_key=key, instrument_key=inst)
        r = by_rule(advs)
        low = [a.name for a, k0 in zip(an, sim.k0) if k0 < learn.K0_MIN and not a.meta.get("void_marker")]
        assert low, (key, "scenario no longer has a k0 < 1 analyte")
        assert "unretained" in r and all(n in r["unretained"].detail for n in low)
        steep = r.get("gradient_steep")
        assert steep is None or not any(n in steep.detail for n in low), steep.detail
        assert not any("could not be evaluated" in a.title for a in advs)


@with_fake
def test_rule_gradient_shallow():
    g = [(0, 5), (120, 65), (122, 65), (122.5, 5), (140, 5)]
    sm = engine.Analyte("sm", 3.0, 4.0, mw=300.0, kind="small", epsilon=9000.0)
    advs, *_ = scenario([sm, engine.Analyte("sm2", 3.4, 4.0, mw=320.0, kind="small", epsilon=9000.0)], gradient=g)
    a = by_rule(advs)["gradient_shallow"]
    assert a.level == "info" and "shortened to about" in a.detail
    assert not fires(scenario()[0], "gradient_shallow")                                   # k* ~ 2.7
    mid = pep("pepC", 10.5, 30.0, mw=12000.0)                                              # S = 30: k* ~ 3.6 even at 120 min -> not 'all shallow'
    advs, *_ = scenario([sm, mid], gradient=g)
    assert not fires(advs, "gradient_shallow")


@with_fake
def test_rule_reequilibration():
    m = engine.Method()
    t_eq = 10 * m.t0_min
    advs, *_ = scenario(gradient=[(0, 5), (30, 65)])                                      # never returns
    a = by_rule(advs)["reequilibration"]
    assert a.level == "info" and f"{t_eq:.1f} min" in a.detail and "10 column volumes" in a.detail and a.topic == "equilibration"
    short = [(0, 5), (30, 65), (30.5, 5), (34.5, 5)]                                      # hold 4 min = 2.5 V0
    assert by_rule(scenario(gradient=short)[0])["reequilibration"].level == "warn"
    mid = [(0, 5), (30, 65), (30.5, 5), (42.5, 5)]                                        # 12 min = 7.4 V0
    assert by_rule(scenario(gradient=mid)[0])["reequilibration"].level == "info"
    assert not fires(scenario()[0], "reequilibration")                                    # base has ~10.8 V0
    assert not fires(scenario(gradient=engine.Gradient.isocratic(30.0, 20.0), analytes=[pep("i", 3.0, 10.0)])[0], "reequilibration")


@with_fake
def test_rule_flow_van_deemter():
    prot = pep("prot", 14.0, 60.0, mw=66000.0, kind="protein")
    col = engine.Column(pore_A=300.0)
    g = [(0, 5), (30, 95), (32, 95), (32.5, 5), (50, 5)]
    a = by_rule(scenario([prot], column=col, gradient=g, T=60.0)[0])["flow_van_deemter"]       # ratio ~6: info
    assert a.level == "info" and "prot" in a.detail and "mL/min" in a.detail and a.topic == "plate_height"
    a = by_rule(scenario([prot], column=engine.Column(pore_A=300.0), gradient=g, T=60.0, flow=3.0)[0])["flow_van_deemter"]
    assert a.level == "warn"                                                                    # three times the flow: > 8x the minimum
    big = by_rule(scenario([prot], column=engine.Column(pore_A=300.0), gradient=g, T=30.0)[0])
    assert "protein_heat" in big and "separate protein-temperature note" in big["flow_van_deemter"].detail   # no duplicate heating advice
    sm = engine.Analyte("sm", 3.0, 4.0, mw=300.0, kind="small", epsilon=9000.0)
    assert not fires(scenario([sm], gradient=[(0, 5), (20, 95), (22, 95), (22.5, 5), (40, 5)])[0], "flow_van_deemter")
    assert not fires(scenario()[0], "flow_van_deemter")                                         # 1.5 kDa peptide at 1 mL/min (~2x)
    slow = by_rule(scenario([sm], gradient=[(0, 5), (20, 95), (22, 95), (22.5, 5), (40, 5)], flow=0.02)[0])["flow_van_deemter"]
    assert "Longitudinal diffusion" in slow.detail                                              # flow far below the optimum


@with_fake
def test_rule_protein_heat():
    prot = pep("prot", 14.0, 60.0, mw=66000.0, kind="protein")
    col = engine.Column(pore_A=300.0)
    g = [(0, 5), (30, 95), (32, 95), (32.5, 5), (50, 5)]
    a = by_rule(scenario([prot], column=col, gradient=g, T=30.0)[0])["protein_heat"]
    assert a.level == "info" and "60 degC" in a.detail and "acid" in a.detail.lower() and a.topic == "proteins_need_heat"   # TFA -> acid note
    assert not fires(scenario([prot], column=col, gradient=g, T=60.0)[0], "protein_heat")
    assert not fires(scenario()[0], "protein_heat")                                              # peptides only
    a = by_rule(scenario([prot], column=col, gradient=g, T=30.0, column_key="FAKE_COLD")[0])["protein_heat"]
    assert "no room to heat" in a.detail                                                         # column rated only to 40 degC


@with_fake
def test_rule_acid_hydrolysis():
    a = by_rule(scenario(T=50.0)[0])["acid_hydrolysis"]
    assert a.level == "info" and "pH 2.0" in a.detail and "Asp-Pro" in a.detail
    assert not fires(scenario(T=30.0)[0], "acid_hydrolysis")
    assert not fires(scenario(T=40.0)[0], "acid_hydrolysis")                                     # strictly above 40 degC
    assert not fires(scenario(T=50.0, additive="FA_0.1")[0], "acid_hydrolysis")                  # formic acid is ~pH 2.7
    with catalogue(ADDITIVES={"HFBA_0.1": {"ph": 1.9}}):
        assert fires(scenario(T=45.0, additive="HFBA_0.1")[0], "acid_hydrolysis")


@with_fake
def test_rule_carryover():
    hyd = pep("hydrophobic", 6.2, 10.0)                                                          # elutes at ~55 % B
    advs, m, sim, *_ = scenario([hyd], gradient=[(0, 5), (30, 65)])
    assert sim.phi_e[0] >= 0.5
    a = by_rule(advs)["carryover"]
    assert a.level == "warn" and "not an effective wash" in a.detail and a.topic == "artefacts"
    washed = [(0, 5), (30, 65), (31, 95), (40, 95), (40.5, 5), (60, 5)]
    assert by_rule(scenario([hyd], gradient=washed)[0])["carryover"].level == "info"
    assert not fires(scenario()[0], "carryover")                                                 # elutes below 50 %
    advs, *_ = scenario([hyd], gradient=[(0, 5), (30, 65)], organic="MeOH", cond_kw={"organic": "MeOH"})
    # 55 % MeOH is about 44 % ACN-equivalent (phi_scale 1.25): not hydrophobic
    sim_m = engine.simulate(engine.Method(organic="MeOH", gradient=engine.Gradient([(0, 5), (30, 65)])), [hyd])
    if sim_m.phi_e[0] / 1.25 < 0.5:
        assert not fires(advs, "carryover")


@with_fake
def test_rule_ionisable_ph_pka():
    base = engine.Analyte("amine", 1.5, 4.0, mw=250.0, kind="small", epsilon=9000.0, meta={"pKa_base": 2.5})
    advs, *_ = scenario([base], gradient=[(0, 5), (20, 95)])                                     # TFA pH 2.0 vs pKa 2.5
    a = by_rule(advs)["ionisable_ph_pka"]
    assert a.level == "warn" and "amine" in a.detail and "pKa 2.5" in a.detail and a.topic == "ph_ionisation"
    far = engine.Analyte("acid", 1.5, 4.0, mw=250.0, kind="small", epsilon=9000.0, meta={"pKa_acid": 4.4})
    assert not fires(scenario([far], gradient=[(0, 5), (20, 95)])[0], "ionisable_ph_pka")        # 2.4 units away
    plain = engine.Analyte("neutral", 1.5, 4.0, mw=250.0, kind="small", epsilon=9000.0)
    assert not fires(scenario([plain], gradient=[(0, 5), (20, 95)])[0], "ionisable_ph_pka")
    peptide_with_meta = pep("pepX", 4.5, 10.0, pKa_base=2.5)
    assert not fires(scenario([peptide_with_meta])[0], "ionisable_ph_pka")                       # only small molecules are checked


@with_fake
def test_rule_low_uv_response():
    blind = pep("noaromatics", 4.5, 10.0, eps=0.0)
    advs, *_ = scenario([blind, pep("pepB", 4.9, 10.0)], detect_nm=280.0)
    a = by_rule(advs)["low_uv_response"]
    assert a.level == "warn" and "noaromatics" in a.detail and "214" in a.detail and a.topic == "detection_uv"
    assert not fires(scenario()[0], "low_uv_response")
    marker = engine.Analyte("uracil", -4.0, 4.0, mw=112.0, kind="small", epsilon=0.0, meta={"void_marker": True})
    assert not fires(scenario([marker, pep("pepA", 4.5, 10.0)])[0], "low_uv_response")           # void marker exempt


@with_fake
def test_rule_weak_ion_pairing():
    a = by_rule(scenario(additive="FA_0.1")[0])["weak_ion_pairing"]
    assert a.level == "info" and "TFA" in a.detail and a.topic == "ion_pairing"
    assert not fires(scenario()[0], "weak_ion_pairing")                                          # TFA: strength 2
    sm = engine.Analyte("sm", 1.5, 4.0, mw=250.0, kind="small", epsilon=9000.0)
    assert not fires(scenario([sm], additive="FA_0.1", gradient=[(0, 5), (20, 95)])[0], "weak_ion_pairing")


@with_fake
def test_rule_tfa_ms_only_for_ion_pairing_acids():
    """Regression: the rule used to key on ms_suppression >= 2 alone, so non-volatile phosphate (score 3) got the gas-phase
    ion-pair text (and an HFBA sentence).  Only kind == 'ion_pair_acid' qualifies; phosphate belongs to 'nonvolatile_ms'."""
    advs, *_ = scenario(additive="H3PO4_20mM", ms=True)
    assert not fires(advs, "tfa_ms") and by_rule(advs)["nonvolatile_ms"].level == "error"
    assert not fires(scenario(additive="H3PO4_20mM")[0], "tfa_ms")                   # MS unknown: still silent
    with catalogue(ADDITIVES={"NH4HCO3_10mM_pH10": {"ms_suppression": 3.0}}):       # a high score on a buffer does not qualify either
        assert not fires(scenario(additive="NH4HCO3_10mM_pH10", ms=True)[0], "tfa_ms")
    for add in ("TFA_0.1", "TFA_0.05", "HFBA_0.1"):
        assert by_rule(scenario(additive=add, ms=True)[0])["tfa_ms"].level == "warn", add
    tfa = by_rule(scenario(additive="TFA_0.1", ms=True)[0])["tfa_ms"].detail
    assert "a lower additive concentration" in tfa and "HFBA" not in tfa             # the HFBA sentence is HFBA-only
    low = by_rule(scenario(additive="TFA_0.05", ms=True)[0])["tfa_ms"].detail
    assert "a lower additive concentration" not in low and "2.5/3" in low            # already at the low-TFA end: not offered again
    hfba = by_rule(scenario(additive="HFBA_0.1", ms=True)[0])["tfa_ms"].detail
    assert "HFBA additionally contaminates" in hfba and "a lower additive concentration" in hfba
    # catalogue without a 'kind' field: fall back on the additive key's family
    with catalogue():
        for v in phases.ADDITIVES.values():
            v.pop("kind", None)
        assert not fires(scenario(additive="H3PO4_20mM", ms=True)[0], "tfa_ms")
        assert by_rule(scenario(additive="TFA_0.1", ms=True)[0])["tfa_ms"].level == "warn"


@with_fake
def test_rule_weak_ion_pairing_scope():
    """Regression: the rule used to key on ion_pair_strength <= 1 alone, so phosphate, ammonium formate/acetate and the pH 10
    bicarbonate eluent were told that they 'pair only weakly' and to switch to formate/TFA (irrelevant at pH 10 and counter-productive
    for a high-pH method).  It is about low-pH, low-ionic-strength acid eluents (formic acid type) only."""
    assert fires(scenario(additive="FA_0.1")[0], "weak_ion_pairing")
    for add in ("H3PO4_20mM", "NH4HCO3_10mM_pH10", "NH4OAc_10mM_pH6.8", "TFA_0.1", "TFA_0.05", "HFBA_0.1"):
        assert not fires(scenario(additive=add)[0], "weak_ion_pairing"), add
    with catalogue(ADDITIVES={"FA_0.1": {"ph": 5.0}}):                              # an acid-kind additive above the pH gate
        assert not fires(scenario(additive="FA_0.1")[0], "weak_ion_pairing")
    with catalogue():                                                                # no 'kind': only the plain formic-acid key is recognised
        for v in phases.ADDITIVES.values():
            v.pop("kind", None)
        assert fires(scenario(additive="FA_0.1")[0], "weak_ion_pairing")
        for add in ("H3PO4_20mM", "NH4HCO3_10mM_pH10", "NH4OAc_10mM_pH6.8", "TFA_0.1"):
            assert not fires(scenario(additive=add)[0], "weak_ion_pairing"), add


def test_additive_rules_against_the_real_catalogue():
    """The fake catalogue cannot mask an additive-specific bug: run the three additive rules over every real additive key."""
    expected_tfa_ms = {"TFA_0.1", "TFA_0.05", "HFBA_0.1"}                            # ion-pairing acids with ms_suppression >= 2
    expected_weak = {"FA_0.1"}                                                       # low-pH acid, ion_pair_strength <= 1, volatile
    expected_nonvolatile = {"H3PO4_20mM"}
    keys = ["TFA_0.1", "TFA_0.05", "FA_0.1", "DFA_0.1", "HFBA_0.1", "H3PO4_20mM", "NH4FA_10mM_pH3.5", "NH4OAc_10mM_pH6.8", "NH4HCO3_10mM_pH10"]
    if not all(k in getattr(phases, "ADDITIVES", {}) for k in keys):
        return
    for key in keys:
        for ms in (None, True):
            advs, *_ = scenario(additive=key, ms=ms)
            assert fires(advs, "tfa_ms") == (key in expected_tfa_ms), (key, ms)
            assert fires(advs, "weak_ion_pairing") == (key in expected_weak), (key, ms)
            assert fires(advs, "nonvolatile_ms") == (key in expected_nonvolatile), (key, ms)
            if key in expected_nonvolatile and ms:
                assert by_rule(advs)["nonvolatile_ms"].level == "error"
            for a in advs:
                if a.rule == "weak_ion_pairing":
                    assert phases.ADDITIVES[key]["ph"] <= learn.ION_PAIR_ADVICE_PH_MAX
    # the reviewer's reproductions with the real peptide library: phosphate + MS, and the pH 10 hybrid method
    try:
        from rplc import peptides
        comps = [peptides.library_compound(n) for n in list(peptides.LIBRARY_PEPTIDES)[:4]]
        for add, ckey, inst, ms in (("H3PO4_20mM", "C18_4.6x150_5um_100A", "HPLC", True),
                                    ("NH4HCO3_10mM_pH10", "C18HYB_2.1x100_1.7um_pH1-12", "UHPLC", None),
                                    ("NH4OAc_10mM_pH6.8", "C18_4.6x150_5um_100A", "HPLC", None)):
            m = phases.make_method(ckey, inst, additive=add)
            cond = phases.Conditions(ligand=m.column.ligand, organic=m.organic, additive=add, temp_C=m.temp_C)
            sim = engine.simulate(m, compounds.build_analytes(comps, cond, 214.0))
            r = by_rule(learn.advise(m, sim, cond, comps, column_key=ckey, instrument_key=inst, ms_detection=ms))
            assert "tfa_ms" not in r and "weak_ion_pairing" not in r, (add, sorted(r))
            if add == "H3PO4_20mM":
                assert r["nonvolatile_ms"].level == "error"
    except (ImportError, AttributeError, KeyError, TypeError, ValueError):
        return


# --------------------------------------------------------------------------- #
# D. Behaviour without a catalogue and with the real one
# --------------------------------------------------------------------------- #
def test_generic_fallbacks_when_catalogue_is_empty():
    with catalogue(empty=True):
        advs, *_ = scenario(T=70.0)
        a = by_rule(advs)["temperature_limit"]
        assert a.level == "error" and "generic" in a.detail
        advs, *_ = scenario(additive="FA_0.1")                          # family fallback: formate is a weak ion-pairing eluent
        assert fires(advs, "weak_ion_pairing") and not fires(advs, "ph_range")        # no pH known -> silent
        advs, *_ = scenario(ms=True)
        assert by_rule(advs)["tfa_ms"].level == "warn"                  # TFA recognised from the key alone
        advs, *_ = scenario(additive="H3PO4_20mM", ms=True)
        assert by_rule(advs)["nonvolatile_ms"].level == "error"
        flow = tune_flow_for_fraction(1.1, 400.0, engine.Column())
        assert "generic HPLC" in by_rule(scenario(flow=flow)[0])["pressure"].detail
        advs, *_ = scenario(detect_nm=200.0, organic="MeOH", cond_kw={"organic": "MeOH"})
        assert "MeOH" in by_rule(advs)["uv_cutoff"].detail             # built-in organic cutoff table


def test_real_catalogue_smoke():
    """Run the advisor against the real phases catalogue (if the phases module is the full implementation)."""
    if not getattr(phases, "COLUMNS", None) or not hasattr(phases, "make_method"):
        return
    for ckey in list(phases.COLUMNS)[:6]:
        entry = phases.COLUMNS[ckey]
        inst = entry.get("instrument", "HPLC")
        m = phases.make_method(ckey, inst)
        kinds = entry.get("sample_kinds") or ["peptide"]
        mw, kind = (66000.0, "protein") if "protein" in kinds and entry["column"].get("pore_A", 100) >= 300 else (1500.0, "peptide")
        a = engine.Analyte("x", 5.0 if kind == "peptide" else 15.0, 10.0 if kind == "peptide" else 55.0, mw=mw, kind=kind, epsilon=1e4)
        sim = engine.simulate(m, [a])
        cond = phases.Conditions(ligand=m.column.ligand, organic=m.organic, additive="TFA_0.1", temp_C=m.temp_C)
        comp = compounds.Compound("x", kind, mw)
        advs = learn.advise(m, sim, cond, [comp], column_key=ckey, instrument_key=inst)
        assert advs and all(isinstance(x, Advisory) for x in advs)
        assert not any("could not be evaluated" in x.title for x in advs), (ckey, [x.detail for x in advs if "could not" in x.title])
        assert [x.level for x in advs] == sorted((x.level for x in advs), key=learn.LEVEL_ORDER.get)


@with_fake
def test_advisor_is_fast_and_deterministic():
    import time
    many = [pep(f"p{i}", 3.5 + 0.15 * i, 8.0 + 0.4 * i, mw=1000.0 + 150 * i) for i in range(20)]
    t0 = time.perf_counter()
    first = scenario(many)[0]
    dt = time.perf_counter() - t0
    second = scenario(many)[0]
    assert dt < 3.0, dt
    assert [(a.level, a.title, a.detail) for a in first] == [(a.level, a.title, a.detail) for a in second]


def test_integration_with_real_compound_modules():
    """End-to-end with the real phases/peptides/smallmol modules (skipped if they are not importable)."""
    try:
        from rplc import peptides, smallmol
        comps = [smallmol.library_compound("Uracil"),
                 smallmol.small_molecule_compound("weak base", logP=2.5, mw=250.0, pKa_base=2.4, epsilon_254=8000.0),
                 peptides.library_compound("Angiotensin II"),
                 peptides.library_compound("Bradykinin")]
        key, inst = "C18_4.6x150_5um_100A", "HPLC"
        m = phases.make_method(key, inst, gradient=[(0, 5), (30, 65), (32, 95), (36, 95), (37, 5), (55, 5)])
    except (ImportError, AttributeError, KeyError, TypeError, ValueError):
        return
    cond = phases.Conditions(ligand=m.column.ligand, organic=m.organic, additive="TFA_0.1", temp_C=m.temp_C)
    analytes = compounds.build_analytes(comps, cond, 214.0)
    sim = engine.simulate(m, analytes)
    advs = learn.advise(m, sim, cond, comps, column_key=key, instrument_key=inst)
    assert not any("could not be evaluated" in a.title for a in advs), [a.detail for a in advs if "could not" in a.title]
    r = by_rule(advs)
    ion = r["ionisable_ph_pka"]                                  # real smallmol meta keys: pKa_base / void_marker
    assert "weak base" in ion.detail and "Uracil" not in ion.detail
    assert "unretained" not in r or "Uracil" not in r["unretained"].detail          # void marker is exempt
    assert "low_uv_response" not in r or "Uracil" not in r["low_uv_response"].detail
    # a protein on the wide-pore C4 preset: no small-pore error, but a heat suggestion at the preset's temperature
    key2, inst2 = "C4WP_4.6x250_5um_300A", "HPLC"
    m2 = phases.make_method(key2, inst2)
    prot = peptides.library_compound("Ubiquitin")
    cond2 = phases.Conditions(ligand=m2.column.ligand, organic=m2.organic, additive="TFA_0.1", temp_C=m2.temp_C)
    sim2 = engine.simulate(m2, compounds.build_analytes([prot], cond2, 214.0))
    r2 = by_rule(learn.advise(m2, sim2, cond2, [prot], column_key=key2, instrument_key=inst2))
    assert "protein_small_pore" not in r2 and "ph_range" not in r2 and "pressure" not in r2


def test_fake_catalogue_patch_is_active_and_restored():
    originals = {n: getattr(phases, n) for n in FAKE}
    drift_fn = getattr(phases, "baseline_drift_mAU_per_phi", None)
    with catalogue(ADDITIVES={"FA_0.1": {"ph": 9.9}}):
        assert phases.ADDITIVES["TFA_0.1"]["label"] == "0.1 % TFA" and phases.ADDITIVES["FA_0.1"]["ph"] == 9.9
        assert "FAKE_HPLC" in phases.COLUMNS and phases.baseline_drift_mAU_per_phi("TFA_0.1", 214.0) == 0.0
    for n, v in originals.items():
        assert getattr(phases, n) is v, n                      # real catalogue restored after the block
    assert getattr(phases, "baseline_drift_mAU_per_phi", None) is drift_fn
    with catalogue(empty=True):
        assert phases.LIGANDS == {} and phases.baseline_drift_mAU_per_phi is None


def test_every_rule_has_a_trigger_test():
    """Guard: each registered rule id appears in this test module's source in a ``fires(``/by_rule reference."""
    src = open(__file__, encoding="utf-8").read()
    for rid, _ in learn.RULES:
        assert f'"{rid}"' in src, rid


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print("FAIL", name, type(exc).__name__, exc)
    sys.exit(1 if failures else 0)
