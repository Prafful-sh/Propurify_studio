"""
Tests for rplc/smallmol.py (small-molecule retention, pH/ionisation, curated library).

Run:  python tests/test_smallmol.py     or     python -m pytest tests/test_smallmol.py -q

What is verified
  1. logD limits and monotonicity (acid, base, neutral, amphoteric), array handling
  2. eluent pH lookup from phases.ADDITIVES (+ graceful fallback), pH effect on retention directions
  3. LSS parameter formulas, the toluene / ladder sanity checks documented in the module docstring
  4. void marker behaviour through compounds.to_analyte and engine.simulate
  5. library integrity: unique names, required keys, SMILES parse, MW == RDKit average MW (0.05 Da),
     experimental-logP vs Crippen test-time report (informational, not a failure)
  6. epsilon_at, ph_scan, mixes, input validation, determinism
  7. homologous ladders: regular CH2 spacing (alkylbenzene logP series-regularisation) and the
     documented limits of the logP-only model for polar solutes (reversed xanthine/paracetamol
     order, hydrocortisone under-retention) incl. the warning texts, library flags and
     ``model_warnings`` (every statement made in the docs is checked against the model here)

NOTE: the retention ladder tests check the *model* (internal consistency and the documented
plausibility checks); they are not validation against measured chromatograms.
"""

from __future__ import annotations

import contextlib
import math
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from rplc import compounds as CP  # noqa: E402
from rplc import engine as E  # noqa: E402
from rplc import phases  # noqa: E402
from rplc import smallmol as sm  # noqa: E402
from rplc.phases import Conditions  # noqa: E402

try:  # verification-only dependency (never imported by app code)
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors
except Exception:  # pragma: no cover
    Chem = None

PHENONES = ["Acetophenone", "Propiophenone", "Butyrophenone", "Valerophenone",
            "Hexanophenone", "Heptanophenone", "Octanophenone"]
ALKYLBENZENES = ["Benzene", "Toluene", "Ethylbenzene", "Propylbenzene", "Butylbenzene"]
PARABENS = ["Methylparaben", "Ethylparaben", "Propylparaben", "Butylparaben"]
LADDERS = {"alkylbenzene": ALKYLBENZENES, "alkylphenone": PHENONES, "paraben": PARABENS}
COND = Conditions()   # default additive TFA_0.1


@contextlib.contextmanager
def additive(key: str, ph=7.0, **extra):
    """Temporarily register a test additive in phases.ADDITIVES (restored afterwards).

    The entry is a copy of the real/stub 'TFA_0.1' entry with ``ph`` and ``extra`` overridden, so that
    other modules (phases.condition_modifiers) still find every key they may need."""
    entry = dict(phases.ADDITIVES.get("TFA_0.1", {"label": key}))
    entry.update({"label": key, "ph": ph, **extra})
    if ph is None:
        entry.pop("ph")
    old = phases.ADDITIVES.get(key)
    phases.ADDITIVES[key] = entry
    try:
        yield Conditions(additive=key)
    finally:
        if old is None:
            phases.ADDITIVES.pop(key, None)
        else:
            phases.ADDITIVES[key] = old


def lib(name):
    return sm.library_compound(name)


def logk(c, cond, pct):
    lkw, S = sm.ref_params(c, cond)
    return lkw - S * pct / 100.0


# ------------------------------------------------------------------ 1. logD
def test_logD_acid_limits():
    logP, pKa = 3.0, 4.4
    assert abs(sm.logD(logP, pKa, None, 0.5) - logP) < 1e-3                       # pH << pKa -> neutral
    assert abs(sm.logD(logP, pKa, None, 12.0) - (logP - sm.ION_LOGP_DROP)) < 1e-3  # pH >> pKa -> ionised
    mid = logP + math.log10((1 + 10 ** -sm.ION_LOGP_DROP) / 2)
    assert abs(sm.logD(logP, pKa, None, pKa) - mid) < 1e-9                         # at pKa ~ logP - 0.30
    assert abs((sm.logD(logP, pKa, None, pKa) - logP) + 0.30) < 0.01


def test_logD_base_limits():
    logP, pKa = 3.5, 9.5
    assert abs(sm.logD(logP, None, pKa, 2.0) - (logP - sm.ION_LOGP_DROP)) < 1e-3  # pH << pKa -> cation
    assert abs(sm.logD(logP, None, pKa, 13.0) - logP) < 1e-3                        # pH >> pKa -> neutral
    assert abs((sm.logD(logP, None, pKa, pKa) - logP) + 0.30) < 0.01


def test_logD_neutral_and_assumption_range():
    for pH in (0.0, 2.0, 7.0, 14.0):
        assert sm.logD(2.2, None, None, pH) == 2.2
    assert 3.0 <= sm.ION_LOGP_DROP <= 4.0                       # documented 3-4 log unit assumption
    assert abs(sm.logD(2.0, 4.0, None, 14.0, ion_drop=3.0) - (-1.0)) < 1e-3
    # separate cation drop
    assert abs(sm.logD(2.0, None, 9.0, 1.0, ion_drop=3.5, cation_drop=2.0) - 0.0) < 1e-3


def test_logD_monotonic_and_vectorised():
    pH = np.linspace(0.0, 14.0, 141)
    ld_acid = sm.logD(3.0, 4.4, None, pH)
    ld_base = sm.logD(3.0, None, 9.5, pH)
    assert isinstance(ld_acid, np.ndarray) and ld_acid.shape == pH.shape
    assert np.all(np.diff(ld_acid) <= 1e-12) and np.all(np.diff(ld_base) >= -1e-12)
    assert isinstance(sm.logD(3.0, 4.4, None, 7.0), float)
    assert ld_acid.max() <= 3.0 + 1e-12 and ld_acid.min() >= 3.0 - sm.ION_LOGP_DROP - 1e-9


def test_logD_amphoteric_independent_sites():
    # acid pKa 4, base pKa 9: at pH 6.5 the neutral microstate is ~1e-5 -> fully penalised
    v = sm.logD(2.0, 4.0, 9.0, 6.5)
    assert 2.0 - 3.5 - 0.05 < v < 2.0 - 3.4
    # far outside both pKa windows the other site's ionisation still applies
    assert abs(sm.logD(2.0, 4.0, 9.0, 1.0) - (2.0 - 3.5)) < 0.01   # cation (acid neutral, base protonated)


def test_ionisation_fractions_match_brute_force_microstates():
    """Independent check: Boltzmann-weight the four microstates of two independent sites."""
    for pa, pb in [(4.4, None), (None, 9.5), (4.0, 9.0), (3.0, 3.5)]:
        for pH in (0.5, 2.0, 3.2, 4.0, 6.5, 9.0, 11.5):
            w_n = 1.0
            w_a = 10.0 ** (pH - pa) if pa is not None else 0.0
            w_c = 10.0 ** (pb - pH) if pb is not None else 0.0
            w_z = w_a * w_c
            tot = w_n + w_a + w_c + w_z
            fr = sm.ionisation_fractions(pa, pb, pH)
            assert isinstance(fr["neutral"], float)
            for key, w in (("neutral", w_n), ("anion", w_a), ("cation", w_c), ("zwitterion", w_z)):
                assert abs(fr[key] - w / tot) < 1e-12, (pa, pb, pH, key)
    # logD of a monoprotic acid/base from the textbook expression D = P (f_N + (1-f_N) 10^-d)
    for pH in (1.0, 3.0, 4.4, 5.5, 8.0):
        f_n = 1.0 / (1.0 + 10.0 ** (pH - 4.4))
        ref = 3.0 + math.log10(f_n + (1 - f_n) * 10.0 ** -3.5)
        assert abs(sm.logD(3.0, 4.4, None, pH) - ref) < 1e-12
        f_nb = 1.0 / (1.0 + 10.0 ** (9.5 - pH))
        refb = 3.0 + math.log10(f_nb + (1 - f_nb) * 10.0 ** -3.5)
        assert abs(sm.logD(3.0, None, 9.5, pH) - refb) < 1e-12


def test_ionisation_fractions_sum_to_one():
    pH = np.linspace(0, 14, 57)
    for pa, pb in [(4.4, None), (None, 9.5), (4.0, 9.0), (None, None)]:
        fr = sm.ionisation_fractions(pa, pb, pH)
        tot = fr["neutral"] + fr["anion"] + fr["cation"] + fr["zwitterion"]
        assert np.allclose(tot, 1.0, atol=1e-12)
        assert np.allclose(fr["ionised"], 1.0 - fr["neutral"])
        assert np.all(fr["neutral"] >= 0) and np.all(fr["neutral"] <= 1)
    fr = sm.ionisation_fractions(4.4, None, np.array([4.4]))
    assert abs(fr["neutral"][0] - 0.5) < 1e-12 and abs(fr["anion"][0] - 0.5) < 1e-12


# ------------------------------------------------------------------ 2. eluent pH
def test_eluent_pH_lookup_and_fallback():
    ph0, note0 = sm.eluent_pH(Conditions(additive="NO_SUCH_ADDITIVE"))
    assert ph0 == sm.DEFAULT_ELUENT_PH == 2.0 and note0                         # default + note
    assert sm.eluent_pH(None)[0] == 2.0 and sm.eluent_pH(None)[1]
    with additive("TEST_PH_6.8", ph=6.8) as cond:
        assert sm.eluent_pH(cond) == (6.8, "")
    with additive("TEST_NO_PH", ph=None) as cond:                               # key present, 'ph' missing
        p, note = sm.eluent_pH(cond)
        assert p == 2.0 and note
    with additive("TEST_BAD_PH", ph="not a number") as cond:
        p, note = sm.eluent_pH(cond)
        assert p == 2.0 and note
    # the stub / real module always defines TFA_0.1 with a pH
    p, note = sm.eluent_pH(Conditions())
    assert math.isfinite(p) and note == ""
    # ref_params must not raise for unknown additives
    lkw, S = sm.ref_params(lib("Ibuprofen"), Conditions(additive="NO_SUCH_ADDITIVE"))
    assert math.isfinite(lkw) and math.isfinite(S)


def test_neutral_retention_independent_of_ph():
    tol = lib("Toluene")
    with additive("TEST_A2", ph=2.0) as c2, additive("TEST_A10", ph=10.0) as c10:
        assert sm.ref_params(tol, c2) == sm.ref_params(tol, c10)
        nap = lib("Naphthalene")
        assert sm.ref_params(nap, c2) == sm.ref_params(nap, c10)


def test_acid_retention_drops_with_ph_at_eluent_level():
    for name in ("Ibuprofen", "Naproxen", "Ketoprofen", "Benzoic acid"):
        c = lib(name)
        with additive("TEST_A2", ph=2.0) as c2, additive("TEST_A7", ph=7.0) as c7:
            lo, hi = logk(c, c7, 50.0), logk(c, c2, 50.0)
        assert hi - lo > 1.0, (name, hi, lo)            # ionised: > 1 log unit lower k at 50 % ACN
        assert hi - lo < 3.0                            # but bounded by the assumed ion drop


def test_base_retention_rises_with_ph_at_eluent_level():
    for name in ("Propranolol", "Amitriptyline", "Nortriptyline", "Lidocaine", "Diphenhydramine"):
        c = lib(name)
        with additive("TEST_A2", ph=2.0) as c2, additive("TEST_A10", ph=10.0) as c10:
            lo, hi = logk(c, c2, 50.0), logk(c, c10, 50.0)
        assert hi - lo > 0.6, (name, hi, lo)            # neutral base is retained far more than the cation
        assert hi - lo < 3.0


def test_ion_pair_strength_only_helps_cations():
    base, acid, neut = lib("Propranolol"), lib("Ibuprofen"), lib("Toluene")
    with additive("TEST_IP0", ph=2.0, ion_pair_strength=0) as c0, \
            additive("TEST_IP3", ph=2.0, ion_pair_strength=3) as c3:
        d_base = logk(base, c3, 50.0) - logk(base, c0, 50.0)
        assert d_base > 0.2
        assert sm.ref_params(neut, c0) == sm.ref_params(neut, c3)
        assert sm.ref_params(acid, c0) == sm.ref_params(acid, c3)     # acid is neutral at pH 2
    # bonus is capped so that it can never exceed the ion drop itself
    with additive("TEST_IP_HUGE", ph=2.0, ion_pair_strength=1e6) as ch:
        assert math.isfinite(logk(base, ch, 50.0))
        assert sm.effective_logD(base, ch) <= base.meta["logP"] + 1e-9


# ------------------------------------------------------------------ 3. LSS parameters
def test_ref_params_formulas_neutral():
    c = lib("Toluene")
    lp = c.meta["logP"]                      # series-regularised alkylbenzene logP (experimental 2.73)
    assert lp == 2.67 and c.meta["logP_experimental"] == 2.73
    lkw, S = sm.ref_params(c, COND)
    assert abs(lkw - sm.A_LOGKW * lp - sm.B_LOGKW) < 1e-12
    assert abs(S - (0.25 * math.sqrt(c.mw) + sm.S_HYD * lp)) < 1e-12
    assert (sm.A_LOGKW, sm.B_LOGKW, sm.S_SNYDER_COEF) == (0.85, 0.0, 0.25)
    # a user compound with the recalled experimental logP follows the same formulas
    u = sm.small_molecule_compound("toluene (exp. logP)", logP=2.73, mw=c.mw)
    assert abs(sm.ref_params(u, COND)[0] - sm.A_LOGKW * 2.73) < 1e-12


def test_toluene_k_at_50pct_acn_order_2():
    k = sm.k_ref(lib("Toluene"), COND, 50.0)
    assert 1.8 <= k <= 2.6, k                 # typical textbook order for toluene on C18/ACN (recalled, not verified)
    assert 1.0 <= sm.k_ref(lib("Benzene"), COND, 50.0) <= 1.6
    lkw, S = sm.ref_params(lib("Toluene"), COND)
    assert 0.50 < lkw / S < 0.70          # toluene k = 1 at roughly 50-70 % ACN (module docstring check)
    # the documented failure of the pure Snyder rule for toluene (why S_HYD exists)
    tol = lib("Toluene")
    pure = 10 ** (0.85 * tol.meta["logP"] - 0.25 * math.sqrt(tol.mw) * 0.5)
    assert pure > 10
    pure_k1 = 100 * 0.85 * tol.meta["logP"] / (0.25 * math.sqrt(tol.mw))
    assert pure_k1 > 90                 # pure Snyder S would need ~95 % ACN for k = 1 (docstring check)
    assert abs(lkw / S * 100 - 58.7) < 0.1 and abs(S - 3.87) < 0.01     # numbers quoted in the docstring


def test_S_in_snyder_like_range_for_typical_drug_sizes():
    for name in ("Caffeine", "Paracetamol", "Ibuprofen", "Naproxen", "Ketoprofen", "Propranolol", "Lidocaine"):
        c = lib(name)
        S = sm.ref_params(c, COND)[1]
        assert 3.0 <= S <= 6.5, (name, S)
    # Snyder part scales as sqrt(M)
    c = lib("Caffeine")        # logD <= 0 -> pure Snyder base
    assert abs(sm.ref_params(c, COND)[1] - 0.25 * math.sqrt(c.mw)) < 1e-12


def test_alkylphenone_ladder_constant_increment_per_ch2():
    ks = {50.0: None, 65.0: None}
    for pct in ks:
        lk = np.array([logk(lib(n), COND, pct) for n in PHENONES])
        inc = np.diff(lk)
        assert np.all(inc > 0.12) and np.all(inc < 0.40), (pct, inc)
        assert inc.max() - inc.min() < 0.10, (pct, inc)          # nearly constant log k step per CH2
        alpha = 10 ** inc
        assert 1.3 < alpha.min() and alpha.max() < 2.4
    # increment shrinks as organic content rises (LSS: d log alpha / d phi = -dS)
    inc50 = np.diff([logk(lib(n), COND, 50.0) for n in PHENONES]).mean()
    inc65 = np.diff([logk(lib(n), COND, 65.0) for n in PHENONES]).mean()
    assert inc65 < inc50


def _ladder_logk_steps(names, pct):
    return np.diff([logk(lib(n), COND, pct) for n in names])


def test_alkylbenzene_ladder_regular_ch2_spacing():
    """Review finding: the recalled (non-additive) logP steps gave an irregular, non-monotonic CH2 spacing
    (log k steps 0.30/0.19/0.27/0.37 at 50 % ACN, spread 0.19).  With the series-regularised logP the
    ladder is regular like the other homologous series."""
    for pct in (30.0, 50.0, 65.0):
        inc = _ladder_logk_steps(ALKYLBENZENES, pct)
        assert np.all(inc > 0.12) and np.all(inc < 0.40), (pct, inc)
        assert inc.max() - inc.min() < 0.03, (pct, inc)                 # was 0.19 at 50 % ACN
        assert np.all(np.diff(inc) > -0.01), (pct, inc)                 # no step shrinks along the ladder
        alpha = 10 ** inc
        assert 1.35 < alpha.min() and alpha.max() < 2.35, (pct, alpha)
    # numbers quoted in the module docstring (50 % ACN: alpha 1.66-1.73)
    alpha50 = 10 ** _ladder_logk_steps(ALKYLBENZENES, 50.0)
    assert 1.62 < alpha50.min() and alpha50.max() < 1.78
    assert alpha50[-1] - alpha50[0] < 0.1


def test_unregularised_alkylbenzene_logP_gives_irregular_ladder_root_cause():
    """Documents the root cause: the recalled experimental logP values themselves are irregular."""
    exp = sm.ALKYLBENZENE_LOGP_EXPERIMENTAL
    assert exp == (2.13, 2.73, 3.15, 3.69, 4.38)
    assert np.allclose(np.diff(exp), [0.60, 0.42, 0.54, 0.69])
    comps = [sm.small_molecule_compound(n, logP=lp, mw=lib(n).mw) for n, lp in zip(ALKYLBENZENES, exp)]
    inc = np.diff([logk(c, COND, 50.0) for c in comps])
    assert inc.max() - inc.min() > 0.15                                   # reviewer: 0.186
    assert np.diff(inc).max() > 0.05 and np.diff(inc).min() < -0.05       # non-monotonic step sizes
    assert 1.38 < 10 ** inc.min() < 1.48 and 10 ** inc.max() > 2.0        # alpha(CH2) 1.42 ... 2.08
    # ... and the resulting retention-time gaps in the 5-95 %B / 20 min gradient (docstring: 1.9, 0.9, 1.1, 1.2 min)
    method = E.Method(column=E.Column(150, 4.6, 5.0), gradient=E.Gradient.linear(5, 95, 20), flow_mL_min=1.0)
    t = E.simulate(method, CP.build_analytes(comps, COND, 214.0)).t_R
    gaps = np.diff(t)
    assert np.allclose(gaps, [1.86, 0.92, 1.10, 1.24], atol=0.03), gaps
    assert np.diff(gaps).max() > 0.12                                      # gaps grow again: not monotone
    new_t = E.simulate(method, CP.build_analytes([lib(n) for n in ALKYLBENZENES], COND, 214.0)).t_R
    assert np.allclose(np.diff(new_t), [1.69, 1.34, 1.07, 0.91], atol=0.03), np.diff(new_t)     # docstring values


def test_alkylbenzene_logP_series_regularisation_is_a_flagged_least_squares_line():
    exp = np.array(sm.ALKYLBENZENE_LOGP_EXPERIMENTAL)
    n = np.arange(exp.size)
    slope, icpt = np.polyfit(n, exp, 1)                                   # independent recomputation
    assert abs(sm.ALKYLBENZENE_LOGP_PER_CH2 - slope) < 1e-12
    assert np.allclose(sm.ALKYLBENZENE_LOGP, np.round(icpt + slope * n, 2), atol=1e-12)
    assert abs(slope - 0.54) < 0.02                                       # consistent with the +0.54/CH2 phenone estimate
    assert np.max(np.abs(np.array(sm.ALKYLBENZENE_LOGP) - exp)) <= 0.1    # stays inside the stated +/-0.1 band
    assert np.ptp(np.diff(sm.ALKYLBENZENE_LOGP)) <= 0.011                 # regular to rounding (0.01)
    for i, name in enumerate(ALKYLBENZENES):
        e = sm.LIBRARY_SMALL[name]
        assert e["logP"] == sm.ALKYLBENZENE_LOGP[i]
        assert e["logP_experimental"] == sm.ALKYLBENZENE_LOGP_EXPERIMENTAL[i]
        assert e["logP_source"].startswith("series-regularised") and "least-squares" in e["logP_source"]
        assert str(sm.ALKYLBENZENE_LOGP_EXPERIMENTAL[i]) in e["description"]      # recalled value shown to the user
        assert e["logP_confidence"] == "medium"
        c = lib(name)
        assert c.meta["logP"] == e["logP"] and c.meta["logP_experimental"] == e["logP_experimental"]
        assert "series-regularised" in c.meta["logP_source"]
    # nothing else is silently modified: only the alkylbenzenes carry a recalled-vs-used logP pair
    for name, e in sm.LIBRARY_SMALL.items():
        assert (e["logP_experimental"] is not None) == (name in ALKYLBENZENES), name
        assert e["logP_source"].startswith("series-regularised") == (name in ALKYLBENZENES), name
    # the mix text tells the user
    d = sm.MIX_DESCRIPTIONS["Alkylbenzene ladder"]
    assert "series-regularised" in d and "irregular" in d and "0.60, 0.42, 0.54, 0.69" in d


def test_all_homologous_ladders_have_regular_log_k_steps():
    """Consistent treatment of the three ladders (review: phenone ladder regular, alkylbenzene not)."""
    for label, names in LADDERS.items():
        for pct in (30.0, 50.0, 65.0):
            inc = _ladder_logk_steps(names, pct)
            assert inc.max() - inc.min() < 0.05, (label, pct, np.round(inc, 3))   # docstring: within ~0.05
            assert np.all(inc > 0.12) and np.all(inc < 0.45), (label, pct, inc)
            a = 10 ** inc
            lo, hi = {50.0: (1.6, 1.95), 65.0: (1.38, 1.7)}.get(pct, (1.5, 2.6))
            assert lo < a.min() and a.max() < hi, (label, pct, np.round(a, 2))
        # the logP steps behind it (docstring: phenones 0.54-0.61, parabens 0.51-0.57)
    lp = lambda names: np.diff([sm.LIBRARY_SMALL[n]["logP"] for n in names])
    assert lp(PHENONES).min() > 0.535 and lp(PHENONES).max() < 0.615
    assert lp(PARABENS).min() > 0.505 and lp(PARABENS).max() < 0.575
    # rule: a ladder whose recalled logP steps vary by > 0.15 must be flagged series-regularised
    for label, names in LADDERS.items():
        spread = np.ptp(lp(names))
        flagged = all(sm.LIBRARY_SMALL[n]["logP_source"].startswith("series-regularised") for n in names)
        assert spread < 0.15 or flagged, (label, spread)


def test_ladder_gradient_gaps_shrink_monotonically():
    """Review: in a 5-95 %B / 20 min gradient the alkylbenzene gaps were 2.2/1.1/1.35/1.6 min (erratic);
    along a homologous series they should shrink (gradient compression of later, more retained members)."""
    method = E.Method(column=E.Column(150, 4.6, 5.0), gradient=E.Gradient.linear(5, 95, 20), flow_mL_min=1.0)
    for mix in ("Alkylbenzene ladder", "Alkylphenone ladder", "Paraben ladder"):
        comps = [sm.library_compound(m) for m in sm.MIXES[mix]]
        t = E.simulate(method, CP.build_analytes(comps, COND, 254.0)).t_R
        gaps = np.diff(t[1:])                                            # skip the void marker
        assert np.all(gaps > 0.5), (mix, gaps)
        assert np.all(np.diff(gaps) < 0.05), (mix, gaps)                # non-increasing (tolerance 0.05 min)
        if mix == "Alkylbenzene ladder":
            assert np.all(np.diff(gaps) < 0.0), gaps                    # strictly shrinking
            assert 0.3 < gaps[-1] / gaps[0] < 0.9, gaps


def test_retention_order_follows_logP_for_neutral_aromatics():
    names = ["Acetophenone", "Benzene", "Toluene", "Naphthalene", "Biphenyl"]
    ks = [logk(lib(n), COND, 50.0) for n in names]
    lp = [lib(n).meta["logP"] for n in names]
    assert [names[i] for i in np.argsort(ks)] == [names[i] for i in np.argsort(lp)]


def test_meta_overrides():
    c = sm.small_molecule_compound("X", logP=3.0, mw=200.0, log_kw_ref=2.0, S_ref=3.3)
    assert sm.ref_params(c, COND) == (2.0, 3.3)
    c2 = sm.small_molecule_compound("Y", logP=3.0, mw=200.0, pKa_acid=4.0, ion_logP_drop=1.0)
    with additive("TEST_A9", ph=9.0) as c9:
        d = sm.effective_logD(c2, c9)
    assert abs(d - 2.0) < 1e-3                                    # 3.0 - 1.0 for the fully ionised form


# ------------------------------------------------------------------ 4. void marker
def test_void_marker_params_and_flag():
    u = lib("Uracil")
    assert u.meta["void_marker"] is True and u.kind == "small"
    assert sm.ref_params(u, COND) == (sm.VOID_LOG_KW, sm.VOID_S) == (-4.0, 1.0)
    with additive("TEST_A10", ph=10.0) as c10:
        assert sm.ref_params(u, c10) == (-4.0, 1.0)               # pH-independent
    assert lib("Toluene").meta["void_marker"] is False


def test_void_marker_elutes_at_t0_in_simulation():
    method = E.Method(column=E.Column(150, 4.6, 5.0), gradient=E.Gradient.linear(5, 95, 20), flow_mL_min=1.0)
    comps = [lib("Uracil"), lib("Acetophenone"), lib("Toluene")]
    an = CP.build_analytes(comps, COND, 254.0)
    u = an[0]
    assert u.meta["void_marker"] is True and u.log_kw < -3.0 and u.S <= 2.0
    sim = E.simulate(method, an)
    assert abs(sim.t_R[0] - sim.t0) / sim.t0 < 0.02, (sim.t_R[0], sim.t0)
    assert sim.k0[0] < 1e-2
    assert sim.t_R[1] > sim.t_R[0] + 1.0 and sim.t_R[2] > sim.t_R[1]


# ------------------------------------------------------------------ 5. library
REQUIRED_KEYS = ("smiles", "mw", "logP", "logP_source", "logP_confidence", "logP_experimental", "model_warning",
                 "pKa_acid", "pKa_base", "pKa_source", "pKa_confidence", "category", "description", "uv",
                 "epsilon_254", "uv_confidence", "void_marker", "mw_source")


def test_library_size_names_and_required_entries():
    assert len(sm.LIBRARY_SMALL) >= 25
    names = list(sm.LIBRARY_SMALL)
    assert len({n.lower() for n in names}) == len(names)
    smiles = [e["smiles"] for e in sm.LIBRARY_SMALL.values()]
    assert len(set(smiles)) == len(smiles)
    required = (["Uracil", "Caffeine", "Theophylline", "Paracetamol", "Phenol", "Ibuprofen", "Naproxen",
                 "Ketoprofen", "Benzoic acid", "Propranolol", "Amitriptyline", "Nortriptyline", "Lidocaine"]
                + PHENONES + ALKYLBENZENES)
    for n in required:
        assert n in sm.LIBRARY_SMALL, n
    assert sum(e["void_marker"] for e in sm.LIBRARY_SMALL.values()) == 1


def test_library_entry_schema():
    for n, e in sm.LIBRARY_SMALL.items():
        for k in REQUIRED_KEYS:
            assert k in e, (n, k)
        assert e["category"] in sm.LIBRARY_CATEGORIES, (n, e["category"])
        assert e["logP_confidence"] in ("high", "medium", "approx"), n
        assert e["logP_source"] and e["description"] and e["mw_source"]
        assert math.isfinite(e["logP"]) and e["mw"] > 0
        assert e["uv_confidence"] == "illustrative"
        assert set(e["uv"]) == {214.0, 254.0, 280.0} and all(v > 0 for v in e["uv"].values())
        assert e["epsilon_254"] == e["uv"][254.0]
        for key in ("pKa_acid", "pKa_base"):
            v = e[key]
            assert v is None or (isinstance(v, float) and 0.0 < v < 14.0), (n, key, v)
        if e["pKa_acid"] is not None or e["pKa_base"] is not None:
            assert e["pKa_confidence"] in ("high", "medium", "approx"), n
        # acid/base labelling consistent with the category
        if e["category"] == "acid":
            assert e["pKa_acid"] is not None and e["pKa_base"] is None, n
        if e["category"] == "base":
            assert e["pKa_base"] is not None and e["pKa_acid"] is None, n
        if e["logP_confidence"] == "approx" and "estimated" in e["logP_source"]:
            assert n in ("Hexanophenone", "Heptanophenone", "Octanophenone")
        assert e["model_warning"] is None or (isinstance(e["model_warning"], str) and len(e["model_warning"]) > 80), n
        assert e["logP_experimental"] is None or math.isfinite(e["logP_experimental"]), n


def test_library_mw_equals_rdkit_average_mw():
    if Chem is None:
        return
    for n, e in sm.LIBRARY_SMALL.items():
        mol = Chem.MolFromSmiles(e["smiles"])
        assert mol is not None, f"{n}: SMILES does not parse"
        mw = Descriptors.MolWt(mol)
        assert abs(mw - e["mw"]) <= 0.05, (n, e["mw"], mw)


def test_library_logP_vs_crippen_report():
    """Informational: print/warn (never fail) when experimental logP and RDKit Crippen differ by > 1.5."""
    if Chem is None:
        return
    flagged = []
    rows = []
    for n, e in sm.LIBRARY_SMALL.items():
        crip = Crippen.MolLogP(Chem.MolFromSmiles(e["smiles"]))
        d = e["logP"] - crip
        rows.append((n, e["logP"], crip, d))
        if abs(d) > 1.5:
            flagged.append((n, e["logP"], round(crip, 2), round(d, 2)))
    assert len(rows) == len(sm.LIBRARY_SMALL)
    if flagged:
        warnings.warn(f"experimental logP deviates from Crippen by > 1.5 units: {flagged} -- double check", UserWarning)
    # sanity (not a validation): overall agreement should be rough but real
    dev = np.array([r[3] for r in rows])
    assert abs(dev.mean()) < 0.7 and np.sqrt((dev ** 2).mean()) < 1.0, (dev.mean(), np.sqrt((dev ** 2).mean()))


def test_library_stereo_smiles_have_expected_labels():
    """Naproxen is the (S)-enantiomer; steroids carry their natural configuration."""
    if Chem is None:
        return
    def cip(name):
        m = Chem.MolFromSmiles(sm.LIBRARY_SMALL[name]["smiles"])
        return sorted(l for _, l in Chem.FindMolChiralCenters(m, useLegacyImplementation=False))
    assert cip("Naproxen") == ["S"]
    assert cip("Testosterone") == sorted("RSRSSS")          # 8R,9S,10R,13S,14S,17S
    assert cip("Progesterone") == sorted("SSRSSS")          # 8S,9S,10R,13S,14S,17S
    assert cip("Hydrocortisone") == sorted("SSRSSSR")       # 8S,9S,10R,11S,13S,14S,17R


def test_library_compound_factory():
    c = sm.library_compound("Ibuprofen", amount_nmol=2.5)
    assert isinstance(c, CP.Compound) and c.kind == "small" and c.amount_nmol == 2.5
    assert c.meta["logP"] == 3.97 and c.meta["pKa_acid"] == 4.4 and c.meta["pKa_base"] is None
    assert c.meta["library_key"] == "Ibuprofen" and c.meta["smiles"]
    assert c.meta["logP_experimental"] is None and c.meta["model_warning"] is None
    assert abs(c.mw - 206.28) < 0.01
    # case-insensitive, fresh objects, no shared mutable state with the library
    c2 = sm.library_compound("ibuprofen")
    assert c2 is not c and c2.meta["uv"] is not c.meta["uv"]
    c.meta["uv"][254.0] = 1.0
    c.meta["logP"] = -99
    assert sm.LIBRARY_SMALL["Ibuprofen"]["uv"][254.0] != 1.0 and sm.LIBRARY_SMALL["Ibuprofen"]["logP"] == 3.97
    try:
        sm.library_compound("Ibuprofn")
        raise AssertionError("expected KeyError")
    except KeyError as exc:
        assert "Ibuprofen" in str(exc)
    assert sm.library_names("alkylphenone") == PHENONES
    assert "Uracil" in sm.library_names("void marker")


def test_mixes():
    for key in ("Neutral test mix", "Alkylphenone ladder", "Acids & bases (pH demo)", "Drug-like mix"):
        assert key in sm.MIXES
    assert set(sm.MIXES) == set(sm.MIX_DESCRIPTIONS)
    for name, members in sm.MIXES.items():
        assert len(members) >= 4 and len(set(members)) == len(members), name
        assert "Uracil" in members, name
        for m in members:
            assert m in sm.LIBRARY_SMALL, (name, m)
    assert sm.MIXES["Alkylphenone ladder"][1:] == PHENONES
    ab = sm.MIXES["Acids & bases (pH demo)"]
    cats = {sm.LIBRARY_SMALL[m]["category"] for m in ab}
    assert {"acid", "base"} <= cats


# ------------------------------------------------------------------ 5b. documented limits for polar solutes
REVIEWED_POLAR = ("Caffeine", "Theophylline", "Paracetamol", "Hydrocortisone")


def _logk_at(name, pct, cond=COND):
    return logk(lib(name), cond, pct)


def test_polar_limits_documented_in_docstring_are_true_for_the_model():
    """Review finding 2.  Every numerical/qualitative claim made about the polar-solute failures in the module
    docstring and in the warning texts is asserted here, so the docs cannot go stale if constants change."""
    phi = np.linspace(0.0, 1.0, 101)
    caf, thp, par = (lib(n) for n in ("Caffeine", "Theophylline", "Paracetamol"))
    lc, Sc = sm.ref_params(caf, COND)
    lt, St = sm.ref_params(thp, COND)
    lp_, Sp = sm.ref_params(par, COND)
    # (a) k < 1 even in pure water for the xanthines (log kw < 0), k = 0.87 / 0.96 as quoted
    assert lc < 0 and lt < 0 and lp_ > 0
    assert abs(10 ** lc - 0.87) < 0.005 and abs(10 ** lt - 0.96) < 0.005
    assert abs(lt - (-0.02)) < 0.005 and abs(lc - (-0.06)) < 0.005 and abs(lp_ - 0.39) < 0.005
    assert abs(St - 3.36) < 0.005 and abs(Sc - 3.48) < 0.005
    # (b) the ORDER is reversed vs typical C18 (xanthines/paracetamol AFTER caffeine) at EVERY composition
    assert np.all((lt - St * phi) > (lc - Sc * phi))
    assert np.all((lp_ - Sp * phi) > (lc - Sc * phi))
    # (c) hydrocortisone numbers
    lh, Sh = sm.ref_params(lib("Hydrocortisone"), COND)
    assert abs(Sh - 5.65) < 0.005 and abs(lh - 1.37) < 0.005
    k = lambda n, pct: 10 ** _logk_at(n, pct)
    assert abs(k("Hydrocortisone", 35.0) - 0.25) < 0.005 and abs(k("Hydrocortisone", 50.0) - 0.035) < 0.001
    assert abs(100 * lh / Sh - 24.2) < 0.1                                     # k = 1 at ~24 % ACN
    assert abs(k("Testosterone", 35.0) - 5.0) < 0.1 and abs(k("Testosterone", 50.0) - 0.61) < 0.02
    gap = _logk_at("Testosterone", 50.0) - _logk_at("Hydrocortisone", 50.0)
    assert 1.15 < gap < 1.3 and 14 < 10 ** gap < 20                            # "~ 1.2 log units, factor ~ 17"
    # (d) four of the eight 'Drug-like mix' members have k <= 0.06 at 50 % ACN (void marker incl.)
    low = [n for n in sm.MIXES["Drug-like mix"] if n == "Uracil" or k(n, 50.0) <= 0.06]
    assert sorted(low) == sorted(["Uracil", "Paracetamol", "Caffeine", "Hydrocortisone"])
    assert all(k(n, 50.0) > 0.25 for n in ("Carbamazepine", "Diazepam", "Testosterone", "Progesterone"))
    # (e) polar base at pH 2: metoprolol k ~ 1 at 5 % ACN and < 0.1 at 50 %
    assert 0.8 < k("Metoprolol", 5.0) < 1.5 and k("Metoprolol", 50.0) < 0.1
    # (f) b = 0: with logD_eff <= 0 log kw can never exceed 0 (the root cause stated in the docstring)
    assert sm.B_LOGKW == 0.0 and sm.A_LOGKW > 0


def test_polar_pairs_elution_order_reversed_in_gradient_simulation():
    """The reversal is visible in an engine run (5-95 %B / 20 min); the docs say so."""
    method = E.Method(column=E.Column(150, 4.6, 5.0), gradient=E.Gradient.linear(5, 95, 20), flow_mL_min=1.0)
    names = ["Uracil", "Caffeine", "Theophylline", "Paracetamol", "Hydrocortisone", "Testosterone"]
    sim = E.simulate(method, CP.build_analytes([lib(n) for n in names], COND, 254.0))
    t = dict(zip(names, sim.t_R))
    assert t["Caffeine"] < t["Theophylline"] < t["Paracetamol"]                # reversed vs typical C18 (documented)
    assert t["Caffeine"] - sim.t0 < 1.0 and t["Testosterone"] - sim.t0 > 8.0      # caffeine essentially at the front
    assert t["Hydrocortisone"] < t["Testosterone"] - 4.0                       # ... and the steroid pair is over-spread


def test_reviewed_polar_entries_carry_model_warnings_matching_the_model():
    for n in REVIEWED_POLAR + ("Metoprolol",):
        w = sm.LIBRARY_SMALL[n]["model_warning"]
        assert isinstance(w, str) and len(w) > 150, n
        assert lib(n).meta["model_warning"] == w
        assert "not measured" in w or "not quantified" in w, n                    # honest about the evidence
        assert "model" in sm.LIBRARY_SMALL[n]["description"] .lower() and "warning" in sm.LIBRARY_SMALL[n]["description"], n
    # statements about the reversed order
    caf, thp, par = (sm.LIBRARY_SMALL[n]["model_warning"] for n in ("Caffeine", "Theophylline", "Paracetamol"))
    assert "BEFORE theophylline and paracetamol" in caf and "AFTER" in caf
    assert "AFTER caffeine" in thp and "BEFORE caffeine" in thp and "reverses" in thp
    assert "AFTER caffeine" in par and "BEFORE caffeine" in par
    assert "k < 1" in caf and "pure water" in caf and "pure water" in thp
    hc = sm.LIBRARY_SMALL["Hydrocortisone"]["model_warning"]
    assert "under-retained" in hc and "50 % ACN" in hc and "testosterone" in hc and "23-fold" in hc
    assert "S = 5.4" in hc and "log kw = 1.37" in hc
    assert "ion drop" in sm.LIBRARY_SMALL["Metoprolol"]["model_warning"]
    # neutral lipophilic and ionisation-lesson compounds carry no such warning
    for n in ("Toluene", "Naphthalene", "Testosterone", "Progesterone", "Ibuprofen", "Benzoic acid", "Uracil"):
        assert sm.LIBRARY_SMALL[n]["model_warning"] is None, n
    # the mix text states the limits
    d = sm.MIX_DESCRIPTIONS["Drug-like mix"]
    for needle in ("KNOWN MODEL LIMITS", "unretained even in pure water", "AFTER caffeine", "BEFORE caffeine",
                   "hydrocortisone is strongly under-retained", "four of the eight", "t0", "not measured"):
        assert needle in d, needle
    # module docstring states them too
    doc = sm.__doc__
    for needle in ("ORDER of the headline polar pairs is reversed", "theophylline AFTER caffeine",
                   "paracetamol AFTER caffeine", "hydrocortisone", "k = 1 at 24 % ACN", "model_warnings",
                   "Homologous series", "series-regularised", "b = 0"):
        assert needle in doc, needle


def test_model_warnings_flags_library_polar_compounds_not_lipophilic_ones():
    flagged = {n: [w["code"] for w in sm.model_warnings(lib(n), COND)] for n in sm.LIBRARY_SMALL}
    for n in REVIEWED_POLAR:                                                     # reviewer's four are all flagged
        assert flagged[n], n
    assert set(flagged["Caffeine"]) == {"unretained_in_water", "polar_order"}
    assert set(flagged["Theophylline"]) == {"unretained_in_water", "polar_order"}
    assert flagged["Paracetamol"] == ["polar_order"]
    assert flagged["Hydrocortisone"] == ["large_polar_underretained"]
    assert flagged["Metoprolol"] == ["polar_cation"] and flagged["Lidocaine"] == ["polar_cation"]
    expected = set(REVIEWED_POLAR) | {"Metoprolol", "Lidocaine"}
    assert {n for n, v in flagged.items() if v} == expected                      # nothing else is flagged at pH 2
    for w in sm.model_warnings(lib("Caffeine"), COND):
        assert w["level"] == "warn" and set(w) == {"code", "level", "text"} and len(w["text"]) > 80
        assert w["text"].isascii()
    # strongly ionised anions (the pH lesson) are never flagged, nor is the void marker
    with additive("TEST_A7", ph=7.0) as c7, additive("TEST_A10", ph=10.0) as c10:
        for n in ("Ibuprofen", "Benzoic acid", "Naproxen", "Ketoprofen", "Uracil", "Methylparaben"):
            assert sm.model_warnings(lib(n), c7) == [] and sm.model_warnings(lib(n), c10) == [], n
        # a protonated polar base is flagged while protonated (pH 7) but not once neutral (pH 10)
        assert [w["code"] for w in sm.model_warnings(lib("Metoprolol"), c7)] == ["polar_cation"]
        assert sm.model_warnings(lib("Metoprolol"), c10) == []
        # the neutral polar xanthine stays flagged at any pH
        assert sm.model_warnings(lib("Caffeine"), c7) and sm.model_warnings(lib("Caffeine"), c10)
    assert sm.model_warnings(lib("Caffeine"), None)                              # cond=None -> default eluent pH


def test_model_warnings_user_compounds_thresholds_and_overrides():
    codes = lambda c, cond=COND: sorted(w["code"] for w in sm.model_warnings(c, cond))
    mk = sm.small_molecule_compound
    assert codes(mk("polar", logP=-0.5, mw=150.0)) == ["polar_order", "unretained_in_water"]
    assert codes(mk("log kw = 0", logP=0.0, mw=150.0)) == ["polar_order"]           # k = 1 in water is not < 1
    assert codes(mk("lipophilic", logP=3.0, mw=200.0)) == []
    assert codes(mk("edge-in", logP=0.95, mw=200.0)) == ["polar_order"]             # logD 0.95 < 1.0, log kw > 0
    assert codes(mk("edge-out", logP=1.05, mw=200.0)) == []
    assert sm.POLAR_LOGD_LIMIT == 1.0
    assert codes(mk("big polar", logP=1.5, mw=450.0)) == ["large_polar_underretained"]
    assert codes(mk("big, logD just under limit", logP=2.4, mw=350.0)) == ["large_polar_underretained"]
    assert codes(mk("big lipophilic", logP=3.0, mw=350.0)) == []
    assert codes(mk("mid-size polar", logP=1.5, mw=290.0)) == []                    # below the 300 Da threshold
    big = mk("big polar", logP=1.5, mw=450.0)
    assert sm.model_warnings(mk("big polar S given", logP=1.5, mw=450.0, S_ref=4.0), COND) == []
    assert sm.model_warnings(mk("kw given", logP=0.0, mw=450.0, log_kw_ref=1.0, S_ref=3.0), COND) == []
    assert sm.model_warnings(mk("kw only", logP=0.0, mw=150.0, log_kw_ref=1.0), COND) == []   # measured value wins
    k50 = sm.k_ref(big, COND, 50.0)
    txt = sm.model_warnings(big, COND)[0]["text"]
    assert "MW 450" in txt and f"{k50:.2g}" in txt                                # numbers in the text are the model's
    # amphiprotic user compound: base protonated at pH 2 -> polar_cation, neutral at pH 10 -> not flagged
    base = mk("polar base", logP=1.5, mw=200.0, pKa_base=9.5)
    with additive("TEST_A10", ph=10.0) as c10:
        assert codes(base) == ["polar_cation"] and codes(base, c10) == []
    # polar acid: neutral (and flagged) at pH 2, ionised (the pH lesson, not flagged) at pH 7
    acid = mk("polar acid", logP=0.5, mw=180.0, pKa_acid=4.0)
    with additive("TEST_A7", ph=7.0) as c7:
        assert codes(acid) == ["polar_order"] and codes(acid, c7) == []
    for bad in (CP.Compound("p", "peptide", 1000.0), CP.Compound("nolp", "small", 150.0)):
        try:
            sm.model_warnings(bad, COND)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


def test_explain_retention_reports_warnings():
    ex = sm.explain_retention(lib("Caffeine"), COND, 50.0)
    assert len(ex["warnings"]) == 2 and ex["model_warning"] == sm.LIBRARY_SMALL["Caffeine"]["model_warning"]
    cautions = [ln for ln in ex["lines"] if ln.startswith("Caution:")]
    assert len(cautions) == 2 and all(any(w in ln for ln in cautions) for w in ex["warnings"])
    ex = sm.explain_retention(lib("Hydrocortisone"), COND, 50.0)
    assert [ln for ln in ex["lines"] if "Large polar solute" in ln]
    for n in ("Toluene", "Testosterone", "Uracil"):
        ex = sm.explain_retention(lib(n), COND, 50.0)
        assert ex["warnings"] == [] and not any(ln.startswith("Caution:") for ln in ex["lines"]), n
        assert ex["model_warning"] is None
    # existing keys unchanged
    for key in ("pH", "pH_note", "logP", "pKa_acid", "pKa_base", "frac_neutral", "frac_anion", "frac_cation",
                "logD_eff", "log_kw", "S", "pct_b", "k_at_pct_b", "pct_b_for_k1", "lines"):
        assert key in ex


# ------------------------------------------------------------------ 6. integration with engine
def test_all_library_compounds_give_valid_analytes_and_simulate():
    method = E.Method(column=E.Column(150, 4.6, 5.0), gradient=E.Gradient.linear(5, 95, 20), flow_mL_min=1.0)
    comps = [sm.library_compound(n) for n in sm.LIBRARY_SMALL]
    for det in (214.0, 254.0):
        an = CP.build_analytes(comps, COND, det)
        for a in an:
            assert math.isfinite(a.log_kw) and 0.5 <= a.S <= 300.0 and a.epsilon > 0 and a.kind == "small"
        sim = E.simulate(method, an)
        assert np.all(np.isfinite(sim.t_R)) and np.all(sim.t_R >= sim.t0 - 1e-9)


def test_mixes_simulate_with_expected_order():
    method = E.Method(column=E.Column(150, 4.6, 5.0), gradient=E.Gradient.linear(5, 95, 20), flow_mL_min=1.0)
    for name, members in sm.MIXES.items():
        comps = [sm.library_compound(m) for m in members]
        sim = E.simulate(method, CP.build_analytes(comps, COND, 254.0))
        assert sim.t_R[0] == sim.t_R.min(), name                       # void marker first
    comps = [sm.library_compound(m) for m in sm.MIXES["Alkylphenone ladder"]]
    sim = E.simulate(method, CP.build_analytes(comps, COND, 254.0))
    assert np.all(np.diff(sim.t_R) > 0)                                # ladder elutes in carbon-number order
    assert sim.min_rs > 1.5                                           # and is well resolved in a 20 min gradient


def test_ph_changes_elution_order_in_simulation():
    method = E.Method(column=E.Column(150, 4.6, 5.0), gradient=E.Gradient.linear(5, 95, 20), flow_mL_min=1.0)
    names = ["Ibuprofen", "Naphthalene", "Propranolol"]
    comps = [sm.library_compound(n) for n in names]
    with additive("TEST_A2", ph=2.0) as c2, additive("TEST_A7", ph=7.0) as c7, additive("TEST_A10", ph=10.0) as c10:
        t2 = E.simulate(method, CP.build_analytes(comps, c2)).t_R
        t7 = E.simulate(method, CP.build_analytes(comps, c7)).t_R
        t10 = E.simulate(method, CP.build_analytes(comps, c10)).t_R
    assert t7[0] < t2[0] - 2.0                     # ibuprofen elutes much earlier when ionised
    assert t10[0] < t2[0] - 2.0
    assert t10[2] > t2[2] + 2.0                    # propranolol elutes much later as the neutral base
    # neutral naphthalene: any shift comes only from phases.condition_modifiers, far smaller than the pH effect
    assert abs(t7[1] - t2[1]) < 0.25 * abs(t7[0] - t2[0])


# ------------------------------------------------------------------ 7. ph_scan
def test_ph_scan_structure_and_consistency():
    pH = np.linspace(1.5, 11.0, 39)
    for name in ("Ibuprofen", "Propranolol", "Toluene", "Uracil"):
        c = lib(name)
        sc = sm.ph_scan(c, COND, pH, pct_b=50.0)
        for key in ("pH", "logk", "k", "logD", "log_kw", "S", "frac_neutral", "frac_anion", "frac_cation",
                    "frac_zwitterion", "frac_ionised"):
            assert isinstance(sc[key], np.ndarray) and sc[key].shape == pH.shape, (name, key)
        assert np.allclose(sc["k"], 10 ** sc["logk"])
        assert np.allclose(sc["frac_neutral"] + sc["frac_anion"] + sc["frac_cation"] + sc["frac_zwitterion"], 1.0)
        assert sc["pct_b"] == 50.0 and sc["note"] and sc["name"] == name
        assert np.all(np.isfinite(sc["logk"]))
        # at the eluent pH the scan equals ref_params
        p_el = sm.eluent_pH(COND)[0]
        one = sm.ph_scan(c, COND, [p_el], 50.0)["logk"][0]
        assert abs(one - logk(c, COND, 50.0)) < 1e-12
    assert sm.ph_scan(lib("Toluene"), COND, None)["pH"].size > 50      # default grid
    sc = sm.ph_scan(lib("Ibuprofen"), COND, pH)
    assert sc["eluent_pH"] == sm.eluent_pH(COND)[0] and sc["eluent_pH_note"] == ""
    sc = sm.ph_scan(lib("Ibuprofen"), Conditions(additive="NO_SUCH_ADDITIVE"), pH)
    assert sc["eluent_pH"] == 2.0 and sc["eluent_pH_note"]


def test_ph_scan_directions_and_plateaus():
    pH = np.linspace(1.5, 11.5, 101)
    ac = sm.ph_scan(lib("Ibuprofen"), COND, pH, 50.0)
    ba = sm.ph_scan(lib("Propranolol"), COND, pH, 50.0)
    ne = sm.ph_scan(lib("Toluene"), COND, pH, 50.0)
    un = sm.ph_scan(lib("Uracil"), COND, pH, 50.0)
    assert np.all(np.diff(ac["logk"]) <= 1e-12)                    # acid: log k decreases with pH
    assert np.all(np.diff(ba["logk"]) >= -1e-12)                   # base: log k increases with pH
    assert np.ptp(ne["logk"]) < 1e-12 and np.ptp(un["logk"]) < 1e-12
    assert abs(un["logk"][0] - (sm.VOID_LOG_KW - sm.VOID_S * 0.5)) < 1e-12
    # acid plateau at low pH equals the neutral-form value, high-pH plateau is the ionised form
    assert abs(ac["logk"][0] - ac["logk_neutral"]) < 0.01
    assert ac["logk_neutral"] - ac["logk"][-1] > 1.0
    # acid ionisation: 50 % at pKa
    i = np.argmin(np.abs(pH - 4.4))
    assert abs(ac["frac_neutral"][i] - 0.5) < 0.05
    # base plateau at high pH: neutral form
    assert abs(ba["logk"][-1] - ba["logk_neutral"]) < 0.05
    # the neutral-form plateau of an acid and base are logP-driven: higher logP -> higher k
    assert lib("Amitriptyline").meta["logP"] > lib("Propranolol").meta["logP"]
    amit = sm.ph_scan(lib("Amitriptyline"), COND, [11.0], 50.0)["logk"][0]
    assert amit > ba["logk"][-1]


def test_ph_scan_validation_and_pct_b_effect():
    c = lib("Ibuprofen")
    for bad in ([], [float("nan")], [1.0, float("inf")]):
        try:
            sm.ph_scan(c, COND, bad)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass
    try:
        sm.ph_scan(c, COND, [3.0], pct_b=120.0)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    lo = sm.ph_scan(c, COND, [3.0], pct_b=30.0)["logk"][0]
    hi = sm.ph_scan(c, COND, [3.0], pct_b=70.0)["logk"][0]
    assert lo > hi                                           # more organic -> less retention


# ------------------------------------------------------------------ 8. epsilon
def test_epsilon_at_library_and_dispatch():
    for n in sm.LIBRARY_SMALL:
        c = lib(n)
        for nm in (190.0, 214.0, 220.0, 254.0, 266.0, 280.0, 300.0, 340.0, 400.0):
            v = sm.epsilon_at(c, nm)
            assert math.isfinite(v) and v > 0, (n, nm)
            assert abs(CP.epsilon_at(c, nm) - v) < 1e-9
        for nm in (214.0, 254.0, 280.0):
            assert abs(sm.epsilon_at(c, nm) - sm.LIBRARY_SMALL[n]["uv"][nm]) < 1e-6 * sm.LIBRARY_SMALL[n]["uv"][nm]


def test_epsilon_physical_trends_and_interpolation():
    ben, aph = lib("Benzene"), lib("Acetophenone")
    assert sm.epsilon_at(ben, 254.0) < 1000 < sm.epsilon_at(aph, 254.0)        # weak vs strong 254 nm absorber
    assert sm.epsilon_at(ben, 214.0) > 5 * sm.epsilon_at(ben, 254.0)           # benzenoid: far stronger at 214
    # between nodes: log-linear interpolation stays within the node values
    c = lib("Caffeine")
    v = sm.epsilon_at(c, 267.0)
    lo, hi = sorted((sm.epsilon_at(c, 254.0), sm.epsilon_at(c, 280.0)))
    assert lo <= v <= hi
    # long-wavelength decay beyond the last point: one decade per 30 nm
    assert abs(sm.epsilon_at(c, 310.0) - sm.epsilon_at(c, 280.0) / 10.0) < 1e-6 * sm.epsilon_at(c, 280.0)
    # held constant below the shortest tabulated wavelength
    assert sm.epsilon_at(c, 200.0) == sm.epsilon_at(c, 214.0)


def test_epsilon_fallback_for_user_compound():
    c = sm.small_molecule_compound("generic", logP=2.0, mw=180.0)
    assert sm.epsilon_at(c, 254.0) == sm.DEFAULT_EPS_254 == 10000.0
    c = sm.small_molecule_compound("generic2", logP=2.0, mw=180.0, epsilon_254=12345.0)
    assert sm.epsilon_at(c, 254.0) == 12345.0 and sm.epsilon_at(c, 214.0) == 12345.0
    c = sm.small_molecule_compound("generic3", logP=2.0, mw=180.0, uv={214.0: 20000.0, 254.0: 5000.0})
    assert abs(sm.epsilon_at(c, 234.0) - math.sqrt(20000.0 * 5000.0)) < 1e-6 * 1e4


# ------------------------------------------------------------------ 9. constructor validation, misc
def test_small_molecule_compound_validation_and_meta():
    c = sm.small_molecule_compound("Foo", logP=1.5, mw=150.0, pKa_acid=4.0, pKa_base=9.0, epsilon_254=8000,
                                   amount_nmol=3.0, tailing_s=1.5, color="#123456", custom="x")
    assert c.kind == "small" and c.mw == 150.0 and c.amount_nmol == 3.0 and c.tailing_s == 1.5 and c.color == "#123456"
    m = c.meta
    assert m["logP"] == 1.5 and m["pKa_acid"] == 4.0 and m["pKa_base"] == 9.0 and m["epsilon_254"] == 8000.0
    assert m["void_marker"] is False and m["custom"] == "x" and "tailing_s" not in m and "color" not in m
    for kw in (dict(mw=0.0), dict(mw=-5.0), dict(mw=float("nan")), dict(logP=float("nan")), dict(logP=float("inf")),
               dict(pKa_acid=float("nan")), dict(pKa_base="abc"), dict(epsilon_254=-1.0), dict(amount_nmol=-1.0)):
        args = dict(logP=1.0, mw=100.0)
        args.update(kw)
        try:
            sm.small_molecule_compound("bad", **args)
            raise AssertionError(f"expected ValueError for {kw}")
        except ValueError:
            pass
    try:
        sm.small_molecule_compound("", logP=1.0, mw=100.0)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    # ref_params on a compound lacking logP / wrong kind gives a clear error
    try:
        sm.ref_params(CP.Compound("p", "peptide", 1000.0), COND)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    try:
        sm.ref_params(CP.Compound("nolp", "small", 150.0), COND)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "logP" in str(exc)


def test_explain_retention_and_determinism():
    c = lib("Ibuprofen")
    with additive("TEST_A7", ph=7.0) as c7:
        ex = sm.explain_retention(c, c7, 50.0)
    assert ex["pH"] == 7.0 and ex["frac_anion"] > 0.99 and ex["lines"]
    assert ex["logD_eff"] < c.meta["logP"] - 2.0
    assert abs(ex["k_at_pct_b"] - 10 ** (ex["log_kw"] - ex["S"] * 0.5)) < 1e-12
    assert any("Void" in ln for ln in sm.explain_retention(lib("Uracil"), COND)["lines"])
    ex2 = sm.explain_retention(lib("Toluene"), Conditions(additive="NO_SUCH_ADDITIVE"))
    assert ex2["pH_note"] and any("Note:" in ln for ln in ex2["lines"])
    a = [sm.ref_params(lib(n), COND) for n in sm.LIBRARY_SMALL]
    b = [sm.ref_params(lib(n), COND) for n in sm.LIBRARY_SMALL]
    assert a == b


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items(), key=lambda kv: kv[1].__code__.co_firstlineno
                                if callable(kv[1]) and hasattr(kv[1], "__code__") else 0)
           if k.startswith("test_") and callable(v)]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        for fn in fns:
            fn()
            print(f"PASS  {fn.__name__}")
    for w in rec:
        print("WARNING:", w.message)
    print(f"\n{len(fns)} smallmol tests passed")
