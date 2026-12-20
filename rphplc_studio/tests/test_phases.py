"""Tests for rplc/phases.py (catalogue + condition modifiers + method builder).

Run:  cd rphplc_studio && PYTHONPATH=. python -m pytest tests/test_phases.py -q
  or  python tests/test_phases.py

Tolerance bands used for the pressure checks (generic classes, +/-30 % physics model):
  4.6x150 mm 5 um,   1.0 mL/min, 50 % ACN, 25-40 degC  ->  60-100 bar   (task target)
  2.1x100 mm 1.7 um, 0.4 mL/min, 50 % ACN, 25-40 degC  -> 350-550 bar   (task target)
  every preset at its defaults: gradient maximum between 5 bar and 85 % of min(column, instrument) limit.
pyteomics / biopython are not needed here; RDKit (verification only) is used for molar masses of
the acids in the pH self-consistency check and is skipped if unavailable.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from rplc import engine
from rplc import physics as ph
from rplc import phases as P
from rplc.phases import Conditions

KINDS = ("small", "peptide", "protein")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _walk_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk_strings(k)
            yield from _walk_strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk_strings(v)


def _toy(kind):
    return {"small": (2.5, 5.0, 300.0), "peptide": (7.0, 15.0, 2000.0),
            "protein": (16.0, 40.0, 25000.0)}[kind]


def _analyte(cond, kind, name="toy"):
    lkw, s, mw = _toy(kind)
    d, sc = P.condition_modifiers(cond, kind)
    return engine.Analyte(name, lkw + d, s * sc, mw=mw, kind=kind)


def _isocratic_pressure(column_key, flow, temp, pct_b=50.0, organic="ACN"):
    m = P.make_method(column_key, None, flow_mL_min=flow, temp_C=temp, organic=organic,
                      gradient=engine.Gradient.isocratic(pct_b, 10.0))
    a = engine.Analyte("x", 1.0, 4.0, mw=300.0, kind="small")
    _, dp = engine.simulate(m, [a]).pressure_trace()
    return float(dp.max())


# --------------------------------------------------------------------------- #
# Conditions / schema
# --------------------------------------------------------------------------- #
def test_conditions_contract():
    c = Conditions()
    assert (c.ligand, c.organic, c.additive, c.temp_C, c.cal) == ("C18", "ACN", "TFA_0.1", 30.0, (1.0, 0.0))
    with pytest.raises(Exception):
        c.ligand = "C8"          # frozen
    assert P.REF_TEMP_C == 25.0


def test_ligands_schema():
    assert set(P.LIGANDS) == {"C18", "C8", "C4", "PHENYL", "POLYMER"}
    req = {"label", "carbon_load_pct", "ph_min", "ph_max", "max_temp_C", "rel_retention", "S_scale",
           "selectivity", "best_for", "pitfalls", "confidence"}
    for k, e in P.LIGANDS.items():
        assert req <= set(e), (k, req - set(e))
        assert set(e["rel_retention"]) == set(KINDS)
        assert set(e["S_scale"]) == set(KINDS)
        assert e["confidence"] == "approx"
        assert e["ph_min"] < e["ph_max"] and e["max_temp_C"] > 20
        assert e["carbon_load_pct"] is None or 0 < e["carbon_load_pct"] < 30
        for kind in KINDS:
            assert 0 < e["rel_retention"][kind] <= 1.0
            assert 0.8 <= e["S_scale"][kind] <= 1.2
        assert isinstance(e["label"], str) and len(e["label"]) >= 2
        for f in ("selectivity", "best_for", "pitfalls"):
            assert isinstance(e[f], str) and len(e[f]) > 20
    assert P.LIGANDS["C18"]["rel_retention"] == {"small": 1.0, "peptide": 1.0, "protein": 1.0}
    # silica windows, polymer wide window
    for k in ("C18", "C8", "C4", "PHENYL"):
        assert (P.LIGANDS[k]["ph_min"], P.LIGANDS[k]["ph_max"]) == (2.0, 8.0)
        assert P.LIGANDS[k]["max_temp_C"] <= 60.0
    assert (P.LIGANDS["POLYMER"]["ph_min"], P.LIGANDS["POLYMER"]["ph_max"]) == (1.0, 13.0)
    assert P.LIGANDS["POLYMER"]["carbon_load_pct"] is None


def test_ligand_retention_ordering_and_implied_shifts():
    for kind in KINDS:
        r = {k: P.LIGANDS[k]["rel_retention"][kind] for k in P.LIGANDS}
        assert r["C18"] >= r["C8"] > r["C4"], (kind, r)            # shorter chain, less retention
    assert 0.5 <= P.LIGANDS["C8"]["rel_retention"]["small"] <= 0.7  # task guidance
    assert P.LIGANDS["C4"]["rel_retention"]["small"] < P.LIGANDS["C8"]["rel_retention"]["small"]
    assert 0.6 <= P.LIGANDS["PHENYL"]["rel_retention"]["small"] <= 0.8
    # proteins: C4 elutes earlier than C18 by a few % organic at representative S
    for lig in ("C8", "C4", "PHENYL", "POLYMER"):
        for kind in KINDS:
            shift = P.ligand_elution_shift_pct(lig, kind)
            assert -15.0 < shift < 0.0, (lig, kind, shift)
    assert -6.0 < P.ligand_elution_shift_pct("C4", "protein") < -1.5
    assert P.ligand_elution_shift_pct("C18", "protein") == 0.0
    with pytest.raises(ValueError):
        P.ligand_elution_shift_pct("C18", "protein", S=0.0)


def test_organics_schema_and_values():
    assert set(P.ORGANICS) == {"ACN", "MeOH", "IPA"}
    req = {"label", "phi_scale", "uv_cutoff_nm", "ms_ok", "high_pressure", "notes", "best_for"}
    for k, e in P.ORGANICS.items():
        assert req <= set(e), (k, req - set(e))
        assert isinstance(e["ms_ok"], bool) and isinstance(e["high_pressure"], bool)
        assert e["phi_scale"] > 0
        assert k in ph.ORGANIC_INFO                              # physics.py knows the same names
    assert P.ORGANICS["ACN"]["phi_scale"] == 1.0
    assert 1.2 <= P.ORGANICS["MeOH"]["phi_scale"] <= 1.4          # contract range
    assert 0.6 <= P.ORGANICS["IPA"]["phi_scale"] <= 0.8
    assert P.ORGANICS["ACN"]["uv_cutoff_nm"] == 190 and P.ORGANICS["MeOH"]["uv_cutoff_nm"] == 205
    assert P.ORGANICS["IPA"]["uv_cutoff_nm"] == 205
    assert P.ORGANICS["ACN"]["high_pressure"] is False
    assert P.ORGANICS["MeOH"]["high_pressure"] and P.ORGANICS["IPA"]["high_pressure"]


def test_organic_pressure_flags_match_physics_viscosity():
    vmax = {k: P.ORGANICS[k]["viscosity_max_cP_25C"] for k in P.ORGANICS}
    assert vmax["ACN"] < 1.1                      # ACN/water max ~0.97 cP
    assert vmax["MeOH"] > 1.4 * vmax["ACN"] and vmax["IPA"] > 2.5 * vmax["ACN"]
    assert abs(P.ORGANICS["ACN"]["phi_at_viscosity_max"] - 0.2) < 0.1
    assert abs(P.ORGANICS["MeOH"]["phi_at_viscosity_max"] - 0.4) < 0.1
    # MeOH / IPA gradients really give higher simulated pressures on the same column
    key = "C18_4.6x150_5um_100A"
    p_acn = P.max_pressure_estimate_bar(P.make_method(key))
    p_meoh = P.max_pressure_estimate_bar(P.make_method(key, organic="MeOH"))
    p_ipa = P.max_pressure_estimate_bar(P.make_method(key, organic="IPA"))
    assert p_meoh > 1.3 * p_acn and p_ipa > 2.0 * p_acn


def test_additives_schema():
    expected = {"TFA_0.1", "TFA_0.05", "FA_0.1", "DFA_0.1", "HFBA_0.1", "H3PO4_20mM",
                "NH4FA_10mM_pH3.5", "NH4OAc_10mM_pH6.8", "NH4HCO3_10mM_pH10"}
    assert set(P.ADDITIVES) == expected
    req = {"label", "conc_text", "ph", "kind", "uv_cutoff_nm", "ms_suppression", "ion_pair_strength",
           "volatile", "notes", "confidence"}
    for k, e in P.ADDITIVES.items():
        assert req <= set(e), (k, req - set(e))
        assert e["kind"] in ("ion_pair_acid", "acid", "buffer", "base_buffer")
        assert isinstance(e["ph"], float) and 1.5 < e["ph"] < 11
        assert 0.0 <= e["ms_suppression"] <= 3.0 and 0.0 <= e["ion_pair_strength"] <= 3.0
        assert isinstance(e["volatile"], bool)
        assert 185 <= e["uv_cutoff_nm"] <= 230
        assert e["confidence"] in ("approx", "illustrative")
        assert e["drift_confidence"] == "illustrative"
    A = P.ADDITIVES
    # pH values from the brief
    assert 2.0 <= A["TFA_0.1"]["ph"] <= 2.1 and abs(A["TFA_0.05"]["ph"] - 2.3) < 0.11
    assert abs(A["FA_0.1"]["ph"] - 2.7) < 0.11 and 2.0 <= A["HFBA_0.1"]["ph"] <= 2.2
    assert 2.1 <= A["H3PO4_20mM"]["ph"] <= 2.5 and A["NH4FA_10mM_pH3.5"]["ph"] == 3.5
    assert abs(A["NH4OAc_10mM_pH6.8"]["ph"] - 6.8) < 0.11 and A["NH4HCO3_10mM_pH10"]["ph"] == 10.0
    # ion-pair strength order HFBA > TFA > DFA > FA, and TFA 0.05 between TFA 0.1 and DFA
    ips = {k: A[k]["ion_pair_strength"] for k in A}
    assert ips["HFBA_0.1"] > ips["TFA_0.1"] > ips["TFA_0.05"] > ips["DFA_0.1"] > ips["FA_0.1"]
    assert ips["FA_0.1"] > ips["NH4OAc_10mM_pH6.8"] or ips["FA_0.1"] >= ips["NH4HCO3_10mM_pH10"]
    # MS behaviour: TFA/HFBA strong, FA weak, phosphate unusable (non-volatile)
    ms = {k: A[k]["ms_suppression"] for k in A}
    assert ms["TFA_0.1"] >= ms["TFA_0.05"] > ms["DFA_0.1"] > ms["FA_0.1"]
    assert ms["HFBA_0.1"] >= ms["TFA_0.1"] and ms["H3PO4_20mM"] == 3.0
    assert A["H3PO4_20mM"]["volatile"] is False
    assert all(A[k]["volatile"] for k in A if k != "H3PO4_20mM")
    assert A["H3PO4_20mM"]["uv_cutoff_nm"] <= 200       # UV transparent to ~200 nm
    # pH ordering of the strong ion-pairing acids vs formic acid
    assert A["TFA_0.1"]["ph"] < A["TFA_0.05"]["ph"] < A["FA_0.1"]["ph"] < A["NH4FA_10mM_pH3.5"]["ph"]


def test_additive_ph_self_consistency_with_ideal_weak_acid():
    """Own numerical check of the listed pH against an ideal-solution weak-acid calculation
    (densities and pKa recalled approximate values).  Tolerance 0.35 pH units."""
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors
    except Exception:                       # pragma: no cover - verification-only dependency
        pytest.skip("rdkit not available")

    def ideal_ph(c_molar, pka):
        ka = 10.0 ** -pka
        x = (-ka + math.sqrt(ka * ka + 4.0 * ka * c_molar)) / 2.0
        return -math.log10(x)

    def molar(smiles, density_g_mL, vv_pct):
        mw = Descriptors.MolWt(Chem.MolFromSmiles(smiles))
        return density_g_mL * 10.0 * vv_pct / mw         # g/L = density*1000 mL/L * pct/100

    cases = {
        "TFA_0.1": (molar("OC(=O)C(F)(F)F", 1.489, 0.1), 0.5),
        "TFA_0.05": (molar("OC(=O)C(F)(F)F", 1.489, 0.05), 0.5),
        "FA_0.1": (molar("OC=O", 1.22, 0.1), 3.75),
        "DFA_0.1": (molar("OC(=O)C(F)F", 1.526, 0.1), 1.24),
        "HFBA_0.1": (molar("OC(=O)C(F)(F)C(F)(F)C(F)(F)F", 1.645, 0.1), 0.4),
        "H3PO4_20mM": (0.020, 2.15),
    }
    # molarity sanity (mM) quoted in the conc_text strings
    assert abs(cases["TFA_0.1"][0] * 1e3 - 13.1) < 0.3 and abs(cases["FA_0.1"][0] * 1e3 - 26.5) < 0.6
    assert abs(cases["HFBA_0.1"][0] * 1e3 - 7.7) < 0.2
    for key, (c, pka) in cases.items():
        calc = ideal_ph(c, pka)
        assert abs(P.ADDITIVES[key]["ph"] - calc) <= 0.35, (key, P.ADDITIVES[key]["ph"], calc)


def test_instruments_schema_and_ordering():
    assert set(P.INSTRUMENTS) == {"HPLC", "UHPLC", "SEMIPREP"}
    req = {"label", "dwell_mL", "sigma_ec_uL", "detector_tau_s", "max_pressure_bar", "inj_uL_default",
           "flow_range", "notes"}
    for k, e in P.INSTRUMENTS.items():
        assert req <= set(e), (k, req - set(e))
        lo, hi = e["flow_range"]
        assert 0 < lo < hi
        assert e["dwell_mL"] > 0 and e["sigma_ec_uL"] > 0 and e["detector_tau_s"] > 0
        assert e["flow_cell_path_cm"] > 0
    I = P.INSTRUMENTS
    assert I["UHPLC"]["dwell_mL"] < I["HPLC"]["dwell_mL"] < I["SEMIPREP"]["dwell_mL"]
    assert I["UHPLC"]["sigma_ec_uL"] < I["HPLC"]["sigma_ec_uL"] < I["SEMIPREP"]["sigma_ec_uL"]
    assert I["UHPLC"]["max_pressure_bar"] > I["HPLC"]["max_pressure_bar"] >= 400
    assert I["UHPLC"]["inj_uL_default"] < I["HPLC"]["inj_uL_default"] < I["SEMIPREP"]["inj_uL_default"]


def test_columns_schema_and_required_presets():
    assert len(P.COLUMNS) >= 10
    req = {"label", "column", "sample_kinds", "default_flow_mL_min", "flow_range", "max_pressure_bar",
           "ph_min", "ph_max", "max_temp_C", "instrument", "notes"}
    for k, e in P.COLUMNS.items():
        assert req <= set(e), (k, req - set(e))
        col = e["column"]
        assert {"name", "ligand", "pore_A", "dp_um", "eps_t", "flow_resistance", "length_mm", "id_mm"} <= set(col)
        assert col["ligand"] in P.LIGANDS
        assert e["instrument"] in P.INSTRUMENTS
        assert set(e["sample_kinds"]) <= set(KINDS) and e["sample_kinds"]
        lo, hi = e["flow_range"]
        assert lo <= e["default_flow_mL_min"] <= hi
        assert e["ph_min"] < e["ph_max"]
        c = P.make_column(k)
        assert isinstance(c, engine.Column) and c.ligand == col["ligand"] and c.name
        assert 0.4 <= c.eps_t <= 0.85 and 400 <= c.flow_resistance <= 2000
    # silica presets must never claim a wider pH window than a ligand preset allows unless hybrid/polymer
    for k, e in P.COLUMNS.items():
        lig = P.LIGANDS[e["column"]["ligand"]]
        if "HYB" not in k and lig["base"] == "silica":
            assert e["ph_min"] >= lig["ph_min"] and e["ph_max"] <= lig["ph_max"]

    def find(**want):
        hits = []
        for k, e in P.COLUMNS.items():
            c = e["column"]
            if all(c.get(a) == v for a, v in want.items()):
                hits.append(k)
        return hits

    assert find(ligand="C18", length_mm=150, id_mm=4.6, dp_um=5, pore_A=100)           # classic
    assert find(ligand="C18", length_mm=100, id_mm=2.1, dp_um=1.7)                      # UHPLC
    assert find(ligand="C18", length_mm=250, id_mm=4.6, dp_um=5, pore_A=300)           # wide-pore C18
    assert any(P.COLUMNS[k]["column"]["pore_A"] >= 300 and "core-shell" in P.COLUMNS[k]["particle"]
               for k in find(ligand="C18", length_mm=150, id_mm=2.1))                   # core-shell
    assert find(ligand="C4", length_mm=250, id_mm=4.6, pore_A=300)                       # wide-pore C4
    assert find(ligand="C4", length_mm=100, id_mm=2.1)
    assert find(ligand="C8") and find(ligand="PHENYL")
    poly = find(ligand="POLYMER", pore_A=1000)
    assert poly and P.COLUMNS[poly[0]]["ph_min"] <= 1.0 and P.COLUMNS[poly[0]]["ph_max"] >= 13.0
    assert find(ligand="C18", length_mm=250, id_mm=21.2, dp_um=10)                      # semi-prep
    # a pH-stable (hybrid) C18 exists for the pH 10 buffer
    assert any(e["ph_max"] >= 10.0 and e["column"]["ligand"] == "C18" for e in P.COLUMNS.values())
    # wide-pore columns are flagged for protein use, 100 A ones are not
    for k, e in P.COLUMNS.items():
        if e["column"]["pore_A"] < 200:
            assert "protein" not in e["sample_kinds"], k


def test_make_column_returns_independent_objects():
    key = "C18_4.6x150_5um_100A"
    c1, c2 = P.make_column(key), P.make_column(key)
    c1.length_mm = 999.0
    assert c2.length_mm == 150.0 and P.COLUMNS[key]["column"]["length_mm"] == 150.0
    with pytest.raises(KeyError):
        P.make_column("nope")
    with pytest.raises(ValueError):
        P.make_column("nope")


def test_no_emoji_and_plain_text():
    for table in (P.LIGANDS, P.ORGANICS, P.ADDITIVES, P.COLUMNS, P.INSTRUMENTS):
        for s in _walk_strings(table):
            for ch in s:
                o = ord(ch)
                assert o < 0x2000 or 0x2010 <= o <= 0x2200, (s, ch)     # no emoji / pictographs


# --------------------------------------------------------------------------- #
# condition_modifiers
# --------------------------------------------------------------------------- #
def test_identity_at_reference_for_every_additive_and_kind():
    for add in P.ADDITIVES:
        for kind in KINDS:
            c = Conditions(ligand="C18", organic="ACN", additive=add, temp_C=25.0, cal=(1.3, 0.2))
            assert P.condition_modifiers(c, kind) == (0.0, 1.0), (add, kind)
    assert P.temperature_effect(25.0, "peptide") == (0.0, 1.0)


def test_temperature_trend_is_monotonic_and_sized_sensibly():
    temps = np.arange(5.0, 91.0, 5.0)
    for kind in KINDS:
        d = np.array([P.condition_modifiers(Conditions(temp_C=t), kind)[0] for t in temps])
        s = np.array([P.condition_modifiers(Conditions(temp_C=t), kind)[1] for t in temps])
        assert np.all(np.diff(d) < 0), kind                 # higher T -> lower log kw
        assert np.all(np.diff(s) <= 0) and np.all(np.diff(s) < 0.0)   # S falls slowly
        assert 0.9 < s.min() and s.max() < 1.05             # ... but only weakly
        assert d[temps == 25.0][0] == 0.0
        assert d[0] > 0 > d[-1]
    pk = {k: P.percent_k_change_per_degC(k) for k in KINDS}
    assert -3.0 <= pk["small"] <= -1.0, pk                  # rule of thumb 1-2 % (brief 1.5-3 %)
    assert pk["peptide"] < pk["small"] and pk["protein"] < pk["peptide"]   # steeper for large solutes
    # finite-difference agreement with the analytic local slope at 25 degC
    for kind in KINDS:
        d1 = P.condition_modifiers(Conditions(temp_C=25.5), kind)[0]
        d0 = P.condition_modifiers(Conditions(temp_C=24.5), kind)[0]
        pct = 100.0 * (10.0 ** (d1 - d0) - 1.0)
        assert abs(pct - pk[kind]) < 0.1 * abs(pk[kind])
    # 10 degC for a small solute lowers k by roughly 10-25 %
    d35 = P.condition_modifiers(Conditions(temp_C=35.0), "small")[0]
    assert 0.75 <= 10.0 ** d35 <= 0.92


def test_organic_scaling_directions_and_definition():
    for kind in KINDS:
        d_a, s_a = P.condition_modifiers(Conditions(organic="ACN", temp_C=25.0), kind)
        d_m, s_m = P.condition_modifiers(Conditions(organic="MeOH", temp_C=25.0), kind)
        d_i, s_i = P.condition_modifiers(Conditions(organic="IPA", temp_C=25.0), kind)
        assert d_a == d_m == d_i == 0.0                     # k_w is a pure-water property here
        assert s_m == pytest.approx(1.0 / P.ORGANICS["MeOH"]["phi_scale"]) and s_m < 1.0
        assert s_i == pytest.approx(1.0 / P.ORGANICS["IPA"]["phi_scale"]) and s_i > 1.0
    # definition: phi_ACN_equivalent = phi_org / phi_scale  -> equal k at phi_MeOH = 1.25 * phi_ACN
    lkw, S = 3.0, 5.0
    k_acn = 10.0 ** (lkw - S * 0.40)
    _, sm = P.condition_modifiers(Conditions(organic="MeOH", temp_C=25.0), "small")
    _, si = P.condition_modifiers(Conditions(organic="IPA", temp_C=25.0), "small")
    assert 10.0 ** (lkw - S * sm * 0.50) == pytest.approx(k_acn)           # 40 % ACN ~ 50 % MeOH
    assert 10.0 ** (lkw - S * si * 0.28) == pytest.approx(k_acn)           # 40 % ACN ~ 28 % IPA


def test_ligand_modifiers_direction():
    for kind in KINDS:
        d18 = P.condition_modifiers(Conditions(ligand="C18", temp_C=25.0), kind)[0]
        d8 = P.condition_modifiers(Conditions(ligand="C8", temp_C=25.0), kind)[0]
        d4 = P.condition_modifiers(Conditions(ligand="C4", temp_C=25.0), kind)[0]
        assert d18 == 0.0 and d4 < d8 < 0.0
        for lig in ("PHENYL", "POLYMER"):
            assert P.condition_modifiers(Conditions(ligand=lig, temp_C=25.0), kind)[0] < 0.0
        assert d8 == pytest.approx(math.log10(P.LIGANDS["C8"]["rel_retention"][kind]))


def test_effects_are_additive_and_cal_is_ignored():
    c = Conditions(ligand="C8", organic="MeOH", temp_C=45.0, cal=(0.9, 1.5))
    d, s = P.condition_modifiers(c, "peptide")
    d_lig = math.log10(P.LIGANDS["C8"]["rel_retention"]["peptide"])
    d_t, s_t = P.temperature_effect(45.0, "peptide")
    assert d == pytest.approx(d_lig + d_t)
    assert s == pytest.approx(s_t / 1.25)
    assert P.condition_modifiers(Conditions(ligand="C8", organic="MeOH", temp_C=45.0), "peptide") == (d, s)


def test_condition_modifiers_errors():
    with pytest.raises(ValueError):
        P.condition_modifiers(Conditions(), "lipid")
    for bad in (Conditions(ligand="C30"), Conditions(organic="THF"), Conditions(additive="HCl")):
        with pytest.raises(ValueError):
            P.condition_modifiers(bad, "small")
        with pytest.raises(KeyError):
            P.condition_modifiers(bad, "small")
    for t in (-5.0, 200.0):
        with pytest.raises(ValueError):
            P.condition_modifiers(Conditions(temp_C=t), "small")


def test_modifiers_move_retention_times_the_right_way_through_the_engine():
    """Use the exact engine retention model with a 5-95 %B gradient on the classic column."""
    base = P.make_method("C18_4.6x150_5um_100A", gradient=engine.Gradient.linear(5, 95, 30))

    def tr(cond, kind):
        lkw, s, _ = _toy(kind)
        d, sc = P.condition_modifiers(cond, kind)
        m = base.replace(temp_C=cond.temp_C, organic=cond.organic)
        return float(engine.retention_times(m, [lkw + d], [s * sc])[0])

    for kind in KINDS:
        ref = tr(Conditions(temp_C=25.0), kind)
        assert tr(Conditions(ligand="C8", temp_C=25.0), kind) < ref
        assert tr(Conditions(ligand="C4", temp_C=25.0), kind) < tr(Conditions(ligand="C8", temp_C=25.0), kind)
        assert tr(Conditions(organic="MeOH", temp_C=25.0), kind) > ref       # weaker eluent, same %B
        assert tr(Conditions(organic="IPA", temp_C=25.0), kind) < ref        # stronger eluent
        assert tr(Conditions(temp_C=60.0), kind) < tr(Conditions(temp_C=40.0), kind) < ref


# --------------------------------------------------------------------------- #
# Pressure calibration
# --------------------------------------------------------------------------- #
def test_pressure_classic_4p6x150_5um_band():
    for T in (25.0, 30.0, 40.0):
        dp = _isocratic_pressure("C18_4.6x150_5um_100A", 1.0, T)
        assert 60.0 <= dp <= 100.0, (T, dp)


def test_pressure_uhplc_2p1x100_1p7um_band():
    for T in (25.0, 30.0, 40.0):
        dp = _isocratic_pressure("C18_2.1x100_1.7um_UHPLC", 0.4, T)
        assert 350.0 <= dp <= 550.0, (T, dp)


def test_pressure_scaling_with_flow_and_length():
    a = _isocratic_pressure("C18_4.6x150_5um_100A", 1.0, 30.0)
    assert _isocratic_pressure("C18_4.6x150_5um_100A", 2.0, 30.0) == pytest.approx(2.0 * a, rel=1e-6)
    long_ = _isocratic_pressure("C18_4.6x250_5um_100A", 1.0, 30.0)
    assert long_ == pytest.approx(a * 250.0 / 150.0, rel=1e-6)
    assert _isocratic_pressure("C18_4.6x150_5um_100A", 1.0, 60.0) < a      # hotter -> thinner eluent


def test_every_preset_gradient_pressure_is_plausible_and_below_limits():
    toy = engine.Analyte("x", 1.0, 4.0, mw=300.0, kind="small")
    for key, e in P.COLUMNS.items():
        m = P.make_method(key, None)
        sim = engine.simulate(m, [toy])
        _, dp = sim.pressure_trace()
        pmax = float(dp.max())
        limit = P.pressure_limit_bar(key, e["instrument"])
        assert 5.0 <= pmax <= 0.85 * limit, (key, pmax, limit)
        # helper agrees with the engine's own trace
        t2, dp2 = P.pressure_profile_bar(m, n=600)
        assert float(dp2.max()) == pytest.approx(pmax, rel=1e-9)
        assert P.max_pressure_estimate_bar(m) == pytest.approx(pmax, rel=0.01)
    assert P.pressure_limit_bar() == 400.0
    assert P.pressure_limit_bar("C18_2.1x100_1.7um_UHPLC", "HPLC") == 400.0
    assert P.pressure_limit_bar("POLY_4.6x150_8um_1000A", "HPLC") == 150.0


def test_viscosity_maximum_visible_in_gradient_pressure():
    m = P.make_method("C18_4.6x150_5um_100A", gradient=engine.Gradient.linear(0, 100, 30))
    t, dp = P.pressure_profile_bar(m, n=600)
    imax = int(np.argmax(dp))
    assert 0.0 < t[imax] < 12.0 and dp[imax] > dp[0] and dp[imax] > dp[len(dp) // 2 + 100]


# --------------------------------------------------------------------------- #
# make_method
# --------------------------------------------------------------------------- #
def test_make_method_defaults_and_population():
    m = P.make_method("C18_4.6x150_5um_100A")
    inst = P.INSTRUMENTS["HPLC"]
    assert isinstance(m, engine.Method) and isinstance(m.column, engine.Column)
    assert m.gradient.points == [(0.0, 5.0), (30.0, 65.0)]
    assert m.flow_mL_min == 1.0 and m.temp_C == 30.0 and m.organic == "ACN"
    assert m.phi_A == 0.0 and m.phi_B == 1.0
    assert m.dwell_mL == inst["dwell_mL"] and m.sigma_ec_uL == inst["sigma_ec_uL"]
    assert m.inj_uL == inst["inj_uL_default"] and m.sample_phi is None and m.run_time_min is None
    d = m.detector
    assert d.wavelength_nm == 214.0 and d.tau_s == inst["detector_tau_s"] and d.path_cm == 1.0
    assert d.drift_mAU_per_phi == pytest.approx(P.baseline_drift_mAU_per_phi("TFA_0.1", 214.0, "ACN"))
    assert d.drift_mAU_per_phi > 20.0
    u = P.make_method("C18_2.1x100_1.7um_UHPLC", "UHPLC")
    assert u.dwell_mL == P.INSTRUMENTS["UHPLC"]["dwell_mL"] and u.inj_uL == P.INSTRUMENTS["UHPLC"]["inj_uL_default"]
    assert u.flow_mL_min == 0.4 and u.temp_C == 40.0
    s = P.make_method("C18WP_21.2x250_10um_300A", "SEMIPREP")
    assert s.flow_mL_min == 20.0 and s.inj_uL == 500.0 and s.dwell_mL == 5.0
    assert s.detector.path_cm == P.INSTRUMENTS["SEMIPREP"]["flow_cell_path_cm"]
    assert s.detector.drift_mAU_per_phi == pytest.approx(
        P.baseline_drift_mAU_per_phi("TFA_0.1", 214.0) * s.detector.path_cm)


def test_make_method_overrides_and_semantics():
    g = engine.Gradient.linear(10, 90, 20)
    m = P.make_method("C18_4.6x250_5um_100A", "UHPLC", gradient=g, flow_mL_min=0.8, temp_C=45.0, organic="MeOH",
                      additive="FA_0.1", detect_nm=254.0, inj_uL=20.0, sample_phi=0.1, phi_B=0.9,
                      run_time_min=40.0)
    assert m.gradient.points == g.points and m.gradient is not g
    assert (m.flow_mL_min, m.temp_C, m.organic, m.inj_uL, m.sample_phi, m.run_time_min) == (0.8, 45.0, "MeOH", 20.0, 0.1, 40.0)
    assert m.dwell_mL == P.INSTRUMENTS["UHPLC"]["dwell_mL"]
    assert m.detector.wavelength_nm == 254.0 and m.detector.drift_mAU_per_phi < 0.5   # negligible >= 250 nm
    # phi_B semantics: 100 %B is phi_B organic
    assert float(m.phi_from_pct(100.0)) == pytest.approx(0.9) and float(m.phi_from_pct(50.0)) == pytest.approx(0.45)
    # list-of-points gradient accepted
    m2 = P.make_method("C18_4.6x150_5um_100A", gradient=[(0, 20), (10, 80), (12, 80)])
    assert m2.gradient.points == [(0.0, 20.0), (10.0, 80.0), (12.0, 80.0)]
    # instrument_key=None -> column's own instrument
    m3 = P.make_method("C18_2.1x100_1.7um_UHPLC", None)
    assert m3.dwell_mL == P.INSTRUMENTS["UHPLC"]["dwell_mL"]


def test_make_method_errors():
    with pytest.raises(KeyError):
        P.make_method("nope")
    with pytest.raises(KeyError):
        P.make_method("C18_4.6x150_5um_100A", "GC")
    for kw in (dict(organic="THF"), dict(additive="HCl"), dict(flow_mL_min=0.0), dict(flow_mL_min=-1.0),
               dict(phi_B=0.0), dict(phi_B=1.5), dict(inj_uL=0.0), dict(sample_phi=1.5), dict(temp_C=300.0),
               dict(detect_nm=0.0)):
        with pytest.raises(ValueError):
            P.make_method("C18_4.6x150_5um_100A", **kw)
    with pytest.raises(TypeError):
        P.make_method("C18_4.6x150_5um_100A", gradient="5-65")


_COL = "C18_4.6x150_5um_100A"


def test_make_method_gradient_value_errors_keep_engine_type_and_message():
    """A well-formed gradient with bad NUMBERS is a ValueError carrying engine.Gradient's own message
    (it used to be re-raised as a misleading TypeError about the argument's form)."""
    nan, inf = float("nan"), float("inf")
    cases = {
        "%B > 100": ([(0, 5), (10, 150)], "0..100"),
        "%B < 0": ([(0, -5), (10, 50)], "0..100"),
        "%B nan": ([(0, 5), (10, nan)], "0..100"),
        "%B inf": ([(0, 5), (10, inf)], "0..100"),
        "negative time": ([(-1, 5), (10, 50)], ">= 0"),
        "empty list": ([], "at least one point"),
        "empty tuple": ((), "at least one point"),
    }
    for label, (grad, needle) in cases.items():
        with pytest.raises(ValueError) as exc:
            P.make_method(_COL, gradient=grad)
        assert not isinstance(exc.value, TypeError), label
        assert needle in str(exc.value), (label, str(exc.value))
        assert "gradient must be None" not in str(exc.value), label          # no misleading form message
        with pytest.raises(ValueError) as ref:                               # text identical to the engine's own
            engine.Gradient(grad)
        assert str(exc.value) == str(ref.value), label
    # the engine does not check times for NaN / inf; make_method must not let them through
    for bad in ([(nan, 5), (10, 50)], [(0, 5), (nan, 50)], [(0, 5), (inf, 50)], [(0, 5), (-inf, 50)]):
        with pytest.raises(ValueError):
            P.make_method(_COL, gradient=bad)
    # an engine.Gradient that was corrupted after construction is judged by the same rules
    g = engine.Gradient([(0.0, 5.0), (10.0, 50.0)])
    g.points = [(0.0, 5.0), (10.0, 150.0)]
    with pytest.raises(ValueError, match="0..100"):
        P.make_method(_COL, gradient=g)
    g.points = [(0.0, 5.0), (float("inf"), 50.0)]
    with pytest.raises(ValueError, match="finite"):
        P.make_method(_COL, gradient=g)


def test_make_method_gradient_form_errors_are_type_errors():
    """Wrong FORM (not a sequence of numeric (time, %B) pairs) stays a TypeError with the original cause chained."""
    for bad in ("5-65", b"5-65", "", 5, 5.0, object(), [1, 2], (0, 5), [(0, 5, 7)], [(0,)], [(0, "a")],
                [(0, None)], [None], [(0, 5), "ab"], {"a": 1}):
        with pytest.raises(TypeError) as exc:
            P.make_method(_COL, gradient=bad)
        assert "gradient must be None" in str(exc.value) and "(time_min, pct_B)" in str(exc.value), repr(bad)
    # the underlying problem is chained for debugging when there is one
    with pytest.raises(TypeError) as exc:
        P.make_method(_COL, gradient=[(0, 5, 7)])
    assert isinstance(exc.value.__cause__, ValueError)


def test_make_method_gradient_accepted_forms():
    ref = [(0.0, 5.0), (10.0, 50.0), (12.0, 50.0)]
    for g in (ref, tuple(ref), [list(p) for p in ref], iter(ref), (p for p in ref), np.array(ref),
              engine.Gradient(list(ref))):
        m = P.make_method(_COL, gradient=g)
        assert m.gradient.points == ref
        assert all(isinstance(v, float) for p in m.gradient.points for v in p)
    # unsorted input is sorted and a missing t = 0 is back-filled by the engine, not rejected here
    assert P.make_method(_COL, gradient=[(10, 50), (0, 5)]).gradient.points == [(0.0, 5.0), (10.0, 50.0)]
    assert P.make_method(_COL, gradient=[(5, 20), (10, 50)]).gradient.points[0] == (0.0, 20.0)
    # None -> documented default; a single point is a valid isocratic program
    assert P.make_method(_COL).gradient.points == [(0.0, 5.0), (30.0, 65.0)]
    assert P.make_method(_COL, gradient=[(0, 40)]).gradient.points == [(0.0, 40.0)]


def test_phi_B_changes_elution_composition_consistently():
    a = engine.Analyte("x", 3.0, 5.0, mw=300.0, kind="small")
    m1 = P.make_method("C18_4.6x150_5um_100A", phi_B=1.0)
    m2 = P.make_method("C18_4.6x150_5um_100A", phi_B=0.8)
    s1, s2 = engine.simulate(m1, [a]), engine.simulate(m2, [a])
    assert s2.t_R[0] > s1.t_R[0]                       # less organic in B -> later elution
    for s, pb in ((s1, 1.0), (s2, 0.8)):
        assert s.phi_e[0] == pytest.approx(pb * s.pct_b_e[0] / 100.0)


def test_round_trip_every_preset_through_engine_simulate():
    for key, e in P.COLUMNS.items():
        kind = e["sample_kinds"][0] if "protein" not in e["sample_kinds"] else "protein"
        m = P.make_method(key, None)
        cond = P.conditions_for_column(key)
        assert cond.ligand == e["column"]["ligand"] and cond.temp_C == m.temp_C
        an = _analyte(cond, kind)
        sim = engine.simulate(m, [an])
        assert np.isfinite(sim.t_R[0]) and sim.t_R[0] > m.t0_min + m.t_dwell_min
        assert bool(sim.eluted[0]), (key, sim.t_R[0], sim.run_time)
        assert 5.0 < sim.pct_b_e[0] < 65.0, (key, sim.pct_b_e[0])
        assert np.isfinite(sim.sigma_t[0]) and sim.sigma_t[0] > 0 and sim.height_mAU[0] > 0
        t, y = sim.chromatogram(n=500)
        assert np.all(np.isfinite(y))
        # baseline drift present at 214 nm, negligible at 254 nm
        t, y_flat = sim.chromatogram(n=200, baseline=False)
        assert np.all(np.isfinite(y_flat))
    # all organic x additive x wavelength combinations build and simulate
    an = engine.Analyte("x", 2.5, 5.0, mw=300.0, kind="small")
    for org in P.ORGANICS:
        for add in P.ADDITIVES:
            for wl in (210.0, 254.0):
                m = P.make_method("C18_4.6x150_5um_100A", organic=org, additive=add, detect_nm=wl)
                sim = engine.simulate(m, [an])
                assert np.isfinite(sim.t_R[0])
                assert m.detector.drift_mAU_per_phi > 0.0


def test_baseline_drift_in_synthesised_chromatogram_has_right_sign_and_size():
    an = engine.Analyte("x", 0.0, 5.0, mw=300.0, kind="small")     # elutes very early
    m = P.make_method("C18_4.6x150_5um_100A", gradient=engine.Gradient.linear(5, 95, 30))
    sim = engine.simulate(m, [an])
    _, y = sim.chromatogram(n=2000)
    assert y[-1] - y[len(y) // 2] > 0.0                                  # rises through the gradient
    m254 = P.make_method("C18_4.6x150_5um_100A", detect_nm=254.0, gradient=engine.Gradient.linear(5, 95, 30))
    _, y254 = engine.simulate(m254, [an]).chromatogram(n=2000)
    assert abs(y254[-1] - y254[len(y254) // 2]) < 0.2 * abs(y[-1] - y[len(y) // 2])


# --------------------------------------------------------------------------- #
# baseline drift model
# --------------------------------------------------------------------------- #
def test_baseline_drift_wavelength_dependence_and_ordering():
    f = P.baseline_drift_mAU_per_phi
    for add in P.ADDITIVES:
        vals = [f(add, w, "ACN") for w in (200.0, 205.0, 210.0, 214.0, 220.0, 230.0, 240.0, 254.0, 280.0)]
        assert all(v >= 0.0 for v in vals), add
        assert all(a >= b for a, b in zip(vals, vals[1:])), (add, vals)            # decays with wavelength
        assert f(add, 250.0, "ACN") < 0.5 and f(add, 280.0, "ACN") < 0.01          # negligible >= 250 nm
        assert f(add, 214.0, "ACN") > f(add, 230.0, "ACN") * 5.0
    assert f("TFA_0.1", 214.0) > f("TFA_0.05", 214.0) > 0.0               # more TFA, more drift
    assert f("TFA_0.1", 214.0) > 10.0 * f("H3PO4_20mM", 214.0)            # phosphate is the UV-transparent one
    assert f("TFA_0.1", 214.0) > 10.0 * f("NH4HCO3_10mM_pH10", 214.0)
    # methanol / IPA add their own UV edge; ACN is nearly transparent at 214
    assert f("TFA_0.1", 214.0, "MeOH") > f("TFA_0.1", 214.0, "ACN") + 30.0
    assert f("H3PO4_20mM", 210.0, "MeOH") > 10.0 * f("H3PO4_20mM", 210.0, "ACN")
    assert f("TFA_0.1", 214.0, "IPA") > f("TFA_0.1", 214.0, "ACN") + 30.0
    # order of magnitude (illustrative): tens of mAU per unit phi for 0.1 % TFA at 214 nm
    assert 10.0 < f("TFA_0.1", 214.0) < 150.0
    with pytest.raises(ValueError):
        f("TFA_0.1", -1.0)
    with pytest.raises(KeyError):
        f("nope", 214.0)


# --------------------------------------------------------------------------- #
# text and convenience
# --------------------------------------------------------------------------- #
def test_mobile_phase_text():
    assert P.mobile_phase_text(Conditions()) == "A: water + 0.1 % (v/v) TFA   B: acetonitrile + 0.1 % TFA"
    t = P.mobile_phase_text(Conditions(organic="MeOH", additive="FA_0.1"))
    assert "methanol" in t and "formic acid" in t and t.startswith("A: water + ")
    t = P.mobile_phase_text(Conditions(organic="IPA", additive="HFBA_0.1"), 0.95)
    assert "95 % 2-propanol / 5 % water" in t and "HFBA" in t
    t = P.mobile_phase_text(Conditions(additive="NH4HCO3_10mM_pH10"), 0.9)
    assert "90 % acetonitrile / 10 % water" in t and "ammonium bicarbonate" in t
    assert "7 % water" in P.mobile_phase_text(Conditions(), 0.93)
    for add in P.ADDITIVES:
        for org in P.ORGANICS:
            txt = P.mobile_phase_text(Conditions(organic=org, additive=add))
            assert txt.startswith("A: water + ") and "   B: " in txt
    for bad in (0.0, 1.2, -0.1):
        with pytest.raises(ValueError):
            P.mobile_phase_text(Conditions(), bad)


def _b_line(text):
    """The 'B: ...' recipe without the bracketed note."""
    assert "   B: " in text
    return text.split("   B: ", 1)[1].split("   [", 1)[0]


def _b_organic_pct(text):
    """Organic percentage printed in the B line (100.0 when B is the pure solvent)."""
    import re
    m = re.match(r"(\d+(?:\.\d+)?) % ", _b_line(text))
    return float(m.group(1)) if m else 100.0


def test_max_recommended_phi_B_reads_the_catalogue():
    for key, add in P.ADDITIVES.items():
        cap = add["precip_caution_phi_B"]
        assert P.max_recommended_phi_B(key) == (1.0 if cap is None else cap)
        assert 0.5 <= P.max_recommended_phi_B(key) <= 1.0
    # the three ammonium buffers and phosphate have a caution, the acids do not
    assert {k for k in P.ADDITIVES if P.max_recommended_phi_B(k) < 1.0} == {
        "H3PO4_20mM", "NH4FA_10mM_pH3.5", "NH4OAc_10mM_pH6.8", "NH4HCO3_10mM_pH10"}
    with pytest.raises(KeyError):
        P.max_recommended_phi_B("nope")


def test_mobile_phase_text_never_prints_an_unpreparable_buffer_recipe():
    """Regression: salts must not be shown dissolved in 100 % organic (the default phi_B = 1.0)."""
    for add_key, add in P.ADDITIVES.items():
        cap = P.max_recommended_phi_B(add_key)
        for org_key, org in P.ORGANICS.items():
            cond = Conditions(organic=org_key, additive=add_key)
            solvent = org["solvent_name"]
            for pb in (1.0, 0.999, 0.99, 0.97, 0.96, 0.95, 0.9, 0.8, 0.7, 0.5, 0.1):
                txt = P.mobile_phase_text(cond, pb)
                assert txt.startswith("A: water + ")
                # the B line can always be prepared: organic content <= the catalogue caution
                assert _b_organic_pct(txt) <= 100.0 * cap + 1e-9, (add_key, org_key, pb, txt)
                if cap < 1.0:
                    # never the literal "B: <solvent> + <salt>" (pure organic) for a salt
                    assert f"B: {solvent} + " not in txt, (add_key, org_key, pb, txt)
                    assert "water" in _b_line(txt), (add_key, org_key, pb)
                # note present exactly when the requested phi_B exceeds the caution
                noted = "[Eluent B shown at" in txt
                assert noted == (pb > cap + 1e-12), (add_key, org_key, pb)
                # ... which is exactly when compatibility_warnings reports the precipitation caution
                warned = any("precipitate" in s for s in P.compatibility_warnings(cond, phi_B=pb))
                assert warned == noted, (add_key, org_key, pb)
    # the concrete strings from the review
    t = P.mobile_phase_text(Conditions(additive="NH4OAc_10mM_pH6.8"))
    assert "B: 95 % acetonitrile / 5 % water + 10 mM ammonium acetate" in t
    assert "B: acetonitrile + 10 mM ammonium acetate" not in t
    assert "not the requested 100 %" in t and "95 % or less" in t and "approximate" in t
    t = P.mobile_phase_text(Conditions(additive="H3PO4_20mM"))
    assert "B: 80 % acetonitrile / 20 % water + 20 mM phosphoric acid" in t and "not the requested 100 %" in t
    for key in ("NH4FA_10mM_pH3.5", "NH4HCO3_10mM_pH10"):
        t = P.mobile_phase_text(Conditions(additive=key))
        assert "B: 95 % acetonitrile / 5 % water + " in t and "[Eluent B shown at 95 %" in t
    # requested value is reported in the note
    t = P.mobile_phase_text(Conditions(additive="NH4OAc_10mM_pH6.8", organic="MeOH"), 0.97)
    assert "B: 95 % methanol / 5 % water + 10 mM ammonium acetate" in t and "not the requested 97 %" in t


def test_mobile_phase_text_unchanged_when_no_caution_applies():
    # additives without a precipitation caution: pure-organic B is a valid recipe, no note, ever
    for key in ("TFA_0.1", "TFA_0.05", "FA_0.1", "DFA_0.1", "HFBA_0.1"):
        for org in P.ORGANICS:
            t = P.mobile_phase_text(Conditions(organic=org, additive=key))
            assert f"B: {P.ORGANICS[org]['solvent_name']} + " in t and "[" not in t and "water" not in _b_line(t)
    # salts at or below the caution: the plain recipe for the requested phi_B, no note
    t = P.mobile_phase_text(Conditions(additive="NH4OAc_10mM_pH6.8"), 0.95)
    assert t.endswith("B: 95 % acetonitrile / 5 % water + 10 mM ammonium acetate") and "[" not in t
    t = P.mobile_phase_text(Conditions(additive="H3PO4_20mM"), 0.8)
    assert t.endswith("B: 80 % acetonitrile / 20 % water + 20 mM phosphoric acid") and "[" not in t
    t = P.mobile_phase_text(Conditions(additive="NH4FA_10mM_pH3.5"), 0.5)
    assert t.endswith("B: 50 % acetonitrile / 50 % water + 10 mM ammonium formate")


def test_column_volumes_and_equilibration():
    m = P.make_method("C18_4.6x150_5um_100A")
    v0 = ph.void_volume_mL(150.0, 4.6, 0.65)
    assert P.column_volumes(m) == pytest.approx(v0) and 1.5 < v0 < 1.7
    assert P.equilibration_time_min(m) == pytest.approx(10.0 * v0 / 1.0)
    assert P.equilibration_time_min(m, 5) == pytest.approx(5.0 * v0)
    assert P.equilibration_time_min(m, 10, include_dwell=True) == pytest.approx(10.0 * v0 + m.t_dwell_min)
    m2 = m.replace(flow_mL_min=2.0)
    assert P.equilibration_time_min(m2) == pytest.approx(0.5 * P.equilibration_time_min(m))
    with pytest.raises(ValueError):
        P.equilibration_time_min(m, -1)


def test_conditions_for_column_helper():
    c = P.conditions_for_column("C4WP_4.6x250_5um_300A", organic="MeOH", additive="FA_0.1")
    assert (c.ligand, c.organic, c.additive, c.temp_C, c.cal) == ("C4", "MeOH", "FA_0.1", 50.0, (1.0, 0.0))
    c = P.conditions_for_column("C8_4.6x150_5um_100A", temp_C=35.0, cal=(0.9, 1.0))
    assert c.ligand == "C8" and c.temp_C == 35.0 and c.cal == (0.9, 1.0)


def test_compatibility_warnings():
    W = P.compatibility_warnings
    classic, hplc = "C18_4.6x150_5um_100A", "HPLC"
    assert W(Conditions(temp_C=30.0), classic, hplc, 1.0) == []
    # pH vs ligand/column window
    w = W(Conditions(additive="NH4HCO3_10mM_pH10", temp_C=30.0), classic)
    assert any("above the generic upper limit" in s for s in w)
    assert not any("upper limit" in s for s in W(
        Conditions(ligand="C18", additive="NH4HCO3_10mM_pH10", temp_C=30.0), "C18HYB_2.1x100_1.7um_pH1-12"))
    assert not any("limit" in s and "pH" in s for s in W(
        Conditions(ligand="POLYMER", additive="NH4HCO3_10mM_pH10", temp_C=40.0)))
    assert any("upper limit" in s for s in W(Conditions(additive="NH4HCO3_10mM_pH10")))       # ligand window only
    # temperature
    assert any("exceeds the generic limit" in s for s in W(Conditions(temp_C=70.0), classic))
    assert any("Low pH combined with temperature" in s for s in W(Conditions(temp_C=50.0), classic))
    assert not any("Low pH combined" in s for s in W(Conditions(ligand="POLYMER", temp_C=50.0)))
    assert not any("Low pH combined" in s for s in W(Conditions(additive="FA_0.1", temp_C=50.0), classic))
    # salts at high organic
    assert any("precipitate" in s for s in W(Conditions(additive="H3PO4_20mM"), phi_B=0.95))
    assert not any("precipitate" in s for s in W(Conditions(additive="H3PO4_20mM"), phi_B=0.7))
    # MS compatibility and UV cut-off
    assert any("non-volatile" in s for s in W(Conditions(additive="H3PO4_20mM"), ms_detection=True))
    assert any("suppresses" in s for s in W(Conditions(additive="TFA_0.1"), ms_detection=True))
    assert W(Conditions(additive="FA_0.1", temp_C=30.0), ms_detection=True) == []
    assert any("UV cut-off" in s for s in W(Conditions(), detect_nm=205.0))
    assert not any("UV cut-off" in s for s in W(Conditions(), detect_nm=254.0))
    # flow range and instrument mismatch
    assert any("preset range" in s for s in W(Conditions(), classic, hplc, 5.0))
    assert any("HPLC range" in s for s in W(Conditions(), classic, hplc, 20.0))
    assert any("intended for a UHPLC" in s for s in W(Conditions(), "C18_2.1x100_1.7um_UHPLC", "HPLC", 0.4))
    assert any("does not match" in s for s in W(Conditions(ligand="C8"), classic))


def test_unknown_preset_error_is_both_key_and_value_error():
    try:
        P.make_method("zzz")
    except P.UnknownPresetError as e:
        assert isinstance(e, KeyError) and isinstance(e, ValueError)
        assert "zzz" in str(e) and "available" in str(e)
    else:
        raise AssertionError("expected UnknownPresetError")


if __name__ == "__main__":
    import traceback

    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except BaseException as exc:      # noqa: BLE001
                if exc.__class__.__name__ == "Skipped":
                    print("SKIP", name)
                    continue
                fails += 1
                print("FAIL", name)
                traceback.print_exc()
    sys.exit(1 if fails else 0)
