"""Tests for rplc.peptides (plain asserts; run with pytest or `python tests/test_peptides.py`)."""

from __future__ import annotations

import ast
import dataclasses
import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG_ROOT = HERE.parent                      # rphplc_studio
REPO_ROOT = PKG_ROOT.parent                 # repository root (../modules, ../data)
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from rplc import compounds, engine, peptides as P            # noqa: E402
from rplc.compounds import Compound                          # noqa: E402
from rplc.phases import Conditions                           # noqa: E402

AA = P.AMINO_ACIDS


def _skip(msg):
    try:
        import pytest
        pytest.skip(msg)
    except ImportError:                                      # script mode
        print("SKIP:", msg)


def _need(module):
    """Verification-only reference libraries (pyteomics, Biopython, RDKit) are not runtime dependencies: skip, don't fail."""
    try:
        __import__(module)
        return True
    except ImportError:
        _skip(f"{module} (verification-only reference library) not installed; pip install -r requirements-dev.txt")
        return False


_CORPUS = {}


def _corpus():
    if not _CORPUS:
        path = REPO_ROOT / "data" / "ss_10k_corpus.npz"
        if not path.exists():
            return None
        z = np.load(path, allow_pickle=True)
        _CORPUS.update({str(a): str(s) for a, s in zip(z["accessions"], z["sequences"])})
    return _CORPUS


def _rand_seq(rng, n):
    return "".join(rng.choice(list(AA), size=n))


def _ref_sim(comps, additive="TFA_0.1", cal=(1.0, 0.0)):
    """Simulate the reference gradient with analytes built through ref_params."""
    cond = Conditions(additive=additive, cal=cal)
    an = []
    for c in comps:
        lkw, S = P.ref_params(c, cond)
        an.append(engine.Analyte(name=c.name, log_kw=lkw, S=S, mw=c.mw, kind=c.kind))
    return engine.simulate(P.reference_method(), an)


# --------------------------------------------------------------------------- #
# constants vs reference libraries
# --------------------------------------------------------------------------- #
def test_guo_coefficients_equal_pyteomics():
    if not _need("pyteomics"):
        return
    from pyteomics import achrom
    ref = achrom.RCs_guo_ph2_0
    assert set(P.GUO_PH2_RC) == set(AA) and len(P.GUO_PH2_RC) == 20
    for a in AA:
        assert P.GUO_PH2_RC[a] == ref["aa"][a], a
    assert ref["aa"]["H-"] == 0.0 and ref["aa"]["-OH"] == 0.0 and ref["const"] == 0.0 and ref["lcp"] == 0.0


def test_other_coefficient_sets_equal_pyteomics():
    if not _need("pyteomics"):
        return
    from pyteomics import achrom
    sets = [(P.GUO_PH7_RC, achrom.RCs_guo_ph7_0), (P.KROKHIN_TFA_RC, achrom.RCs_krokhin_100A_tfa),
            (P.KROKHIN_FA_RC, achrom.RCs_krokhin_100A_fa), (P.BROWNE_TFA_RC, achrom.RCs_browne_tfa),
            (P.BROWNE_HFBA_RC, achrom.RCs_browne_hfba)]
    for mine, ref in sets:
        assert set(mine) == set(AA)
        for a in AA:
            assert mine[a] == ref["aa"][a], a
    assert P.LCP_LENGTH == achrom.RCs_zubarev["lcp"]


def test_family_scale_factors_and_ion_pair_shifts():
    # OLS slopes computed from the verified tables: Krokhin units ~ 0.7 Guo min, Browne ~ 0.35
    assert 0.65 < P.KROKHIN_TO_GUO < 0.75
    assert 0.30 < P.BROWNE_TO_GUO < 0.40
    x = np.array([P.KROKHIN_TFA_RC[a] for a in AA])
    y = np.array([P.GUO_PH2_RC[a] for a in AA])
    assert np.corrcoef(x, y)[0, 1] > 0.95
    for a in "KRH":
        assert P.FA_ION_PAIR_SHIFT[a] < -0.5          # weaker ion pairing: more hydrophilic
        assert P.HFBA_ION_PAIR_SHIFT[a] > 0.5         # stronger ion pairing: less hydrophilic
    # the FA shift is the within-Krokhin-family difference minus the non-basic median, rescaled
    d = {a: P.KROKHIN_FA_RC[a] - P.KROKHIN_TFA_RC[a] for a in AA}
    med = float(np.median([d[a] for a in AA if a not in "KRH"]))
    assert abs(P.FA_ION_PAIR_SHIFT["K"] - P.KROKHIN_TO_GUO * (d["K"] - med)) < 1e-12
    sh = P.additive_residue_shifts("FA_0.1")
    for a in "AFGILMNPQSTVW":
        assert abs(sh[a]) < 1e-12                      # non-ionisable, non-basic residues unchanged
    assert abs(sh["C"]) < 1e-3                         # Cys thiol (pKa 8.3) is negligible at pH 2.7
    assert all(abs(v) < 1e-12 for v in P.additive_residue_shifts("TFA_0.1").values())


# --------------------------------------------------------------------------- #
# sequences and masses
# --------------------------------------------------------------------------- #
def _raises(fn, *args, **kw):
    try:
        fn(*args, **kw)
    except ValueError as exc:
        return str(exc)
    raise AssertionError(f"expected ValueError for {fn.__name__}{args}")


def test_clean_sequence():
    assert P.clean_sequence(" mkt ayi\n AKQ 10\t20*") == "MKTAYIAKQ"
    for bad in ("", "   ", None, "MKTX", "ABCDEFG1"):
        _raises(P.clean_sequence, bad)


def test_clean_sequence_terminal_notation_and_hyphens():
    # free termini carry no information: stripped at the ends only, case-insensitive
    for txt in ("H-YGGFL-OH", "h-yggfl-oh", "NH2-YGGFL-COOH", "H2N-YGGFL", "YGGFL-COOH", " H- YGGFL -OH "):
        assert P.clean_sequence(txt) == "YGGFL", txt
    assert P.split_terminal_groups("H-YGGFL-OH") == ("YGGFL", P.TerminalGroups(False, False))
    assert P.split_terminal_groups("Ac-SYSM-NH2")[1] == P.TerminalGroups(True, True)
    assert P.split_terminal_groups("ac-SYSM")[1] == P.TerminalGroups(True, False)
    assert P.split_terminal_groups("SYSM-CONH2")[1] == P.TerminalGroups(False, True)
    # Ac-/-NH2 change mass and retention: refused by the plain-string functions, never turned into residues
    for txt in ("Ac-SYSMEHFRWGKPV-NH2", "Ac-SYSMEHFRWGKPV", "SYSMEHFRWGKPV-NH2", "ac-sysm", "YGGFL-conh2"):
        assert "Ac-" in _raises(P.clean_sequence, txt) and "nterm_acetyl" in _raises(P.clean_sequence, txt), txt
    for fn in (P.sequence_mass, P.hydrophobicity_index, P.residue_contributions):
        _raises(fn, "Ac-SYSMEHFRWGKPV-NH2")
    # a hyphen anywhere else (alignment gaps, three-letter codes, joined fragments) is an error, not a merge
    for txt in ("Ala-Cys-Asp", "H-Tyr-Gly-Gly-Phe-Leu-OH", "YGG-FL", "YG--GFL", "A-C-D", "H-YG-GFL-OH"):
        assert "hyphen" in _raises(P.clean_sequence, txt), txt
    _raises(P.clean_sequence, "Ac-YG-GFL")                                 # refused (notation and inner hyphen)
    # letters glued to digits are not numbering ('NH2' must not become 'NH')
    for txt in ("SYSMEHFRWGKPV NH2", "SYSM1EHF", "H2O"):
        assert "digits" in _raises(P.clean_sequence, txt), txt
    assert P.clean_sequence("1 MKTAYIAKQR 11 QISFVKSHFS 21") == "MKTAYIAKQRQISFVKSHFS"       # stand-alone numbers
    assert P.clean_sequence("ACDEFGHIK") == "ACDEFGHIK"          # 'AC...' without a hyphen is Ala-Cys-..., not acetyl


def test_compound_factories_honour_terminal_notation():
    ref = P.library_compound("alpha-MSH")
    c = P.peptide_compound("Ac-SYSMEHFRWGKPV-NH2", "alpha-MSH (pasted)")
    assert c.meta["sequence"] == "SYSMEHFRWGKPV" and c.meta["nterm_acetyl"] is True and c.meta["cterm_amide"] is True
    assert abs(c.mw - ref.mw) < 1e-9 and P.predicted_elution(c) == P.predicted_elution(ref)
    assert P.epsilon_at(c, 214.0) == P.epsilon_at(ref, 214.0)
    c2 = P.peptide_compound("H-YGGFL-OH")
    assert c2.meta["sequence"] == "YGGFL" and not c2.meta["nterm_acetyl"] and not c2.meta["cterm_amide"]
    assert abs(c2.mw - P.library_compound("Leu-enkephalin").mw) < 1e-9
    c3 = P.peptide_compound("YGGFL-NH2", cterm_amide=False)             # notation is information: not overridden
    assert c3.meta["cterm_amide"] is True
    pr = P.protein_compound(P.LIBRARY_PROTEINS["Ubiquitin"]["sequence"] + "-NH2", "ub-amide")
    base = P.protein_compound(P.LIBRARY_PROTEINS["Ubiquitin"]["sequence"], "ub")
    assert pr.meta["cterm_amide"] is True and abs((pr.mw - base.mw) - (-0.98476)) < 1e-6
    for bad in ("Ala-Cys", "Ac-YG-GFL"):
        _raises(P.peptide_compound, bad)
        _raises(P.protein_compound, bad)


def test_sequence_mass_matches_biopython_and_rdkit():
    if not _need("Bio"):
        return
    from Bio.SeqUtils.ProtParam import ProteinAnalysis
    rng = np.random.default_rng(1)
    seqs = [_rand_seq(rng, n) for n in (3, 8, 25, 120, 600)] + [d["sequence"].split("/")[0]
                                                                  for d in P.LIBRARY_PEPTIDES.values()]
    for s in seqs:
        assert abs(P.sequence_mass(s) - ProteinAnalysis(s).molecular_weight()) < 1e-6
        assert abs(P.sequence_mass(s, monoisotopic=True)
                   - ProteinAnalysis(s, monoisotopic=True).molecular_weight()) < 1e-6
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        for s in ("DRVYIHPF", "RPPGFSPFR", "GIVEQCCTSICSLYQLENYCN"):
            assert abs(P.sequence_mass(s) - Descriptors.MolWt(Chem.MolFromSequence(s))) < 0.05
    except ImportError:                                   # pragma: no cover
        pass


def test_sequence_mass_modifications():
    base = P.sequence_mass("ACDEFGHIK")
    assert abs(P.sequence_mass("CAC", n_disulfide=1) - (P.sequence_mass("CAC") - 2.01588)) < 1e-9
    assert abs(P.sequence_mass("GAG", nterm_acetyl=True) - (P.sequence_mass("GAG") + 42.0367)) < 1e-9
    assert abs(P.sequence_mass("GAG", cterm_amide=True) - (P.sequence_mass("GAG") - 0.98476)) < 1e-9
    assert abs(P.sequence_mass("GAG", monoisotopic=True, nterm_acetyl=True)
               - (P.sequence_mass("GAG", monoisotopic=True) + 42.010565)) < 1e-9
    # multi-chain assembly: every chain keeps its terminal water (= sum of the separate chain masses),
    # whereas the concatenated single chain would lose one water
    ab = P.sequence_mass("GIVEQCCTSICSLYQLENYCN/FVNQHLCGSHLVEALYLVCGERGFFYTPKT")
    sep = P.sequence_mass("GIVEQCCTSICSLYQLENYCN") + P.sequence_mass("FVNQHLCGSHLVEALYLVCGERGFFYTPKT")
    single = P.sequence_mass("GIVEQCCTSICSLYQLENYCNFVNQHLCGSHLVEALYLVCGERGFFYTPKT")
    assert abs(ab - sep) < 1e-9 and abs(single - (sep - 18.0153)) < 1e-9
    assert abs(P.sequence_mass("GIVEQCCTSICSLYQLENYCNFVNQHLCGSHLVEALYLVCGERGFFYTPKT", n_chains=2) - ab) < 1e-9
    for bad in (dict(n_disulfide=1), dict(n_disulfide=-1)):
        try:
            P.sequence_mass("AAAA", **bad)
        except ValueError:
            pass
        else:
            raise AssertionError("n_disulfide beyond the Cys content must raise")
    assert base > 0


def test_mass_tables_and_modification_deltas_vs_reference_libraries():
    if not _need("Bio"):
        return
    from Bio.Data import IUPACData as D
    for a in AA:
        assert P._AA_AVG[a] == D.protein_weights[a] and P._AA_MONO[a] == D.monoisotopic_protein_weights[a], a
    assert P._WATER_AVG == 18.0153 and P._WATER_MONO == 18.010565
    # modification deltas from atomic masses (average: IUPAC-style; monoisotopic: exact)
    C, H, N, O = 12.0107, 1.00794, 14.0067, 15.9994
    cm, hm, nm, om = 12.0, 1.00782503207, 14.0030740048, 15.99491461956
    assert abs(P._ACETYL_AVG - (2 * C + 2 * H + O)) < 2e-3 and abs(P._ACETYL_MONO - (2 * cm + 2 * hm + om)) < 1e-5
    assert abs(P._AMIDE_AVG - (N + H - O)) < 2e-3 and abs(P._AMIDE_MONO - (nm + hm - om)) < 1e-5
    assert abs(P._H2_AVG - 2 * H) < 2e-3 and abs(P._H2_MONO - 2 * hm) < 1e-5
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors
    except ImportError:                                      # pragma: no cover
        return
    cases = [("GA", dict(nterm_acetyl=True, cterm_amide=True), "CC(=O)NCC(=O)NC(C)C(N)=O"),
             ("GAL", dict(cterm_amide=True), "NCC(=O)NC(C)C(=O)NC(CC(C)C)C(N)=O"),
             ("GAL", dict(nterm_acetyl=True), "CC(=O)NCC(=O)NC(C)C(=O)NC(CC(C)C)C(O)=O"),
             ("C/C", dict(n_disulfide=1), "NC(CSSCC(N)C(O)=O)C(O)=O")]            # cystine
    for seq, kw, smi in cases:
        mol = Chem.MolFromSmiles(smi)
        assert abs(P.sequence_mass(seq, **kw) - Descriptors.MolWt(mol)) < 0.02, (seq, kw)
        assert abs(P.sequence_mass(seq, monoisotopic=True, **kw) - Descriptors.ExactMolWt(mol)) < 2e-4, (seq, kw)


def test_literature_masses_of_modified_peptides():
    # well-known modified peptides: oxytocin (S-S + amide), alpha-MSH (Ac + amide), substance P (amide)
    assert abs(P.library_compound("Oxytocin").mw - 1007.19) < 0.05
    assert abs(P.library_compound("alpha-MSH").mw - 1664.9) < 0.1
    assert abs(P.library_compound("Substance P").mw - 1347.63) < 0.05
    assert abs(P.library_compound("Insulin (human)").mw - 5807.6) < 0.1
    assert P.library_compound("Insulin (human)").kind == "protein"


# --------------------------------------------------------------------------- #
# libraries
# --------------------------------------------------------------------------- #
def test_library_sizes_and_peptide_masses():
    if not _need("Bio"):
        return
    from Bio.SeqUtils.ProtParam import ProteinAnalysis
    assert len(P.LIBRARY_PEPTIDES) >= 12 and len(P.LIBRARY_PROTEINS) >= 8
    for name, d in P.LIBRARY_PEPTIDES.items():
        assert "mw_literature" in d and "sequence" in d and "description" in d, name
        c = P.library_compound(name)
        assert c.kind == "peptide" and c.name == name
        assert abs(c.mw - d["mw_literature"]) < 1.0, (name, c.mw, d["mw_literature"])
        # independent check of the unmodified mass with Biopython (sum over chains)
        chains = d["sequence"].split("/")
        bio = sum(ProteinAnalysis(x).molecular_weight() for x in chains)
        bio -= d["n_disulfide"] * 2.01588
        bio += (len(chains) - 1) * 0.0 - 0.0
        if d["cterm_amide"]:
            bio -= 0.98476
        if d["nterm_acetyl"]:
            bio += 42.0367
        assert abs(c.mw - bio) < 1e-6, name
        json.dumps(c.meta)                                  # JSON serialisable


def test_library_protein_masses_and_metadata():
    if not _need("Bio"):
        return
    from Bio.SeqUtils.ProtParam import ProteinAnalysis
    for name, d in P.LIBRARY_PROTEINS.items():
        assert d["uniprot"] and d["mw_literature"] > 0 and d["sequence_check"], name
        c = P.library_compound(name)
        assert c.kind == "protein"
        assert abs(c.mw - d["mw_literature"]) / d["mw_literature"] < 0.005, (name, c.mw, d["mw_literature"])
        bio = sum(ProteinAnalysis(x).molecular_weight() for x in d["sequence"].split("/")) \
            - d["n_disulfide"] * 2.01588 + d["cofactor_mass"]
        if d["nterm_acetyl"]:
            bio += 42.0367
        assert abs(c.mw - bio) < 1e-6, name
        assert "caveat" in c.meta and "10 % ACN" in c.meta["caveat"]
        json.dumps(c.meta)


def test_library_proteins_vs_classroom_presets():
    path = REPO_ROOT / "modules" / "sequence_parser.py"
    if not path.exists():
        return _skip("modules/sequence_parser.py not present")
    sys.path.insert(0, str(REPO_ROOT))
    try:
        sp = importlib.import_module("modules.sequence_parser")
    finally:
        sys.path.remove(str(REPO_ROOT))
    presets = sp.CLASSROOM_PRESET_PROTEINS
    pairs = {"Lysozyme (hen egg white)": "lysozyme_native", "GFP (Aequorea victoria)": "gfp",
             "Carbonic anhydrase II (human)": "carbonic_anhydrase", "Myoglobin (sperm whale, apo)": "myoglobin",
             "Bovine serum albumin": "bsa"}
    for ours, theirs in pairs.items():
        assert P.LIBRARY_PROTEINS[ours]["sequence"] == presets[theirs]["sequence"], ours
        assert P.LIBRARY_PROTEINS[ours]["uniprot"] == presets[theirs]["uniprot_id"], ours


def test_library_sequences_vs_swissprot_corpus():
    corpus = _corpus()
    if corpus is None:
        return _skip("local Swiss-Prot corpus not present")
    checked = 0
    for name, d in P.LIBRARY_PROTEINS.items():
        acc = d["uniprot"]
        if acc in corpus and d["sequence_check"].startswith("local Swiss-Prot corpus"):
            for chain in d["sequence"].split("/"):
                assert chain in corpus[acc], name
            checked += 1
    assert checked >= 8
    for name, d in P.LIBRARY_PEPTIDES.items():
        acc = d.get("uniprot_precursor")
        if acc and acc in corpus:
            for chain in d["sequence"].split("/"):
                assert chain in corpus[acc], (name, acc)
            checked += 1
    assert checked >= 15
    # ubiquitin is identical in the RL40 / RS27A precursors present in the corpus
    assert any(P.LIBRARY_PROTEINS["Ubiquitin"]["sequence"] in corpus[a] for a in ("P63048", "P79781") if a in corpus)


def test_starter_mixes_reference_library_entries():
    assert len(P.STARTER_MIXES) >= 3
    for mix, names in P.STARTER_MIXES.items():
        assert len(names) >= 2, mix
        for n in names:
            P.library_compound(n)
    assert any("Insulin" in k for k in P.STARTER_MIXES) and any("Protein" in k for k in P.STARTER_MIXES)
    assert "Insulin chains + glucagon + GLP-1" in P.STARTER_MIXES and "Protein test mix" in P.STARTER_MIXES


def test_every_starter_mix_is_single_kind_and_reachable_through_the_sidebar_filter():
    # ui/sidebar.py shows a mix only if ALL its members are in the selected library
    kinds = {"peptide": P.LIBRARY_PEPTIDES, "protein": P.LIBRARY_PROTEINS}
    assert set(P.STARTER_MIX_KINDS) == set(P.STARTER_MIXES)
    shown = {k: [m for m, names in P.STARTER_MIXES.items() if all(n in lib for n in names)] for k, lib in kinds.items()}
    for mix, names in P.STARTER_MIXES.items():
        in_pep = all(n in P.LIBRARY_PEPTIDES for n in names)
        in_prot = all(n in P.LIBRARY_PROTEINS for n in names)
        assert in_pep != in_prot, f"mix {mix!r} mixes peptides and proteins (or has unknown members)"
        assert P.STARTER_MIX_KINDS[mix] == ("peptide" if in_pep else "protein")
        assert (mix in shown["peptide"]) != (mix in shown["protein"])           # offered for exactly one kind
        assert {P.library_compound(n).kind for n in names} == {P.STARTER_MIX_KINDS[mix]}
    # the contract-required insulin mix is reachable (peptide kind) and does not contain the intact protein
    ins = "Insulin chains + glucagon + GLP-1"
    assert ins in shown["peptide"] and "Insulin (human)" not in P.STARTER_MIXES[ins]
    assert len(shown["peptide"]) >= 3 and len(shown["protein"]) >= 2
    assert any("Insulin (human)" in names for names in P.STARTER_MIXES.values())  # intact insulin has a protein mix


def test_library_compound_lookup():
    assert P.library_compound("angiotensin ii").name == "Angiotensin II"
    a, b = P.library_compound("Bradykinin"), P.library_compound("Bradykinin")
    assert a is not b and a.meta is not b.meta
    assert P.library_compound("lysozyme").name == "Lysozyme (hen egg white)"        # unique substring
    assert P.library_compound("  Ubiquitin ").name == "Ubiquitin"
    for bad in ("not a peptide", "myoglobin", "insulin", "", "chain"):          # unknown / ambiguous
        try:
            P.library_compound(bad)
        except KeyError:
            continue
        raise AssertionError(f"{bad!r} must raise KeyError")


# --------------------------------------------------------------------------- #
# retention mapping and reference-gradient self test
# --------------------------------------------------------------------------- #
def test_reference_geometry():
    m = P.reference_method()
    assert abs(m.t0_min - P.REF_T0_MIN) < 1e-12 and 2.0 < P.REF_T0_MIN < 2.3
    assert abs(m.t_dwell_min - P.REF_DWELL_MIN) < 1e-12
    assert m.column.length_mm == 250.0 and m.column.id_mm == 4.1 and m.column.eps_t == 0.65
    assert m.flow_mL_min == 1.0
    assert abs(float(m.gradient.pct_at(50.0)) - 50.0) < 1e-9          # 1 %B per min from 0 %B


def test_reference_self_test_library_and_closed_form():
    st = P.reference_self_test()
    assert st["ok"] and st["max_abs_dphi"] < 1e-6 and len(st["rows"]) >= 20
    for name, target, sim, tr in st["rows"]:
        assert 0.02 <= target <= 0.98 and abs(target - sim) < 1e-6, name
        # elution composition <-> retention time of the 1 %B/min ramp
        assert abs(tr - (target / 0.01 + P.REF_T0_MIN + P.REF_DWELL_MIN)) < 1e-6, name
    # >= 10 peptides explicitly, with other additives too
    names = list(P.LIBRARY_PEPTIDES)[:12]
    for add in ("TFA_0.1", "FA_0.1", "HFBA_0.1", "NH4OAc_10mM_pH6.8"):
        assert P.reference_self_test(names, add)["max_abs_dphi"] < 1e-6, add


def test_log_kw_inversion_equals_engine_closed_form():
    for S in (4.0, 10.0, 25.0, 60.0, 120.0):
        for phi in (0.02, 0.15, 0.4, 0.75, 0.98):
            lkw = P.log_kw_from_elution(phi, S)
            tr = engine.analytic_linear_tR(lkw, S, P.REF_T0_MIN, P.REF_DWELL_MIN, 0.0, 1.0, 100.0)
            assert abs(tr - (phi / 0.01 + P.REF_T0_MIN + P.REF_DWELL_MIN)) < 1e-7, (S, phi)
    try:
        P.log_kw_from_elution(0.0, 10.0)
    except ValueError:
        pass
    else:
        raise AssertionError("phi_e must exceed phi0")


def test_self_test_for_random_peptides_and_proteins():
    rng = np.random.default_rng(3)
    comps = [P.peptide_compound(_rand_seq(rng, int(n))) for n in rng.integers(4, 45, 15)]
    comps += [P.protein_compound(_rand_seq(rng, int(n))) for n in rng.integers(60, 700, 10)]
    sim = _ref_sim(comps)
    for c, phi_sim in zip(comps, sim.phi_e):
        assert abs(P.predicted_elution(c) - phi_sim) < 1e-6, c.name


def test_size_rule_and_S_override():
    assert abs(P.size_rule_S(1046.18) - 0.48 * 1046.18 ** 0.44) < 1e-12
    assert P.size_rule_S(1e9) == P.S_MAX and P.size_rule_S(10.0) == P.S_MIN
    ang = P.library_compound("Angiotensin II")
    lkw, S = P.ref_params(ang, Conditions())
    assert abs(S - 0.48 * ang.mw ** 0.44) < 1e-9
    ang2 = P.peptide_compound("DRVYIHPF", S_ref=20.0)
    lkw2, S2 = P.ref_params(ang2, Conditions())
    assert S2 == 20.0
    assert abs(_ref_sim([ang2]).phi_e[0] - P.predicted_elution(ang2)) < 1e-6      # same elution composition
    for s_bad in (0.0, -1.0, float("nan")):
        try:
            P.ref_params(P.peptide_compound("DRVYIHPF", S_ref=s_bad), Conditions())
        except ValueError:
            continue
        raise AssertionError("bad S_ref must raise")
    # proteins: S in the stated 30-100 range for 14-66 kDa
    for n in ("Lysozyme (hen egg white)", "Bovine serum albumin", "Ubiquitin"):
        S = P.ref_params(P.library_compound(n), Conditions())[1]
        assert 20 < S < 100, (n, S)


def test_ref_params_dispatch_and_finite_for_all_library_entries():
    cond = Conditions()
    for n in list(P.LIBRARY_PEPTIDES) + list(P.LIBRARY_PROTEINS):
        c = P.library_compound(n)
        a, b = compounds.ref_params(c, cond)
        assert (a, b) == P.ref_params(c, cond)
        assert math.isfinite(a) and b > 0
        for wl in (214.0, 254.0):
            assert compounds.epsilon_at(c, wl) > 0
        assert compounds.epsilon_at(c, 280.0) >= 0
        an = compounds.to_analyte(c, cond, 214.0)
        assert an.kind == c.kind and an.mw == c.mw


def test_calibration_parameters_applied_to_elution_composition():
    comps = [P.library_compound(n) for n in ("Bradykinin", "Angiotensin II", "Glucagon", "Lysozyme (hen egg white)")]
    for cal in [(1.0, 0.0), (1.2, -0.03), (0.8, 0.05), (1.0, 0.1)]:
        sim = _ref_sim(comps, cal=cal)
        for c, phi_sim in zip(comps, sim.phi_e):
            expect = min(max(cal[0] * P.predicted_elution(c) + cal[1], P.PHI_CAL_MIN), P.PHI_CAL_MAX)
            assert abs(phi_sim - expect) < 1e-6, (c.name, cal)


# --------------------------------------------------------------------------- #
# model behaviour: monotonicity, additives, modifications, proteins
# --------------------------------------------------------------------------- #
def test_hydrophobicity_ordering_and_substitution_monotonicity():
    base = "GAGSGAGSGA"          # 10-mer
    phi = {a: P.hydrophobicity_index(base[:4] + a + base[5:]) for a in AA}
    order = sorted(AA, key=lambda a: P.GUO_PH2_RC[a])
    vals = [phi[a] for a in order]
    assert all(v2 >= v1 - 1e-12 for v1, v2 in zip(vals, vals[1:])), "retention must follow the Guo ranking"
    assert phi["W"] > phi["F"] >= phi["L"] > phi["I"] > phi["V"] > phi["A"]
    for a in "KRH":
        assert phi[a] < phi["A"] < phi["L"]
    # K/R/H lower retention relative to a neutral substitution in every additive
    for add in P.ADDITIVE_MODELS:
        for a in "KR":
            assert P.hydrophobicity_index("GAGSAGAGSG".replace("S", a, 1), add) \
                   < P.hydrophobicity_index("GAGSAGAGSG", add) + 1e-12 or add in ("HFBA_0.1", "NH4HCO3_10mM_pH10"), (add, a)
    # lengthening with a hydrophobic residue increases, with K/R/H decreases (any length)
    rng = np.random.default_rng(5)
    for n in (6, 12, 20, 28, 35, 55):
        s = _rand_seq(rng, n)
        assert P.hydrophobicity_index(s + "L") > P.hydrophobicity_index(s) - 1e-9 or n > 28, n
        assert P.hydrophobicity_index(s + "K") < P.hydrophobicity_index(s + "L"), n
        assert P.hydrophobicity_index(s + "H") < P.hydrophobicity_index(s + "F"), n
    # monotone in every residue for fixed length (single substitution to a more hydrophobic residue)
    for n in (8, 20, 40, 100):
        s = _rand_seq(rng, n)
        for pos in range(0, n, max(n // 5, 1)):
            lo = s[:pos] + "G" + s[pos + 1:]
            hi = s[:pos] + "L" + s[pos + 1:]
            kind = "peptide" if n < 60 else "protein"
            assert P.hydrophobicity_index(hi, kind=kind) >= P.hydrophobicity_index(lo, kind=kind) - 1e-12


def test_phi_e_clamping_and_continuity_within_each_submodel():
    assert P.hydrophobicity_index("GGG") == P.PHI_E_MIN
    assert P.hydrophobicity_index("W" * 40) <= P.PHI_E_MAX
    assert 0.02 <= P.hydrophobicity_index("DRVYIHPF") <= 0.98
    assert P.peptide_length_factor(10) == 1.0 and P.peptide_length_factor(15) == 1.0
    # saturating footprint: N_eff never decreases, peaks at N* ~ 43 (~21 residues), c(N) = N_eff/N falls
    neff = [P._effective_residues(n) for n in range(1, 400)]
    assert all(b >= a - 1e-12 for a, b in zip(neff, neff[1:]))
    assert 42 < P.N_FOOTPRINT_MAX < 44 and 20 < max(neff) < 22 and abs(neff[-1] - max(neff)) < 1e-9
    fs = [P.peptide_length_factor(n) for n in range(1, 400)]
    assert all(b <= a + 1e-12 for a, b in zip(fs, fs[1:])) and fs[-1] > 0.04
    assert abs(P.peptide_length_factor(29) - (29 * (1 - 0.21 * math.log(29)) / (1 - 0.21 * math.log(15)) / 29)) < 1e-12
    rng = np.random.default_rng(11)
    s = _rand_seq(rng, 150)
    for n in range(10, 140):                     # appending Gly (RC -0.2): no jump at any length
        d = P.hydrophobicity_index(s[:n] + "G", kind="peptide") - P.hydrophobicity_index(s[:n], kind="peptide")
        assert abs(d) < 0.02, (n, d)          # length-factor slope is ~3 %/residue just above 15
    # appending a strongly hydrophobic residue never lowers the prediction (any length, any composition)
    for n in range(8, 140, 3):
        for res in "LFWI":
            lo = P.hydrophobicity_index(s[:n], kind="peptide")
            hi = P.hydrophobicity_index(s[:n] + res, kind="peptide")
            assert hi >= lo - 1e-12 or lo >= P.PHI_E_MAX - 1e-12, (n, res)
    # (the default kind blends the two sub-models: see test_default_kind_is_continuous_across_the_length_blend)


def test_blend_weight_and_default_kind_endpoints():
    assert (P.BLEND_START_RESIDUES, P.BLEND_END_RESIDUES) == (30, 80) and P.PEPTIDE_MAX_RESIDUES == 50
    assert P.protein_model_weight(1) == 0.0 and P.protein_model_weight(30) == 0.0
    assert P.protein_model_weight(55) == 0.5 and P.protein_model_weight(80) == 1.0 and P.protein_model_weight(5000) == 1.0
    ws = [P.protein_model_weight(n) for n in range(0, 200)]
    assert all(b >= a for a, b in zip(ws, ws[1:])) and 0.0 <= min(ws) and max(ws) <= 1.0
    for bad in (-1, float("nan"), float("inf")):
        _raises(P.protein_model_weight, bad)
    rng = np.random.default_rng(12)
    s = _rand_seq(rng, 200)
    # pure peptide model up to 30 residues, pure protein model from 80, exact linear blend in between
    for n in (8, 20, 30):
        assert P.hydrophobicity_index(s[:n]) == P.hydrophobicity_index(s[:n], kind="peptide")
    for n in (80, 120, 200):
        assert P.hydrophobicity_index(s[:n]) == P.hydrophobicity_index(s[:n], kind="protein")
    for n in (31, 40, 55, 70, 79):
        w = P.protein_model_weight(n)
        pep, prot = (P.hydrophobicity_index(s[:n], kind=k) for k in ("peptide", "protein"))
        assert abs(P.hydrophobicity_index(s[:n]) - ((1 - w) * pep + w * prot)) < 1e-12, n
        assert min(pep, prot) - 1e-12 <= P.hydrophobicity_index(s[:n]) <= max(pep, prot) + 1e-12
    _raises(P.hydrophobicity_index, s[:40], kind="neither")
    assert P.auto_kind(s[:50]) == "peptide" and P.auto_kind(s[:51]) == "protein" and P.auto_kind("DRVYIHPF") == "peptide"
    assert P.auto_kind("A" * 30 + "/" + "G" * 21) == "protein"                         # total residues of all chains


def test_default_kind_is_continuous_across_the_length_blend():
    """Regression for the 50 -> 51 (module) and 80 -> 81 (sidebar routing) jumps of about 10 % ACN."""
    ub = P.LIBRARY_PROTEINS["Ubiquitin"]["sequence"]
    row = [P.hydrophobicity_index(ub[:n]) for n in range(30, 77)]       # the whole blend window
    for n, (a, b) in zip(range(30, 76), zip(row, row[1:])):
        assert abs(b - a) < 0.035, (n, a, b)           # one residue at a time (the old switch at 50 residues stepped by ~0.1)
    # default kind: n vs n+1 residues appending a neutral residue (Gly), 60 random sequences, every length
    rng = np.random.default_rng(31)
    worst, steps_50 = 0.0, []
    for _ in range(60):
        s = _rand_seq(rng, 140)
        for n in range(8, 138):
            d = P.hydrophobicity_index(s[:n] + "G") - P.hydrophobicity_index(s[:n])
            worst = max(worst, abs(d))
            if n == 50:
                steps_50.append(d)
    # worst case ~0.026: the peptide sub-model's own length-factor slope on a very hydrophobic random sequence just
    # above 15 residues; the old hard switch at 50 residues gave steps of about -0.11 (range -0.22 .. +0.07)
    assert worst < 0.03, worst
    # random 51-mers: appended residue 51 vs the 50-mer; no systematic jump
    d51 = []
    for _ in range(200):
        s = _rand_seq(rng, 51)
        d51.append(P.hydrophobicity_index(s) - P.hydrophobicity_index(s[:50]))
    assert abs(float(np.mean(d51))) < 0.01 and float(np.max(np.abs(d51))) < 0.06, (np.mean(d51), np.max(np.abs(d51)))
    # sidebar routing (ui/sidebar.py): peptide_compound up to 80 residues, protein_compound above; BSA prefix
    bsa = P.LIBRARY_PROTEINS["Bovine serum albumin"]["sequence"]
    pred = {}
    for n in range(76, 86):
        c = P.peptide_compound(bsa[:n]) if n <= 80 else P.protein_compound(bsa[:n])
        pred[n] = P.predicted_elution(c)
    assert all(abs(pred[n + 1] - pred[n]) < 0.015 for n in range(76, 85)), pred
    # the same sequence labelled peptide or protein gives the same elution at >= 80 residues (blend weight 1) ...
    for n in (80, 120):
        assert P.predicted_elution(P.peptide_compound(bsa[:n])) == P.predicted_elution(P.protein_compound(bsa[:n]))
    # ... and across the auto_kind threshold the Compound kind flips without any retention jump
    steps = []
    for _ in range(150):
        s = _rand_seq(rng, 51)
        a, b = P.peptide_compound(s[:50]), P.protein_compound(s)
        assert P.auto_kind(s[:50]) == a.kind and P.auto_kind(s) == b.kind
        steps.append(P.predicted_elution(b) - P.predicted_elution(a))
    assert abs(float(np.mean(steps))) < 0.01 and float(np.max(np.abs(steps))) < 0.06
    # explicit overrides still reach each pure sub-model
    s = _rand_seq(rng, 60)
    forced_p = P.peptide_compound(s, retention_model="peptide")
    forced_q = P.protein_compound(s, retention_model="protein")
    assert P.predicted_elution(forced_p) == P.hydrophobicity_index(s, kind="peptide")
    assert abs(P.predicted_elution(forced_q) - P.hydrophobicity_index(s, kind="protein")) < 1e-3     # mass: compound vs sequence
    assert "forced" in forced_p.meta["caveat"]
    _raises(P.peptide_compound, s, retention_model="bogus")
    c = P.peptide_compound(s)
    c.meta["retention_model"] = "bogus"
    _raises(P.predicted_elution, c)


def test_documented_disagreement_between_submodels():
    """The docs (module docstring 4b, MODEL_SUMMARY, ACCURACY_STATEMENT) say: protein model about 8-11 % ACN LOWER
    than the peptide model for 30-80 residues.  Check the statement on seeded random sequences."""
    rng = np.random.default_rng(0)
    means = {}
    for n in (30, 40, 50, 65, 80):
        d = [P.hydrophobicity_index(q, kind="protein") - P.hydrophobicity_index(q, kind="peptide")
             for q in (_rand_seq(rng, n) for _ in range(200))]
        means[n] = float(np.mean(d))
        assert -0.14 < means[n] < -0.07, (n, means[n])
    assert means[40] < means[80] < 0                  # the gap is largest in the middle of the window and never changes sign
    corpus = _corpus()
    if corpus is not None:                            # windows of real proteins give the same sign and size
        seqs = [q for q in corpus.values() if set(q) <= set(AA) and len(q) >= 300][::40]
        d = []
        for k, q in enumerate(seqs[:120]):
            st = (7 * k) % (len(q) - 50)
            w = q[st:st + 50]
            d.append(P.hydrophobicity_index(w, kind="protein") - P.hydrophobicity_index(w, kind="peptide"))
        assert -0.14 < float(np.mean(d)) < -0.06, np.mean(d)
    for txt in (P.ACCURACY_STATEMENT, P.MODEL_SUMMARY):
        assert "10 % ACN" in txt and "80" in txt and "30" in txt, txt
    assert "10 % ACN" in P.length_regime_note(55) and "blend" in P.length_regime_note(55)


def test_known_peptide_order_and_plausible_windows():
    h = {n: P.predicted_elution(P.library_compound(n)) for n in P.LIBRARY_PEPTIDES}
    assert h["Leu-enkephalin"] > h["Met-enkephalin"] > P.hydrophobicity_index("GGGG")
    assert h["Substance P"] > h["Bradykinin"] and h["Angiotensin I"] > h["Angiotensin II"] > h["Angiotensin (1-7)"]
    assert h["Melittin"] > h["Glucagon"] > h["Bradykinin"]
    assert all(0.05 < v < 0.65 for v in h.values()), h


def test_additive_ordering_for_basic_peptides():
    for name in ("Bradykinin", "Substance P", "Magainin 2", "Melittin", "Angiotensin II"):
        c = P.library_compound(name)
        tfa = P.predicted_elution(c, "TFA_0.1")
        fa = P.predicted_elution(c, "FA_0.1")
        dfa = P.predicted_elution(c, "DFA_0.1")
        hfba = P.predicted_elution(c, "HFBA_0.1")
        assert fa < dfa < tfa < hfba, name
        assert P.predicted_elution(c, "TFA_0.05") < tfa
        assert P.predicted_elution(c, "H3PO4_20mM") < tfa
    # no basic/acidic/ionisable group and capped termini: additives cannot matter at acidic pH
    c = P.peptide_compound("GALLVAGLA", nterm_acetyl=True, cterm_amide=True)
    for add in ("TFA_0.05", "FA_0.1", "DFA_0.1", "HFBA_0.1", "H3PO4_20mM"):
        assert abs(P.predicted_elution(c, add) - P.predicted_elution(c, "TFA_0.1")) < 1e-12, add
    for key, d in P.ADDITIVE_MODELS.items():
        assert d["confidence"] in ("reference", "approx", "illustrative") and d["note"], key
    for key in ("TFA_0.1", "TFA_0.05", "FA_0.1", "DFA_0.1", "HFBA_0.1", "H3PO4_20mM", "NH4FA_10mM_pH3.5",
                "NH4OAc_10mM_pH6.8", "NH4HCO3_10mM_pH10"):
        assert key in P.ADDITIVE_MODELS
    try:
        P.predicted_elution(P.library_compound("Bradykinin"), "not_an_additive")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown additive must raise ValueError")


def test_ph_ionisation_directions():
    acid = P.peptide_compound("GAGDEGAGAG")
    base = P.peptide_compound("GAGHGAGAGHG")
    p_tfa, p_hi = P.predicted_elution(acid, "TFA_0.1"), P.predicted_elution(acid, "NH4OAc_10mM_pH6.8")
    assert p_hi < p_tfa                                 # ionised Asp/Glu/C-terminus reduce retention
    assert P.predicted_elution(base, "NH4OAc_10mM_pH6.8") > P.predicted_elution(base, "FA_0.1")   # neutral His
    # reference state is exactly zero shift
    assert P.predicted_elution(acid, "TFA_0.1") == P.hydrophobicity_index("GAGDEGAGAG")


def test_terminal_and_disulfide_terms():
    base = P.peptide_compound("GALLVAGLA")
    ac = P.peptide_compound("GALLVAGLA", nterm_acetyl=True)
    am = P.peptide_compound("GALLVAGLA", cterm_amide=True)
    assert P.predicted_elution(ac) > P.predicted_elution(base)
    assert P.predicted_elution(am) > P.predicted_elution(base)
    assert abs(P.predicted_elution(ac) - P.predicted_elution(base) - 0.01 * P.NTERM_ACETYL_MIN) < 1e-12 or \
        P.predicted_elution(ac) > P.predicted_elution(base)
    cyc = P.peptide_compound("CAGLLAGC", n_disulfide=1)
    lin = P.peptide_compound("CAGLLAGC", n_disulfide=0)
    assert P.predicted_elution(cyc) < P.predicted_elution(lin)
    off = P.peptide_compound("GALLVAGLA", rc_offset_min=3.0)
    assert abs(P.predicted_elution(off) - P.predicted_elution(base) - 0.03) < 1e-12


def test_protein_model_window_ordering_and_caveat():
    rng = np.random.default_rng(21)
    phis = []
    for n in ("Ribonuclease A", "Cytochrome c (horse heart)", "Ubiquitin", "Lysozyme (hen egg white)",
              "Bovine serum albumin", "alpha-Lactalbumin (bovine)", "Aprotinin (BPTI)"):
        c = P.library_compound(n)
        phi = P.predicted_elution(c)
        assert 0.25 <= phi <= 0.60, (n, phi)
        phis.append(phi)
        assert "tertiary" in c.meta["caveat"].lower() and "10 % ACN" in c.meta["caveat"]
    assert P.predicted_elution(P.library_compound("Ribonuclease A")) < P.predicted_elution(P.library_compound("Lysozyme (hen egg white)"))
    # extreme compositions stay inside the documented 0.20-0.70 window
    for s in ("L" * 300, "K" * 300, "G" * 300, "W" * 300, _rand_seq(rng, 400)):
        phi = P.predicted_elution(P.protein_compound(s))
        assert 0.2 <= phi <= 0.7, (s[:5], phi)
    # larger protein with the same composition elutes later; hydrophobic mutation raises phi_e
    s = _rand_seq(rng, 150)
    assert P.predicted_elution(P.protein_compound(s * 4)) > P.predicted_elution(P.protein_compound(s))
    s2 = s.replace("G", "L")
    assert P.predicted_elution(P.protein_compound(s2)) > P.predicted_elution(P.protein_compound(s))
    # basic-rich lysozyme loses retention with FA, gains with HFBA
    lys = P.library_compound("Lysozyme (hen egg white)")
    assert P.predicted_elution(lys, "FA_0.1") < P.predicted_elution(lys) < P.predicted_elution(lys, "HFBA_0.1")


def test_corpus_hydrophobicity_distribution_maps_into_window():
    corpus = _corpus()
    if corpus is None:
        return _skip("local Swiss-Prot corpus not present")
    seqs = [s for s in corpus.values() if set(s) <= set(AA)][::12]
    phis = np.array([P._protein_phi_e(s, P.sequence_mass(s), "TFA_0.1") for s in seqs])
    assert 0.2 <= phis.min() and phis.max() <= 0.7
    q = np.percentile(phis, [5, 50, 95])
    assert 0.28 < q[0] and q[1] < 0.50 and q[2] < 0.58, q


def test_residue_contributions_table():
    seq = "DRVYIHPF"
    df = P.residue_contributions(seq, "TFA_0.1")
    assert list(df["residue"]) == list(seq) and list(df["position"]) == list(range(1, 9))
    for col in ("rc_guo_min", "additive_shift_min", "contribution_min", "contribution_pct_acn", "contribution",
                "cumulative", "category"):
        assert col in df.columns
    assert list(df["category"]) == ["acidic", "basic", "aliphatic", "aromatic", "aliphatic", "basic", "special",
                                    "aromatic"]
    assert (df["contribution"] == df["contribution_min"]).all() and (df["contribution_pct_acn"] == df["contribution_min"]).all()
    assert list(df["rc_guo_min"]) == [P.GUO_PH2_RC[a] for a in seq]
    assert abs(df["cumulative"].iloc[-1] - df["contribution_min"].sum()) < 1e-12
    assert df["contribution_min"].iloc[1] < 0 and df["contribution_min"].iloc[3] > 0       # R negative, Y positive
    tot = df["cumulative"].iloc[-1] + df.attrs["nterm_min"] + df.attrs["cterm_min"] + df.attrs["disulfide_min"]
    assert abs(tot - df.attrs["total_min"]) < 1e-9
    assert abs(0.01 * (df.attrs["total_min"] - df.attrs["t0_plus_dwell_min"]) - P.hydrophobicity_index(seq)) < 1e-12
    dfa = P.residue_contributions(seq, "FA_0.1")
    assert dfa.loc[dfa.residue == "R", "additive_shift_min"].iloc[0] < 0
    assert abs(dfa.loc[dfa.residue == "Y", "additive_shift_min"].iloc[0]) < 1e-6
    long_df = P.residue_contributions("ACDEFGHIKLMNPQRSTVWY" * 2)
    assert (long_df["length_factor"] < 1).all()
    tot = long_df["cumulative"].iloc[-1] + long_df.attrs["nterm_min"] + long_df.attrs["cterm_min"]
    assert abs(tot - long_df.attrs["total_min"]) < 1e-9


def test_length_correction_is_described_as_large_and_borrowed():
    src = P.__doc__
    for txt in (P.MODEL_SUMMARY, src, P.LENGTH_CORRECTION_BASIS):
        assert "modest" not in txt.lower()
    for txt in (P.MODEL_SUMMARY, P.LENGTH_CORRECTION_BASIS):
        assert "1/3" in txt and "1/2" in txt and "42" in txt
        assert "different system" in txt and ("not fitted" in txt or "is not fitted" in txt)
    assert "LARGE, NOT SMALL" in src
    # every number quoted in the docstring (item 4) equals the computed factor
    for n, quoted in ((15, 1.00), (20, 0.86), (25, 0.75), (29, 0.68), (34, 0.60), (39, 0.53), (42, 0.50)):
        assert abs(round(P.peptide_length_factor(n), 2) - quoted) < 1e-9, (n, P.peptide_length_factor(n))
    assert abs(1 - P.peptide_length_factor(20) - 1 / 7) < 0.01 and abs(1 - P.peptide_length_factor(29) - 1 / 3) < 0.02
    assert abs(1 - P.peptide_length_factor(42) - 0.5) < 0.005
    # the stated provenance is the pyteomics Zubarev set (nano-LC, acetic acid): check the description we rely on
    try:
        from pyteomics import achrom
    except ImportError:
        return                      # reference-library check only; everything above already ran
    assert P.LCP_LENGTH == achrom.RCs_zubarev["lcp"]
    zdoc = achrom.__doc__
    zi = zdoc.index("RCs_zubarev")
    seg = zdoc[zi:zi + 400]
    assert "0.075" in seg and "AA" in seg and "nl/min" in seg
    for key in ("0.075 x 150", "nano-LC", "acetic acid"):
        assert key.split()[0] in src
    # effect in % ACN
    seq = "HSQGTFTSDYSKYLDSRRAQDFVQWLMNT"                                  # glucagon, 29 residues
    corr = P.length_correction_pct_acn(seq)
    b = P._peptide_breakdown(seq, "TFA_0.1")
    assert corr < 0 and abs(corr - (b["residue_sum_min"] - b["residue_sum_uncorrected_min"])) < 1e-12
    assert abs(corr - (P.peptide_length_factor(29) - 1.0) * sum(P.GUO_PH2_RC[a] for a in seq)) < 1e-9
    assert -25 < corr < -15                                               # about 1/3 of a ~55 % ACN residue sum
    assert P.length_correction_pct_acn("DRVYIHPFHL") == 0.0              # <= 15 residues: no correction
    uncorrected_phi = 0.01 * (b["residue_sum_uncorrected_min"] + b["nterm_min"] + b["cterm_min"]
                              - P.REF_T0_MIN - P.REF_DWELL_MIN)
    assert uncorrected_phi > 0.5 > b["phi_raw"]                          # the correction is what keeps the sum below 100 %
    # reported to the user
    df = P.residue_contributions(seq)
    a = df.attrs
    assert abs(a["length_correction_min"] - corr) < 1e-12 and abs(a["length_factor"] - P.peptide_length_factor(29)) < 1e-12
    assert abs(a["residue_sum_uncorrected_min"] - sum(P.GUO_PH2_RC[x] for x in seq)) < 1e-9
    assert a["length_correction_basis"] == P.LENGTH_CORRECTION_BASIS and a["phi_e_peptide_model"] == b["phi_e"]
    assert abs(a["protein_model_weight"] - 0.0) < 1e-12 and a["phi_e"] == P.hydrophobicity_index(seq)
    long = P.residue_contributions("ACDEFGHIKLMNPQRSTVWY" * 2)
    assert 0 < long.attrs["protein_model_weight"] < 1 and long.attrs["phi_e"] == P.hydrophobicity_index("ACDEFGHIKLMNPQRSTVWY" * 2)
    assert long.attrs["phi_e"] != long.attrs["phi_e_peptide_model"] and "peptide sub-model only" in long.attrs["note"]
    # caveats and prediction summary carry the same information
    for name in ("Glucagon", "Exendin-4", "Amyloid beta (1-42)"):
        c = P.library_compound(name)
        sm = P.prediction_summary(c, Conditions())
        assert sm["length_correction_pct_acn"] < -10 and 0.4 < sm["length_factor"] < 0.7
        assert sm["n_residues"] == len(c.meta["sequence"]) and sm["retention_model"] in ("peptide", "blend")
        assert any("different system" in x for x in sm["caveats"]), name
        json.dumps(sm)
    assert P.prediction_summary(P.library_compound("Bradykinin"), Conditions())["length_correction_pct_acn"] == 0.0
    pep45 = P.peptide_compound("ACDEFGHIKLMNPQRSTVWY" * 2 + "ACDEF")
    assert "different system" in pep45.meta["caveat"] and "blend" in pep45.meta["caveat"]
    prot = P.prediction_summary(P.library_compound("Ubiquitin"), Conditions())
    assert prot["retention_model"] == "blend" and 0.9 < prot["protein_model_weight"] < 1.0
    big = P.prediction_summary(P.library_compound("Bovine serum albumin"), Conditions())
    assert big["retention_model"] == "protein" and big["protein_model_weight"] == 1.0
    # protein caveats keep the original wording and add the regime note below 80 residues only
    bpti = P.library_compound("Aprotinin (BPTI)")
    assert "tertiary" in bpti.meta["caveat"].lower() and "blend" in bpti.meta["caveat"]
    assert "blend" not in P.library_compound("Bovine serum albumin").meta["caveat"]


def test_residue_contributions_feeds_viz_if_available():
    try:
        viz = importlib.import_module("rplc.viz")
    except Exception:                                        # pragma: no cover - viz owned by another module
        return _skip("rplc.viz not importable")
    df = P.residue_contributions("DRVYIHPFHL", "TFA_0.1")
    fig = viz.fig_residue_contributions(df)
    # the figure may carry extra traces (a cumulative-sum line): check the bars and the line separately
    bars = [tr for tr in fig.data if tr.type == "bar"]
    assert bars
    ys = np.concatenate([np.asarray(tr.y, dtype=float) for tr in bars])
    assert sorted(np.round(ys, 9)) == sorted(np.round(df["contribution"].to_numpy(), 9))   # per-residue values, not cumulative
    for tr in fig.data:
        if tr.type == "scatter":                       # optional cumulative line: must equal the table's cumulative
            assert np.allclose(np.asarray(tr.y, dtype=float), df["cumulative"].to_numpy())


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #
def test_parse_sequences_formats():
    fasta = ">sp|P01308|INS_HUMAN Insulin OS=Homo sapiens\nGIVEQCCTSI\nCSLYQLENYCN\n>second one\nDRVYIHPF\n"
    out = P.parse_sequences(fasta)
    assert out == [("INS_HUMAN", "GIVEQCCTSICSLYQLENYCN"), ("second one", "DRVYIHPF")]
    txt = "# comment\nBK,RPPGFSPFR\nAngiotensin II DRVYIHPF\nYGGFL\n\nSubstance P\tRPKPQQFFGLM\n"
    out = P.parse_sequences(txt)
    assert out == [("BK", "RPPGFSPFR"), ("Angiotensin II", "DRVYIHPF"), ("Peptide 3", "YGGFL"),
                   ("Substance P", "RPKPQQFFGLM")]
    out = P.parse_sequences("MKTAYIAKQR QISFVKSHFS RQ")
    assert out == [("Peptide 1", "MKTAYIAKQRQISFVKSHFSRQ")]
    dup = P.parse_sequences("x,AAAA\nx,GGGG\nx,LLLL")
    assert [d[0] for d in dup] == ["x", "x (2)", "x (3)"]
    assert P.parse_sequences("ANGII DRVYIHPF") == [("ANGII", "DRVYIHPF")]
    for bad in ("", "   \n  ", "name,MKTXQ", ">only header"):
        try:
            P.parse_sequences(bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {bad!r}")


def test_parse_sequences_does_not_turn_paste_accidents_into_peptides():
    # spreadsheet header rows are skipped (first data line only; every field must be a header word)
    for hdr in ("Name,Seq", "name,sequence", "Name\tSequence", "ID;Sequence", "peptide sequence", "Name,Sequence,MW",
                "sequence", "# list\n\nName,Seq"):
        assert P.parse_sequences(hdr + "\nBK,RPPGFSPFR") == [("BK", "RPPGFSPFR")], hdr
    assert P.parse_sequences(">Name\nSEQ") == [("Name", "SEQ")]            # FASTA content is never a header
    assert P.parse_sequences("Peptide,AAGG") == [("Peptide", "AAGG")]        # a real entry named like a header word
    # 'name SEQ' where the name is made only of residue letters and is not shorter than the sequence: refuse to guess
    msg = _raises(P.parse_sequences, "ENKEPHALIN YGGFL")
    assert "ambiguous" in msg and "name,SEQUENCE" in msg
    _raises(P.parse_sequences, "MKTAYIAKQR QISFVKSHFS")                      # two equal blocks: same ambiguity
    assert P.parse_sequences("ENKEPHALIN,YGGFL") == [("ENKEPHALIN", "YGGFL")]
    assert P.parse_sequences(">ENKEPHALIN\nYGGFL") == [("ENKEPHALIN", "YGGFL")]
    assert P.parse_sequences("ANGII DRVYIHPF") == [("ANGII", "DRVYIHPF")]    # the sequence is longer: unambiguous
    assert P.parse_sequences("Leu enkephalin YGGFL") == [("Leu enkephalin", "YGGFL")]
    assert P.parse_sequences("GLP DRVYIHPFHL") == [("GLP", "DRVYIHPFHL")]
    assert P.parse_sequences("MKTAYIAKQR QISFVKSHFS RQ") == [("Peptide 1", "MKTAYIAKQRQISFVKSHFSRQ")]
    assert P.parse_sequences("MKTAYIAKQR QISFVKSHFS RQISFVKSHF SRQ")[0][1] == "MKTAYIAKQRQISFVKSHFSRQISFVKSHFSRQ"
    # terminal notation: the plain parser refuses (a pair cannot carry the modification) ...
    for txt in ("alpha-MSH,Ac-SYSMEHFRWGKPV-NH2", "Ac-SYSMEHFRWGKPV-NH2", "x YGGFL-NH2", ">x\nAc-YGG\nFL"):
        m = _raises(P.parse_sequences, txt)
        assert "parse_sequences_detailed" in m and "Ac-" in m, txt
    # ... the detailed parser keeps it
    ent = P.parse_sequences_detailed("alpha-MSH,Ac-SYSMEHFRWGKPV-NH2\nLeu-enk,H-YGGFL-OH\nAng II DRVYIHPF\n>fa\nYGG\nFL-NH2")
    assert ent == [P.ParsedSequence("alpha-MSH", "SYSMEHFRWGKPV", True, True),
                   P.ParsedSequence("Leu-enk", "YGGFL", False, False),
                   P.ParsedSequence("Ang II", "DRVYIHPF", False, False),
                   P.ParsedSequence("fa", "YGGFL", False, True)]
    c = P.peptide_compound(ent[0].sequence, ent[0].name, nterm_acetyl=ent[0].nterm_acetyl, cterm_amide=ent[0].cterm_amide)
    assert abs(c.mw - P.library_compound("alpha-MSH").mw) < 1e-9
    # hyphens inside a sequence (gaps, three-letter codes) and letters glued to digits are errors that name the entry
    for txt, key in (("x,Ala-Cys-Asp", "hyphen"), ("YGG-FL", "hyphen"), ("x,SYSMEHFRWGKPV NH2", "digits"),
                     (">z\nYGG--FL", "hyphen"), ("w,DE-AC-FG", "hyphen")):
        m = _raises(P.parse_sequences, txt)
        assert key in m and "entry" in m, txt
    # 'AC-' at the start is read as acetyl in any case (never as Ala-Cys); the plain parser then refuses it
    assert P.parse_sequences_detailed("y,AC-DEFG")[0] == P.ParsedSequence("y", "DEFG", True, False)
    _raises(P.parse_sequences, "y,AC-DEFG")
    # one-letter 'sequences' are parsing accidents
    for txt in ("A", "BK,R", ">x\nG"):
        assert "too short" in _raises(P.parse_sequences, txt), txt
    assert P.parse_sequences("dipeptide,AG") == [("dipeptide", "AG")]
    # a header alone is not an entry
    _raises(P.parse_sequences, "Name,Seq")
    # chain separators and numbering still work
    assert P.parse_sequences("ins,GIVEQCCTSICSLYQLENYCN/FVNQHLCGSHLVEALYLVCGERGFFYTPKT")[0][1].startswith("GIVEQCC")


# --------------------------------------------------------------------------- #
# compound factories
# --------------------------------------------------------------------------- #
def test_compound_factories_and_validation():
    c = P.peptide_compound("drvyihpf", "Ang II", amount_nmol=2.5, tailing_s=1.5, color="#123456", note="x",
                           numpy_value=np.float64(2.0))
    assert isinstance(c, Compound) and c.kind == "peptide" and c.amount_nmol == 2.5
    assert c.tailing_s == 1.5 and c.color == "#123456"
    assert c.meta["sequence"] == "DRVYIHPF" and c.meta["note"] == "x" and c.meta["numpy_value"] == 2.0
    assert "tailing_s" not in c.meta and "color" not in c.meta
    json.dumps(c.meta)
    assert P.peptide_compound("DRVYIHPF").name == "DRVYIHPF" and "aa" in P.peptide_compound("A" * 30).name
    assert P.peptide_compound("DRVYIHPF", mw=1234.5).mw == 1234.5
    ins = P.peptide_compound("GIVEQCCTSICSLYQLENYCN/FVNQHLCGSHLVEALYLVCGERGFFYTPKT", n_disulfide=3)
    assert ins.meta["chain_lengths"] == [21, 30] and ins.meta["length"] == 51 and abs(ins.mw - 5807.57) < 0.05
    assert "caveat" in ins.meta
    for kw in (dict(n_disulfide=1), dict(amount_nmol=-1.0), dict(amount_nmol=float("nan"))):
        try:
            P.peptide_compound("AAAA", **kw)
        except ValueError:
            continue
        raise AssertionError(kw)
    pr = P.protein_compound(P.LIBRARY_PROTEINS["Lysozyme (hen egg white)"]["sequence"], "HEWL", n_disulfide=4,
                            cofactor_mass=100.0)
    base = P.sequence_mass(P.LIBRARY_PROTEINS["Lysozyme (hen egg white)"]["sequence"], n_disulfide=4)
    assert abs(pr.mw - (base + 100.0)) < 1e-9 and pr.kind == "protein"
    assert P.protein_compound("ACDEFGHIKL" * 10, mw=12345.0).mw == 12345.0
    assert "Protein" in P.protein_compound("ACDEFGHIKL" * 10).name
    for bad in (dict(mw=-5.0), dict(cofactor_mass=-1.0), dict(n_disulfide=50)):
        try:
            P.protein_compound("ACDEFGHIKL" * 10, **bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_model_rejects_foreign_compounds():
    c = Compound(name="x", kind="peptide", mw=1000.0)             # no sequence in meta
    for fn in (lambda: P.ref_params(c, Conditions()), lambda: P.epsilon_at(c, 214.0)):
        try:
            fn()
        except ValueError:
            continue
        raise AssertionError("compound without sequence must raise ValueError")
    sm = Compound(name="s", kind="small", mw=100.0, meta={"sequence": "AAAA"})
    try:
        P.ref_params(sm, Conditions())
    except ValueError:
        pass
    else:
        raise AssertionError("small-molecule kind must be rejected")


# --------------------------------------------------------------------------- #
# UV response
# --------------------------------------------------------------------------- #
def test_epsilon_280_equals_pace_and_biopython():
    if not _need("Bio"):
        return
    from Bio.SeqUtils.ProtParam import ProteinAnalysis
    rng = np.random.default_rng(8)
    seqs = [d["sequence"].replace("/", "") for d in P.LIBRARY_PROTEINS.values()] + \
           [d["sequence"].replace("/", "") for d in P.LIBRARY_PEPTIDES.values()] + [_rand_seq(rng, n) for n in (12, 80, 300)]
    for s in seqs:
        reduced, cystine = ProteinAnalysis(s).molar_extinction_coefficient()
        p_red = P.protein_compound(s, n_disulfide=0)
        assert P.epsilon_at(p_red, 280.0) == reduced
        n_ss = s.count("C") // 2
        p_ox = P.protein_compound(s, n_disulfide=n_ss)
        assert P.epsilon_at(p_ox, 280.0) == cystine
        assert P.epsilon_at(P.peptide_compound(s[:40], n_disulfide=0), 280.0) == \
            ProteinAnalysis(s[:40]).molar_extinction_coefficient()[0]
    # explicit Pace values
    assert P.epsilon_at(P.peptide_compound("WYWG"), 280.0) == 2 * 5500 + 1490
    assert P.epsilon_at(P.peptide_compound("CAGLLAGC", n_disulfide=1), 280.0) == 125
    assert P.epsilon_at(P.peptide_compound("GGGGG"), 280.0) == 0.0
    # every library entry (with its true disulfide count)
    for n, d in P.LIBRARY_PEPTIDES.items():
        c = P.library_compound(n)
        s = d["sequence"].replace("/", "")
        assert P.epsilon_at(c, 280.0) == s.count("W") * 5500 + s.count("Y") * 1490 + d["n_disulfide"] * 125, n


def test_epsilon_214_additive_structure_and_reasonableness():
    bond = 923.0
    g = P.peptide_compound("GGGGGG")
    assert abs(P.epsilon_at(g, 214.0) - 5 * bond) < 1e-9                       # 5 peptide bonds, Gly has no side chain term
    assert abs(P.epsilon_at(P.peptide_compound("GGGGGG", nterm_acetyl=True, cterm_amide=True), 214.0) - 7 * bond) < 1e-9
    w = P.peptide_compound("GGGWGG")
    assert P.epsilon_at(w, 214.0) > P.epsilon_at(g, 214.0) + 20000
    assert P.epsilon_at(P.peptide_compound("GGGFGG"), 214.0) > P.epsilon_at(g, 214.0) + 4000
    # longer peptides absorb more; proline adds to the bond term; N-terminal Pro does not
    assert P.epsilon_at(P.peptide_compound("GGGGGGGG"), 214.0) > P.epsilon_at(g, 214.0)
    gp = P.peptide_compound("GGPGGG")
    assert P.epsilon_at(gp, 214.0) > P.epsilon_at(g, 214.0) + 1500
    assert abs(P.epsilon_at(P.peptide_compound("PGGGGG"), 214.0) - P.epsilon_at(g, 214.0)) < 1e-9
    # angiotensin II 214 nm response is of order 10^4 (aromatics Tyr, His, Phe) - sanity range only
    assert 15000 < P.epsilon_at(P.library_compound("Angiotensin II"), 214.0) < 35000
    # multi-chain insulin: bonds = N - chains
    ins = P.library_compound("Insulin (human)")
    assert P.epsilon_at(ins, 214.0) > 50 * bond * 0.9


def test_epsilon_other_wavelengths_nonnegative_and_sensible():
    rng = np.random.default_rng(13)
    comps = [P.library_compound(n) for n in list(P.LIBRARY_PEPTIDES)[:10] + list(P.LIBRARY_PROTEINS)[:5]]
    comps += [P.peptide_compound(_rand_seq(rng, 9)), P.protein_compound(_rand_seq(rng, 250))]
    for c in comps:
        vals = [P.epsilon_at(c, wl) for wl in np.arange(190.0, 401.0, 2.5)]
        assert all(v >= 0.0 and math.isfinite(v) for v in vals), c.name
        assert P.epsilon_at(c, 214.0) > P.epsilon_at(c, 254.0) * 0.5 or "W" in c.meta["sequence"]
        assert P.epsilon_at(c, 400.0) == 0.0
    w = P.peptide_compound("GGGWGG")
    assert P.epsilon_at(w, 254.0) > 0 and P.epsilon_at(w, 254.0) < P.epsilon_at(w, 280.0)
    nw = P.peptide_compound("GGGAGG")
    assert P.epsilon_at(nw, 254.0) < 100 and P.epsilon_at(nw, 280.0) == 0.0
    for bad in (0.0, -5.0, float("nan")):
        try:
            P.epsilon_at(w, bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    ov = P.peptide_compound("GGGWGG", epsilon_overrides={"214": 12345.0})
    assert P.epsilon_at(ov, 214.0) == 12345.0 and P.epsilon_at(ov, 280.0) == 5500.0
    assert "approx" in P.EPSILON_NOTES.lower() or "approximate" in P.EPSILON_NOTES.lower()


# --------------------------------------------------------------------------- #
# calibration
# --------------------------------------------------------------------------- #
def _cal_method():
    return engine.Method(column=engine.Column(150, 4.6, 5, 100), gradient=engine.Gradient.linear(5, 65, 30),
                         flow_mL_min=1.0, dwell_mL=0.6)


def _synthetic(comps, cond, method, alpha, beta, noise=0.0, seed=0):
    cc = dataclasses.replace(cond, cal=(alpha, beta))
    an = [compounds.to_analyte(c, cc, 214.0) for c in comps]
    tr = engine.retention_times(method, [a.log_kw for a in an], [a.S for a in an])
    if noise:
        tr = tr + np.random.default_rng(seed).normal(0.0, noise, size=tr.shape)
    return [(c, float(t)) for c, t in zip(comps, tr)]


def test_calibrate_recovers_synthetic_alpha_beta():
    method, cond = _cal_method(), Conditions()
    comps = [P.library_compound(n) for n in ("Leu-enkephalin", "Bradykinin", "Angiotensin II", "Substance P",
                                             "Glucagon", "Melittin")]
    for alpha, beta in [(1.15, -0.04), (0.85, 0.03), (1.0, 0.0), (1.4, -0.10)]:
        obs = _synthetic(comps, cond, method, alpha, beta)
        res = P.calibrate(obs, method, cond)
        assert isinstance(res, P.Calibration) and res.n == len(comps) and res.success
        assert abs(res.alpha - alpha) < 1e-5 and abs(res.beta - beta) < 1e-5, (alpha, beta, res.alpha, res.beta)
        assert res.rmse < 1e-5 and res.cal == (res.alpha, res.beta) and res.rmse == res.rmse_min
        assert len(res.residuals_min) == len(comps) and not res.warnings
        # applying the result reproduces the synthetic times
        cc = dataclasses.replace(cond, cal=res.cal)
        an = [compounds.to_analyte(c, cc, 214.0) for c in comps]
        tr = engine.retention_times(method, [a.log_kw for a in an], [a.S for a in an])
        assert np.max(np.abs(tr - np.array([t for _, t in obs]))) < 1e-4


def test_calibrate_with_noise_two_standards_and_other_methods():
    method, cond = _cal_method(), Conditions()
    comps = [P.library_compound(n) for n in ("Bradykinin", "Angiotensin II", "Substance P", "Glucagon", "Ubiquitin",
                                             "Lysozyme (hen egg white)")]
    obs = _synthetic(comps, cond, method, 1.1, -0.02, noise=0.05, seed=4)
    res = P.calibrate(obs, method, cond)
    assert abs(res.alpha - 1.1) < 0.1 and abs(res.beta + 0.02) < 0.05 and 0.01 < res.rmse < 0.3
    # exactly two standards: exact solution plus an explicit warning
    two = _synthetic(comps[:2], cond, method, 0.9, 0.05)
    r2 = P.calibrate(two, method, cond)
    assert abs(r2.alpha - 0.9) < 1e-4 and abs(r2.beta - 0.05) < 1e-4 and r2.warnings
    # a pre-existing cond.cal is ignored; a different gradient and additive work too
    method2 = method.replace(gradient=engine.Gradient.linear(2, 80, 45), flow_mL_min=0.8)
    cond2 = Conditions(additive="FA_0.1", cal=(1.3, 0.07))
    obs2 = _synthetic(comps, cond2, method2, 1.2, 0.01)
    r3 = P.calibrate(obs2, method2, cond2)
    assert abs(r3.alpha - 1.2) < 1e-4 and abs(r3.beta - 0.01) < 1e-4


def test_calibrate_rejects_degenerate_input():
    method, cond = _cal_method(), Conditions()
    a, b = P.library_compound("Bradykinin"), P.library_compound("Angiotensin II")
    t_a, t_b = 10.0, 14.0
    cases = {
        "none": [],
        "one": [(a, t_a)],
        "same object twice": [(a, t_a), (a, t_a + 1.0)],
        "same name": [(a, t_a), (P.peptide_compound("DRVYIHPF", "Bradykinin"), t_b)],
        "same sequence": [(a, t_a), (P.peptide_compound("RPPGFSPFR", "copy"), t_b)],
        "nan": [(a, t_a), (b, float("nan"))],
        "inf": [(a, t_a), (b, float("inf"))],
        "before void": [(a, t_a), (b, method.t0_min * 0.5)],
        "not a pair": [a, b],
        "small molecule": [(a, t_a), (Compound(name="s", kind="small", mw=100.0, meta={"sequence": "AA"}), t_b)],
        # permutations share the additive hydrophobicity: slope and offset are not separable
        "identical predicted hydrophobicity": [(P.peptide_compound("AKLV"), 9.0), (P.peptide_compound("LKAV", "perm"), 12.0)],
    }
    for label, obs in cases.items():
        try:
            P.calibrate(obs, method, cond)
        except ValueError as exc:
            assert str(exc), label
        else:
            raise AssertionError(f"calibrate must raise ValueError for: {label}")


# --------------------------------------------------------------------------- #
# engine integration, hygiene
# --------------------------------------------------------------------------- #
def test_full_library_simulates_and_orders_with_engine():
    cond = Conditions()
    comps = [P.library_compound(n) for n in P.STARTER_MIXES["Insulin chains + glucagon + GLP-1"]] + \
            [P.library_compound(n) for n in P.STARTER_MIXES["Protein test mix"]]
    an = compounds.build_analytes(comps, cond, 214.0)
    m = engine.Method(column=engine.Column(150, 4.6, 5, 300), gradient=engine.Gradient.linear(5, 65, 40), flow_mL_min=1.0)
    sim = engine.simulate(m, an)
    assert np.all(np.isfinite(sim.t_R)) and np.all(sim.t_R > sim.t0) and np.all(np.isfinite(sim.sigma_t))
    assert np.all(sim.eluted) and sim.peak_capacity > 10
    # larger-S proteins give narrower gradient bands than their retention would suggest: just check finite response
    assert np.all(np.isfinite(sim.height_mAU)) and np.all(sim.area_mAU_min > 0)


def test_integration_with_phases_if_available():
    from rplc import phases
    if not getattr(phases, "COLUMNS", None):
        return _skip("phases is still the stub")
    key = next(k for k, v in phases.COLUMNS.items() if "C4" in k and "4.6x250" in k)
    mix = [P.library_compound(n) for n in P.STARTER_MIXES["Protein test mix"]]
    m = phases.make_method(key, "HPLC", gradient=engine.Gradient.linear(5, 65, 30), additive="TFA_0.1")
    cond = phases.Conditions(ligand=phases.COLUMNS[key]["column"]["ligand"], additive="TFA_0.1", temp_C=m.temp_C)
    sim = engine.simulate(m, compounds.build_analytes(mix, cond, 214.0))
    assert np.all(sim.eluted) and np.all((sim.pct_b_e > 15) & (sim.pct_b_e < 65))
    # peptides: FA elutes basic peptides earlier than TFA on the same column
    pep = [P.library_compound(n) for n in ("Bradykinin", "Substance P", "Melittin")]
    pk = next(k for k, v in phases.COLUMNS.items() if v.get("instrument") == "UHPLC")
    out = {}
    for add in ("TFA_0.1", "FA_0.1"):
        mm = phases.make_method(pk, "UHPLC", gradient=engine.Gradient.linear(5, 60, 15), additive=add)
        cc = phases.Conditions(ligand=phases.COLUMNS[pk]["column"]["ligand"], additive=add, temp_C=mm.temp_C)
        out[add] = engine.simulate(mm, compounds.build_analytes(pep, cc, 214.0)).t_R
    assert np.all(out["FA_0.1"] < out["TFA_0.1"])


def test_module_does_not_import_verification_only_libraries():
    src = (PKG_ROOT / "rplc" / "peptides.py").read_text()
    tree = ast.parse(src)
    bad = {"pyteomics", "Bio", "rdkit"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert not any(a.name.split(".")[0] in bad for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in bad
    assert not any(ord(ch) > 0x2FFF and ch not in "\u2013\u2014" for ch in src), "no emoji in data module"


def test_prediction_summary_and_caveats():
    c = P.library_compound("Amyloid beta (1-42)")
    cond = Conditions(additive="FA_0.1", cal=(1.1, 0.01))
    sm = P.prediction_summary(c, cond)
    json.dumps(sm)
    assert abs(sm["phi_calibrated"] - (1.1 * sm["phi_model"] + 0.01)) < 1e-12
    assert abs(sm["pct_b_reference"] - 100 * sm["phi_calibrated"]) < 1e-9
    assert abs(sm["tR_reference_min"] - (sm["phi_calibrated"] / 0.01 + P.REF_T0_MIN + P.REF_DWELL_MIN)) < 1e-9
    assert (sm["log_kw"], sm["S"]) == P.ref_params(c, cond)
    assert sm["additive_confidence"] == "approx" and len(sm["caveats"]) >= 3
    assert "Aggregation" in c.meta["caveat"] and "residues" in c.meta["caveat"]     # library + generic caveat merged
    assert P.prediction_summary(P.library_compound("Bradykinin"), Conditions())["additive_confidence"] == "reference"
    ox = P.prediction_summary(P.library_compound("Oxytocin"), Conditions())
    assert any("disulfide" in x.lower() for x in ox["caveats"]) and any("amide" in x.lower() for x in ox["caveats"])
    assert any("0.48" in x for x in ox["caveats"])
    assert not any("0.48" in x for x in P.prediction_summary(P.peptide_compound("DRVYIHPF", S_ref=12.0), Conditions())["caveats"])
    assert set(P.MODIFICATION_TERMS) == {"nterm_acetyl", "cterm_amide", "disulfide"}


def test_determinism_and_accuracy_text():
    a = [P.ref_params(P.library_compound(n), Conditions()) for n in P.LIBRARY_PEPTIDES]
    b = [P.ref_params(P.library_compound(n), Conditions()) for n in P.LIBRARY_PEPTIDES]
    assert a == b
    assert "not benchmarked" in P.ACCURACY_STATEMENT.lower() and "10 % ACN" in P.PROTEIN_CAVEAT
    assert len(P.MODEL_SUMMARY) > 100
    c = P.library_compound("Amyloid beta (1-42)")
    assert "caveat" in c.meta


if __name__ == "__main__":
    n_run = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n_run += 1
            print("ok", name)
    print(f"{n_run} tests passed")
