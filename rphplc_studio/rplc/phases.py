"""
Stationary phase / mobile phase / instrument catalogue and the
conditions -> retention modifiers for RP-HPLC Studio.

Scope and honesty statement
---------------------------
Every number in this module is a *generic-class engineering value* for teaching and
order-of-magnitude method planning.  Nothing here is a vendor specification, and
nothing has been benchmarked against measured chromatograms.  Each catalogue entry
carries ``"confidence"`` (``"approx"`` or ``"illustrative"``) and, where useful,
a ``"confidence_note"``.  Where a value was checked, the check is named in a comment
and repeated in ``tests/test_phases.py``.

How the pieces fit together (see CONTRACT.md, "Data flow")
----------------------------------------------------------
``peptides|smallmol.ref_params`` give LSS parameters on the REFERENCE system
(fully porous C18, acetonitrile/water, 25 degC, additive/pH of ``cond``).  This module
turns a different ligand / organic / temperature into two numbers::

    log10 k(phi) = (log_kw_ref + d_logkw) - (S_ref * S_scale) * phi

    d_logkw  = log10(rel_retention[ligand][kind])            ligand: k relative to C18
             + (-dH/(R ln10)) * (1/T - 1/T_ref)               van't Hoff, constant dH
    S_scale  = S_scale[ligand][kind]                          (1.0, no established effect)
             / phi_scale[organic]                             organic: phi_ACN_eq = phi / phi_scale
             * (1 + beta_S * (T - T_ref))                     weak, flagged illustrative

The additive does NOT enter :func:`condition_modifiers`: pH / ion-pairing effects on
retention are the business of ``peptides`` and ``smallmol`` (they read
``ADDITIVES[cond.additive]``).  What *this* module adds for additives is catalogue data
(pH, ion-pair strength, UV cut-off, MS compatibility, mobile-phase recipe text) and
the illustrative baseline-drift model.

Conventions
-----------
time min, flow mL/min, length mm, particle diameter um, pore size Angstrom (keys use
``A``), pressure bar, viscosity cP, temperature degC, ``phi`` organic volume fraction
0..1, ``%B`` 0..100.  ``phi_B`` is the *organic volume fraction of eluent B*:
``phi_B = 1.0`` means B is 100 % organic (plus additive), ``phi_B = 0.95`` means B is
95 % organic / 5 % water (plus additive).  Eluent A is always aqueous (``phi_A = 0``).
In every recipe the additive is assumed to be present at the *same concentration* in A
and B.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import engine
from . import physics as ph

REF_TEMP_C = 25.0
_LN10 = ph.LN10
_R = ph.R_GAS

KINDS: Tuple[str, ...] = ("small", "peptide", "protein")

# Typical S (per unit phi) used ONLY to express rel_retention as an approximate
# "elution shift in % organic" for display and tests.
#   small   : S ~ 0.25 sqrt(M) -> ~4 for M ~ 250-300 Da   (Snyder-type rule, approximate)
#   peptide : S ~ 0.48 M^0.44  -> ~14 for ~2 kDa            (Snyder-type rule, approximate)
#   protein : S ~ 0.48 M^0.44  -> ~40 for ~25 kDa           (Snyder-type rule, approximate)
REPRESENTATIVE_S: Dict[str, float] = {"small": 4.0, "peptide": 14.0, "protein": 40.0}


@dataclass(frozen=True)
class Conditions:
    ligand: str = "C18"                 # key of LIGANDS
    organic: str = "ACN"                # key of ORGANICS
    additive: str = "TFA_0.1"           # key of ADDITIVES
    temp_C: float = 30.0
    cal: Tuple[float, float] = (1.0, 0.0)   # peptide hydrophobicity calibration (alpha, beta); see peptides.calibrate


class UnknownPresetError(KeyError, ValueError):
    """Unknown catalogue key.  Subclasses both KeyError and ValueError so that callers
    may catch either; ``str()`` gives a readable message (KeyError would add quotes)."""

    def __str__(self) -> str:  # pragma: no cover - trivial
        return str(self.args[0]) if self.args else ""


# =========================================================================== #
# Lookups / validation
# =========================================================================== #
def _check_kind(kind: str) -> str:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    return kind


def _lookup(table: Dict[str, dict], key: str, what: str) -> dict:
    try:
        return table[key]
    except (KeyError, TypeError):
        raise UnknownPresetError(f"Unknown {what} {key!r}; available: {sorted(table)}") from None


def _get_ligand(key: str) -> dict:
    return _lookup(LIGANDS, key, "ligand")


def _get_organic(key: str) -> dict:
    return _lookup(ORGANICS, key, "organic modifier")


def _get_additive(key: str) -> dict:
    return _lookup(ADDITIVES, key, "additive")


def _get_column(key: str) -> dict:
    return _lookup(COLUMNS, key, "column preset")


def _get_instrument(key: str) -> dict:
    return _lookup(INSTRUMENTS, key, "instrument")


# =========================================================================== #
# LIGANDS
# =========================================================================== #
# rel_retention: k of the ligand relative to C18 at the same phi, T and solute class,
# used as d_logkw = log10(rel).
#
# DESIGN RULE (important for proteins): for large solutes log k_w is very large
# (e.g. S*phi_elution ~ 40*0.35 = 14 log units), so a *small* change in elution
# composition corresponds to a *large* change in k_w.  The numbers below were chosen so
# that, at the representative S of each class, the implied shift in elution composition
# vs C18 is of the order of the usual bench experience (a few % organic):
#
#                 small (S~4)        peptide (S~14)      protein (S~40)
#   C8            ~ -6 % org          ~ -2 % org          ~ -2 % org
#   C4            ~ -13 % org         ~ -4 % org          ~ -4 % org
#   PHENYL        ~ -4 % org          ~ -2 % org          ~ -2 % org
#   POLYMER       ~ -2 % org          ~ -2 % org          ~ -2 % org
#
# i.e. for proteins a "k ratio" of 0.03 (C4) corresponds to only ~4 % lower organic at
# elution.  These are approximate class averages, NOT measurements; real shifts depend
# on the solute, the pore size, the carbon load and the vendor.  The POLYMER row is the
# least certain.  See ligand_elution_shift_pct().
#
# S_scale: no ligand-specific correction to S is established well enough to include
# (S for a given solute is, to first order, column independent for small solutes).
# The key is kept at 1.0 so the structure exists for later refinement.  NOTE: because
# phi_e ~ (log k_w - log k_e)/S, even a 5-10 % change in S would move proteins by several
# % organic, so no unverified value is inserted.
LIGANDS: Dict[str, dict] = {
    "C18": {
        "label": "C18 (octadecyl) on silica",
        "base": "silica",
        "carbon_load_pct": 15.0,
        "carbon_load_note": "typical for ~100 A silica; wide-pore (300 A+) materials usually lower (roughly 6-12 %)",
        "ph_min": 2.0, "ph_max": 8.0, "max_temp_C": 60.0,
        "rel_retention": {"small": 1.0, "peptide": 1.0, "protein": 1.0},
        "S_scale": {"small": 1.0, "peptide": 1.0, "protein": 1.0},
        "selectivity": (
            "Hydrophobic (dispersive) retention; the reference phase of this app. Residual silanols "
            "give secondary interactions with protonated bases, mainly at mid pH and low ionic strength."),
        "best_for": (
            "Small molecules, peptides (on >= ~130 A pores), tryptic digests; the usual first choice for scouting."),
        "pitfalls": (
            "Large proteins can be very strongly retained and recover poorly on C18. Bonded-phase hydrolysis at "
            "low pH combined with heat (generic window here: pH 2-8, <= 60 degC). Some C18 phases can lose retention "
            "(dewetting) when run in ~100 % water."),
        "confidence": "approx",
        "confidence_note": "Generic silica C18 class; limits are typical, not a specification.",
    },
    "C8": {
        "label": "C8 (octyl) on silica",
        "base": "silica",
        "carbon_load_pct": 9.0,
        "carbon_load_note": "typical for ~100 A silica; approximate",
        "ph_min": 2.0, "ph_max": 8.0, "max_temp_C": 60.0,
        "rel_retention": {"small": 0.55, "peptide": 0.50, "protein": 0.15},
        "S_scale": {"small": 1.0, "peptide": 1.0, "protein": 1.0},
        "selectivity": (
            "Like C18 but less hydrophobic; retention of small molecules is typically about half to two thirds of "
            "C18 (the model uses 0.55). Similar selectivity to C18 for most analytes."),
        "best_for": (
            "Moderately to strongly hydrophobic small molecules or peptides that are too retained on C18; "
            "faster methods."),
        "pitfalls": (
            "Less retention of polar analytes (they may elute near t0). Bonded-phase loss at low pH and "
            "high temperature, as for other silica phases."),
        "confidence": "approx",
        "confidence_note": "Relative retention is a class average; the real ratio depends on carbon load and phase chemistry.",
    },
    "C4": {
        "label": "C4 (butyl) on silica, typically wide-pore",
        "base": "silica",
        "carbon_load_pct": 5.0,
        "carbon_load_note": "typical for wide-pore silica; approximate",
        "ph_min": 2.0, "ph_max": 8.0, "max_temp_C": 60.0,
        "rel_retention": {"small": 0.30, "peptide": 0.25, "protein": 0.03},
        "S_scale": {"small": 1.0, "peptide": 1.0, "protein": 1.0},
        "selectivity": (
            "Short, weakly retentive chain. Large solutes are retained less than on C18 and typically elute at "
            "lower organic content (the model: ~4 % lower for proteins, ~4 % for peptides), often with better "
            "recovery."),
        "best_for": (
            "Intact proteins, large or very hydrophobic peptides (> ~5 kDa), antibodies and their fragments (usually "
            "with heat)."),
        "pitfalls": (
            "Poor retention of small molecules and small hydrophilic peptides. Short chains are less sterically "
            "shielded, so loss of bonded phase at low pH with heat can be faster than for C18 (typical qualitative "
            "behaviour; not quantified here)."),
        "confidence": "approx",
        "confidence_note": "Protein k ratio is far below 1 because of the multi-point-contact (large S) argument in the module comment.",
    },
    "PHENYL": {
        "label": "Phenyl / phenyl-hexyl on silica",
        "base": "silica",
        "carbon_load_pct": 10.0,
        "carbon_load_note": "typical; approximate",
        "ph_min": 2.0, "ph_max": 8.0, "max_temp_C": 60.0,
        "rel_retention": {"small": 0.70, "peptide": 0.55, "protein": 0.12},
        "S_scale": {"small": 1.0, "peptide": 1.0, "protein": 1.0},
        "selectivity": (
            "Less hydrophobic than C18 plus pi-pi interactions with aromatic and unsaturated analytes. Generally "
            "the pi-pi contribution is more pronounced with methanol than with acetonitrile (acetonitrile's "
            "own pi electrons compete). The model captures only the lower hydrophobic retention, NOT the pi-pi selectivity."),
        "best_for": (
            "Aromatic compounds, positional isomers and cases where C18 does not separate a critical pair "
            "(orthogonal selectivity)."),
        "pitfalls": (
            "Selectivity differences are not predicted by this app; treat phenyl predictions as hydrophobicity-only."),
        "confidence": "approx",
        "confidence_note": "Hydrophobic retention only; pi-pi selectivity is not modelled.",
    },
    "POLYMER": {
        "label": "Polymeric reversed phase (polystyrene/divinylbenzene, PS/DVB)",
        "base": "polymer",
        "carbon_load_pct": None,
        "carbon_load_note": "not applicable (no bonded alkyl phase)",
        "ph_min": 1.0, "ph_max": 13.0, "max_temp_C": 80.0,
        "rel_retention": {"small": 0.80, "peptide": 0.60, "protein": 0.15},
        "S_scale": {"small": 1.0, "peptide": 1.0, "protein": 1.0},
        "selectivity": (
            "Hydrophobic and pi-pi retention on an organic polymer surface; no silanols, so no silanol tailing "
            "and no silica dissolution. Selectivity can differ noticeably from alkyl-silica phases."),
        "best_for": (
            "Extreme pH (1-13), high-pH peptide/protein separations, sanitisation (NaOH) and harsh cleaning, "
            "wide-pore (~1000 A) protein separations, high temperature."),
        "pitfalls": (
            "Usually lower efficiency than good silica phases; polymeric beads can swell/shrink in organic solvent "
            "and generally have lower pressure limits. Some polymeric phases tolerate higher temperatures; 80 degC is a "
            "conservative generic limit used here."),
        "confidence": "approx",
        "confidence_note": "Lowest-confidence row of the table: treat polymer predictions as qualitative.",
    },
}


def ligand_elution_shift_pct(ligand: str, kind: str, S: Optional[float] = None) -> float:
    """Approximate shift of the elution composition (in % organic, ACN-equivalent) relative to
    C18 implied by ``rel_retention``: ``100 * log10(rel) / S``.  ``S`` defaults to
    ``REPRESENTATIVE_S[kind]``.  Negative = elutes earlier than on C18.  Teaching aid only."""
    lig = _get_ligand(ligand)
    kind = _check_kind(kind)
    s = REPRESENTATIVE_S[kind] if S is None else float(S)
    if s <= 0:
        raise ValueError("S must be positive")
    return 100.0 * math.log10(lig["rel_retention"][kind]) / s


# =========================================================================== #
# ORGANICS
# =========================================================================== #
def _viscosity_max_25C(key: str) -> Tuple[float, float]:
    phi = np.linspace(0.0, 1.0, 101)
    eta = np.asarray(ph.viscosity_cP(phi, 25.0, key))
    i = int(np.argmax(eta))
    return float(eta[i]), float(phi[i])


# phi_scale: phi_ACN_equivalent = phi_org / phi_scale, S_eff = S / phi_scale.
#   ACN  1.00  reference.
#   MeOH 1.25  equal-retention rule of thumb ~40 % ACN ~ 50 % MeOH (iso-eluotropic nomogram
#              folklore).  The true ratio depends on composition and solute (roughly 1.2-1.4).
#   IPA  0.70  IPA is a stronger eluent than ACN per volume; typical equal-retention ratios
#              phi_IPA/phi_ACN ~ 0.6-0.8 (solute dependent), mid-range taken.
# The organic is assumed NOT to change log k_w (k_w is a pure-water property in the LSS picture);
# real extrapolated k_w differs somewhat between ACN and MeOH, which is ignored here.
ORGANICS: Dict[str, dict] = {
    "ACN": {
        "label": "Acetonitrile (ACN)",
        "solvent_name": "acetonitrile",
        "phi_scale": 1.0,
        "uv_cutoff_nm": 190.0,
        "ms_ok": True,
        "high_pressure": False,
        "notes": (
            "Low viscosity (lowest back-pressure of the three, small viscosity maximum near 20 % in water), "
            "UV-transparent down to ~190 nm and the usual choice for peptides and LC-MS. Aprotic; "
            "often gives sharper peaks than methanol (lower viscosity, better mass transfer)."),
        "best_for": "Default for peptides, proteins, general method development, low-wavelength UV (210-220 nm).",
        "confidence": "approx",
    },
    "MeOH": {
        "label": "Methanol (MeOH)",
        "solvent_name": "methanol",
        "phi_scale": 1.25,
        "uv_cutoff_nm": 205.0,
        "ms_ok": True,
        "high_pressure": True,
        "notes": (
            "Weaker eluent than ACN (about 25 % more organic for similar retention in the model), protic "
            "(hydrogen-bond donor/acceptor selectivity, stronger pi-pi on phenyl phases). Much higher viscosity "
            "with a maximum near 40 % in water: expect clearly higher back-pressure than with ACN, especially "
            "at low temperature. UV absorbance rises below ~215 nm, so low-wavelength gradients drift."),
        "best_for": "Selectivity changes for small molecules, phenyl phases, UV >= 220 nm, lower solvent cost.",
        "confidence": "approx",
    },
    "IPA": {
        "label": "2-Propanol (IPA)",
        "solvent_name": "2-propanol",
        "phi_scale": 0.70,
        "uv_cutoff_nm": 205.0,
        "ms_ok": True,
        "high_pressure": True,
        "notes": (
            "Stronger eluent than ACN (less organic needed; the model uses 0.7), very viscous (maximum near "
            "50 % in water): high back-pressure, so use low flow and/or elevated temperature. Helps elute very "
            "hydrophobic peptides and proteins; usually blended with ACN rather than used alone."),
        "best_for": "Large hydrophobic peptides, membrane-protein fragments, proteins sticking to C4/C18; carry-over washes.",
        "confidence": "approx",
    },
}
for _k, _o in ORGANICS.items():
    _o["viscosity_max_cP_25C"], _o["phi_at_viscosity_max"] = _viscosity_max_25C(_k)


# =========================================================================== #
# ADDITIVES
# =========================================================================== #
# pH of the aqueous eluent (approximate; apparent pH shifts with organic content and is ignored):
#   Ideal weak-acid estimate from concentration and pKa (own calculation, tests re-run it):
#     0.1 % TFA   13.1 mM  pKa ~0.2-0.5 -> 1.9   (measured/typically quoted 2.0-2.1)  -> 2.0
#     0.05 % TFA   6.5 mM                  -> 2.2   (quoted ~2.3)                       -> 2.3
#     0.1 % FA    26.5 mM  pKa 3.75       -> 2.7                                         -> 2.7
#     0.1 % DFA   15.9 mM  pKa ~1.2       -> 1.9   (guidance range 2.2-2.4; TFA reads ~0.1-0.2
#                                                   above its ideal value) -> 2.1, +/-0.3, LOW confidence
#     0.1 % HFBA   7.7 mM                 -> 2.1                                         -> 2.1
#     20 mM H3PO4 pKa1 2.15               -> 2.05  (buffered pH 2.5 phosphate is also common) -> 2.1
# The densities and pKa values used for these checks are recalled approximate values.
#
# uv_cutoff_nm: wavelength at which the eluent absorbs ~1 AU in a 1 cm cell, from commonly
# tabulated values for ~10 mM / 0.1 % solutions (recalled, approximate); DFA (by analogy with
# TFA/FA), HFBA (7.7 mM vs 13 mM TFA, equal epsilon assumed -> ~2 nm lower) and 0.05 % TFA
# (A ~ c, 7 nm per decade -> ~2 nm lower) are assumed, not recalled.
#
# ion_pair_strength 0..3 and ms_suppression 0..3 are ORDINAL teaching scores (not measured
# quantities); order HFBA > TFA > DFA > FA, TFA/HFBA strongest MS suppressors.
#
# drift: see baseline_drift_mAU_per_phi() (illustrative model).
ADDITIVES: Dict[str, dict] = {
    "TFA_0.1": {
        "label": "0.1 % TFA",
        "conc_text": "0.1 % (v/v), about 13 mM",
        "a_text": "0.1 % (v/v) TFA", "b_text": "0.1 % TFA",
        "ph": 2.0, "kind": "ion_pair_acid",
        "uv_cutoff_nm": 210.0,
        "ms_suppression": 3.0, "ion_pair_strength": 2.0,
        "volatile": True, "precip_caution_phi_B": None,
        "notes": (
            "Strong acid (pKa roughly 0.2-0.5): suppresses carboxylate and silanol ionisation (pH about 2) and "
            "ion-pairs with protonated amines (N-terminus, Lys, Arg, His), which increases retention of basic "
            "peptides and sharpens their peaks. Absorbs below ~215-220 nm, so the 214 nm baseline drifts during "
            "a gradient (see baseline_drift_mAU_per_phi). Strongly suppresses electrospray signal (commonly "
            "reported to be several-fold or more) and lingers in LC-MS systems."),
        "confidence": "approx",
    },
    "TFA_0.05": {
        "label": "0.05 % TFA",
        "conc_text": "0.05 % (v/v), about 6.5 mM",
        "a_text": "0.05 % (v/v) TFA", "b_text": "0.05 % TFA",
        "ph": 2.3, "kind": "ion_pair_acid",
        "uv_cutoff_nm": 208.0,
        "ms_suppression": 2.5, "ion_pair_strength": 1.6,
        "volatile": True, "precip_caution_phi_B": None,
        "notes": (
            "Half the TFA concentration: somewhat weaker ion pairing, a little less UV absorbance and MS "
            "suppression, slightly higher pH than 0.1 % TFA. A compromise sometimes used for LC-MS of peptides; "
            "peak shape of basic peptides may be poorer than at 0.1 %."),
        "confidence": "approx",
    },
    "FA_0.1": {
        "label": "0.1 % formic acid",
        "conc_text": "0.1 % (v/v), about 27 mM",
        "a_text": "0.1 % (v/v) formic acid", "b_text": "0.1 % formic acid",
        "ph": 2.7, "kind": "acid",
        "uv_cutoff_nm": 210.0,
        "ms_suppression": 0.5, "ion_pair_strength": 0.5,
        "volatile": True, "precip_caution_phi_B": None,
        "notes": (
            "Weak acid (pKa 3.75), the standard LC-MS additive. Formate is a weak ion-pairing anion, so basic "
            "peptides are less retained than with TFA and peaks are often broader or tailing, especially on "
            "columns with active silanols and at low ionic strength. Also absorbs at low UV wavelengths "
            "(about 210-220 nm), so UV baseline at 214 nm is not 'clean'."),
        "confidence": "approx",
    },
    "DFA_0.1": {
        "label": "0.1 % difluoroacetic acid (DFA)",
        "conc_text": "0.1 % (v/v), about 16 mM",
        "a_text": "0.1 % (v/v) DFA", "b_text": "0.1 % DFA",
        "ph": 2.1, "kind": "ion_pair_acid",
        "uv_cutoff_nm": 210.0,
        "ms_suppression": 1.5, "ion_pair_strength": 1.2,
        "volatile": True, "precip_caution_phi_B": None,
        "notes": (
            "Intermediate between TFA and formic acid in acid strength (pKa about 1.2) and ion pairing; sometimes "
            "proposed as an MS-friendlier alternative to TFA. Scores here are interpolated by chemical "
            "reasoning, not measured; pH is the least certain of the acids (ideal calculation 1.9, guidance range "
            "2.2-2.4)."),
        "confidence": "approx",
        "confidence_note": "pH +/- 0.3; ordinal scores interpolated between TFA and FA.",
    },
    "HFBA_0.1": {
        "label": "0.1 % heptafluorobutyric acid (HFBA)",
        "conc_text": "0.1 % (v/v), about 7.7 mM",
        "a_text": "0.1 % (v/v) HFBA", "b_text": "0.1 % HFBA",
        "ph": 2.1, "kind": "ion_pair_acid",
        "uv_cutoff_nm": 208.0,
        "ms_suppression": 3.0, "ion_pair_strength": 3.0,
        "volatile": True, "precip_caution_phi_B": None,
        "notes": (
            "Longer perfluoroalkyl chain than TFA: the strongest ion-pairing agent here. It raises retention of "
            "basic and hydrophilic peptides and can change selectivity markedly. It adsorbs onto the stationary "
            "phase and is slow to wash out (long equilibration; dedicating the column is common practice), and "
            "it strongly suppresses electrospray and contaminates LC-MS systems."),
        "confidence": "approx",
    },
    "H3PO4_20mM": {
        "label": "20 mM phosphoric acid / phosphate (low pH)",
        "conc_text": "20 mM",
        "a_text": "20 mM phosphoric acid (pH about 2.1; buffer to 2.5 with phosphate salt if desired)",
        "b_text": "20 mM phosphoric acid",
        "ph": 2.1, "kind": "acid",
        "uv_cutoff_nm": 200.0,
        "ms_suppression": 3.0, "ion_pair_strength": 0.3,
        "volatile": False, "precip_caution_phi_B": 0.8,
        "notes": (
            "Non-volatile and NOT compatible with LC-MS. Transparent to below ~200 nm, giving a very flat "
            "low-UV baseline, and the ionic strength gives good peak shape for basic analytes. Phosphate salts "
            "can precipitate at high organic content (commonly cited caution above ~70-80 % ACN, lower with "
            "MeOH; approximate): keep phi_B <= ~0.8 or use the free acid, and flush with water-rich solvent "
            "before shutdown."),
        "confidence": "approx",
    },
    "NH4FA_10mM_pH3.5": {
        "label": "10 mM ammonium formate, pH 3.5",
        "conc_text": "10 mM",
        "a_text": "10 mM ammonium formate, pH 3.5 (adjusted with formic acid)",
        "b_text": "10 mM ammonium formate",
        "ph": 3.5, "kind": "buffer",
        "uv_cutoff_nm": 200.0,
        "ms_suppression": 0.5, "ion_pair_strength": 0.3,
        "volatile": True, "precip_caution_phi_B": 0.95,
        "notes": (
            "Volatile buffer close to the formate pKa (3.75), hence good buffering capacity at this pH. Ionic "
            "strength improves the peak shape of bases compared with formic acid alone. Weak ion pairing, so "
            "basic peptides elute earlier than with TFA. LC-MS compatible. Buffer salts can precipitate in "
            "very high organic: keep a few % water in B (phi_B <= ~0.95)."),
        "confidence": "approx",
    },
    "NH4OAc_10mM_pH6.8": {
        "label": "10 mM ammonium acetate, ~pH 6.8",
        "conc_text": "10 mM",
        "a_text": "10 mM ammonium acetate (natural pH, about 6.8)",
        "b_text": "10 mM ammonium acetate",
        "ph": 6.8, "kind": "buffer",
        "uv_cutoff_nm": 205.0,
        "ms_suppression": 0.5, "ion_pair_strength": 0.2,
        "volatile": True, "precip_caution_phi_B": 0.95,
        "notes": (
            "Volatile, LC-MS compatible, near-neutral. pH 6.8 lies between the pKa values of acetic acid (4.76) "
            "and ammonium (9.25), so buffering capacity is poor. Acidic residues are ionised and bases protonated: "
            "peptide selectivity differs strongly from TFA/FA conditions, and silanols are largely ionised, "
            "which can increase tailing of bases on silica phases. Within the pH window of silica phases (<= 8)."),
        "confidence": "approx",
    },
    "NH4HCO3_10mM_pH10": {
        "label": "10 mM ammonium bicarbonate, pH 10",
        "conc_text": "10 mM",
        "a_text": "10 mM ammonium bicarbonate, pH adjusted to about 10 with ammonium hydroxide",
        "b_text": "10 mM ammonium bicarbonate",
        "ph": 10.0, "kind": "base_buffer",
        "uv_cutoff_nm": 190.0,
        "ms_suppression": 0.5, "ion_pair_strength": 0.1,
        "volatile": True, "precip_caution_phi_B": 0.95,
        "notes": (
            "High-pH volatile buffer. REQUIRES a pH-stable column (hybrid-silica or polymeric): ordinary silica "
            "C18 dissolves above ~pH 8. Basic compounds are neutral and retained more, acids are ionised and "
            "elute early. Prepare fresh and keep bottles closed (CO2/NH3 loss shifts pH). Often used for "
            "orthogonal first-dimension peptide fractionation."),
        "confidence": "approx",
    },
}

# --- illustrative baseline-drift model ----------------------------------------------- #
# A(lambda) = min(1000 mAU * 10^((cutoff - lambda)/DECADE_NM), A_CAP)  for a component whose
# UV cut-off (A = 1 AU at 1 cm) is `cutoff`; DECADE_NM = 7 nm per decade is an ASSUMED
# slope of the absorbance edge (illustrative, not measured).
#   organic part   : the organic absorbance appears in full as phi goes 0 -> 1.
#   additive part  : the additive is in A and B at equal concentration, so only a fraction
#                    DRIFT_FRACTION of its absorbance changes between aqueous and organic
#                    surroundings.  0.15 is taken from the common bench practice of using
#                    ~15 % less TFA in B to flatten the 214 nm baseline (e.g. 0.1 % / 0.085 %);
#                    recalled practice, NOT verified, and applied to every additive.
# Result for 0.1 % TFA at 214 nm in ACN ~ +40 mAU per unit phi (1 cm cell).  Illustrative.
DRIFT_DECADE_NM = 7.0
DRIFT_FRACTION = 0.15
_A_CAP_mAU = 3000.0


def _edge_absorbance_mAU(wavelength_nm: float, cutoff_nm: float) -> float:
    return min(1000.0 * 10.0 ** ((cutoff_nm - wavelength_nm) / DRIFT_DECADE_NM), _A_CAP_mAU)


def baseline_drift_mAU_per_phi(additive_key: str, wavelength_nm: float, organic: str = "ACN") -> float:
    """ILLUSTRATIVE baseline rise (mAU, 1 cm flow cell) for the organic fraction at the detector
    going 0 -> 1 with the additive at equal concentration in eluents A and B.

    Sign: positive (baseline rises with organic).  Size: additive part ~
    ``DRIFT_FRACTION * A_additive(lambda)`` plus the full absorbance edge of the organic
    solvent itself, each ~10x per 7 nm toward the UV cut-off and capped at 3 AU.  Wavelength
    dependence: decays by ~10x per 7 nm; negligible (well below 1 mAU/phi) at >= 250 nm for
    every entry.  The numbers are NOT measured and only show the correct sign, trend and
    order of magnitude (tens of mAU at 214 nm for TFA, ~0 at 254 nm).  Scale by flow-cell
    path (cm) for other cells; make_method does this.
    """
    add = _get_additive(additive_key)
    org = _get_organic(organic)
    lam = float(wavelength_nm)
    if lam <= 0:
        raise ValueError("wavelength_nm must be positive")
    drift_add = DRIFT_FRACTION * _edge_absorbance_mAU(lam, add["uv_cutoff_nm"])
    drift_org = _edge_absorbance_mAU(lam, org["uv_cutoff_nm"])
    return float(drift_add + drift_org)


for _k, _a in ADDITIVES.items():
    _a["baseline_drift_mAU_per_phi_214_ACN"] = baseline_drift_mAU_per_phi(_k, 214.0, "ACN")
    _a["drift_confidence"] = "illustrative"


# =========================================================================== #
# INSTRUMENTS
# =========================================================================== #
# Generic system classes.  Extra keys beyond the contract: flow_cell_path_cm,
# detector_noise_mAU (illustrative rms noise, only used if a noisy trace is drawn).
INSTRUMENTS: Dict[str, dict] = {
    "HPLC": {
        "label": "Conventional HPLC (<= ~400 bar), analytical",
        "dwell_mL": 0.8,
        "sigma_ec_uL": 8.0,
        "detector_tau_s": 0.2,
        "max_pressure_bar": 400.0,
        "inj_uL_default": 10.0,
        "flow_range": (0.1, 5.0),
        "flow_cell_path_cm": 1.0,
        "detector_noise_mAU": 0.05,
        "notes": (
            "Generic binary/quaternary pump, standard tubing and a ~10 mm flow cell. Gradient dwell volume of "
            "0.4-1.5 mL is typical for such systems (0.8 mL used); extra-column band broadening sigma ~ 8 uL "
            "(variance ~ 64 uL^2) is an assumed, plausible value for conventional systems. Not a specific instrument."),
        "confidence": "approx",
    },
    "UHPLC": {
        "label": "UHPLC (<= ~1000 bar), low-dispersion",
        "dwell_mL": 0.3,
        "sigma_ec_uL": 2.5,
        "detector_tau_s": 0.05,
        "max_pressure_bar": 1000.0,
        "inj_uL_default": 2.0,
        "flow_range": (0.05, 2.0),
        "flow_cell_path_cm": 1.0,
        "detector_noise_mAU": 0.03,
        "notes": (
            "Generic low-dispersion system for 2.1 mm columns packed with sub-2 um or 2.7 um core-shell "
            "particles: dwell volume 0.1-0.4 mL (0.3 used), extra-column sigma of a few uL. Extra-column "
            "dispersion still limits the efficiency of short, narrow-bore columns with early eluting peaks."),
        "confidence": "approx",
    },
    "SEMIPREP": {
        "label": "Semi-preparative HPLC (<= ~400 bar)",
        "dwell_mL": 5.0,
        "sigma_ec_uL": 60.0,
        "detector_tau_s": 0.5,
        "max_pressure_bar": 400.0,
        "inj_uL_default": 500.0,
        "flow_range": (2.0, 50.0),
        "flow_cell_path_cm": 0.3,
        "detector_noise_mAU": 0.1,
        "notes": (
            "Generic semi-preparative system with a large mixer/tubing dwell volume (several mL, so gradients "
            "arrive late at the column), short-path flow cell to avoid detector saturation at high load, and "
            "injection volumes of 0.1 to several mL. At high loads the model's analytical band-broadening "
            "ignores mass overload; it is not a loadability model."),
        "confidence": "approx",
    },
}


# =========================================================================== #
# COLUMNS
# =========================================================================== #
# Generic column CLASSES, not vendor products.  Flow resistance Phi (dP = Phi*eta*L*u0/dp^2,
# see physics.pressure_drop_bar) was calibrated so that simulated pressures match the
# stated operating-point targets (tests/test_phases.py):
#   4.6x150 mm 5 um           50 % ACN, 1.0 mL/min  -> ~60-100 bar   (Phi = 1050 -> ~62-78 bar, 25-40 degC)
#   2.1x100 mm 1.7 um         50 % ACN, 0.4 mL/min  -> ~350-550 bar  (Phi = 650  -> ~430-535 bar, 25-40 degC)
# The other classes use the same logic (Phi 1050 for >= 5 um fully porous, 650 for sub-2 um and
# core-shell).  Accuracy of the resulting pressures is ~ +/-30 % at best; real columns differ in
# permeability, frits, and temperature gradients (frictional heating is not modelled).
_PHI_5UM = 1050.0
_PHI_SUB2 = 650.0


def _col(label: str, *, ligand: str, length_mm: float, id_mm: float, dp_um: float, pore_A: float,
         eps_t: float, flow_resistance: float, sample_kinds: List[str], default_flow_mL_min: float,
         flow_range: Tuple[float, float], max_pressure_bar: float, ph_min: float, ph_max: float,
         max_temp_C: float, instrument: str, default_temp_C: float, particle: str, notes: str,
         name: Optional[str] = None) -> dict:
    return {
        "label": label,
        "column": {
            "length_mm": float(length_mm), "id_mm": float(id_mm), "dp_um": float(dp_um),
            "pore_A": float(pore_A), "eps_t": float(eps_t), "flow_resistance": float(flow_resistance),
            "ligand": ligand, "name": name or label,
        },
        "sample_kinds": list(sample_kinds),
        "default_flow_mL_min": float(default_flow_mL_min),
        "flow_range": (float(flow_range[0]), float(flow_range[1])),
        "max_pressure_bar": float(max_pressure_bar),
        "ph_min": float(ph_min), "ph_max": float(ph_max), "max_temp_C": float(max_temp_C),
        "instrument": instrument,
        "default_temp_C": float(default_temp_C),
        "particle": particle,
        "notes": notes + " Generic class; all values are engineering approximations, not a vendor specification.",
        "confidence": "approx",
    }


COLUMNS: Dict[str, dict] = {
    # ------------------------------------------------------------------ small molecules
    "C18_4.6x150_5um_100A": _col(
        "C18, 4.6 x 150 mm, 5 um, 100 A (classic small-molecule)",
        ligand="C18", length_mm=150, id_mm=4.6, dp_um=5, pore_A=100, eps_t=0.65, flow_resistance=_PHI_5UM,
        sample_kinds=["small"], default_flow_mL_min=1.0, flow_range=(0.5, 2.0), max_pressure_bar=400,
        ph_min=2.0, ph_max=8.0, max_temp_C=60, instrument="HPLC", default_temp_C=30.0,
        particle="fully porous silica",
        notes=("The textbook analytical column. 100 A pores are fine for small molecules and peptides up to roughly "
               "2-3 kDa; larger peptides and proteins experience restricted diffusion in the pores (use >= 130-300 A).")),
    "C18_4.6x250_5um_100A": _col(
        "C18, 4.6 x 250 mm, 5 um, 100 A",
        ligand="C18", length_mm=250, id_mm=4.6, dp_um=5, pore_A=100, eps_t=0.65, flow_resistance=_PHI_5UM,
        sample_kinds=["small"], default_flow_mL_min=1.0, flow_range=(0.5, 2.0), max_pressure_bar=400,
        ph_min=2.0, ph_max=8.0, max_temp_C=60, instrument="HPLC", default_temp_C=30.0,
        particle="fully porous silica",
        notes="Longer version of the classic column: more plates and resolution, ~1.7x the volume and pressure."),
    "C18_2.1x100_1.7um_UHPLC": _col(
        "C18, 2.1 x 100 mm, 1.7 um, 100 A (UHPLC)",
        ligand="C18", length_mm=100, id_mm=2.1, dp_um=1.7, pore_A=100, eps_t=0.65, flow_resistance=_PHI_SUB2,
        sample_kinds=["small"], default_flow_mL_min=0.4, flow_range=(0.1, 0.7), max_pressure_bar=1000,
        ph_min=2.0, ph_max=8.0, max_temp_C=60, instrument="UHPLC", default_temp_C=40.0,
        particle="fully porous silica",
        notes=("Sub-2 um particles give high efficiency and fast gradients but need a UHPLC pump and low-dispersion "
               "plumbing; at 0.4 mL/min and 50 % ACN the model gives roughly 400-550 bar.")),
    "C18_2.1x50_1.7um_UHPLC": _col(
        "C18, 2.1 x 50 mm, 1.7 um, 100 A (UHPLC, fast)",
        ligand="C18", length_mm=50, id_mm=2.1, dp_um=1.7, pore_A=100, eps_t=0.65, flow_resistance=_PHI_SUB2,
        sample_kinds=["small"], default_flow_mL_min=0.5, flow_range=(0.1, 1.0), max_pressure_bar=1000,
        ph_min=2.0, ph_max=8.0, max_temp_C=60, instrument="UHPLC", default_temp_C=40.0,
        particle="fully porous silica",
        notes="Short column for fast screening; extra-column dispersion matters most here."),
    "C18HYB_2.1x100_1.7um_pH1-12": _col(
        "C18 hybrid, 2.1 x 100 mm, 1.7 um, 130 A (pH 1-12, UHPLC)",
        ligand="C18", length_mm=100, id_mm=2.1, dp_um=1.7, pore_A=130, eps_t=0.65, flow_resistance=_PHI_SUB2,
        sample_kinds=["small", "peptide"], default_flow_mL_min=0.4, flow_range=(0.1, 0.7), max_pressure_bar=1000,
        ph_min=1.0, ph_max=12.0, max_temp_C=80, instrument="UHPLC", default_temp_C=40.0,
        particle="fully porous hybrid organic-inorganic silica",
        notes=("Class of high-pH-tolerant C18 columns (hybrid-silica particles) that can be used with ammonium "
               "bicarbonate at pH 10 where ordinary silica C18 dissolves. The generic limits used here (pH 1-12, "
               "80 degC) are typical of the class; the real limit depends on the product and conditions.")),
    "C8_4.6x150_5um_100A": _col(
        "C8, 4.6 x 150 mm, 5 um, 100 A",
        ligand="C8", length_mm=150, id_mm=4.6, dp_um=5, pore_A=100, eps_t=0.65, flow_resistance=_PHI_5UM,
        sample_kinds=["small", "peptide"], default_flow_mL_min=1.0, flow_range=(0.5, 2.0), max_pressure_bar=400,
        ph_min=2.0, ph_max=8.0, max_temp_C=60, instrument="HPLC", default_temp_C=30.0,
        particle="fully porous silica",
        notes="Less retentive than C18 (k about half for small molecules): useful for hydrophobic analytes."),
    "PHENYL_4.6x150_5um_100A": _col(
        "Phenyl-hexyl, 4.6 x 150 mm, 5 um, 100 A",
        ligand="PHENYL", length_mm=150, id_mm=4.6, dp_um=5, pore_A=100, eps_t=0.65, flow_resistance=_PHI_5UM,
        sample_kinds=["small", "peptide"], default_flow_mL_min=1.0, flow_range=(0.5, 2.0), max_pressure_bar=400,
        ph_min=2.0, ph_max=8.0, max_temp_C=60, instrument="HPLC", default_temp_C=30.0,
        particle="fully porous silica",
        notes=("Alternative selectivity for aromatic analytes; the model reproduces only the lower hydrophobic "
               "retention, not the pi-pi selectivity.")),
    # ------------------------------------------------------------------ peptides
    "C18_2.1x150_1.7um_130A_peptide": _col(
        "C18, 2.1 x 150 mm, 1.7 um, 130 A (UHPLC, peptides)",
        ligand="C18", length_mm=150, id_mm=2.1, dp_um=1.7, pore_A=130, eps_t=0.65, flow_resistance=_PHI_SUB2,
        sample_kinds=["peptide"], default_flow_mL_min=0.3, flow_range=(0.1, 0.5), max_pressure_bar=1000,
        ph_min=2.0, ph_max=8.0, max_temp_C=60, instrument="UHPLC", default_temp_C=40.0,
        particle="fully porous silica",
        notes="Typical format for peptide mapping / proteomics-type separations of peptides up to ~3-5 kDa."),
    "C18WP_4.6x250_5um_300A": _col(
        "C18 wide-pore, 4.6 x 250 mm, 5 um, 300 A",
        ligand="C18", length_mm=250, id_mm=4.6, dp_um=5, pore_A=300, eps_t=0.68, flow_resistance=_PHI_5UM,
        sample_kinds=["peptide", "protein"], default_flow_mL_min=1.0, flow_range=(0.5, 2.0), max_pressure_bar=400,
        ph_min=2.0, ph_max=8.0, max_temp_C=60, instrument="HPLC", default_temp_C=40.0,
        particle="fully porous wide-pore silica",
        notes=("Classic format for peptide purification/analysis and small to medium proteins. 300 A pores give "
               "good access for peptides and many proteins (commonly quoted up to several tens of kDa); very large or "
               "elongated proteins may prefer ~1000 A.")),
    "C18WP_CS_2.1x150_2.7um_300A": _col(
        "C18 wide-pore core-shell, 2.1 x 150 mm, 2.7 um, 300 A",
        ligand="C18", length_mm=150, id_mm=2.1, dp_um=2.7, pore_A=300, eps_t=0.50, flow_resistance=_PHI_SUB2,
        sample_kinds=["peptide", "protein"], default_flow_mL_min=0.3, flow_range=(0.1, 0.6), max_pressure_bar=600,
        ph_min=2.0, ph_max=8.0, max_temp_C=60, instrument="UHPLC", default_temp_C=50.0,
        particle="core-shell (superficially porous) silica",
        notes=("Core-shell particles give high efficiency at moderate pressure and a short diffusion path, which "
               "helps proteins. Total porosity ~0.5 (less than fully porous). Generic pore size; real core-shell "
               "wide-pore products vary.")),
    # ------------------------------------------------------------------ proteins
    "C4WP_4.6x250_5um_300A": _col(
        "C4 wide-pore, 4.6 x 250 mm, 5 um, 300 A",
        ligand="C4", length_mm=250, id_mm=4.6, dp_um=5, pore_A=300, eps_t=0.68, flow_resistance=_PHI_5UM,
        sample_kinds=["peptide", "protein"], default_flow_mL_min=1.0, flow_range=(0.5, 2.0), max_pressure_bar=400,
        ph_min=2.0, ph_max=8.0, max_temp_C=60, instrument="HPLC", default_temp_C=50.0,
        particle="fully porous wide-pore silica",
        notes=("The traditional protein column: weaker retention than C18 so proteins elute earlier and recover better. "
               "Elevated temperature (50-60 degC here; many labs go higher on suitable phases) sharpens protein peaks.")),
    "C4WP_2.1x100_1.7um_300A": _col(
        "C4 wide-pore, 2.1 x 100 mm, 1.7 um, 300 A (UHPLC)",
        ligand="C4", length_mm=100, id_mm=2.1, dp_um=1.7, pore_A=300, eps_t=0.68, flow_resistance=_PHI_SUB2,
        sample_kinds=["peptide", "protein"], default_flow_mL_min=0.3, flow_range=(0.1, 0.5), max_pressure_bar=1000,
        ph_min=2.0, ph_max=8.0, max_temp_C=60, instrument="UHPLC", default_temp_C=50.0,
        particle="fully porous wide-pore silica",
        notes="UHPLC-format protein column (intact proteins, antibody fragments); generic class."),
    "POLY_4.6x150_8um_1000A": _col(
        "Polymeric (PS/DVB), 4.6 x 150 mm, 8 um, 1000 A",
        ligand="POLYMER", length_mm=150, id_mm=4.6, dp_um=8, pore_A=1000, eps_t=0.72, flow_resistance=_PHI_5UM,
        sample_kinds=["peptide", "protein"], default_flow_mL_min=1.0, flow_range=(0.5, 1.5), max_pressure_bar=150,
        ph_min=1.0, ph_max=13.0, max_temp_C=80, instrument="HPLC", default_temp_C=60.0,
        particle="polymeric (PS/DVB) macroporous",
        notes=("Very wide pores for large proteins; stable from pH 1 to 13 and at elevated temperature; lower pressure "
               "limit than silica columns. Predictions on this phase are the least certain in the app.")),
    # ------------------------------------------------------------------ preparative
    "C18WP_10x250_5um_300A": _col(
        "C18 wide-pore, 10 x 250 mm, 5 um, 300 A (semi-prep)",
        ligand="C18", length_mm=250, id_mm=10.0, dp_um=5, pore_A=300, eps_t=0.68, flow_resistance=_PHI_5UM,
        sample_kinds=["peptide", "protein"], default_flow_mL_min=5.0, flow_range=(2.0, 8.0), max_pressure_bar=300,
        ph_min=2.0, ph_max=8.0, max_temp_C=60, instrument="SEMIPREP", default_temp_C=30.0,
        particle="fully porous wide-pore silica",
        notes="Common semi-prep format for milligram-scale peptide purification (flow scaled ~ id^2 from 4.6 mm)."),
    "C18WP_21.2x250_10um_300A": _col(
        "C18 wide-pore, 21.2 x 250 mm, 10 um, 300 A (semi-prep)",
        ligand="C18", length_mm=250, id_mm=21.2, dp_um=10, pore_A=300, eps_t=0.68, flow_resistance=_PHI_5UM,
        sample_kinds=["peptide", "protein"], default_flow_mL_min=20.0, flow_range=(8.0, 40.0), max_pressure_bar=300,
        ph_min=2.0, ph_max=8.0, max_temp_C=60, instrument="SEMIPREP", default_temp_C=30.0,
        particle="fully porous wide-pore silica",
        notes=("Preparative-scale format; loadability depends strongly on the separation and is not modelled. Large "
               "particles (10 um) mean lower efficiency but low pressure at 20 mL/min.")),
}


# =========================================================================== #
# Temperature model
# =========================================================================== #
# van't Hoff:   ln k = -dH/(R T) + const   =>   d log10 k / dT = dH / (R ln10 T^2)
# Effective enthalpy of transfer (kJ/mol; negative = exothermic = retention falls with T):
#   small   -12   at 25 degC -> d log10 k / dT = -0.0071 /K = about -1.6 % k per degC.
#                 Consistent with the commonly quoted rule of thumb of order 1-2 % per degC
#                 (a 10 degC rise lowers k by roughly 15 %); NOT benchmarked here.
#   peptide -25   -> about -3.4 % k per degC (more contact area -> larger |dH|).  Equivalent to
#                 roughly 1 % organic per 10 degC at S ~ 14.  Illustrative.
#   protein -100  -> about -12.7 % k per degC at 25 degC.  Very approximate: real protein behaviour
#                 is not van't Hoff-like (conformation changes, unfolding and on-column
#                 aggregation/refolding make the trend non-monotonic for some proteins).
#                 Chosen so that, per degC, the shift in the ELUTION composition of a protein
#                 (d log kw / S, with S ~ 30-60) is at least that of a peptide (an earlier -60 kJ/mol
#                 made proteins respond LESS than peptides, which is backwards; the integration test
#                 flagged it).  Illustrative; real proteins typically shift a few % ACN over 30 K.
# CONTRACT.md quotes 0.5-1.5 % per degC for small molecules; the task brief said 1.5-3 %; the
# value used (1.6 %) is at the upper end of the former and lower end of the latter.
# Constant dH (no dCp).
_DELTA_H_J_MOL: Dict[str, float] = {"small": -12.0e3, "peptide": -25.0e3, "protein": -100.0e3}

# S decreases weakly with T: part of the enthalpy at phi = 0 is lost by phi = 1 (dH becomes less
# negative with organic), which makes S fall slowly as T rises.  Order-of-magnitude estimate
# -0.05 to -0.1 % per K for representative S; -0.1 % per K used, clamped to a +/-30 % range.
# Illustrative: a secondary correction to the d_logkw term.  For proteins (S ~ 30-100) a size-independent
# -0.1 %/K would shift S*phi_e by about as much as the van't Hoff term shifts log kw and cancel most of the
# temperature response, so a 3x smaller coefficient is used for them.
_S_TEMP_COEF_PER_K_BY_KIND: Dict[str, float] = {"small": -0.001, "peptide": -0.001, "protein": -0.0003}
_S_TEMP_COEF_PER_K = -0.001                  # kept for backwards compatibility (small molecules / peptides)
_S_TEMP_FACTOR_BOUNDS = (0.7, 1.3)
_TEMP_RANGE_C = (0.0, 150.0)


def _check_temp(temp_C: float) -> float:
    t = float(temp_C)
    if not (_TEMP_RANGE_C[0] <= t <= _TEMP_RANGE_C[1]):
        raise ValueError(
            f"temp_C={temp_C!r} outside the supported range {_TEMP_RANGE_C[0]:g}-{_TEMP_RANGE_C[1]:g} degC")
    return t


def temperature_effect(temp_C: float, kind: str) -> Tuple[float, float]:
    """(d_logkw_T, S_factor_T) relative to ``REF_TEMP_C``: van't Hoff shift of log k_w and the
    weak (illustrative) temperature factor on S.  Exactly (0.0, 1.0) at the reference."""
    kind = _check_kind(kind)
    t = _check_temp(temp_C)
    t_k, t_ref = t + 273.15, REF_TEMP_C + 273.15
    d_logkw = (-_DELTA_H_J_MOL[kind] / (_R * _LN10)) * (1.0 / t_k - 1.0 / t_ref)
    lo, hi = _S_TEMP_FACTOR_BOUNDS
    s_factor = min(max(1.0 + _S_TEMP_COEF_PER_K_BY_KIND[kind] * (t - REF_TEMP_C), lo), hi)
    return d_logkw + 0.0, s_factor


def percent_k_change_per_degC(kind: str, temp_C: float = REF_TEMP_C) -> float:
    """Local d k / k per degC in percent at ``temp_C`` implied by the van't Hoff term (negative)."""
    kind = _check_kind(kind)
    t_k = float(temp_C) + 273.15
    dlog = _DELTA_H_J_MOL[kind] / (_R * _LN10 * t_k * t_k)
    return 100.0 * (10.0 ** dlog - 1.0)


# =========================================================================== #
# condition_modifiers
# =========================================================================== #
def condition_modifiers(cond: Conditions, kind: str) -> Tuple[float, float]:
    """``(d_log_kw, S_scale)`` turning reference-system LSS parameters into effective ones.

    ``kind`` in ``'small' | 'peptide' | 'protein'``.  Reference system = C18, ACN, 25 degC:
    returns exactly ``(0.0, 1.0)`` there, for every additive (the additive is handled by
    ``peptides.ref_params`` / ``smallmol.ref_params``; ``cond.cal`` is applied there too).

    d_logkw  = log10(LIGANDS[ligand]['rel_retention'][kind]) + van't Hoff term(T, kind)
    S_scale  = LIGANDS[ligand]['S_scale'][kind] / ORGANICS[organic]['phi_scale'] * (1 + beta*(T - 25))

    Directions: shorter ligand -> d_logkw < 0; MeOH -> S_scale < 1 (needs more organic: weaker);
    IPA -> S_scale > 1 (stronger eluent); higher T -> d_logkw < 0 and S_scale slightly < 1.

    Accuracy: not benchmarked; the ligand factors are class averages (see LIGANDS), the
    temperature enthalpies are effective approximate values, the organic scale factors are
    rule-of-thumb equal-retention ratios.  Mixed effects (e.g. MeOH on phenyl pi-pi selectivity,
    protein conformational changes with T) are not modelled.
    Raises ``ValueError``/``UnknownPresetError`` for unknown keys, kinds or temperatures
    outside 0-150 degC.
    """
    kind = _check_kind(kind)
    lig = _get_ligand(cond.ligand)
    org = _get_organic(cond.organic)
    _get_additive(cond.additive)          # validated for a clear error; does not change the result
    d_temp, s_temp = temperature_effect(cond.temp_C, kind)
    d_logkw = math.log10(lig["rel_retention"][kind]) + d_temp
    s_scale = lig.get("S_scale", {}).get(kind, 1.0) / org["phi_scale"] * s_temp
    return float(d_logkw + 0.0), float(s_scale)


# =========================================================================== #
# Builders
# =========================================================================== #
def make_column(key: str) -> engine.Column:
    """Fresh :class:`engine.Column` from a preset (never shares state with the catalogue)."""
    entry = _get_column(key)
    return engine.Column(**dict(entry["column"]))


def conditions_for_column(column_key: str, *, organic: str = "ACN", additive: str = "TFA_0.1",
                          temp_C: Optional[float] = None, cal: Tuple[float, float] = (1.0, 0.0)) -> Conditions:
    """:class:`Conditions` whose ligand matches the column preset (temperature defaults to the
    preset's ``default_temp_C``) - convenience so ligand and column cannot disagree."""
    entry = _get_column(column_key)
    t = entry["default_temp_C"] if temp_C is None else float(temp_C)
    return Conditions(ligand=entry["column"]["ligand"], organic=organic, additive=additive,
                      temp_C=t, cal=tuple(cal))


DEFAULT_GRADIENT_POINTS: Tuple[Tuple[float, float], ...] = ((0.0, 5.0), (30.0, 65.0))


_GRADIENT_FORM_MSG = "gradient must be None, an engine.Gradient or a sequence of (time_min, pct_B) pairs"


def _gradient_points(gradient) -> List[Tuple[float, float]]:
    """Convert a sequence of ``(time_min, pct_B)`` rows to a list of float pairs.

    Only the *shape* of the input is handled here: anything that is not an iterable of
    two-element numeric rows raises ``TypeError`` (with the original exception chained).
    Whether the numbers make sense (range, sign, emptiness) is NOT judged here; that is
    ``engine.Gradient``'s job and its ``ValueError`` must reach the caller unchanged."""
    if isinstance(gradient, (str, bytes)):          # a string is iterable but is never a gradient
        raise TypeError(_GRADIENT_FORM_MSG)
    try:
        return [(float(t), float(b)) for t, b in gradient]
    except (TypeError, ValueError) as exc:           # not iterable / row not a pair / non-numeric
        raise TypeError(_GRADIENT_FORM_MSG) from exc


def _as_gradient(gradient) -> engine.Gradient:
    """Normalise the ``gradient`` argument of :func:`make_method` to a fresh ``engine.Gradient``.

    Exceptions: ``TypeError`` when the argument has the wrong form (see ``_gradient_points``);
    ``ValueError`` (message from ``engine.Gradient``, e.g. ``%B must be within 0..100``,
    ``Gradient times must be >= 0``, ``Gradient needs at least one point``) when the form is
    right but the values are not.  Non-finite times are also rejected with ``ValueError``
    because ``engine.Gradient`` itself does not check them (it only rejects out-of-range %B,
    which includes NaN %B)."""
    if gradient is None:
        return engine.Gradient.linear(DEFAULT_GRADIENT_POINTS[0][1], DEFAULT_GRADIENT_POINTS[1][1],
                                      DEFAULT_GRADIENT_POINTS[1][0])
    if isinstance(gradient, engine.Gradient):
        points = list(gradient.points)               # copy: never share the caller's list
    else:
        points = _gradient_points(gradient)
    grad = engine.Gradient(points)                   # its ValueError propagates unchanged
    if not all(math.isfinite(t) for t, _ in grad.points):
        raise ValueError("Gradient times must be finite")
    return grad


def make_method(column_key: str, instrument_key: Optional[str] = "HPLC", *, gradient=None,
                flow_mL_min: Optional[float] = None, temp_C: Optional[float] = None, organic: str = "ACN",
                additive: str = "TFA_0.1", detect_nm: float = 214.0, inj_uL: Optional[float] = None,
                sample_phi: Optional[float] = None, phi_B: Optional[float] = None,
                run_time_min: Optional[float] = None) -> engine.Method:
    """Fully populated :class:`engine.Method` from catalogue presets.

    * ``instrument_key=None`` selects the column preset's own instrument class (extension; the
      contract default stays ``'HPLC'``, which gives HPLC dwell/extra-column values even for a
      UHPLC column - that mismatch is the caller's choice).
    * ``gradient``: ``None`` -> linear 5 -> 65 %B over 30 min; or an ``engine.Gradient``; or a
      list of ``(time_min, %B)``.
    * ``phi_B``: organic volume fraction of eluent B (None -> 1.0 = pure organic).  %B in the
      gradient always means percent of eluent B; the engine converts to organic fraction with
      ``phi = phi_A + (phi_B - phi_A) * %B / 100`` and ``phi_A = 0``.
    * flow / temperature default to the column preset; injection volume to the instrument preset;
      dwell volume, extra-column sigma, detector time constant, noise, cell path come from the
      instrument; detector drift from :func:`baseline_drift_mAU_per_phi` (illustrative, scaled by
      cell path).
    Flow outside the preset range and pressure/pH/temperature limits are NOT enforced here; use
    :func:`compatibility_warnings` and :func:`max_pressure_estimate_bar`.
    """
    entry = _get_column(column_key)
    if instrument_key is None:
        instrument_key = entry["instrument"]
    inst = _get_instrument(instrument_key)
    _get_organic(organic)
    _get_additive(additive)
    column = make_column(column_key)

    flow = entry["default_flow_mL_min"] if flow_mL_min is None else float(flow_mL_min)
    if not flow > 0:
        raise ValueError("flow_mL_min must be positive")
    temp = _check_temp(entry["default_temp_C"] if temp_C is None else temp_C)
    phi_b = 1.0 if phi_B is None else float(phi_B)
    if not (0.0 < phi_b <= 1.0):
        raise ValueError("phi_B (organic volume fraction of eluent B) must be in (0, 1]")
    inj = inst["inj_uL_default"] if inj_uL is None else float(inj_uL)
    if not inj > 0:
        raise ValueError("inj_uL must be positive")
    if sample_phi is not None and not (0.0 <= float(sample_phi) <= 1.0):
        raise ValueError("sample_phi must be within 0..1 (organic volume fraction of the sample solvent)")
    if not float(detect_nm) > 0:
        raise ValueError("detect_nm must be positive")

    det = engine.Detector(
        wavelength_nm=float(detect_nm), path_cm=float(inst["flow_cell_path_cm"]),
        tau_s=float(inst["detector_tau_s"]), noise_mAU=float(inst["detector_noise_mAU"]), baseline_mAU=0.0,
        drift_mAU_per_phi=baseline_drift_mAU_per_phi(additive, detect_nm, organic) * float(inst["flow_cell_path_cm"]),
    )
    return engine.Method(
        column=column, gradient=_as_gradient(gradient), flow_mL_min=flow, temp_C=temp, organic=organic,
        phi_A=0.0, phi_B=phi_b, dwell_mL=float(inst["dwell_mL"]), inj_uL=inj,
        sample_phi=None if sample_phi is None else float(sample_phi),
        sigma_ec_uL=float(inst["sigma_ec_uL"]), detector=det, run_time_min=run_time_min,
    )


# =========================================================================== #
# Text / convenience
# =========================================================================== #
def _pct_text(x: float) -> str:
    return f"{x:.4g}"


def max_recommended_phi_B(additive_key: str) -> float:
    """Highest organic volume fraction of eluent B (0..1) at which the additive is normally
    still kept in solution; ``1.0`` when the catalogue records no precipitation caution.

    Single source of truth for :func:`mobile_phase_text` and :func:`compatibility_warnings`
    (both read ``ADDITIVES[key]['precip_caution_phi_B']``).  The values are approximate
    rules of thumb (see the notes of the individual additives), one number per additive and
    not specific to the organic solvent; they are not measured solubility limits."""
    cap = _get_additive(additive_key).get("precip_caution_phi_B")
    return 1.0 if cap is None else float(cap)


def mobile_phase_text(cond: Conditions, phi_B: float = 1.0) -> str:
    """Recipe line, e.g. ``"A: water + 0.1 % (v/v) TFA   B: acetonitrile + 0.1 % TFA"``.

    ``phi_B < 1`` shows the water content of B (``"B: 95 % acetonitrile / 5 % water + ..."``).
    The additive is assumed to be at the same concentration in A and B.

    Buffer salts (ammonium formate/acetate/bicarbonate) and phosphate cannot be dissolved in
    (nearly) pure organic solvent.  When ``phi_B`` exceeds the additive's
    ``precip_caution_phi_B`` (see :func:`max_recommended_phi_B`; approximate rule of thumb)
    the B line is therefore shown at that organic content, which can be prepared, and a bracketed
    note says what was changed.  The returned text then no longer describes the requested
    ``phi_B``: a simulation run with that ``phi_B`` models an eluent B that cannot be made
    with this additive, so the note asks the user to lower the organic content of B."""
    add = _get_additive(cond.additive)
    org = _get_organic(cond.organic)
    requested = float(phi_B)
    if not (0.0 < requested <= 1.0):
        raise ValueError("phi_B must be in (0, 1]")
    cap = max_recommended_phi_B(cond.additive)
    capped = requested > cap + 1e-12
    pb = cap if capped else requested
    name = org["solvent_name"]
    if pb >= 1.0 - 1e-12:
        b = f"{name} + {add['b_text']}"
    else:
        b = f"{_pct_text(100.0 * pb)} % {name} / {_pct_text(100.0 * (1.0 - pb))} % water + {add['b_text']}"
    text = f"A: water + {add['a_text']}   B: {b}"
    if capped:
        text += (f"   [Eluent B shown at {_pct_text(100.0 * cap)} % organic, not the requested "
                 f"{_pct_text(100.0 * requested)} %: this additive can precipitate above about that "
                 f"(approximate), so the requested B cannot be prepared. "
                 f"Lower the organic content of B to {_pct_text(100.0 * cap)} % or less so the "
                 f"model matches this recipe.]")
    return text


def column_volumes(method: engine.Method) -> float:
    """One column volume = V0 in mL (mobile-phase volume of the column, eps_T * pi r^2 L).
    (Geometric volume would be V0/eps_T, about 1.5x larger.)"""
    return float(method.column.v0_mL)


def equilibration_time_min(method: engine.Method, n_column_volumes: float = 10,
                           *, include_dwell: bool = False) -> float:
    """Re-equilibration time ``n * V0 / flow`` in min (default 10 column volumes, a common
    rule of thumb; peptides with ion-pairing agents, buffers and HFBA often need more).
    ``include_dwell=True`` adds the gradient dwell time (the pump must also flush the mixer
    and tubing before the column sees the starting composition)."""
    n = float(n_column_volumes)
    if n < 0:
        raise ValueError("n_column_volumes must be >= 0")
    t = n * method.column.v0_mL / method.flow_mL_min
    if include_dwell:
        t += method.t_dwell_min
    return float(t)


def pressure_limit_bar(column_key: Optional[str] = None, instrument_key: Optional[str] = None) -> float:
    """Lowest of the column and instrument pressure limits (bar); 400 if neither is given."""
    lims = []
    if column_key is not None:
        lims.append(_get_column(column_key)["max_pressure_bar"])
    if instrument_key is not None:
        lims.append(_get_instrument(instrument_key)["max_pressure_bar"])
    return float(min(lims)) if lims else 400.0


def pressure_profile_bar(method: engine.Method, n: int = 400) -> Tuple[np.ndarray, np.ndarray]:
    """Column pressure drop (bar) vs time without needing analytes: same integration as
    ``engine.Simulation.pressure_trace`` (viscosity averaged along the column)."""
    t = np.linspace(0.0, method.effective_run_time, int(n))
    xs = (np.arange(24) + 0.5) / 24.0
    phi = method.phi_inlet(t[:, None] - method.t0_min * xs[None, :])
    eta = ph.viscosity_cP(phi, method.temp_C, method.organic).mean(axis=1)
    col = method.column
    dp = ph.pressure_drop_bar(eta, method.flow_mL_min, col.length_mm, col.id_mm, col.dp_um, col.eps_t,
                              col.flow_resistance)
    return t, np.asarray(dp)


def max_pressure_estimate_bar(method: engine.Method) -> float:
    """Maximum column back-pressure (bar) over the run (no extra-column/frit contribution)."""
    return float(np.max(pressure_profile_bar(method)[1]))


def compatibility_warnings(cond: Conditions, column_key: Optional[str] = None,
                           instrument_key: Optional[str] = None, flow_mL_min: Optional[float] = None,
                           phi_B: float = 1.0, detect_nm: Optional[float] = None,
                           ms_detection: bool = False) -> List[str]:
    """Plain-language warnings for a combination of conditions/column/instrument.  Empty list =
    nothing found by these (generic) rules; it is NOT a guarantee of a working method."""
    out: List[str] = []
    lig = _get_ligand(cond.ligand)
    add = _get_additive(cond.additive)
    org = _get_organic(cond.organic)
    lim = _get_column(column_key) if column_key is not None else lig
    ph_val, t = add["ph"], float(cond.temp_C)
    ph_lo, ph_hi, t_max = lim["ph_min"], lim["ph_max"], lim["max_temp_C"]
    if ph_val < ph_lo:
        out.append(f"Eluent pH {ph_val:g} is below the generic lower limit pH {ph_lo:g} of this phase: "
                   "acid hydrolysis of the bonded phase, shortened column life.")
    if ph_val > ph_hi:
        out.append(f"Eluent pH {ph_val:g} is above the generic upper limit pH {ph_hi:g} of this phase: "
                   "silica dissolves and the column bed collapses; use a hybrid or polymeric column.")
    if t > t_max:
        out.append(f"Temperature {t:g} degC exceeds the generic limit {t_max:g} degC for this phase.")
    if lig["base"] == "silica" and ph_val < 2.2 and t > 40.0 and ph_val >= ph_lo:
        out.append("Low pH combined with temperature above 40 degC accelerates loss of bonded phase on silica "
                   "columns (retention drifts down over time).")
    if phi_B > 1.0 or phi_B <= 0.0:
        out.append("phi_B must be within (0, 1].")
    cap = max_recommended_phi_B(cond.additive)
    if cap < 1.0 and phi_B > cap + 1e-12:
        out.append(f"{add['label']}: salt may precipitate when eluent B exceeds about {100 * cap:.0f} % organic "
                   f"(phi_B = {phi_B:g}); keep some water in B.")
    if ms_detection:
        if not add["volatile"]:
            out.append(f"{add['label']} is non-volatile and not compatible with LC-MS.")
        elif add["ms_suppression"] >= 2.5:
            out.append(f"{add['label']} strongly suppresses electrospray ionisation; formic acid or DFA is "
                       "usually preferred for LC-MS.")
    if detect_nm is not None:
        cutoff = max(add["uv_cutoff_nm"], org["uv_cutoff_nm"])
        if float(detect_nm) < cutoff + 5.0:
            out.append(f"Detection at {float(detect_nm):g} nm is close to or below the UV cut-off "
                       f"(~{cutoff:g} nm) of the eluent: high background and strong gradient baseline drift.")
    if column_key is not None:
        entry = _get_column(column_key)
        if entry["column"]["ligand"] != cond.ligand:
            out.append(f"Conditions ligand {cond.ligand!r} does not match the column preset's ligand "
                       f"{entry['column']['ligand']!r}.")
        if flow_mL_min is not None:
            lo, hi = entry["flow_range"]
            if not (lo <= float(flow_mL_min) <= hi):
                out.append(f"Flow {float(flow_mL_min):g} mL/min is outside the preset range {lo:g}-{hi:g} mL/min "
                           "for this column.")
    if instrument_key is not None and flow_mL_min is not None:
        lo, hi = _get_instrument(instrument_key)["flow_range"]
        if not (lo <= float(flow_mL_min) <= hi):
            out.append(f"Flow {float(flow_mL_min):g} mL/min is outside the {instrument_key} range "
                       f"{lo:g}-{hi:g} mL/min.")
    if column_key is not None and instrument_key is not None:
        if COLUMNS[column_key]["instrument"] != instrument_key:
            out.append(f"Column preset is intended for a {COLUMNS[column_key]['instrument']} system; "
                       f"{instrument_key} dwell volume, extra-column dispersion and pressure limit apply instead.")
    return out
