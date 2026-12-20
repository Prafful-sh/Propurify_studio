"""
Peptide AND protein retention model for RP-HPLC (teaching grade), sequence utilities,
UV response, curated libraries and affine calibration.

Everything here is an *approximation*.  Which parts are verified, which are heuristic
and how large the expected errors are is stated next to each piece; the same hedging is
exposed to users through ``MODEL_SUMMARY``, ``ACCURACY_STATEMENT``, ``PROTEIN_CAVEAT``,
``ADDITIVE_MODELS[...]['confidence']`` and ``Compound.meta['caveat']``.

Model overview
--------------
Reference system (all :func:`ref_params` results refer to it): fully porous C18, acetonitrile
/water, 25 degC, additive/pH taken from the Conditions.  Stationary phase, organic and
temperature changes are applied elsewhere (``phases.condition_modifiers``).

1. Additive residue model (peptides).  Guo et al. (J. Chromatogr. 359 (1986) 499-518),
   0.1 % TFA (pH 2.0), Synchropak RP-P C18 250 x 4.1 mm, A = 0.1 % TFA in water,
   B = 0.1 % TFA in acetonitrile, 1 % B/min, 1 mL/min, 26 degC.  The 20 retention
   coefficients RC_i are copied from ``pyteomics.achrom.RCs_guo_ph2_0`` (equality is asserted
   in the tests).  In that scheme the retention time (min) of a peptide is

       T = sum_i RC_i * c(N)  +  (terminus / modification terms)  +  (additive shifts)       [min]

   with c(N) the length factor below.  Because the reference gradient rises by 1 % B per
   minute, one minute of T corresponds to 1 % ACN.

2. Mapping to an organic fraction at elution (reference gradient, assumed to start at 0 % ACN):

       phi_e = 0.01 * (T - t0_ref - tD_ref)                 (clamped to 0.02 .. 0.98)

   t0_ref = 2.15 min follows from the column geometry (250 x 4.1 mm, eps_T = 0.65, 1 mL/min);
   tD_ref = 0.3 min is an ASSUMED gradient delay (not reported in the pyteomics description of
   the data set; the 26 degC of the original data vs the 25 degC reference of the contract is ignored).  An error of 1 min in tD_ref shifts every predicted phi_e by 1 % ACN, which is
   absorbed by the calibration offset (beta).

3. Retention parameters.  S = 0.48 * M^0.44 (M in Da): an empirical Snyder-type size rule for
   peptides and proteins (approximate, not re-verified offline; override with meta['S_ref']).
   With the exact single-ramp relation (identical to ``engine.analytic_linear_tR``)

       k0     = ( 10^(S (phi_e - phi0)) - 1 ) / (ln10 * b)  +  tD / t0,       b = S * m * t0
       log_kw = log10(k0) + S * phi0

   (phi0 = 0, m = 0.01 per min), so that simulating the reference gradient with
   ``engine.simulate`` returns exactly the intended phi_e (see :func:`reference_self_test`).

4. Length factor (peptides).  Additive models over-predict long peptides (not every residue
   contacts the stationary phase).  A monotone "saturating footprint" correction multiplies the
   residue sum (only that sum; terminus/modification/additive terms are not scaled): the
   effective number of contributing residues is
   N_eff(N) = N * (1 + lcp ln N) / (1 + lcp ln 15) for N > 15 (N_eff = N below), c(N) = N_eff(N)/N.

   THIS CORRECTION IS LARGE, NOT SMALL.  c = 1.00 (15 residues), 0.86 (20), 0.75 (25), 0.68 (29),
   0.60 (34), 0.53 (39), 0.50 (42): it removes about 1/7 of the residue sum at 20 residues, about
   1/3 at 29 residues and about 1/2 at 42 residues.  For a residue sum of 60 min (= 60 % ACN of
   uncorrected elution) that lowers the predicted elution by about 8, 19 and 30 % ACN at 20, 29 and
   42 residues.  :func:`length_correction_pct_acn` returns the effect for a given sequence
   and ``prediction_summary`` / ``residue_contributions`` report it.

   PROVENANCE.  lcp = -0.21 and the multiplicative form (1 + lcp ln N) x (residue sum) are
   those of the published length-corrected model distributed as ``pyteomics.achrom.RCs_zubarev``,
   which was fitted on a DIFFERENT system (per the pyteomics description: Reprosil-Pur C18-AQ
   150 x 0.075 mm, nano-LC at 0.2 uL/min, 0.5 % acetic acid, room temperature).  It was NOT fitted
   to the Guo et al. coefficients used here or to any measurement in this project; the reference
   length N_ref = 15 (below which nothing is corrected) is a chosen value.  The size of the effect
   is therefore a borrowed estimate and is uncertain.  N_eff has its maximum (~21 residues) at
   N* = exp(-(1 + lcp)/lcp) ~ 43; beyond N* the footprint is held constant instead of letting the
   log form turn over, so retention never decreases when a peptide is lengthened with a
   hydrophobic residue.  Above ~30 residues the model is increasingly unreliable: folding,
   disulfide-constrained compactness and aggregation are ignored (compact, cross-linked
   polypeptides such as insulin probably elute earlier than their sequence suggests);
   Compound.meta['caveat'] says so.

4b. Length regimes (peptide model -> protein model).  The peptide model (items 1-4) and the
   protein model (item 7) were built independently and do NOT agree where they overlap: on random
   sequences of 30-80 residues the protein model predicts about 8-11 % ACN LOWER elution than the
   peptide model (mean of protein minus peptide: -9 % ACN at 30 residues, -11 at 40, -11 at 50,
   -9 at 80; standard deviation about 3-6 % ACN; 300 uniform-random sequences per length, seed 0;
   windows of Swiss-Prot proteins in the local corpus give 0.5-1 % ACN smaller magnitudes; this is a
   model-vs-model difference, not an error measured against experiment).  A hard switch at one length therefore produced jumps of that size.  To remove the
   artificial step, the prediction used everywhere (``hydrophobicity_index`` with the default kind,
   ``predicted_elution``, ``ref_params``) is a LINEAR BLEND by total residue count N:

       phi_e = (1 - w(N)) phi_e,peptide + w(N) phi_e,protein,
       w(N) = clip((N - 30)/(80 - 30), 0, 1)

   (pure peptide model up to 30 residues, pure protein model from 80 residues; see
   :func:`protein_model_weight`).  The regime follows the SEQUENCE LENGTH, not ``Compound.kind``
   (a 25-residue 'protein' gets the peptide model; a 150-residue 'peptide' gets the protein model);
   ``Compound.meta['retention_model']`` in {'auto' (default), 'peptide', 'protein'} and
   ``hydrophobicity_index(kind=...)`` force one sub-model.  The blend removes the jump, it does NOT
   resolve the disagreement: between 30 and 80 residues the result inherits the ~10 % ACN
   uncertainty between the two sub-models (or more), and which sub-model is closer to experiment is
   not known here.  ``Compound.kind`` still selects kind-specific terms elsewhere
   (``phases.condition_modifiers``, diffusion), which this module does not control; use
   :func:`auto_kind` so a caller picks the kind with a single shared threshold.

5. Additive / pH dependence (TFA -> FA, DFA, HFBA, phosphate, buffers) is HEURISTIC:
   * weak ion pairing (FA-like): per-residue shifts for K, R, H = KROKHIN_TO_GUO x
     [(RC_FA - RC_TFA) - median of the same difference over the 17 non-basic residues] taken
     from the Krokhin et al. TFA and FA sets (pyteomics ``RCs_krokhin_100A_tfa/_fa``; same
     column and gradient).  The median of the non-basic residues (+0.6) is subtracted
     because it reflects a difference in the normalisation of the two fits, not ion pairing.
     Krokhin units are NOT Guo minutes, so only within-family differences are used, scaled by
     the OLS slope of Guo-pH2 on Krokhin-TFA over the 20 residues (slope ~0.71, r ~0.98).
   * stronger ion pairing (HFBA): mean (RC_HFBA - RC_TFA) of K, R, H from the Browne et al.
     sets (pyteomics ``RCs_browne_tfa/_hfba``, same column and 0.33 % B/min gradient) scaled
     by the Browne->Guo slope (~0.35, consistent with the ratio of the gradient slopes 0.33/1).
     The Browne coefficients are noisy, so the mean over K, R, H is used.
   * N-terminal amine: 0.5 x the mean K/R/H ion-pair shift (assumption).
   * pH: Henderson-Hasselbalch ionisation of D, E, His, C-terminus, N-terminus, Lys, Tyr, Cys
     with textbook pKa values; shift magnitudes for D, E, His are Guo(pH 7) - Guo(pH 2) (same
     paper, but pH 7 used 0.1 M NaClO4 so it is confounded by ion pairing); C-terminus, Lys,
     N-terminus, Tyr, Cys magnitudes are assumptions.  All of it is relative to pH 2.0.
   These shifts have the right sign but their size is uncertain; additives other than 0.1 %
   TFA are flagged ``confidence: approx|illustrative``.

6. Terminal / modification terms (heuristic, small): N-terminal acetylation +2.0 min (removes
   the positive N-terminus), C-terminal amide +0.5 min, each disulfide -1.0 min (cyclisation
   usually, not always, reduces retention of small peptides).

7. Proteins (coarse).  phi_e = 0.45 + 0.25 tanh( (0.40 + 0.15 (hbar - 2.37)
   + 0.04 ln(M / 14 kDa) - 0.45) / 0.25 ), where hbar is the mean residue Guo coefficient
   (including additive shifts).  2.37 is the median hbar of ~14.9k Swiss-Prot sequences (5-95 %
   range 1.78-2.85; computed from the local corpus in the project, not from retention data).
   The intercept (a 14 kDa protein of median hbar elutes at 40 % ACN under the reference
   gradient), slope and size term are DESIGN CHOICES reflecting the commonly observed 30-55 %
   ACN elution window of globular proteins in TFA/ACN; they are not fitted to measurements.
   Tertiary structure, the hydrophobic footprint, aggregation, heme/cofactor loss and
   denaturation are ignored; expect errors of +/- 10 % ACN or more.  This model is used in full
   from 80 residues; between 30 and 80 residues it is blended with the peptide model (item 4b).

Compound.meta keys written here (all JSON-serialisable): sequence (chains concatenated), chain_lengths,
length, n_disulfide, nterm_acetyl, cterm_amide, cofactor_mass (proteins), caveat (long peptides, proteins,
difficult library entries), library fields (description, mw_literature, uniprot ...).  Keys read from the
user: S_ref (override of the size rule), rc_offset_min (empirical retention offset in Guo minutes ~ % ACN,
e.g. for lipidation or dyes), epsilon_overrides ({'214': eps, ...} measured absorptivities),
retention_model ('auto' | 'peptide' | 'protein': force one sub-model, see item 4b).

Sequence input.  Terminal-group notation is recognised ONLY at the two ends of a sequence text:
'H-' / 'NH2-' (free N-terminus) and '-OH' / '-COOH' (free C-terminus) are stripped (they describe the
default state); 'Ac-' (N-terminal acetyl) and '-NH2' / '-CONH2' (C-terminal amide) change mass and
retention, so they are NEVER dropped silently: ``peptide_compound`` / ``protein_compound`` /
:func:`parse_sequences_detailed` turn them into ``nterm_acetyl`` / ``cterm_amide``, while the plain
string functions (``clean_sequence``, ``parse_sequences``, ``sequence_mass`` ...) refuse them with a
message.  A hyphen anywhere else (gaps, three-letter codes) and tokens that mix letters and digits
are rejected instead of being merged into a different peptide.

Accuracy statement: this model has NOT been benchmarked against measured retention times in
this project.  Use :func:`calibrate` with a few standards measured on your own system.

References (data sets are those distributed in pyteomics.achrom and were copied/verified; the size rule
and UV side-chain values could not be re-checked offline and are flagged approximate):
  * Guo D., Mant C.T., Taneja A.K., Parker J.M.R., Hodges R.S. J. Chromatogr. A 359 (1986) 499-518.
  * Dwivedi R.C., Spicer V., Harder M., Antonovici M., Ens W., Standing K.G., Wilkins J.A., Krokhin O.V.
    Anal. Chem. 80 (2008) 7036-7042 (TFA and FA coefficient sets).
  * Browne C.A., Bennett H.P.J., Solomon S. Anal. Biochem. 124 (1982) 201-208 (TFA and HFBA sets).
  * Goloborodko A.A., Mayerhofer C., Zubarev A.R., Tarasova I.A., Gorshkov A.V., Zubarev R.A.,
    Gorshkov M.V. Rapid Commun. Mass Spectrom. 24 (2010) 454-462 (log-length coefficient).
  * Pace C.N., Vajdos F., Fee L., Grimsley G., Gray T. Protein Sci. 4 (1995) 2411-2423 (280 nm).
  * Kuipers B.J.H., Gruppen H. J. Agric. Food Chem. 55 (2007) 5445-5451 (214 nm).
  * Snyder-type size rule S ~ 0.48 M^0.44: empirical rule from the gradient-elution literature on
    peptides and proteins, taken from the project contract; not independently verified here.

Units: time min, phi 0..1, %B 0..100, mass Da, epsilon M^-1 cm^-1.
"""

from __future__ import annotations

import dataclasses
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import optimize

from . import engine
from .compounds import Compound
from .phases import Conditions

__all__ = [
    "AMINO_ACIDS", "GUO_PH2_RC", "ADDITIVE_MODELS", "LIBRARY_PEPTIDES", "LIBRARY_PROTEINS",
    "STARTER_MIXES", "STARTER_MIX_KINDS", "LENGTH_CORRECTION_BASIS", "Calibration", "clean_sequence", "parse_sequences",
    "parse_sequences_detailed", "split_terminal_groups", "ParsedSequence", "TerminalGroups", "sequence_mass",
    "peptide_compound", "protein_compound", "ref_params", "epsilon_at",
    "hydrophobicity_index", "residue_contributions", "library_compound", "calibrate",
    "size_rule_S", "log_kw_from_elution", "reference_method", "reference_self_test",
    "peptide_length_factor", "length_correction_pct_acn", "protein_model_weight", "auto_kind",
    "length_regime_note", "additive_residue_shifts", "predicted_elution", "prediction_summary",
    "MODEL_SUMMARY", "ACCURACY_STATEMENT", "PROTEIN_CAVEAT", "MODIFICATION_TERMS", "EPSILON_NOTES",
]

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

# --------------------------------------------------------------------------- #
# Retention-coefficient tables (copied from pyteomics.achrom; equality is tested)
# --------------------------------------------------------------------------- #
#: Guo et al. 1986, 0.1 % TFA pH 2.0, C18, 1 % B/min (min).  H-/-OH terminal entries are 0.
GUO_PH2_RC: Dict[str, float] = {
    "K": -2.1, "G": -0.2, "L": 8.1, "A": 2.0, "C": 2.6, "E": 1.1, "D": 0.2, "F": 8.1, "I": 7.4,
    "H": -2.1, "M": 5.5, "N": -0.6, "Q": 0.0, "P": 2.0, "S": -0.2, "R": -0.6, "T": 0.6,
    "W": 8.8, "V": 5.0, "Y": 4.5,
}
#: Guo et al. 1986, pH 7.0 (10 mM (NH4)2HPO4, 0.1 M NaClO4; 1.67 % B/min).  Used only for the
#: D/E/His ionisation magnitudes (same paper and column as the pH 2 set).
GUO_PH7_RC: Dict[str, float] = {
    "K": -0.2, "G": -0.2, "L": 9.0, "A": 2.2, "C": 2.6, "E": -1.3, "D": -2.6, "F": 9.0, "I": 8.3,
    "H": 2.2, "M": 6.0, "N": -0.8, "Q": 0.0, "P": 2.2, "S": -0.5, "R": 0.9, "T": 0.3,
    "W": 9.5, "V": 5.7, "Y": 4.6,
}
#: Dwivedi/Krokhin et al. 2008, 0.1 % TFA (hydrophobicity-index-like units, NOT minutes).
KROKHIN_TFA_RC: Dict[str, float] = {
    "K": -3.53, "G": -0.35, "L": 9.44, "A": 1.11, "C": 0.04, "E": 1.08, "D": -0.22, "F": 11.34,
    "I": 7.86, "H": -3.04, "M": 6.57, "N": -1.44, "Q": -0.53, "P": 1.62, "S": -0.33, "R": -2.58,
    "T": 0.48, "W": 13.12, "V": 4.86, "Y": 5.4,
}
#: Same, 0.1 % formic acid.
KROKHIN_FA_RC: Dict[str, float] = {
    "K": -5.08, "G": -0.07, "L": 9.89, "A": 1.63, "C": 0.7, "E": 1.75, "D": 0.95, "F": 11.92,
    "I": 9.06, "H": -5.05, "M": 6.96, "N": -0.59, "Q": 0.2, "P": 1.98, "S": 0.27, "R": -3.55,
    "T": 1.37, "W": 13.67, "V": 5.72, "Y": 5.97,
}
#: Browne et al. 1982, 0.1 % TFA, C18, 0.33 % B/min (min).
BROWNE_TFA_RC: Dict[str, float] = {
    "K": -3.7, "G": -1.2, "L": 20.0, "A": 7.3, "C": -9.2, "E": -7.1, "D": -2.9, "F": 19.2,
    "I": 6.6, "H": -2.1, "M": 5.6, "N": -5.7, "Q": -0.3, "P": 5.1, "S": -4.1, "R": -3.6,
    "T": 0.8, "W": 16.3, "V": 3.5, "Y": 5.9,
}
#: Same column/gradient with 0.13 % heptafluorobutyric acid.
BROWNE_HFBA_RC: Dict[str, float] = {
    "K": -2.5, "G": -2.3, "L": 15.0, "A": 3.9, "C": -14.3, "E": -7.5, "D": -2.8, "F": 14.7,
    "I": 11.0, "H": 2.0, "M": 4.1, "N": -2.8, "Q": 1.8, "P": 5.6, "S": -3.5, "R": 3.2,
    "T": 1.1, "W": 17.8, "V": 2.1, "Y": 3.8,
}
#: Log-length coefficient of the length-corrected model RCs_zubarev (published, other system).
LCP_LENGTH = -0.21

# --------------------------------------------------------------------------- #
# Reference gradient (Guo 1986) and mapping constants
# --------------------------------------------------------------------------- #
REF_COLUMN_LENGTH_MM = 250.0
REF_COLUMN_ID_MM = 4.1
REF_COLUMN_DP_UM = 5.0
REF_COLUMN_EPS_T = 0.65
REF_FLOW_ML_MIN = 1.0
REF_SLOPE_PCT_PER_MIN = 1.0          # % B per min
REF_TEMP_C = 26.0
REF_DWELL_MIN = 0.3                  # ASSUMED gradient delay (min = mL at 1 mL/min)
REF_T0_MIN = engine.Column(length_mm=REF_COLUMN_LENGTH_MM, id_mm=REF_COLUMN_ID_MM,
                           dp_um=REF_COLUMN_DP_UM, eps_t=REF_COLUMN_EPS_T).v0_mL / REF_FLOW_ML_MIN
REF_PH = 2.0                         # pH of the reference (0.1 % TFA) eluent
PHI_E_MIN = 0.02
PHI_E_MAX = 0.98
PHI_CAL_MIN = 0.01                   # clamp after the affine calibration
PHI_CAL_MAX = 0.99
S_MIN, S_MAX = 3.0, 150.0
PEPTIDE_CAVEAT_RESIDUES = 30         # peptide_compound adds a caveat above this length
#: peptide model -> protein model blend (item 4b of the module docstring): pure peptide model up to
#: BLEND_START_RESIDUES, pure protein model from BLEND_END_RESIDUES, linear blend in between.
BLEND_START_RESIDUES = PEPTIDE_CAVEAT_RESIDUES
BLEND_END_RESIDUES = 80
#: Compound-KIND label threshold used by :func:`auto_kind` (single shared value for callers that must
#: choose between peptide_compound and protein_compound for a pasted sequence).  It does NOT select the
#: retention sub-model any more (that follows the length blend), it only labels the Compound.
PEPTIDE_MAX_RESIDUES = 50
#: Shortest sequence accepted by parse_sequences (a single letter is almost always a parsing accident).
MIN_PARSED_RESIDUES = 2
N_LEN_REF = 15
#: residue count at which the log-length footprint N_eff(N) is maximal (held constant beyond)
N_FOOTPRINT_MAX = math.exp(-(1.0 + LCP_LENGTH) / LCP_LENGTH)

# protein model design constants (see module docstring)
PROT_PHI_CENTER = 0.45
PROT_PHI_HALF_WINDOW = 0.25
PROT_PHI_AT_REF = 0.40
PROT_HBAR_REF = 2.37
PROT_SLOPE_PER_HBAR = 0.15
PROT_MW_REF = 14000.0
PROT_SLOPE_PER_LN_MW = 0.04

# terminus / modification heuristics (min)
NTERM_ACETYL_MIN = 2.0
CTERM_AMIDE_MIN = 0.5
DISULFIDE_MIN = -1.0
#: user-visible description of the heuristic terminus/modification terms (values in Guo minutes ~ % ACN)
MODIFICATION_TERMS: Dict[str, Dict[str, Any]] = {
    "nterm_acetyl": {"min": NTERM_ACETYL_MIN, "confidence": "illustrative",
                     "note": "N-terminal acetylation removes the positive N-terminus and is assumed to add +2 % ACN "
                             "(direction is reliable, size is a guess)."},
    "cterm_amide": {"min": CTERM_AMIDE_MIN, "confidence": "illustrative",
                    "note": "C-terminal amide removes the C-terminal carboxylate (important above pH ~3); the "
                            "+0.5 % ACN at acidic pH is a guess."},
    "disulfide": {"min": DISULFIDE_MIN, "confidence": "illustrative",
                  "note": "Each intramolecular disulfide is assumed to lower retention by 1 % ACN (cyclised peptides "
                          "often, not always, elute earlier than the reduced form)."},
}

MODEL_SUMMARY = (
    "Peptides: additive residue coefficients (Guo et al. 1986, 0.1 % TFA, C18) with a length correction, "
    "terminus and modification terms, mapped to the acetonitrile fraction at which the peptide would elute "
    "in the reference gradient (1 %B/min from 0 %B). The length correction is large: it reduces the residue "
    "sum by about 1/3 at 30 residues and by about 1/2 at 42 residues. Its size is borrowed from a published "
    "model fitted on a different system (nano-LC, acetic acid) and is not fitted here. Peptide size sets the "
    "slope S of log k vs phi (S ~ 0.48 M^0.44, approximate). Proteins: coarse model from mean residue "
    "hydrophobicity and size only. Between 30 and 80 residues the prediction is a linear blend of the peptide "
    "and the protein model, which differ by about 10 % ACN there (protein model lower); the blend removes "
    "the jump but not that disagreement. Additives other than 0.1 % TFA are heuristic shifts."
)
ACCURACY_STATEMENT = (
    "Not benchmarked against measured retention in this project. Treat predicted elution compositions "
    "as uncertain by several % ACN for peptides (more for long, very hydrophobic or structured "
    "peptides), by at least about 10 % ACN for sequences of 30-80 residues (the peptide and protein sub-models "
    "disagree by that much there) and by +/- 10 % ACN or more for proteins; calibrate with standards on your "
    "own system."
)
#: provenance of the length factor, shown to users
LENGTH_CORRECTION_BASIS = (
    "The length factor c(N) is borrowed from the log-length coefficient (-0.21) of a published model fitted "
    "on a different system (pyteomics.achrom.RCs_zubarev: nano-LC, acetic acid), with a chosen reference "
    "length of 15 residues; it is not fitted to the Guo et al. coefficients or to any measurement here, and "
    "it is large (about 1/3 of the residue sum at 30 residues, 1/2 at 42).")
PROTEIN_CAVEAT = (
    "Coarse protein model: only mean residue hydrophobicity and size are used. Tertiary structure, the "
    "hydrophobic footprint, denaturation, aggregation and cofactor loss are ignored; expected error is "
    "about +/- 10 % ACN or more. Use calibration with measured standards for quantitative work."
)

# --------------------------------------------------------------------------- #
# Sequence utilities
# --------------------------------------------------------------------------- #
_VALID = set(AMINO_ACIDS)
_CHAIN_SPLIT = re.compile(r"[/:]")

# Terminal-group notation, recognised ONLY at the two ends of a sequence text (case-insensitive).
_N_FREE_RE = re.compile(r"^\s*(?:H|NH2|H2N)\s*-\s*", re.IGNORECASE)
_N_ACETYL_RE = re.compile(r"^\s*(?:Ac|Acetyl)\s*-\s*", re.IGNORECASE)
_C_FREE_RE = re.compile(r"\s*-\s*(?:OH|COOH)\s*$", re.IGNORECASE)
_C_AMIDE_RE = re.compile(r"\s*-\s*(?:NH2|CONH2)\s*$", re.IGNORECASE)


class TerminalGroups(NamedTuple):
    """Modifications announced by terminal-group notation ('Ac-...' and '...-NH2')."""
    nterm_acetyl: bool = False
    cterm_amide: bool = False


_NOTATION_MSG = (
    "terminal-group notation 'Ac-' / '-NH2' found: it changes the mass and the retention and a plain "
    "sequence string cannot carry it. Use peptide_compound(...) / protein_compound(...) or "
    "parse_sequences_detailed(...), which set nterm_acetyl / cterm_amide, or remove the notation and set "
    "those options yourself")


def split_terminal_groups(text) -> Tuple[str, TerminalGroups]:
    """Strip terminal-group notation from the two ends of ``text``.

    Recognised (case-insensitive, only at the ends): ``H-``, ``NH2-``, ``H2N-`` (free N-terminus, no
    information, dropped), ``-OH``, ``-COOH`` (free C-terminus, dropped), ``Ac-``, ``Acetyl-``
    (N-terminal acetyl -> ``nterm_acetyl``) and ``-NH2``, ``-CONH2`` (C-terminal amide ->
    ``cterm_amide``).  Returns ``(remaining_text, TerminalGroups)``; the remaining text is NOT validated.
    Hyphens anywhere else are left in place (and rejected by :func:`clean_sequence`).
    """
    if text is None:
        raise ValueError("empty sequence")
    t = str(text)
    ac = am = False
    m = _N_ACETYL_RE.match(t)
    if m:
        ac, t = True, t[m.end():]
    else:
        m = _N_FREE_RE.match(t)
        if m:
            t = t[m.end():]
    m = _C_AMIDE_RE.search(t)
    if m:
        am, t = True, t[:m.start()]
    else:
        m = _C_FREE_RE.search(t)
        if m:
            t = t[:m.start()]
    return t, TerminalGroups(ac, am)


def _clean_core(txt: str) -> str:
    """Clean text that has NO terminal-group notation left (see :func:`clean_sequence`)."""
    if "-" in txt:
        raise ValueError(
            "hyphen inside the sequence: only terminal-group notation at the very ends (Ac-, H-, -NH2, -OH) "
            "is understood; alignment gaps and three-letter codes (Ala-Cys-...) are not supported")
    for tok in txt.split():
        if re.search(r"[A-Za-z]", tok) and re.search(r"\d", tok):
            raise ValueError(
                f"token {tok!r} mixes letters and digits; only stand-alone numbers (residue numbering) are "
                "ignored. Terminal-group words such as 'NH2' or 'COOH' must be attached with a hyphen "
                "(e.g. 'YGGFL-NH2')")
    out = re.sub(r"[\s\d*/:]", "", txt).upper()
    if not out:
        raise ValueError("empty sequence")
    bad = sorted(set(out) - _VALID)
    if bad:
        raise ValueError(
            f"invalid residue letter(s) {', '.join(bad)}: only the 20 standard amino acids "
            f"({AMINO_ACIDS}) are supported")
    return out


def clean_sequence(s) -> str:
    """Normalise a pasted sequence: upper case, strip whitespace, stand-alone numbers, '*' and chain separators.

    Raises ValueError for empty input, letters outside the 20 standard amino acids (the retention model
    has no coefficients for X, B, Z, U, O ...), a hyphen inside the sequence, tokens that mix letters and
    digits, and terminal-group notation that carries information (``Ac-``, ``-NH2``; see
    :func:`split_terminal_groups` and the module docstring).  Free-terminus notation (``H-``, ``-OH``)
    is stripped.
    """
    core, groups = split_terminal_groups(s)
    if groups.nterm_acetyl or groups.cterm_amide:
        raise ValueError(_NOTATION_MSG)
    return _clean_core(core)


def _chains_and_groups(sequence) -> Tuple[List[str], TerminalGroups]:
    """Split 'CHAIN_A/CHAIN_B' (or ':') into cleaned chains and report end-notation of the whole text."""
    core, groups = split_terminal_groups(sequence)
    parts = [p for p in _CHAIN_SPLIT.split(core) if re.sub(r"[\s\d*\-]", "", p)]
    if not parts:
        raise ValueError("empty sequence")
    return [clean_sequence(p) for p in parts], groups


def _split_chains(sequence) -> List[str]:
    """Cleaned chains of a sequence text; refuses (does not drop) Ac-/-NH2 notation."""
    chains, groups = _chains_and_groups(sequence)
    if groups.nterm_acetyl or groups.cterm_amide:
        raise ValueError(_NOTATION_MSG)
    return chains


def _looks_like_sequence(tok: str) -> bool:
    t = tok.strip()
    return bool(t) and t.isupper() and set(t) <= _VALID


def _fasta_name(header: str) -> str:
    h = header.strip()
    if "|" in h:
        parts = h.split("|")
        if len(parts) >= 3 and parts[0] in ("sp", "tr"):
            return parts[2].split()[0] if parts[2].split() else parts[1]
    return h[:80] if h else "sequence"


_HEADER_SEQ_WORDS = {"seq", "seqs", "sequence", "sequences", "aa", "aa_sequence", "peptide_sequence",
                     "protein_sequence", "residues"}
_HEADER_OTHER_WORDS = {"name", "names", "id", "ids", "label", "peptide", "protein", "compound", "identifier",
                       "title", "description", "accession", "mw", "mass", "length", "amount", "nmol", "notes",
                       "source", "organism", "#"}


def _is_header_line(line: str) -> bool:
    """True for an obvious column-header line such as 'Name,Seq' or 'id<TAB>sequence' (every field is a
    known header word and one of them names the sequence column)."""
    fields = [f.strip().lower() for f in re.split(r"[,;\t]", line) if f.strip()]
    if not fields:
        return False
    words = [w for f in fields for w in ([f] if f in _HEADER_SEQ_WORDS else re.split(r"\s+", f))]
    if not all(w in _HEADER_SEQ_WORDS or w in _HEADER_OTHER_WORDS for w in words):
        return False
    if not any(w in _HEADER_SEQ_WORDS for w in words):
        return False
    # a lone 'seq' could be a tripeptide typed in lower case: only the long words count on their own
    return len(words) >= 2 or words[0] in ("sequence", "sequences")


@dataclass(frozen=True)
class ParsedSequence:
    """One parsed entry: ``sequence`` is clean (20 standard letters); ``nterm_acetyl`` / ``cterm_amide``
    come from 'Ac-' / '-NH2' notation (pass them to peptide_compound / protein_compound)."""
    name: str
    sequence: str
    nterm_acetyl: bool = False
    cterm_amide: bool = False


def parse_sequences_detailed(text: str) -> List[ParsedSequence]:
    """Parse pasted text into :class:`ParsedSequence` entries (name, sequence and terminal modifications).

    Accepted per line (blank lines and lines starting with '#' are ignored; a first line that is an
    obvious column header such as ``Name,Seq`` is skipped):
      * FASTA: ``>name ...`` header followed by one or more sequence lines;
      * ``name,SEQ`` or ``name<TAB>SEQ`` (the last field is the sequence);
      * ``name SEQ`` (the last token is the sequence);
      * a bare ``SEQ`` (named ``Peptide 1``, ``Peptide 2`` ...).  A bare sequence written in at least three
        blocks of equal length separated by spaces (UniProt style, last block not longer) is joined.
    A line of exactly two all-capital residue-letter words whose second word is not longer than the first
    (e.g. ``ENKEPHALIN YGGFL``) could be a name plus a sequence or a two-block sequence: it is REJECTED as
    ambiguous instead of guessed; use ``name,SEQ`` or FASTA.
    ``Ac-`` / ``-NH2`` notation at the ends of a sequence sets ``nterm_acetyl`` / ``cterm_amide`` (a leading
    ``AC-`` is read as acetyl in any letter case, never as Ala-Cys); ``H-`` / ``-OH`` are dropped.  A hyphen inside a sequence, tokens mixing letters and digits, invalid
    residue letters and sequences shorter than ``MIN_PARSED_RESIDUES`` raise ValueError naming the entry.
    Duplicate names get a numeric suffix.
    """
    if text is None:
        raise ValueError("no text to parse")
    lines = str(text).replace("\r", "\n").split("\n")
    entries: List[Tuple[str, str]] = []
    fasta_name: Optional[str] = None
    fasta_parts: List[str] = []
    seen_data_line = False

    def flush():
        nonlocal fasta_name, fasta_parts
        if fasta_name is not None:
            entries.append((fasta_name, "".join(fasta_parts)))
        fasta_name, fasta_parts = None, []

    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            flush()
            fasta_name, fasta_parts = _fasta_name(line[1:]), []
            seen_data_line = True
            continue
        if fasta_name is not None:
            fasta_parts.append(line)
            continue
        if not seen_data_line:
            seen_data_line = True
            if _is_header_line(line):
                continue
        if "," in line or "\t" in line:
            sep = "," if "," in line else "\t"
            name, _, seq = line.rpartition(sep)
            entries.append((name.strip().strip(",") or f"Peptide {len(entries) + 1}", seq))
            continue
        toks = line.split()
        if len(toks) == 1:
            entries.append((f"Peptide {len(entries) + 1}", toks[0]))
        elif all(_looks_like_sequence(t) for t in toks) and len({len(t) for t in toks[:-1]}) <= 1 \
                and len(toks[-1]) <= len(toks[0]):
            if len(toks) >= 3:
                entries.append((f"Peptide {len(entries) + 1}", "".join(toks)))      # blocked sequence
            else:
                raise ValueError(
                    f"ambiguous line {line!r}: both words are made of residue letters, so it could be a name "
                    "followed by a sequence or one sequence split into two blocks. Write 'name,SEQUENCE' "
                    "or FASTA (or join the blocks) to say which")
        else:
            entries.append((" ".join(toks[:-1]), toks[-1]))
    flush()

    out: List[ParsedSequence] = []
    seen: Dict[str, int] = {}
    for name, seq in entries:
        try:
            core, groups = split_terminal_groups(seq)
            cs = _clean_core(core)
            if len(cs) < MIN_PARSED_RESIDUES:
                raise ValueError(f"a sequence of {len(cs)} residue is too short to be a peptide "
                                 f"(minimum {MIN_PARSED_RESIDUES}); check the line format")
        except ValueError as exc:
            raise ValueError(f"entry {name!r}: {exc}") from None
        base = name
        if base in seen:
            seen[base] += 1
            name = f"{base} ({seen[base]})"
        else:
            seen[base] = 1
        out.append(ParsedSequence(name, cs, groups.nterm_acetyl, groups.cterm_amide))
    if not out:
        raise ValueError("no sequences found in the text")
    return out


def parse_sequences(text: str) -> List[Tuple[str, str]]:
    """Parse pasted text into [(name, sequence)]; formats and checks as in :func:`parse_sequences_detailed`.

    A (name, sequence) pair cannot carry terminal modifications, so an entry with 'Ac-' or '-NH2' notation
    raises ValueError (naming the entry and pointing to ``parse_sequences_detailed``) instead of silently
    losing the modification.
    """
    out: List[Tuple[str, str]] = []
    for e in parse_sequences_detailed(text):
        if e.nterm_acetyl or e.cterm_amide:
            raise ValueError(f"entry {e.name!r}: {_NOTATION_MSG}")
        out.append((e.name, e.sequence))
    return out

# average / monoisotopic masses of the free amino acids (copied from Biopython's IUPACData,
# verified against Biopython in the tests); a chain loses one H2O per peptide bond.
_AA_AVG = {
    "A": 89.0932, "C": 121.1582, "D": 133.1027, "E": 147.1293, "F": 165.1891, "G": 75.0666,
    "H": 155.1546, "I": 131.1729, "K": 146.1876, "L": 131.1729, "M": 149.2113, "N": 132.1179,
    "P": 115.1305, "Q": 146.1445, "R": 174.201, "S": 105.0926, "T": 119.1192, "V": 117.1463,
    "W": 204.2252, "Y": 181.1885,
}
_AA_MONO = {
    "A": 89.047678, "C": 121.019749, "D": 133.037508, "E": 147.053158, "F": 165.078979,
    "G": 75.032028, "H": 155.069477, "I": 131.094629, "K": 146.105528, "L": 131.094629,
    "M": 149.051049, "N": 132.053492, "P": 115.063329, "Q": 146.069142, "R": 174.111676,
    "S": 105.042593, "T": 119.058243, "V": 117.078979, "W": 204.089878, "Y": 181.073893,
}
_WATER_AVG, _WATER_MONO = 18.0153, 18.010565
_H2_AVG, _H2_MONO = 2.01588, 2.01565            # lost per disulfide
_ACETYL_AVG, _ACETYL_MONO = 42.0367, 42.010565   # C2H2O added at the N-terminus
_AMIDE_AVG, _AMIDE_MONO = -0.98476, -0.984016    # -OH -> -NH2 at the C-terminus


def sequence_mass(seq, monoisotopic: bool = False, n_disulfide: int = 0,
                  nterm_acetyl: bool = False, cterm_amide: bool = False,
                  n_chains: Optional[int] = None) -> float:
    """Molecular mass (Da) of a peptide/protein.

    Average mass by default (equal to Biopython ``molecular_weight`` for an unmodified
    chain).  ``n_disulfide`` removes 2 H per bond; an N-terminal acetyl adds C2H2O, a C-terminal
    amide replaces OH by NH2.  A multi-chain assembly (e.g. insulin) may be given as
    'CHAIN_A/CHAIN_B' or via ``n_chains``: every chain keeps its terminal water, so the mass is the
    sum of the separate chain masses (a concatenated single chain would be one H2O lighter).
    """
    chains = _split_chains(seq)
    nch = len(chains) if n_chains is None else int(n_chains)
    if nch < 1:
        raise ValueError("n_chains must be >= 1")
    if n_chains is not None and len(chains) > 1 and nch != len(chains):
        raise ValueError("n_chains conflicts with the chain separators in the sequence")
    full = "".join(chains)
    n_cys = full.count("C")
    if not (isinstance(n_disulfide, (int, np.integer)) and 0 <= n_disulfide <= n_cys // 2):
        raise ValueError(f"n_disulfide must be an integer between 0 and {n_cys // 2} for this sequence")
    tab, water = (_AA_MONO, _WATER_MONO) if monoisotopic else (_AA_AVG, _WATER_AVG)
    h2, ac, am = (_H2_MONO, _ACETYL_MONO, _AMIDE_MONO) if monoisotopic else (_H2_AVG, _ACETYL_AVG, _AMIDE_AVG)
    m = sum(tab[a] for a in full) - (len(full) - nch) * water
    m -= n_disulfide * h2
    if nterm_acetyl:
        m += ac
    if cterm_amide:
        m += am
    return float(m)


# --------------------------------------------------------------------------- #
# Size rule, retention-parameter mapping
# --------------------------------------------------------------------------- #
def size_rule_S(mw: float) -> float:
    """S = 0.48 * M^0.44 (M in Da), clamped to [3, 150].

    Empirical Snyder-type rule for peptides and proteins; APPROXIMATE (not re-verified here).
    """
    mw = float(mw)
    if not np.isfinite(mw) or mw <= 0:
        raise ValueError("mw must be a positive finite number")
    return float(min(max(0.48 * mw ** 0.44, S_MIN), S_MAX))


def log_kw_from_elution(phi_e: float, S: float, *, t0: Optional[float] = None,
                        t_dwell: Optional[float] = None, slope_per_min: Optional[float] = None,
                        phi0: float = 0.0) -> float:
    """log10 k_w of a solute that elutes at organic fraction ``phi_e`` in a single linear ramp.

    Exact inversion of the LSS gradient equation (see module docstring).  Defaults are the
    reference gradient (t0 ~ 2.15 min, dwell 0.3 min, 0.01 per min from phi0 = 0).
    """
    t0 = REF_T0_MIN if t0 is None else float(t0)
    tD = REF_DWELL_MIN if t_dwell is None else float(t_dwell)
    m = REF_SLOPE_PCT_PER_MIN / 100.0 if slope_per_min is None else float(slope_per_min)
    if not (phi_e > phi0):
        raise ValueError("phi_e must exceed the starting composition phi0")
    b = S * m * t0
    k0 = (10.0 ** (S * (phi_e - phi0)) - 1.0) / (math.log(10.0) * b) + tD / t0
    return float(math.log10(k0) + S * phi0)


def reference_method() -> engine.Method:
    """engine.Method reproducing the Guo reference gradient (assumed geometry/dwell)."""
    col = engine.Column(length_mm=REF_COLUMN_LENGTH_MM, id_mm=REF_COLUMN_ID_MM, dp_um=REF_COLUMN_DP_UM,
                        eps_t=REF_COLUMN_EPS_T, ligand="C18", name="Guo 1986 reference (assumed)")
    return engine.Method(
        column=col, gradient=engine.Gradient.linear(0.0, 100.0, 100.0 / REF_SLOPE_PCT_PER_MIN),
        flow_mL_min=REF_FLOW_ML_MIN, temp_C=REF_TEMP_C, organic="ACN", phi_A=0.0, phi_B=1.0,
        dwell_mL=REF_DWELL_MIN * REF_FLOW_ML_MIN, inj_uL=20.0, sigma_ec_uL=8.0)


# --------------------------------------------------------------------------- #
# Additive / pH heuristics
# --------------------------------------------------------------------------- #
def _ols_slope(x: Dict[str, float], y: Dict[str, float]) -> float:
    xs = np.array([x[a] for a in AMINO_ACIDS])
    ys = np.array([y[a] for a in AMINO_ACIDS])
    return float(np.polyfit(xs, ys, 1)[0])


#: OLS slope of Guo-pH2 on Krokhin-TFA over the 20 residues (converts Krokhin units to Guo minutes)
KROKHIN_TO_GUO = _ols_slope(KROKHIN_TFA_RC, GUO_PH2_RC)
#: same for Browne-TFA (min at 0.33 % B/min -> Guo min at 1 % B/min)
BROWNE_TO_GUO = _ols_slope(BROWNE_TFA_RC, GUO_PH2_RC)

_BASIC = ("K", "R", "H")
_fa_delta = {a: KROKHIN_FA_RC[a] - KROKHIN_TFA_RC[a] for a in AMINO_ACIDS}
_fa_baseline = float(np.median([_fa_delta[a] for a in AMINO_ACIDS if a not in _BASIC]))
#: Guo-minute shifts of K/R/H when TFA is replaced by formic acid (negative: more hydrophilic)
FA_ION_PAIR_SHIFT: Dict[str, float] = {a: KROKHIN_TO_GUO * (_fa_delta[a] - _fa_baseline) for a in _BASIC}
#: Guo-minute shift of K/R/H when TFA is replaced by HFBA (positive: more retained); mean of K, R, H
HFBA_ION_PAIR_SHIFT: Dict[str, float] = {
    a: BROWNE_TO_GUO * float(np.mean([BROWNE_HFBA_RC[x] - BROWNE_TFA_RC[x] for x in _BASIC])) for a in _BASIC}
_NTERM_IP_FACTOR = 0.5   # assumption: N-terminal amine ion pairs like 0.5 x the mean basic side chain

# ionisable groups: (kind, model pKa, shift in min for a full charge change)
_PKA = {"Cterm": 3.2, "D": 3.9, "E": 4.1, "H": 6.0, "Nterm": 8.0, "C": 8.3, "Y": 10.1, "K": 10.5, "R": 12.5}
_ACID_SHIFT = {  # negative shift when the acid group becomes ionised
    "D": GUO_PH7_RC["D"] - GUO_PH2_RC["D"], "E": GUO_PH7_RC["E"] - GUO_PH2_RC["E"],
    "Cterm": -2.6,   # assumed ~ mean of D and E
    "C": -2.0, "Y": -3.0,   # assumed
}
_BASE_SHIFT = {  # positive shift when the basic group loses its charge
    "H": GUO_PH7_RC["H"] - GUO_PH2_RC["H"],  # confounded by NaClO4 in the pH 7 set
    "Nterm": NTERM_ACETYL_MIN, "K": 4.0, "R": 4.0,   # N-term/K/R assumed
}

#: heuristic additive models.  f_weak: fraction of the TFA->FA ion-pair shift; f_hfba: fraction of the
#: TFA->HFBA shift; ph: approximate pH of the aqueous eluent (used for ionisation only).
ADDITIVE_MODELS: Dict[str, Dict[str, Any]] = {
    "TFA_0.1": {"label": "0.1 % TFA", "ph": 2.0, "f_weak": 0.0, "f_hfba": 0.0, "confidence": "reference",
                "note": "Reference of the Guo et al. coefficients (pH 2.0)."},
    "TFA_0.05": {"label": "0.05 % TFA", "ph": 2.3, "f_weak": 0.2, "f_hfba": 0.0, "confidence": "illustrative",
                 "note": "Weaker ion pairing than 0.1 % TFA; the factor 0.2 of the FA shift is an assumption."},
    "FA_0.1": {"label": "0.1 % formic acid", "ph": 2.7, "f_weak": 1.0, "f_hfba": 0.0, "confidence": "approx",
               "note": "Basic residues (K, R, H) and the N-terminus become more hydrophilic (shift from the "
                       "Krokhin et al. TFA/FA coefficient sets, rescaled)."},
    "DFA_0.1": {"label": "0.1 % difluoroacetic acid", "ph": 2.0, "f_weak": 0.5, "f_hfba": 0.0,
                "confidence": "illustrative",
                "note": "Assumed to lie half-way between TFA and FA in ion-pairing strength (no data used)."},
    "HFBA_0.1": {"label": "0.1 % heptafluorobutyric acid", "ph": 2.0, "f_weak": 0.0, "f_hfba": 1.0,
                 "confidence": "approx",
                 "note": "Stronger, more hydrophobic ion pairing: basic residues are less hydrophilic than "
                         "in TFA (shift from the noisy Browne et al. sets, averaged over K, R, H)."},
    "H3PO4_20mM": {"label": "20 mM phosphoric acid", "ph": 2.1, "f_weak": 1.0, "f_hfba": 0.0,
                   "confidence": "illustrative",
                   "note": "Hydrophilic anion: treated like FA (no hydrophobic ion pairing)."},
    "NH4FA_10mM_pH3.5": {"label": "10 mM ammonium formate, pH 3.5", "ph": 3.5, "f_weak": 1.0, "f_hfba": 0.0,
                         "confidence": "illustrative",
                         "note": "FA-like ion pairing plus partial ionisation of Asp/Glu and the C-terminus."},
    "NH4OAc_10mM_pH6.8": {"label": "10 mM ammonium acetate, pH 6.8", "ph": 6.8, "f_weak": 1.0, "f_hfba": 0.0,
                          "confidence": "illustrative",
                          "note": "Acidic residues ionised (less retained), His largely neutral (more retained)."},
    "NH4HCO3_10mM_pH10": {"label": "10 mM ammonium bicarbonate, pH 10", "ph": 10.0, "f_weak": 1.0, "f_hfba": 0.0,
                          "confidence": "illustrative",
                          "note": "N-terminus/His neutral, Lys partly neutral (more retained), Tyr/Cys partly ionised."},
}


def _additive(additive_key: str) -> Dict[str, Any]:
    try:
        return ADDITIVE_MODELS[additive_key]
    except KeyError:
        raise ValueError(f"unknown additive {additive_key!r}; known: {sorted(ADDITIVE_MODELS)}") from None


def _q_acid(pH: float, group: str) -> float:
    return 1.0 / (1.0 + 10.0 ** (_PKA[group] - pH))        # ionised (anionic) fraction


def _q_base(pH: float, group: str) -> float:
    return 1.0 / (1.0 + 10.0 ** (pH - _PKA[group]))        # charged (cationic) fraction


def _group_shift(group: str, add: Dict[str, Any]) -> float:
    """Shift (min, relative to the reference state: pH 2.0 with TFA) of one ionisable group."""
    pH = add["ph"]
    if group in _ACID_SHIFT:
        return _ACID_SHIFT[group] * (_q_acid(pH, group) - _q_acid(REF_PH, group))
    q = _q_base(pH, group)
    if group == "Nterm":
        w = _NTERM_IP_FACTOR * float(np.mean([FA_ION_PAIR_SHIFT[a] for a in _BASIC]))
        h = _NTERM_IP_FACTOR * float(np.mean([HFBA_ION_PAIR_SHIFT[a] for a in _BASIC]))
    elif group in _BASIC:
        w, h = FA_ION_PAIR_SHIFT[group], HFBA_ION_PAIR_SHIFT[group]
    else:
        w = h = 0.0
    ion_pair = q * (add["f_weak"] * w + add["f_hfba"] * h)
    neutralisation = _BASE_SHIFT[group] * (_q_base(REF_PH, group) - q)
    return ion_pair + neutralisation


def additive_residue_shifts(additive_key: str = "TFA_0.1") -> Dict[str, float]:
    """Per-residue-letter shifts (Guo minutes ~ % ACN) of the additive/pH model relative to
    0.1 % TFA; entries 'Nterm' and 'Cterm' give the terminal-group shifts of an unmodified
    peptide.  HEURISTIC; see the module docstring.  Cys is returned for a free thiol."""
    add = _additive(additive_key)
    out = {a: 0.0 for a in AMINO_ACIDS}
    for a in ("D", "E", "C", "Y", "H", "K", "R"):
        out[a] = _group_shift(a, add)
    out["Nterm"] = _group_shift("Nterm", add)
    out["Cterm"] = _group_shift("Cterm", add)
    return out


# --------------------------------------------------------------------------- #
# Peptide / protein model internals
# --------------------------------------------------------------------------- #
def _effective_residues(n: float) -> float:
    """N_eff(N): effective number of contributing residues (see module docstring, item 4)."""
    n = float(n)
    if n <= N_LEN_REF:
        return n
    m = min(n, N_FOOTPRINT_MAX)
    return m * (1.0 + LCP_LENGTH * math.log(m)) / (1.0 + LCP_LENGTH * math.log(N_LEN_REF))


def peptide_length_factor(n_residues: int) -> float:
    """c(N) = N_eff(N)/N: 1 up to 15 residues, then the saturating log-length correction.

    Not a small correction: c = 0.86 (20 residues), 0.75 (25), 0.68 (29), 0.60 (34), 0.53 (39), 0.50 (42);
    the multiplicative form and the coefficient are borrowed from a model fitted on a different system
    (``pyteomics.achrom.RCs_zubarev``: nano-LC, acetic acid) and are not fitted here (module docstring, item 4).
    """
    n = int(n_residues)
    if n < 1:
        raise ValueError("n_residues must be >= 1")
    return float(_effective_residues(n) / n)


def length_correction_pct_acn(seq, additive_key: str = "TFA_0.1", *, n_disulfide: int = 0) -> float:
    """Change (% ACN; 1 Guo minute = 1 % ACN) of the peptide model's residue sum caused by the length factor.

    ``(c(N) - 1) * residue_sum``: negative for a sequence with a positive residue sum (it lowers the predicted
    elution), 0 up to 15 residues.  It is the effect inside the PEPTIDE sub-model, before clamping and before
    the blend with the protein model (``prediction_summary`` reports the blend weight).  Borrowed, not
    fitted: see ``peptide_length_factor``.
    """
    s = "".join(_split_chains(seq))
    b = _peptide_breakdown(s, additive_key, n_disulfide=n_disulfide)
    return float(b["residue_sum_min"] - b["residue_sum_uncorrected_min"])


def protein_model_weight(n_residues: int) -> float:
    """Weight w(N) of the protein sub-model in the length blend (0 = pure peptide model, 1 = pure protein model).

    ``w = clip((N - BLEND_START_RESIDUES) / (BLEND_END_RESIDUES - BLEND_START_RESIDUES), 0, 1)`` with
    30 and 80 residues; N is the total number of residues of all chains.  The blend only removes the
    artificial step between two sub-models that differ by about 10 % ACN (module docstring, item 4b).
    """
    n = float(n_residues)
    if not np.isfinite(n) or n < 0:
        raise ValueError("n_residues must be a non-negative finite number")
    return float(min(max((n - BLEND_START_RESIDUES) / float(BLEND_END_RESIDUES - BLEND_START_RESIDUES), 0.0), 1.0))


def auto_kind(seq) -> str:
    """Compound-kind label for a pasted sequence: 'peptide' for <= ``PEPTIDE_MAX_RESIDUES`` (50) residues,
    else 'protein'.  One shared threshold for callers (e.g. the sidebar) so that no second, different cut-off
    is needed.  The kind no longer decides which retention sub-model is used (the length blend does), so the
    predicted elution is continuous across this threshold; kind still selects kind-specific terms in
    ``phases.condition_modifiers`` and the diffusion/peak-width model."""
    return "peptide" if len("".join(_split_chains(seq))) <= PEPTIDE_MAX_RESIDUES else "protein"


def length_regime_note(n_residues: int, model: str = "auto") -> str:
    """User-facing text about the retention sub-model(s) and the length correction used at this length
    ('' for 15 residues or fewer, where nothing is corrected and the peptide model applies)."""
    n = int(n_residues)
    w = _model_weight(n, model)
    parts: List[str] = []
    if w <= 0.75 and n > N_LEN_REF:          # only while the peptide sub-model carries real weight
        c = peptide_length_factor(n)
        parts.append(f"The peptide model's length correction (borrowed from a published model fitted on a different "
                     f"system - nano-LC, acetic acid - and not fitted here) removes {100.0 * (1.0 - c):.0f} % of the "
                     f"residue sum at {n} residues.")
    if model != "auto":
        parts.append(f"The retention sub-model is forced to '{model}' for this compound (no length blend).")
    elif w >= 1.0:
        parts.append(f"At {n} residues the coarse protein model is used in full.")
    elif w > 0.0:
        parts.append(f"At {n} residues the prediction is a blend of the peptide model ({100.0 * (1.0 - w):.0f} %) and "
                     f"the coarse protein model ({100.0 * w:.0f} %); the two differ by about 10 % ACN here "
                     f"(protein model lower), so the result is uncertain by at least that.")
    elif n > N_LEN_REF:
        parts.append(f"At {n} residues the peptide model is used in full.")
    return " ".join(parts)


def _free_cys_fraction(seq: str, n_disulfide: int) -> float:
    n_c = seq.count("C")
    return 0.0 if n_c == 0 else max(0, n_c - 2 * n_disulfide) / n_c


def _peptide_breakdown(seq: str, additive_key: str, *, n_disulfide: int = 0, nterm_acetyl: bool = False,
                       cterm_amide: bool = False, rc_offset_min: float = 0.0) -> Dict[str, Any]:
    shifts = additive_residue_shifts(additive_key)
    free_frac = _free_cys_fraction(seq, n_disulfide)
    rc = [GUO_PH2_RC[a] for a in seq]
    sh = [shifts[a] * (free_frac if a == "C" else 1.0) for a in seq]
    cN = peptide_length_factor(len(seq))
    uncorrected = sum(rc) + sum(sh)
    residue_sum = cN * uncorrected
    nterm = NTERM_ACETYL_MIN if nterm_acetyl else shifts["Nterm"]
    cterm = CTERM_AMIDE_MIN if cterm_amide else shifts["Cterm"]
    mod = DISULFIDE_MIN * n_disulfide
    total = residue_sum + nterm + cterm + mod + float(rc_offset_min)
    phi_raw = 0.01 * (total - REF_T0_MIN - REF_DWELL_MIN)
    return {"rc": rc, "shift": sh, "length_factor": cN, "residue_sum_min": residue_sum,
            "residue_sum_uncorrected_min": uncorrected, "nterm_min": nterm,
            "cterm_min": cterm, "disulfide_min": mod, "offset_min": float(rc_offset_min), "total_min": total,
            "phi_raw": phi_raw, "phi_e": float(min(max(phi_raw, PHI_E_MIN), PHI_E_MAX))}


def _protein_phi_e(seq: str, mw: float, additive_key: str, *, n_disulfide: int = 0,
                   rc_offset_min: float = 0.0) -> float:
    shifts = additive_residue_shifts(additive_key)
    free_frac = _free_cys_fraction(seq, n_disulfide)
    tot = sum(GUO_PH2_RC[a] + shifts[a] * (free_frac if a == "C" else 1.0) for a in seq)
    hbar = tot / len(seq)
    z = (PROT_PHI_AT_REF - PROT_PHI_CENTER + PROT_SLOPE_PER_HBAR * (hbar - PROT_HBAR_REF)
         + PROT_SLOPE_PER_LN_MW * math.log(max(mw, 500.0) / PROT_MW_REF) + 0.01 * float(rc_offset_min))
    phi = PROT_PHI_CENTER + PROT_PHI_HALF_WINDOW * math.tanh(z / PROT_PHI_HALF_WINDOW)
    return float(min(max(phi, PHI_E_MIN), PHI_E_MAX))


_MODELS = ("auto", "peptide", "protein")


def _model_weight(n_residues: int, model: str) -> float:
    """Protein-model weight for ``model`` in {'auto' (length blend), 'peptide' (0), 'protein' (1)}."""
    if model == "auto":
        return protein_model_weight(n_residues)
    if model == "peptide":
        return 0.0
    if model == "protein":
        return 1.0
    raise ValueError(f"model/kind must be one of {_MODELS} (or None for 'auto'), got {model!r}")


def _phi_e_model(seq: str, mw: float, additive_key: str, *, n_disulfide: int = 0, nterm_acetyl: bool = False,
                 cterm_amide: bool = False, rc_offset_min: float = 0.0, model: str = "auto") -> float:
    """Organic fraction at elution (reference gradient, uncalibrated): linear blend of the peptide and the
    protein sub-model with weight w(N) (module docstring, item 4b).  Both sub-models are clamped to
    [PHI_E_MIN, PHI_E_MAX] first, so the blend is too.  The terminus terms (acetyl/amide) exist only in the
    peptide sub-model; the protein sub-model ignores them."""
    w = _model_weight(len(seq), model)
    if w >= 1.0:
        return _protein_phi_e(seq, mw, additive_key, n_disulfide=n_disulfide, rc_offset_min=rc_offset_min)
    pep = _peptide_breakdown(seq, additive_key, n_disulfide=n_disulfide, nterm_acetyl=nterm_acetyl,
                             cterm_amide=cterm_amide, rc_offset_min=rc_offset_min)["phi_e"]
    if w <= 0.0:
        return float(pep)
    prot = _protein_phi_e(seq, mw, additive_key, n_disulfide=n_disulfide, rc_offset_min=rc_offset_min)
    return float((1.0 - w) * pep + w * prot)


def _info(c: Compound) -> Dict[str, Any]:
    m = c.meta
    seq = m.get("sequence")
    if not seq:
        raise ValueError(f"compound {c.name!r} has no meta['sequence']; build it with peptide_compound/protein_compound")
    seq = clean_sequence(seq)
    lens = m.get("chain_lengths") or [len(seq)]
    model = m.get("retention_model") or "auto"
    if model not in _MODELS:
        raise ValueError(f"meta['retention_model'] must be one of {_MODELS}, got {model!r}")
    return {"seq": seq, "chain_lengths": [int(x) for x in lens], "n_disulfide": int(m.get("n_disulfide", 0)),
            "nterm_acetyl": bool(m.get("nterm_acetyl", False)), "cterm_amide": bool(m.get("cterm_amide", False)),
            "rc_offset_min": float(m.get("rc_offset_min", 0.0)), "model": model}


def predicted_elution(c: Compound, additive_key: str = "TFA_0.1") -> float:
    """Uncalibrated organic fraction (0..1) at which ``c`` elutes in the reference gradient.

    The retention sub-model follows the SEQUENCE LENGTH (peptide model up to 30 residues, protein model from
    80, linear blend between; module docstring item 4b), not ``c.kind``, so the prediction is continuous in
    the number of residues.  ``c.meta['retention_model']`` ('peptide' | 'protein') forces one sub-model.
    ``c.kind`` must still be 'peptide' or 'protein'.
    """
    if c.kind not in ("peptide", "protein"):
        raise ValueError("peptides.ref_params only handles kind 'peptide' or 'protein'")
    i = _info(c)
    return _phi_e_model(i["seq"], c.mw, additive_key, n_disulfide=i["n_disulfide"], nterm_acetyl=i["nterm_acetyl"],
                        cterm_amide=i["cterm_amide"], rc_offset_min=i["rc_offset_min"], model=i["model"])


def _S_of(c: Compound) -> float:
    s = c.meta.get("S_ref")
    if s is not None:
        s = float(s)
        if not np.isfinite(s) or s <= 0:
            raise ValueError("meta['S_ref'] must be a positive finite number")
        return s
    return size_rule_S(c.mw)


def _ref_params(c: Compound, additive_key: str, cal: Tuple[float, float]) -> Tuple[float, float]:
    alpha, beta = float(cal[0]), float(cal[1])
    phi = predicted_elution(c, additive_key)
    phi_cal = float(min(max(alpha * phi + beta, PHI_CAL_MIN), PHI_CAL_MAX))
    S = _S_of(c)
    return log_kw_from_elution(phi_cal, S), S


def ref_params(c: Compound, cond: Conditions) -> Tuple[float, float]:
    """(log_kw_ref, S_ref) on the reference system (C18, ACN, 25 degC) for the additive of ``cond``.

    The affine calibration ``cond.cal = (alpha, beta)`` is applied to the predicted elution
    composition of the reference gradient.  Accuracy: see ``ACCURACY_STATEMENT``.
    """
    return _ref_params(c, cond.additive, cond.cal)


def hydrophobicity_index(seq, additive_key: str = "TFA_0.1", kind: Optional[str] = None, *,
                         n_disulfide: int = 0, nterm_acetyl: bool = False, cterm_amide: bool = False) -> float:
    """Organic fraction (0..1) at elution in the reference gradient (uncalibrated).

    ``kind`` None (default, 'auto') -> the length-dependent blend of the peptide and the protein model
    (pure peptide model up to 30 residues, pure protein model from 80, linear in between; average mass from the
    sequence), so the value is continuous in the number of residues.  ``kind='peptide'`` or ``'protein'``
    forces that sub-model at any length (the peptide model is unreliable far above ~30 residues, the protein
    model far below ~80).  The two sub-models differ by about 10 % ACN between 30 and 80 residues; see the module
    docstring, item 4b.  Acetyl/amide terms act in the peptide sub-model only.
    """
    chains = _split_chains(seq)
    s = "".join(chains)
    kind = kind or "auto"
    if kind not in _MODELS:
        raise ValueError("kind must be 'peptide', 'protein' or None")
    mass = sequence_mass(seq, n_disulfide=n_disulfide, nterm_acetyl=nterm_acetyl, cterm_amide=cterm_amide) \
        if _model_weight(len(s), kind) > 0.0 else 0.0
    return _phi_e_model(s, mass, additive_key, n_disulfide=n_disulfide, nterm_acetyl=nterm_acetyl,
                        cterm_amide=cterm_amide, model=kind)


_RESIDUE_CLASS = {**{a: "aromatic" for a in "FWY"}, **{a: "aliphatic" for a in "AVLIM"},
                  **{a: "basic" for a in "KRH"}, **{a: "acidic" for a in "DE"},
                  **{a: "polar" for a in "STNQ"}, **{a: "special" for a in "GPC"}}


def residue_contributions(seq, additive_key: str = "TFA_0.1", *, n_disulfide: int = 0,
                          nterm_acetyl: bool = False, cterm_amide: bool = False) -> pd.DataFrame:
    """Tidy per-residue table of the peptide-model retention sum (for teaching plots).

    Columns: position (1-based), residue, category (aromatic / aliphatic / basic / acidic / polar /
    special), rc_guo_min (Guo coefficient), additive_shift_min (additive/pH heuristic), length_factor
    c(N), contribution_min = c(N)*(rc+shift), contribution_pct_acn and ``contribution`` (identical
    numbers: 1 min = 1 % ACN in the 1 %B/min reference gradient; ``contribution`` is the generic name
    that plotting code looks for), cumulative / cumulative_pct_acn.  The bars are the PEPTIDE sub-model's
    residue contributions AFTER the length factor c(N).

    ``DataFrame.attrs``: the terminal and modification terms (nterm_min, cterm_min, disulfide_min), total_min
    (peptide model, minutes), ``phi_e_peptide_model`` (clamped organic fraction of the peptide sub-model alone),
    ``phi_e`` (the prediction used elsewhere = ``hydrophobicity_index(seq)``: equal to the former up to 30
    residues, blended with the protein model between 30 and 80), ``protein_model_weight``, ``length_factor``,
    ``residue_sum_uncorrected_min`` and ``length_correction_min`` (= how much the length factor changed the
    residue sum, in % ACN; large above ~20 residues), ``length_correction_basis`` (provenance of the factor:
    borrowed from a model fitted on a different system, not fitted here), t0_plus_dwell_min, additive and note.
    Above ~30 residues the additive model becomes unreliable (see ``peptide_compound`` caveat).
    """
    s = "".join(_split_chains(seq))
    b = _peptide_breakdown(s, additive_key, n_disulfide=n_disulfide, nterm_acetyl=nterm_acetyl,
                           cterm_amide=cterm_amide)
    contrib = [b["length_factor"] * (r + x) for r, x in zip(b["rc"], b["shift"])]
    df = pd.DataFrame({
        "position": np.arange(1, len(s) + 1), "residue": list(s), "category": [_RESIDUE_CLASS[a] for a in s],
        "rc_guo_min": b["rc"], "additive_shift_min": b["shift"], "length_factor": b["length_factor"],
        "contribution": contrib, "contribution_min": contrib, "contribution_pct_acn": contrib})
    df["cumulative"] = df["contribution_min"].cumsum()
    df["cumulative_pct_acn"] = df["cumulative"]
    w = protein_model_weight(len(s))
    phi_final = hydrophobicity_index("/".join(_split_chains(seq)), additive_key, n_disulfide=n_disulfide,
                                     nterm_acetyl=nterm_acetyl, cterm_amide=cterm_amide)
    note = "1 min = 1 % ACN (1 %B/min reference gradient); " + ACCURACY_STATEMENT
    regime = length_regime_note(len(s))
    if regime:
        note += " " + regime
    if w > 0.0:
        note += " The bars show the peptide sub-model only."
    df.attrs.update({
        "nterm_min": b["nterm_min"], "cterm_min": b["cterm_min"], "disulfide_min": b["disulfide_min"],
        "total_min": b["total_min"], "phi_e": phi_final, "phi_e_peptide_model": b["phi_e"],
        "protein_model_weight": w, "length_factor": b["length_factor"],
        "residue_sum_uncorrected_min": b["residue_sum_uncorrected_min"],
        "length_correction_min": b["residue_sum_min"] - b["residue_sum_uncorrected_min"],
        "length_correction_basis": LENGTH_CORRECTION_BASIS,
        "t0_plus_dwell_min": REF_T0_MIN + REF_DWELL_MIN, "additive": additive_key, "note": note})
    return df


def prediction_summary(c: Compound, cond: Conditions) -> Dict[str, Any]:
    """Teaching summary of the reference-system prediction for one compound (JSON-friendly).

    Keys: phi_model, phi_calibrated (organic fractions at elution in the reference gradient),
    pct_b_reference (= 100 * phi_calibrated), tR_reference_min, S, log_kw, additive,
    additive_confidence, confidence_note, caveats (list of strings), and the length-regime fields
    n_residues, retention_model ('peptide' | 'blend' | 'protein': which sub-model(s) produced phi_model),
    protein_model_weight (0..1), length_factor (peptide sub-model's c(N)) and length_correction_pct_acn
    (change of the peptide sub-model's residue sum caused by c(N), % ACN, <= 0 for a positive sum; borrowed,
    not fitted; not used when protein_model_weight == 1).
    """
    i = _info(c)
    n_res = len(i["seq"])
    w = _model_weight(n_res, i["model"])
    phi = predicted_elution(c, cond.additive)
    alpha, beta = float(cond.cal[0]), float(cond.cal[1])
    phi_cal = float(min(max(alpha * phi + beta, PHI_CAL_MIN), PHI_CAL_MAX))
    S = _S_of(c)
    add = _additive(cond.additive)
    caveats = [ACCURACY_STATEMENT]
    if c.meta.get("caveat"):
        caveats.insert(0, str(c.meta["caveat"]))
    regime = length_regime_note(n_res, i["model"])
    if regime and regime not in str(c.meta.get("caveat", "")):
        caveats.append(regime)
    if add["confidence"] != "reference":
        caveats.append(f"Additive model '{add['label']}' is heuristic ({add['confidence']}): {add['note']}")
    if c.meta.get("S_ref") is None:
        caveats.append("Slope S comes from the empirical size rule S = 0.48 M^0.44 (approximate); override with "
                       "meta['S_ref'] if you have measured gradient data.")
    if c.kind == "peptide":
        if c.meta.get("nterm_acetyl"):
            caveats.append(MODIFICATION_TERMS["nterm_acetyl"]["note"])
        if c.meta.get("cterm_amide"):
            caveats.append(MODIFICATION_TERMS["cterm_amide"]["note"])
        if int(c.meta.get("n_disulfide", 0)) > 0:
            caveats.append(MODIFICATION_TERMS["disulfide"]["note"])
    pb = _peptide_breakdown(i["seq"], cond.additive, n_disulfide=i["n_disulfide"])
    return {"phi_model": phi, "phi_calibrated": phi_cal, "pct_b_reference": 100.0 * phi_cal,
            "tR_reference_min": phi_cal / 0.01 + REF_T0_MIN + REF_DWELL_MIN, "S": S,
            "log_kw": log_kw_from_elution(phi_cal, S), "additive": cond.additive,
            "additive_confidence": add["confidence"], "confidence_note": add["note"], "caveats": caveats,
            "n_residues": n_res, "retention_model": "peptide" if w <= 0.0 else ("protein" if w >= 1.0 else "blend"),
            "protein_model_weight": w, "length_factor": pb["length_factor"],
            "length_correction_pct_acn": pb["residue_sum_min"] - pb["residue_sum_uncorrected_min"]}


# --------------------------------------------------------------------------- #
# Reference-gradient self test
# --------------------------------------------------------------------------- #
def reference_self_test(names: Optional[Sequence[str]] = None, additive_key: str = "TFA_0.1",
                        tol: float = 1e-6) -> Dict[str, Any]:
    """Simulate the reference gradient with ``engine.simulate`` and compare the simulated
    elution composition with the intended phi_e (default: all library peptides and proteins).

    Returns dict(max_abs_dphi, ok, rows=[(name, phi_target, phi_sim, tR_min)]).
    """
    names = list(names) if names is not None else list(LIBRARY_PEPTIDES) + list(LIBRARY_PROTEINS)
    comps = [library_compound(n) for n in names]
    method = reference_method()
    analytes, targets = [], []
    for c in comps:
        phi = predicted_elution(c, additive_key)
        S = _S_of(c)
        analytes.append(engine.Analyte(name=c.name, log_kw=log_kw_from_elution(phi, S), S=S, mw=c.mw, kind=c.kind))
        targets.append(phi)
    sim = engine.simulate(method, analytes)
    rows = [(c.name, t, float(p), float(r)) for c, t, p, r in zip(comps, targets, sim.phi_e, sim.t_R)]
    worst = float(max(abs(r[1] - r[2]) for r in rows))
    return {"max_abs_dphi": worst, "ok": worst <= tol, "rows": rows}


# --------------------------------------------------------------------------- #
# Compound factories
# --------------------------------------------------------------------------- #
def _pop_compound_fields(meta: Dict[str, Any]) -> Dict[str, Any]:
    return {k: meta.pop(k) for k in ("tailing_s", "color") if k in meta}


def _jsonable(meta: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in meta.items():
        if isinstance(v, np.generic):
            v = v.item()
        elif isinstance(v, tuple):
            v = list(v)
        out[k] = v
    return out


def _check_retention_model(meta: Dict[str, Any]) -> None:
    if meta.get("retention_model") is not None and meta["retention_model"] not in _MODELS:
        raise ValueError(f"retention_model must be one of {_MODELS}, got {meta['retention_model']!r}")


def _check_amount(amount_nmol: float) -> float:
    a = float(amount_nmol)
    if not np.isfinite(a) or a < 0:
        raise ValueError("amount_nmol must be a finite non-negative number")
    return a


def peptide_compound(sequence, name: Optional[str] = None, *, amount_nmol: float = 1.0, n_disulfide: int = 0,
                     nterm_acetyl: bool = False, cterm_amide: bool = False, **meta) -> Compound:
    """Build a peptide Compound.  ``sequence`` may be 'CHAIN_A/CHAIN_B' for disulfide-linked chains and may
    carry terminal-group notation at its ends ('Ac-SYSM...-NH2' sets ``nterm_acetyl`` / ``cterm_amide``
    in addition to the keyword arguments; 'H-' / '-OH' are dropped).

    Extra keyword arguments go to ``Compound.meta`` (keys with special meaning: ``S_ref``
    overrides the size rule; ``rc_offset_min`` adds an empirical offset in Guo minutes (~ % ACN)
    e.g. for lipidation or dyes; ``retention_model`` ('auto' | 'peptide' | 'protein') forces a retention
    sub-model instead of the length blend; ``tailing_s``/``color``/``mw`` set the Compound fields).
    Above 30 residues a caveat describes the size of the length correction and the blend with the protein
    model (the retention model follows the sequence length, not the kind).
    """
    chains, groups = _chains_and_groups(sequence)
    nterm_acetyl = bool(nterm_acetyl) or groups.nterm_acetyl
    cterm_amide = bool(cterm_amide) or groups.cterm_amide
    seq = "".join(chains)
    _check_retention_model(meta)
    fields = _pop_compound_fields(meta)
    mw_override = meta.pop("mw", None)
    mw = float(mw_override) if mw_override is not None else sequence_mass(
        "/".join(chains), n_disulfide=n_disulfide, nterm_acetyl=nterm_acetyl, cterm_amide=cterm_amide)
    info = {"sequence": seq, "chain_lengths": [len(c) for c in chains], "length": len(seq),
            "n_disulfide": int(n_disulfide), "nterm_acetyl": bool(nterm_acetyl), "cterm_amide": bool(cterm_amide)}
    if len(seq) > PEPTIDE_CAVEAT_RESIDUES:
        info["caveat"] = (f"{len(seq)} residues: above ~{PEPTIDE_CAVEAT_RESIDUES} residues the additive peptide model "
                          "ignores folding, disulfide-constrained compactness and aggregation, so errors are "
                          f"larger. {length_regime_note(len(seq), meta.get('retention_model') or 'auto')} "
                          + ACCURACY_STATEMENT)
    generic = info.get("caveat")
    info.update(meta)
    if generic and meta.get("caveat") and meta["caveat"] != generic:
        info["caveat"] = f"{meta['caveat']} {generic}"
    return Compound(name=name or (seq if len(seq) <= 12 else f"Peptide {len(seq)} aa"), kind="peptide", mw=mw,
                    amount_nmol=_check_amount(amount_nmol), meta=_jsonable(info), **fields)


def protein_compound(sequence, name: Optional[str] = None, *, mw: Optional[float] = None, cofactor_mass: float = 0.0,
                     n_disulfide: int = 0, amount_nmol: float = 1.0, nterm_acetyl: bool = False, **meta) -> Compound:
    """Build a protein Compound (coarse retention model, see ``PROTEIN_CAVEAT``).

    ``mw`` overrides the computed mass (e.g. glycoproteins); otherwise mass = sequence mass (with
    ``n_disulfide`` bonds) + ``cofactor_mass``.  Cofactors are NOT modelled in retention or UV
    (most non-covalent cofactors such as heme b are lost under acidic RP conditions).  'Ac-' / '-NH2'
    notation at the ends of ``sequence`` sets ``nterm_acetyl`` / ``cterm_amide`` (the protein retention model
    ignores both terms; mass and UV use them).

    The retention sub-model follows the sequence length, not the kind: below 80 residues the prediction is a
    blend with the peptide model (below 30 residues the peptide model alone); the caveat says so.
    ``meta['retention_model']`` ('peptide' | 'protein') forces one sub-model.
    """
    chains, groups = _chains_and_groups(sequence)
    nterm_acetyl = bool(nterm_acetyl) or groups.nterm_acetyl
    cterm_amide = groups.cterm_amide
    seq = "".join(chains)
    _check_retention_model(meta)
    fields = _pop_compound_fields(meta)
    meta.pop("mw", None)
    cof = float(cofactor_mass)
    if not np.isfinite(cof) or cof < 0:
        raise ValueError("cofactor_mass must be finite and >= 0")
    mass = float(mw) if mw is not None else sequence_mass("/".join(chains), n_disulfide=n_disulfide,
                                                           nterm_acetyl=nterm_acetyl, cterm_amide=cterm_amide) + cof
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("mw must be positive and finite")
    info = {"sequence": seq, "chain_lengths": [len(c) for c in chains], "length": len(seq),
            "n_disulfide": int(n_disulfide), "nterm_acetyl": bool(nterm_acetyl), "cterm_amide": bool(cterm_amide),
            "cofactor_mass": cof, "caveat": PROTEIN_CAVEAT}
    info.update(meta)
    model = info.get("retention_model") or "auto"
    if len(seq) < BLEND_END_RESIDUES or model != "auto":
        note = length_regime_note(len(seq), model)
        if note:
            info["caveat"] = f"{info['caveat']} {note}"
    return Compound(name=name or f"Protein {len(seq)} aa", kind="protein", mw=mass,
                    amount_nmol=_check_amount(amount_nmol), meta=_jsonable(info), **fields)


# --------------------------------------------------------------------------- #
# UV response
# --------------------------------------------------------------------------- #
#: Peptide-bond absorptivity vs wavelength; 923 M^-1 cm^-1 at 214 nm (Kuipers & Gruppen 2007).
#: Other anchor values (nm, M^-1 cm^-1) are an ILLUSTRATIVE exponential-like shape, not data.
_EPS_BOND = [(200, 4300.0), (205, 2400.0), (210, 1450.0), (214, 923.0), (220, 470.0), (230, 160.0),
             (240, 55.0), (250, 15.0), (260, 3.0), (270, 0.0)]
#: Aromatic / ring side chains: anchors at 214 follow Kuipers & Gruppen (2007) (rounded, flagged
#: approximate); anchors at 280 are Pace et al. 1995 (Trp 5500, Tyr 1490); 254 nm values are rough;
#: the rest of each curve is illustrative interpolation.
_EPS_AROMATIC = {
    "W": [(200, 23000.0), (214, 29050.0), (220, 33000.0), (230, 18000.0), (240, 6000.0), (254, 2800.0),
          (270, 5200.0), (280, 5500.0), (290, 1800.0), (300, 150.0), (310, 0.0)],
    "Y": [(200, 9000.0), (214, 5375.0), (222, 8000.0), (230, 3800.0), (240, 1000.0), (254, 400.0),
          (270, 1400.0), (280, 1490.0), (290, 500.0), (300, 20.0), (310, 0.0)],
    "F": [(200, 9000.0), (206, 9300.0), (214, 5200.0), (220, 1500.0), (230, 150.0), (240, 100.0),
          (254, 180.0), (260, 190.0), (270, 100.0), (280, 0.0), (290, 0.0)],
    "H": [(200, 6000.0), (211, 5900.0), (214, 5125.0), (220, 3500.0), (230, 900.0), (240, 100.0),
          (250, 20.0), (260, 0.0)],
}
#: cystine (per S-S bond): 125 at 280 nm (Pace 1995); the 214 and 254 values are rough.
_EPS_CYSTINE = [(200, 4000.0), (214, 1000.0), (230, 600.0), (254, 330.0), (270, 200.0), (280, 125.0),
                (290, 60.0), (300, 20.0), (310, 0.0)]
#: small side-chain terms at 214 nm (M^-1 cm^-1, approximate, scaled with the bond curve elsewhere)
_EPS214_SMALL = {"M": 980.0, "C": 225.0, "R": 100.0, "N": 140.0, "Q": 140.0, "D": 60.0, "E": 80.0, "S": 60.0,
                 "T": 70.0, "K": 40.0, "L": 45.0, "I": 45.0, "V": 45.0, "A": 30.0, "G": 0.0}
#: extra absorption of an in-chain proline amide (about 3x a normal bond at 214 nm, K&G 2007)
_EPS214_PRO_EXTRA = 2675.0 - 923.0
EPSILON_NOTES = (
    "UV response is approximate and intended for relative peak-area comparisons. 280 nm: Pace et al. (1995) "
    "(Trp 5500, Tyr 1490, cystine 125 M^-1 cm^-1). 214 nm: peptide bond (923 M^-1 cm^-1 per bond) plus side-chain "
    "terms after Kuipers & Gruppen (2007), rounded and not re-verified here. 254 nm and other wavelengths: rough "
    "interpolation. Cofactor chromophores (e.g. heme) are not included; supply meta['epsilon_overrides'] "
    "({'214': value, ...}) to use measured values.")


def _interp(anchors, wl: float) -> float:
    xs = [a[0] for a in anchors]
    ys = [a[1] for a in anchors]
    return float(np.interp(wl, xs, ys, left=ys[0], right=0.0))


def epsilon_at(c: Compound, detect_nm: float) -> float:
    """Molar absorptivity (M^-1 cm^-1) of a peptide/protein at ``detect_nm``; never negative.

    At 280 nm equals Pace et al. (1995) = Biopython ``molar_extinction_coefficient`` with
    ``meta['n_disulfide']`` cystines.  See ``EPSILON_NOTES`` for the approximations elsewhere.
    """
    wl = float(detect_nm)
    if not np.isfinite(wl) or wl <= 0:
        raise ValueError("detect_nm must be positive and finite")
    ov = c.meta.get("epsilon_overrides")
    if ov:
        key = str(int(round(wl)))
        if key in ov and abs(wl - round(wl)) < 0.5:
            return max(0.0, float(ov[key]))
    i = _info(c)
    seq, lens = i["seq"], i["chain_lengths"]
    starts = set(np.cumsum([0] + lens[:-1]).tolist())
    n_bonds = len(seq) - len(lens) + int(i["nterm_acetyl"]) + int(i["cterm_amide"])
    bond = _interp(_EPS_BOND, wl)
    shape = bond / 923.0
    eps = n_bonds * bond
    for a, tab in _EPS_AROMATIC.items():
        eps += seq.count(a) * _interp(tab, wl)
    eps += sum(_EPS214_SMALL[a] for a in seq if a in _EPS214_SMALL and a != "C") * shape
    n_free = seq.count("C") - 2 * i["n_disulfide"]
    eps += max(n_free, 0) * _EPS214_SMALL["C"] * shape
    eps += sum(1 for k, a in enumerate(seq) if a == "P" and k not in starts) * _EPS214_PRO_EXTRA * shape
    eps += i["n_disulfide"] * _interp(_EPS_CYSTINE, wl)
    return float(max(eps, 0.0))


# --------------------------------------------------------------------------- #
# Libraries.  Literature masses are the commonly quoted average masses (rounded);
# the offline build could not re-fetch them, so each was cross-checked only against the
# independent sequence-derived mass (Biopython) in the tests.
# --------------------------------------------------------------------------- #
def _pep(seq, mw, desc, *, ss=0, ac=False, am=False, precursor=None, **extra):
    """``precursor`` = (UniProt accession, entry name) of a Swiss-Prot precursor that contains the sequence
    (checked against the local corpus in the tests; the species of the entry may differ)."""
    d = {"sequence": seq, "n_disulfide": ss, "nterm_acetyl": ac, "cterm_amide": am, "mw_literature": mw,
         "description": desc}
    if precursor:
        d["uniprot_precursor"], d["uniprot_precursor_entry"] = precursor
    d.update(extra)
    return d


_INS_A = "GIVEQCCTSICSLYQLENYCN"
_INS_B = "FVNQHLCGSHLVEALYLVCGERGFFYTPKT"

LIBRARY_PEPTIDES: Dict[str, Dict[str, Any]] = {
    "Angiotensin II": _pep("DRVYIHPF", 1046.2, "Octapeptide hormone (Ile5 form; identical in human and rat).", precursor=("P01015", "ANGT_RAT")),
    "Angiotensin I": _pep("DRVYIHPFHL", 1296.5, "Decapeptide precursor of angiotensin II.", precursor=("P01015", "ANGT_RAT")),
    "Angiotensin (1-7)": _pep("DRVYIHP", 899.0, "Heptapeptide fragment of angiotensin I/II."),
    "Bradykinin": _pep("RPPGFSPFR", 1060.2, "Nonapeptide kinin; two basic residues, two Pro."),
    "Substance P": _pep("RPKPQQFFGLM", 1347.6, "Undecapeptide neuropeptide, C-terminal amide.", am=True),
    "Leu-enkephalin": _pep("YGGFL", 555.6, "Pentapeptide opioid."),
    "Met-enkephalin": _pep("YGGFM", 573.7, "Pentapeptide opioid."),
    "Oxytocin": _pep("CYIQNCPLG", 1007.2, "Cyclic nonapeptide (Cys1-Cys6 disulfide), C-terminal amide.",
                     ss=1, am=True, precursor=("P01175", "NEU1_BOVIN")),
    "Arg8-vasopressin": _pep("CYFQNCPRG", 1084.2, "Cyclic nonapeptide (Cys1-Cys6 disulfide), C-terminal amide.",
                             ss=1, am=True),
    "alpha-MSH": _pep("SYSMEHFRWGKPV", 1664.9, "Tridecapeptide, N-acetyl and C-terminal amide.", ac=True, am=True),
    "Glu1-Fibrinopeptide B": _pep("EGVNDNEEGFFSAR", 1570.6, "Acidic tetradecapeptide (common MS standard)."),
    "Fibrinopeptide A (human)": _pep("ADSGEGDFLAEGGGVR", 1536.6, "Acidic 16-mer."),
    "Magainin 2": _pep("GIGKFLHSAKKFGKAFVGEIMNS", 2466.9, "Cationic amphipathic antimicrobial peptide (23 aa)."),
    "Melittin": _pep("GIGAVLKVLTTGLPALISWIKRKRQQ", 2846.5, "Bee-venom peptide, amphipathic, strongly basic, C-terminal "
                     "amide; sticky on columns.", am=True, precursor=("P01501", "MEL_APIME")),
    "Glucagon": _pep("HSQGTFTSDYSKYLDSRRAQDFVQWLMNT", 3482.8, "29-residue hormone; prone to aggregation at low pH "
                     "and high concentration.", precursor=("P01275", "GLUC_HUMAN")),
    "GLP-1 (7-36) amide": _pep("HAEGTFTSDVSSYLEGQAAKEFIAWLVKGR", 3297.6, "Incretin hormone, C-terminal amide.",
                               am=True, precursor=("P01275", "GLUC_HUMAN")),
    "Exendin-4": _pep("HGEGTFTSDLSKQMEEEAVRLFIEWLKNGGPSSGAPPPS", 4186.6, "39-residue GLP-1 receptor agonist, "
                      "C-terminal amide.", am=True),
    "Insulin A chain (reduced)": _pep(_INS_A, 2383.7, "Human insulin A chain with free thiols (4 Cys).",
                                      precursor=("P01308", "INS_HUMAN")),
    "Insulin B chain (reduced)": _pep(_INS_B, 3429.9, "Human insulin B chain with free thiols (2 Cys).",
                                      precursor=("P01308", "INS_HUMAN")),
    "PTH (1-34)": _pep("SVSEIQLMHNLGKHLNSMERVEWLRKKLQDVHNF", 4117.8, "N-terminal fragment of parathyroid hormone.",
                       precursor=("P01270", "PTHY_HUMAN")),
    "Amyloid beta (1-40)": _pep("DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVV", 4329.9, "Aggregation-prone; "
                                "retention and recovery are often poor without heating or high pH.",
                                caveat="Aggregation-prone peptide: real retention depends strongly on sample history."),
    "Amyloid beta (1-42)": _pep("DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIA", 4514.1, "More aggregation-prone "
                                "than Abeta(1-40).",
                                caveat="Aggregation-prone peptide: real retention depends strongly on sample history."),
    "LL-37": _pep("LLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES", 4493.3, "Cationic human cathelicidin peptide (37 aa); "
                  "helical, many basic residues."),
}

_P = {
    "RNASE_A": ("KETAAAKFERQHMDSSTSAASSSNYCNQMMKSRNLTKDRCKPVNTFVHESLADVQAVCSQ"
                "KNVACKNGQTNCYQSYSTMSITDCRETGSSKYPNCAYKTTQANKHIIVACEGNPYVPVHF"
                "DASV"),
    "LYSOZYME": ("KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINS"
                 "RWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDV"
                 "QAWIRGCRL"),
    "MB_SPERM_WHALE": ("VLSEGEWQLVLHVWAKVEADVAGHGQDILIRLFKSHPETLEKFDRFKHLKTEAEMKASED"
                       "LKKHGVTVLTALGAILKKKGHHEAELKPLAQSHATKHKIPIKYLEFISEAIIHVLHSRHP"
                       "GDFGADAQGAMNKALELFRKDIAAKYKELGYQG"),
    "MB_HORSE": ("GLSDGEWQQVLNVWGKVEADIAGHGQEVLIRLFTGHPETLEKFDKFKHLKTEAEMKASED"
                 "LKKHGTVVLTALGGILKKKGHHEAELKPLAQSHATKHKIPIKYLEFISDAIIHVLHSKHP"
                 "GDFGADAQGAMTKALELFRNDIAAKYKELGFQG"),
    "CYTC_HORSE": ("GDVEKGKKIFVQKCAQCHTVEKGGKHKTGPNLHGLFGRKTGQAPGFTYTDANKNKGITWK"
                   "EETLMEYLENPKKYIPGTKMIFAGIKKKTEREDLIAYLKKATNE"),
    "UBIQUITIN": "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
    "ALPHA_LA": ("EQLTKCEVFRELKDLKGYGGVSLPEWVCTTFHTSGYDTQAIVQNNDSTEYGLFQINNKIW"
                 "CKDDQNPHSSNICNISCDKFLDDDLTDDIMCVKKILDKVGINYWLAHKALCSEKLDQWLC"
                 "EKL"),
    "TRX": ("SDKIIHLTDDSFDTDVLKADGAILVDFWAEWCGPCKMIAPILDEIADEYQGKLTVAKLNI"
            "DQNPGTAPKYGIRGIPTLLLFKNGEVAATKVGALSKGQLKEFLDANLA"),
    "BPTI": "RPDFCLEPPYTGPCKARIIRYFYNAKAGLCQTFVYGGCRAKRNNFKSAEDCMRTCGGA",
    "CA2": ("SHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILN"
            "NGHAFNVEFDDSQDKAVLKGGPLDGTYRLIQFHFHWGSLDGQGSEHTVDKKKYAAELHLV"
            "HWNTKYGDFGKAVQQPDGLAVLGIFLKVGSAKPGLQKVVDVLDSIKTKGKSADFTNFDPR"
            "GLLPESLDYWTYPGSLTTPPLLECVTWIVLKEPISVSSEQVLKFRKLNFNGEGEPEELMV"
            "DNWRPAQPLKNRQIKASFK"),
    "GFP": ("MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTL"
            "VTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLV"
            "NRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLAD"
            "HYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK"),
    "BSA": ("DTHKSEIAHRFKDLGEEHFKGLVLIAFSQYLQQCPFDEHVKLVNELTEFAKTCVADESHA"
            "GCEKSLHTLFGDELCKVASLRETYGDMADCCEKQEPERNECFLSHKDDSPDLPKLKPDPN"
            "TLCDEFKADEKKFWGKYLYEIARRHPYFYAPELLYYANKYNGVFQECCQAEDKGACLLPK"
            "IETMREKVLASSARQRLRCASIQKFGERALKAWSVARLSQKFPKAEFVEVTKLVTDLTKV"
            "HKECCHGDLLECADDRADLAKYICDNQDTISSKLKECCDKPLLEKSHCIAEVEKDAIPEN"
            "LPPLTADFAEDKDVCKNYQEAKDAFLGSFLYEYSRRHPEYAVSVLLRLAKEYEATLEECC"
            "AKDDPHACYSTVFDKLKHLVDEPQNLIKQNCDQFEKLGEYGFQNALIVRYTRKVPQVSTP"
            "TLVEVSRSLGKVGTRCCTKPESERMPCTEDYLSLILNRLCVLHEKTPVSEKVTKCCTESL"
            "VNRRPCFSALTPDETYVPKAFDEKLFTFHADICTLPDTEKQIKKQTALVELLKHKPKATE"
            "EQLKTVMENFVAFVDKCCAADDKEACFAVEGPKLVVSTQTALA"),
}

_CORPUS = "local Swiss-Prot corpus (data/ss_10k_corpus.npz), exact substring of the precursor"


def _prot(seq, acc, organism, mw, mw_note, desc, *, ss=0, cof=0.0, ac=False, check, **extra):
    d = {"sequence": seq, "uniprot": acc, "organism": organism, "n_disulfide": ss, "cofactor_mass": cof,
         "nterm_acetyl": ac, "mw_literature": mw, "mw_literature_note": mw_note, "description": desc,
         "sequence_check": check}
    d.update(extra)
    return d


LIBRARY_PROTEINS: Dict[str, Dict[str, Any]] = {
    "Ubiquitin": _prot(_P["UBIQUITIN"], "P0CG48", "Homo sapiens", 8564.8, "commonly quoted average mass",
                       "76-residue compact protein; no Cys.",
                       check="exact 76-aa substring of RL40/RS27A precursors in the local corpus (P63048, P79781)"),
    "Insulin (human)": _prot(_INS_A + "/" + _INS_B, "P01308", "Homo sapiens", 5807.6, "commonly quoted average mass",
                             "Two chains (A 21 aa, B 30 aa), three disulfides (A6-A11, A7-B7, A20-B19); the compact, "
                             "cross-linked fold is ignored, so the predicted retention is probably too high.", ss=3,
                             check=_CORPUS + " P01308 (each chain)"),
    "Ribonuclease A": _prot(_P["RNASE_A"], "P61823", "Bos taurus", 13682.0, "commonly quoted, disulfide-bonded",
                            "124 residues, 4 disulfides, many Lys/Arg.", ss=4, check=_CORPUS + " P61823"),
    "Cytochrome c (horse heart)": _prot(
        _P["CYTC_HORSE"], "P00004", "Equus caballus", 12360.0,
        "commonly quoted average mass of the holoprotein (N-acetyl, covalent heme c)",
        "104 residues, covalent heme c (stays attached in acidic RP-HPLC), N-terminal acetyl, no disulfide.",
        cof=616.49, ac=True,
        check="holo mass 12359.9 matches 12360; differs from bovine P62894 at 3 positions (S47T, G60K, G89T)",
        caveat=PROTEIN_CAVEAT + " The heme chromophore is not included in the UV response."),
    "Lysozyme (hen egg white)": _prot(_P["LYSOZYME"], "P00698", "Gallus gallus", 14313.0,
                                      "UniProt-style sequence mass; the disulfide-bonded protein is ~8 Da lighter",
                                      "129 residues, 4 disulfides, very basic (pI ~ 9.3).", ss=4,
                                      check=_CORPUS + " P00698; equals the classroom preset 'lysozyme_native'"),
    "alpha-Lactalbumin (bovine)": _prot(_P["ALPHA_LA"], "P00711", "Bos taurus", 14178.0,
                                        "commonly quoted, disulfide-bonded", "123 residues, 4 disulfides; "
                                        "binds Ca2+ (lost under acidic RP conditions).", ss=4,
                                        check=_CORPUS + " P00711"),
    "Thioredoxin (E. coli)": _prot(_P["TRX"], "P0AA25", "Escherichia coli", 11675.0,
                                   "UniProt mature-chain mass (reduced thiols); oxidised form ~2 Da lighter",
                                   "108 residues; active-site Cys32/Cys35.", ss=1, check=_CORPUS + " P0AA25"),
    "Aprotinin (BPTI)": _prot(_P["BPTI"], "P00974", "Bos taurus", 6511.4, "commonly quoted, disulfide-bonded",
                              "58 residues, 3 disulfides, very basic and compact.", ss=3, check=_CORPUS + " P00974"),
    "Myoglobin (horse heart, apo)": _prot(
        _P["MB_HORSE"], "P68082", "Equus caballus", 16951.5, "commonly quoted apo-protein average mass",
        "153 residues. Non-covalent heme b dissociates under acidic RP conditions, so the apo protein is modelled.",
        check="apo mass 16951.3 matches the quoted 16951.5; accession not verifiable offline",
        caveat=PROTEIN_CAVEAT + " Heme dissociates in TFA/ACN; apo-myoglobin and free heme elute separately."),
    "Myoglobin (sperm whale, apo)": _prot(
        _P["MB_SPERM_WHALE"], "P02185", "Physeter catodon", 17200.0, "commonly quoted ~17.2 kDa",
        "153 residues; modelled as apo protein (heme lost under acidic RP conditions).",
        check=_CORPUS + " P02185; equals the classroom preset 'myoglobin'",
        caveat=PROTEIN_CAVEAT + " Heme dissociates in TFA/ACN."),
    "Carbonic anhydrase II (human)": _prot(_P["CA2"], "P00918", "Homo sapiens", 29100.0,
                                           "commonly quoted ~29.1 kDa (sequence mass 29114)",
                                           "259 residues (Met removed); one free Cys, Zn2+ lost in acid.",
                                           check=_CORPUS + " P00918; equals the classroom preset 'carbonic_anhydrase'"),
    "GFP (Aequorea victoria)": _prot(_P["GFP"], "P42212", "Aequorea victoria", 26886.0,
                                     "UniProt-style sequence mass (chromophore maturation, ~ -20 Da, ignored)",
                                     "238 residues; denatures (loses fluorescence) in TFA/ACN.",
                                     check=_CORPUS + " P42212; equals the classroom preset 'gfp'"),
    "Bovine serum albumin": _prot(_P["BSA"], "P02769", "Bos taurus", 66430.0,
                                  "commonly quoted ~66.4 kDa (sequence mass 66432, 17 disulfides -34 Da)",
                                  "583 residues, 17 disulfides; heterogeneous and prone to carry-over.", ss=17,
                                  check=_CORPUS + " P02769; equals the classroom preset 'bsa'"),
}

#: Starter mixes.  EVERY mix lies entirely in LIBRARY_PEPTIDES or entirely in LIBRARY_PROTEINS (a sample-kind
#: selector that offers only mixes whose members all belong to the selected library would otherwise drop a
#: mixed one); ``STARTER_MIX_KINDS`` gives the kind of each mix and a test enforces the rule.
STARTER_MIXES: Dict[str, List[str]] = {
    "Peptide standards (angiotensin II, bradykinin, enkephalins, substance P ...)": [
        "Leu-enkephalin", "Met-enkephalin", "Bradykinin", "Angiotensin II", "Angiotensin I", "Substance P"],
    "Insulin chains + glucagon + GLP-1": [
        "Insulin A chain (reduced)", "Insulin B chain (reduced)", "Glucagon", "GLP-1 (7-36) amide"],
    "Basic peptides (ion-pairing demo: try TFA vs FA vs HFBA)": [
        "Angiotensin II", "Bradykinin", "Substance P", "Magainin 2", "Melittin", "LL-37"],
    "Hydrophobic / difficult peptides": ["Melittin", "Amyloid beta (1-40)", "Amyloid beta (1-42)", "Exendin-4",
                                         "PTH (1-34)"],
    "Protein test mix": ["Ribonuclease A", "Cytochrome c (horse heart)", "Lysozyme (hen egg white)",
                         "Myoglobin (horse heart, apo)", "Bovine serum albumin"],
    "Small protein mix": ["Aprotinin (BPTI)", "Ubiquitin", "Thioredoxin (E. coli)", "alpha-Lactalbumin (bovine)",
                          "Carbonic anhydrase II (human)"],
    "Intact insulin + small proteins": ["Insulin (human)", "Aprotinin (BPTI)", "Ubiquitin",
                                        "Cytochrome c (horse heart)", "Lysozyme (hen egg white)"],
}


def _mix_kind(names: Sequence[str]) -> str:
    in_pep = all(n in LIBRARY_PEPTIDES for n in names)
    in_prot = all(n in LIBRARY_PROTEINS for n in names)
    return "peptide" if in_pep else ("protein" if in_prot else "mixed")


#: kind of each starter mix: 'peptide' (all members in LIBRARY_PEPTIDES) or 'protein' (all in LIBRARY_PROTEINS).
STARTER_MIX_KINDS: Dict[str, str] = {k: _mix_kind(v) for k, v in STARTER_MIXES.items()}


def _resolve_library_name(name: str) -> Tuple[str, Dict[str, Dict[str, Any]]]:
    q = str(name).strip().lower()
    tables = ((LIBRARY_PEPTIDES, "peptide"), (LIBRARY_PROTEINS, "protein"))
    for tab, _ in tables:
        for k in tab:
            if k.lower() == q:
                return k, tab
    hits = [(k, tab) for tab, _ in tables for k in tab if q and q in k.lower()]
    if len(hits) == 1:
        return hits[0]
    known = sorted(list(LIBRARY_PEPTIDES) + list(LIBRARY_PROTEINS))
    if hits:
        raise KeyError(f"ambiguous library entry {name!r}; matches: {sorted(k for k, _ in hits)}")
    raise KeyError(f"unknown library entry {name!r}; known: {known}")


def library_compound(name: str) -> Compound:
    """Fresh Compound for a library peptide or protein.  ``name`` is matched case-insensitively, either
    exactly or as a unique substring (e.g. 'lysozyme'); ambiguous or unknown names raise KeyError."""
    key, tab = _resolve_library_name(name)
    d = tab[key]
    extra = {k: v for k, v in d.items() if k in ("description", "mw_literature", "uniprot", "uniprot_precursor",
                                                  "organism", "mw_literature_note", "sequence_check", "caveat")}
    extra["library"] = key
    if tab is LIBRARY_PEPTIDES:
        if "caveat" in extra:
            extra["caveat"] = extra["caveat"] + " " + ACCURACY_STATEMENT
        return peptide_compound("/".join(_split_chains(d["sequence"])), key, n_disulfide=d["n_disulfide"],
                                nterm_acetyl=d["nterm_acetyl"], cterm_amide=d["cterm_amide"], **extra)
    return protein_compound(d["sequence"], key, n_disulfide=d["n_disulfide"], cofactor_mass=d["cofactor_mass"],
                            nterm_acetyl=d["nterm_acetyl"], **extra)


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
@dataclass
class Calibration:
    """Result of :func:`calibrate`.  ``cal`` = (alpha, beta) for ``Conditions.cal``:
    phi_e,cal = alpha * phi_e,model + beta (organic fraction at elution in the reference gradient)."""
    alpha: float
    beta: float
    rmse_min: float
    n: int
    names: List[str]
    observed_min: List[float]
    predicted_min: List[float]
    residuals_min: List[float]
    phi_model: List[float]
    phi_calibrated: List[float]
    success: bool
    message: str
    warnings: List[str] = field(default_factory=list)

    @property
    def cal(self) -> Tuple[float, float]:
        return (self.alpha, self.beta)

    @property
    def rmse(self) -> float:
        return self.rmse_min


_ALPHA_BOUNDS = (0.25, 4.0)
_BETA_BOUNDS = (-0.5, 0.5)


def _std_key(c: Compound) -> tuple:
    i = _info(c)
    return (c.kind, i["seq"], tuple(i["chain_lengths"]), i["n_disulfide"], i["nterm_acetyl"], i["cterm_amide"],
            i["rc_offset_min"])


def calibrate(observed: Sequence[Tuple[Compound, float]], method: engine.Method, cond: Conditions,
              detect_nm: float = 214.0) -> Calibration:
    """Fit (alpha, beta) so that simulated retention times match measured ones.

    ``observed``: (Compound, measured t_R in min) pairs measured with ``method`` under the
    conditions ``cond`` (ligand, organic, additive, temperature should describe the same
    system).  The affine map acts on the model's predicted elution composition of the reference
    gradient; retention times are computed with the exact engine (``engine.retention_times``)
    including ``phases.condition_modifiers``.  Any ``cond.cal`` already set is ignored and replaced.
    The fitted map is applied to peptides AND proteins alike (an instrument/column offset is assumed to
    transfer); standards of either kind may be used.
    Needs >= 2 distinct standards spanning a range of predicted hydrophobicity (>= 1 % ACN).
    Raises ValueError for fewer than 2 standards, duplicates, non-finite or non-physical times.
    """
    from . import compounds as _compounds
    items = list(observed)
    if len(items) < 2:
        raise ValueError("calibration needs at least 2 standards (peptides/proteins with measured retention times)")
    comps: List[Compound] = []
    tr = []
    for it in items:
        try:
            c, t = it
        except (TypeError, ValueError):
            raise ValueError("each observation must be a (Compound, retention_time_min) pair") from None
        if not isinstance(c, Compound) or c.kind not in ("peptide", "protein"):
            raise ValueError("standards must be peptide or protein Compounds")
        t = float(t)
        if not np.isfinite(t):
            raise ValueError(f"non-finite retention time for {c.name!r}")
        if t <= method.t0_min:
            raise ValueError(f"retention time of {c.name!r} ({t:.3f} min) is not larger than the column "
                             f"void time ({method.t0_min:.3f} min)")
        comps.append(c)
        tr.append(t)
    keys = [_std_key(c) for c in comps]
    names = [c.name for c in comps]
    if len(set(keys)) != len(keys) or len(set(names)) != len(names):
        raise ValueError("duplicate standards (same name or identical sequence/modifications) - "
                         "each standard may appear only once")
    tr_obs = np.array(tr)
    phi_model = np.array([predicted_elution(c, cond.additive) for c in comps])
    if float(phi_model.max() - phi_model.min()) < 0.01:
        raise ValueError("degenerate standards: their predicted hydrophobicities differ by < 1 % ACN, so "
                         "slope and offset cannot be separated")

    def analytes(x):
        cc = dataclasses.replace(cond, cal=(float(x[0]), float(x[1])))
        return [_compounds.to_analyte(c, cc, detect_nm) for c in comps]

    def predicted(x):
        an = analytes(x)
        return engine.retention_times(method, [a.log_kw for a in an], [a.S for a in an])

    def resid(x):
        return predicted(x) - tr_obs

    starts = [np.array([1.0, 0.0])]
    try:
        phi_obs = np.asarray(method.phi_inlet(tr_obs - method.t0_min), dtype=float)
        A = np.vstack([phi_model, np.ones_like(phi_model)]).T
        sol = np.linalg.lstsq(A, phi_obs, rcond=None)[0]
        starts.append(np.array([float(np.clip(sol[0], 0.4, 3.0)), float(np.clip(sol[1], -0.3, 0.3))]))
    except Exception:    # pragma: no cover - the regression start is only a convenience
        pass
    best = None
    for x0 in starts:
        res = optimize.least_squares(resid, x0, bounds=([_ALPHA_BOUNDS[0], _BETA_BOUNDS[0]],
                                                        [_ALPHA_BOUNDS[1], _BETA_BOUNDS[1]]),
                                     x_scale=[0.5, 0.05], xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=400)
        if best is None or res.cost < best.cost:
            best = res
    alpha, beta = float(best.x[0]), float(best.x[1])
    pred = predicted(best.x)
    rmse = float(np.sqrt(np.mean((pred - tr_obs) ** 2)))
    warns: List[str] = []
    if abs(alpha - _ALPHA_BOUNDS[0]) < 1e-6 or abs(alpha - _ALPHA_BOUNDS[1]) < 1e-6 \
            or abs(beta - _BETA_BOUNDS[0]) < 1e-6 or abs(beta - _BETA_BOUNDS[1]) < 1e-6:
        warns.append("fit reached a parameter bound; check the standards, gradient and conditions")
    if len(comps) == 2:
        warns.append("2 standards determine alpha and beta exactly: the RMSE says nothing about model quality")
    if rmse > 0.5:
        warns.append(f"RMSE {rmse:.2f} min is large: the standards are not consistent with a single affine "
                     "correction of the model hydrophobicity")
    phi_cal = np.clip(alpha * phi_model + beta, PHI_CAL_MIN, PHI_CAL_MAX)
    return Calibration(alpha=alpha, beta=beta, rmse_min=rmse, n=len(comps), names=names,
                       observed_min=[float(x) for x in tr_obs], predicted_min=[float(x) for x in pred],
                       residuals_min=[float(x) for x in (pred - tr_obs)], phi_model=[float(x) for x in phi_model],
                       phi_calibrated=[float(x) for x in phi_cal], success=bool(best.success),
                       message=str(best.message), warnings=warns)
