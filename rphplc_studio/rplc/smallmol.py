"""
Small-molecule retention model for RP-HPLC: logP / pKa / mobile-phase pH -> LSS parameters,
plus a curated teaching library (contract section 2.3).

TEACHING-GRADE MODEL.  Everything here is an empirical, logP-based approximation.  It is meant
to reproduce *trends* (homologous series, the effect of mobile-phase pH on acids and bases,
order of magnitude of k), not to predict the retention time of a real compound on a real
column.  Accuracy against measured data has NOT been benchmarked (no data set was available
offline); expect individual k values to be off by a factor of 2-5, and more for polar,
strongly hydrogen-bonding or ionised compounds.  Constants below are labelled with how they
were chosen.

Model (reference system = fully porous C18, acetonitrile/water, 25 degC; the additive of
``cond`` only enters through the aqueous eluent pH and its ion-pairing strength)
--------------------------------------------------------------------------------
Retention follows the linear-solvent-strength (LSS) model used by ``engine``:

    log10 k = log_kw - S * phi            (phi = organic volume fraction, 0..1)

1. Ionisation.  A solute may have one acidic group (``pKa_acid``) and one basic group
   (``pKa_base``, pKa of the conjugate acid).  With independent sites the species fractions
   at aqueous-eluent pH are

       f_acid_neutral = 1/(1+10^(pH-pKa_acid)),   f_base_neutral = 1/(1+10^(pKa_base-pH))
       neutral  N = f_acid_neutral * f_base_neutral
       anion    A = (1-f_acid_neutral) * f_base_neutral
       cation   C = f_acid_neutral * (1-f_base_neutral)
       doubly ionised (zwitterion-like) Z = (1-f_acid_neutral)*(1-f_base_neutral)

   Every charged species is assumed to partition 10^-d times less than the neutral one
   (d = "ion drop"; Z uses the larger of the two drops).  Hence

       D/P = N + A 10^-d_A + C 10^-d_C + Z 10^-max(d_A, d_C),     logD = logP + log10(D/P)

   :func:`logD` uses the octanol-type assumption d = 3.5 (ionised species ~3-4 log units
   below the neutral form; documented assumption, not a measured value for any compound).

2. Chromatographic effective logD (``ref_params`` / ``ph_scan``).  The same expression is used
   but with smaller drops: ``ION_LOGP_DROP_CHROM`` = 2.5 for anions, ``ION_LOGP_DROP_CHROM_CATION``
   = 2.0 for cations, and for cations a further bonus of ``ION_PAIR_LOG_PER_UNIT`` = 0.2 log units
   per unit of the additive's ``ion_pair_strength`` (phases.ADDITIVES, 0..3; missing -> 0).
   Reasoning: the 3-4 unit octanol drop would give a fully ionised acid (e.g. ibuprofen) a
   2.3 log-unit (~200-fold) lower k than its neutral form at 50 % ACN; the bench experience that
   ionised carboxylic acids elute close to t0 while the neutral forms are well retained is
   better reproduced with 2.5 (1.6 log units at 50 % ACN for ibuprofen).  Protonated amines on
   C18 are in practice retained better than carboxylates (alkyl-shielded charge, silanol and
   ion-pairing contributions; ion pairing with TFA/HFBA is known qualitatively to raise the
   retention of protonated bases), hence the smaller cation drop and the ion-pair bonus.  All of
   these numbers are TUNED FOR PLAUSIBILITY, not fitted to data; ``meta['ion_logP_drop']``
   overrides both drops for one compound.

3. LSS parameters:

       log_kw = A_LOGKW * logD_eff + B_LOGKW                   A_LOGKW = 0.85, B_LOGKW = 0.0
       S      = 0.25 * sqrt(MW) + S_HYD * max(logD_eff, 0)     S_HYD   = 0.55

   * a = 0.85, b = 0 is the supplied starting point from alkylbenzene data (not re-derived).
     b = 0 is also the root of the polar-solute failures listed under "Known limitations": a
     solute with logD_eff <= 0 can never reach log_kw > 0, i.e. k > 1 is impossible even in
     pure water.  A positive b was NOT introduced, because no measured retention data are
     available offline to fix b and S_HYD together (a larger b needs a larger S_HYD to keep toluene
     at k ~ 2: b = 0.5 would need S_HYD ~ 0.9 and give S ~ 8 for progesterone instead of ~6.5);
     changing them blindly would only trade one unquantified error for another.  The consequences are therefore disclosed and flagged
     (``model_warnings``, ``model_warning`` library keys) rather than tuned away.
   * S: Snyder's rule S ~ 0.25 sqrt(M) (typical 3-5 for M = 150-300) is used as the base.
     CHECK: with a = 0.85, b = 0 and the pure Snyder S, toluene (library logP 2.67 = series-
     regularised, experimental 2.73; M 92.1) gets log_kw = 2.27, S = 2.40, i.e. k = 12 at 50 % ACN
     and k = 1 only at ~95 % ACN (unrealistic: toluene is only just retained at ~55-65 % ACN on
     C18).  The Snyder rule under-estimates S for small hydrophobic solutes.  The additive term
     0.55*logD gives S = 3.87 for toluene (k = 2.2 at 50 % ACN, k = 1 at ~59 % ACN; benzene k = 1.3
     at 50 % ACN).  The 0.55 was chosen so that the model reproduces the *typical* textbook behaviour of
     alkylbenzenes on C18/ACN (benzene k of order 1-1.5, methylene selectivity alpha(CH2) of order 1.6-1.7 at
     50 % ACN, recalled and NOT verified against data offline); it is NOT a literature constant.  (An earlier
     value of 0.40 followed an over-high toluene target k of 3-5 and gave alpha(CH2) ~ 1.9, too high.)
   * Methylene selectivity.  With the library logP values the homologous ladders give alpha(CH2) ~ 1.7
     (alkylbenzenes, 1.66-1.73) to ~ 1.8 (alkylphenones, 1.75-1.91) at 50 % ACN, falling with rising
     organic content (LSS: d log alpha / d phi = -dS), and every ladder has a log k step per CH2 that is
     nearly constant (see "Homologous series" below; checked in tests).  Textbook values for C18/ACN are
     of the order of 1.5-1.7 at 50 % ACN (recalled, not verified here), so the model may over-space
     homologues slightly.  The alkylphenone ladder is a little less regular than the alkylbenzene ladder because
     its logP values are experimental and uneven.
   * Override per compound: ``meta['log_kw_ref']`` and ``meta['S_ref']``.
   * Void marker (``meta['void_marker']``): log_kw = -4, S = 1 -> k ~ 1e-4, elutes at t0.

Homologous series (why the alkylbenzene logP values are regularised)
--------------------------------------------------------------------
Retention of a homologous series on C18 is, to a good approximation, linear in carbon number
(log k = A + B n, the Martin-type rule): the CH2 increment is nearly constant.  Experimental
octanol/water logP does not follow this as cleanly: the recalled alkylbenzene values 2.13, 2.73,
3.15, 3.69, 4.38 (benzene .. butylbenzene) give steps of 0.60, 0.42, 0.54, 0.69 per CH2.  Because
the model passes logP straight into log k, these steps used to appear as an irregular, non-monotonic
CH2 spacing (alpha(CH2) at 50 % ACN of 1.78, 1.42, 1.69, 2.08; retention-time gaps of 1.9, 0.9, 1.1,
1.2 min in a 5-95 %B / 20 min gradient), i.e. an artefact of the logP table, not chromatography.  The
root cause is fixed in the data, not by a retention-side patch: the library stores for the five
alkylbenzenes the least-squares straight line through the recalled values (``ALKYLBENZENE_LOGP``,
slope ``ALKYLBENZENE_LOGP_PER_CH2`` = 0.55 per CH2, largest deviation from the recalled values
0.07 logP, i.e. at most ~ 0.06 in log k), tagged ``logP_source`` "series-regularised" with the
recalled number kept in ``logP_experimental``.  The slope agrees with the +0.54 per CH2 used for the
estimated alkylphenones.  The retention-time gaps in the same gradient are now 1.7, 1.3, 1.1, 0.9 min
(shrinking along the series, as expected from gradient compression), with alpha(CH2) 1.66-1.73 at
50 % ACN.  The alkylphenone and paraben ladders are used as recalled: their recalled logP steps vary far
less (0.54-0.61 and 0.51-0.57 per CH2; log k steps constant to ~ 0.04-0.05 between 30 and 65 % ACN),
which is checked in the tests together with the rule that a ladder whose recalled logP steps vary by
more than 0.15 must be flagged series-regularised.  The regularisation is a modelling choice for
teaching: if you need the non-additive experimental logP of an individual alkylbenzene, give it as a
user compound (``small_molecule_compound``) with the logP of your choice.

Known limitations (user-facing)
-------------------------------
* Polar compounds are the weakest part of the model.  logP is an octanol/water scale; C18
  retention also depends on hydrogen-bond acidity/basicity, dipolarity and silanol interactions,
  which a single logP cannot capture.  Consequences visible in this model (reference system,
  pH 2; the real behaviour is described from general chromatographic experience and was NOT
  measured or benchmarked here):

  - Elution ORDER of the headline polar pairs is reversed relative to what is usually seen on C18:
    the model puts theophylline AFTER caffeine (log_kw -0.02 vs -0.06, S 3.36 vs 3.48) and
    paracetamol AFTER caffeine (log_kw 0.39) at every composition, simply because their octanol logP
    is higher (-0.02 / 0.46 vs -0.07).  On typical C18 columns theophylline and paracetamol are
    usually eluted BEFORE caffeine.
  - Caffeine and theophylline have log_kw < 0 (k = 0.87 and 0.96 in pure water), i.e. they
    are predicted to be unretained (k < 1) at every mobile-phase composition and elute close to t0,
    whereas they are normally retained appreciably in highly aqueous eluents.
  - Large polar solutes are strongly under-retained at moderate organic content: S grows as
    sqrt(MW) irrespective of polarity, so hydrocortisone (MW 362, logP 1.61) has S = 5.65 with
    log_kw = 1.37 and k = 0.25 at 35 % ACN and 0.035 at 50 % ACN (k = 1 at 24 % ACN), while
    testosterone has k = 5.0 and 0.61 at the same compositions; the model separates the two by
    ~ 1.2 log units (a factor ~ 17) at 50 % ACN, which is probably much more than seen on real
    columns (not quantified here).  In the isocratic 50 % ACN "Drug-like mix" four of the eight
    members (void marker, paracetamol, caffeine, hydrocortisone) have k <= 0.06, i.e. elute
    within ~ 6 % of t0.
  - Polar bases at pH 2 (the protonated form pays the ion drop; metoprolol: k ~ 1 at 5 % ACN
    and < 0.1 at 50 %; lidocaine is flagged as well) are likewise probably under-retained.
  - Alkyl aryl ketones are probably also under-predicted relative to alkylbenzenes.

  These cases are flagged: ``model_warnings(compound, cond)`` returns the applicable domain-of-
  validity flags for ANY compound (library or user-defined), ``explain_retention`` repeats them,
  and the affected library entries carry a ``model_warning`` text (also in ``MIX_DESCRIPTIONS``).
  Strongly ionised ANIONS are deliberately not flagged: their weak retention in neutral/basic
  eluents is the intended pH lesson.  The flags are heuristics, not an applicability domain
  validated against data.  Use the ``meta`` overrides if you have measured values.
* pH is the pH of the AQUEOUS eluent (phases.ADDITIVES[...]['ph']; default 2.0 with a note if
  the key is unknown).  Apparent pKa values shift in acetonitrile/water relative to water
  (carboxylic and phenolic acids typically move UP, by of the order of 1 unit at ~50 % ACN;
  protonated amines change much less) and the real pH of the mixed mobile phase differs from
  that of the buffer.  None of this is modelled; the pKa is used as the aqueous value.  The
  ionisation state is evaluated once from the aqueous pH, i.e. it does not change along a gradient.
* One acidic and one basic site per compound; polyprotic compounds are not supported.
* Weakly basic/acidic compounds whose ionisation costs little lipophilicity (delocalised
  charge, e.g. caffeine, diazepam) are given no pKa (treated as neutral) because the single
  ion-drop parameter would overstate their pH dependence.
* Silanol effects, peak tailing of bases, ion-pair retention of anions, secondary equilibria and
  temperature / organic-modifier effects (handled by phases.condition_modifiers) are not modelled.

Library provenance and confidence (LIBRARY_SMALL)
-------------------------------------------------
* logP values are the commonly tabulated experimental octanol/water values of the NEUTRAL
  species (Hansch-Leo-type compilations).  They were recalled by the module author, could not
  be re-checked against primary sources offline, and are therefore tagged:
    "high"   = widely tabulated, believed accurate to about +/-0.1;
    "medium" = tabulated but compilations differ by up to ~0.3;
    "approx" = uncertain (>= 0.3) or estimated (the three highest alkylphenones are estimated
               by +0.54 per CH2 from valerophenone and are tagged ``logP_source = "estimated"``).
  The five alkylbenzenes are the exception: their ``logP`` is the series-regularised value
  (``logP_source`` starts with "series-regularised", confidence "medium", recalled value in
  ``logP_experimental``; see "Homologous series").  ``logP_experimental`` is None for every entry
  whose ``logP`` is the recalled/estimated value itself.
  Cross-check (tests/test_smallmol.py): every logP is compared with RDKit's Crippen logP in a
  test-time report; no entry deviates by more than 1.5 units.
* ``model_warning`` (str or None) is a user-facing caution where the logP-only model is known to
  behave badly for that compound (Caffeine, Theophylline, Paracetamol, Hydrocortisone, Metoprolol);
  see "Known limitations".  It is copied into ``Compound.meta`` by ``library_compound``.
* pKa values are the aqueous literature values commonly quoted (confidence tagged likewise).
* MW is the RDKit average molecular weight of the recorded SMILES (tested within 0.05 Da).
  SMILES carry stereochemistry only where the drug is a single enantiomer or a defined natural
  stereo-isomer (naproxen, steroids); racemates are written flat.
* UV absorptivities (``uv`` dict at 214, 254, 280 nm, M^-1 cm^-1) are ILLUSTRATIVE: rounded
  values from memory of typical spectra, solvent/pH dependent, +/-50 % or worse.  They are for
  relative peak heights only.  Note the deliberate deviation from "8000-15000 at 254 nm for
  single-ring aromatics": benzene/alkylbenzenes absorb only weakly at 254 nm (the forbidden
  B-band, epsilon ~ 200) and strongly near 205-214 nm, which is real teaching content.
  The ionisation dependence of spectra (phenols, anilines) is ignored.

All functions are deterministic and use only numpy/scipy.  No network access.
"""

from __future__ import annotations

import copy
import difflib
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import expit

from . import phases
from .compounds import Compound

__all__ = [
    "A_LOGKW", "B_LOGKW", "S_SNYDER_COEF", "S_HYD", "ION_LOGP_DROP", "ION_LOGP_DROP_CHROM",
    "ION_LOGP_DROP_CHROM_CATION",
    "ION_PAIR_LOG_PER_UNIT", "VOID_LOG_KW", "VOID_S", "DEFAULT_ELUENT_PH", "DEFAULT_EPS_254",
    "logD", "ionisation_fractions", "effective_logD", "eluent_pH", "small_molecule_compound",
    "ref_params", "epsilon_at", "ph_scan", "explain_retention", "k_ref", "model_warnings",
    "POLAR_LOGD_LIMIT", "LARGE_POLAR_MW", "LARGE_POLAR_LOGD_LIMIT",
    "ALKYLBENZENE_LOGP_EXPERIMENTAL", "ALKYLBENZENE_LOGP", "ALKYLBENZENE_LOGP_PER_CH2",
    "LIBRARY_SMALL", "MIXES", "MIX_DESCRIPTIONS", "LIBRARY_CATEGORIES",
    "library_compound", "library_names",
]

LN10 = math.log(10.0)

# --------------------------------------------------------------------------- #
# Model constants (see module docstring for how each one was chosen)
# --------------------------------------------------------------------------- #
A_LOGKW = 0.85                 # slope of log_kw vs logD_eff (supplied alkylbenzene starting point)
B_LOGKW = 0.0                  # intercept (supplied starting point)
S_SNYDER_COEF = 0.25           # Snyder rule: S ~ 0.25 * sqrt(MW)
S_HYD = 0.55                   # additive S increment per logD unit (tuned: benzene k ~ 1.3, toluene k ~ 2.2, alpha(CH2) ~ 1.7 at 50 % ACN)
ION_LOGP_DROP = 3.5            # octanol-type drop for logD(): ionised ~3-4 log below neutral (assumption)
ION_LOGP_DROP_CHROM = 2.5      # anion drop used for retention (tuned for plausibility, see docstring)
ION_LOGP_DROP_CHROM_CATION = 2.0   # cation drop used for retention (tuned for plausibility)
ION_PAIR_LOG_PER_UNIT = 0.2    # cation retention bonus per unit additive ion_pair_strength (heuristic)
VOID_LOG_KW = -4.0
VOID_S = 1.0
DEFAULT_ELUENT_PH = 2.0        # used when the additive/pH is unknown (0.1 % TFA-like)
DEFAULT_EPS_254 = 10000.0      # generic fallback when no absorptivity is known (illustrative)
_UV_FALLOFF_NM_PER_DECADE = 30.0   # generic long-wavelength decay beyond the last tabulated point
DEFAULT_PH_GRID = np.round(np.arange(1.5, 11.0001, 0.1), 3)

# Domain-of-validity flags of the logP-only model (heuristic thresholds, NOT validated against data;
# they mark where the model is known to be unreliable, see "Known limitations" in the module docstring).
POLAR_LOGD_LIMIT = 1.0         # effective logD below this: polar solute, elution ORDER unreliable
LARGE_POLAR_MW = 300.0         # Da; with logD_eff below LARGE_POLAR_LOGD_LIMIT: S = 0.25 sqrt(MW) too large
LARGE_POLAR_LOGD_LIMIT = 2.5


def _fit_line_through_integers(values: Sequence[float]) -> Tuple[float, float]:
    """Least-squares straight line y = a + b*n through ``values`` taken at n = 0, 1, 2, ...  -> (a, b)."""
    y = np.asarray(values, dtype=float)
    n = np.arange(y.size, dtype=float)
    dn = n - n.mean()
    b = float(np.sum(dn * (y - y.mean())) / np.sum(dn * dn))
    return float(y.mean() - b * n.mean()), b


# Recalled experimental octanol/water logP of benzene, toluene, ethylbenzene, propylbenzene,
# butylbenzene (n = 0..4 CH2/CH3 units on the ring).  Their steps (0.60, 0.42, 0.54, 0.69 per CH2) are
# irregular; the library uses the least-squares line through them instead (module docstring,
# "Homologous series").
ALKYLBENZENE_LOGP_EXPERIMENTAL: Tuple[float, ...] = (2.13, 2.73, 3.15, 3.69, 4.38)
_AB_INTERCEPT, ALKYLBENZENE_LOGP_PER_CH2 = _fit_line_through_integers(ALKYLBENZENE_LOGP_EXPERIMENTAL)
ALKYLBENZENE_LOGP: Tuple[float, ...] = tuple(
    round(_AB_INTERCEPT + ALKYLBENZENE_LOGP_PER_CH2 * i, 2) for i in range(len(ALKYLBENZENE_LOGP_EXPERIMENTAL)))
_AB_MAX_DEV = max(abs(a - b) for a, b in zip(ALKYLBENZENE_LOGP, ALKYLBENZENE_LOGP_EXPERIMENTAL))


# --------------------------------------------------------------------------- #
# Ionisation and logD
# --------------------------------------------------------------------------- #
def _frac_acid(pKa_acid: Optional[float], pH) -> Tuple[np.ndarray, np.ndarray]:
    """(fraction protonated/neutral, fraction deprotonated) of the acidic site."""
    pH = np.asarray(pH, dtype=float)
    if pKa_acid is None:
        return np.ones_like(pH), np.zeros_like(pH)
    x = LN10 * (pH - float(pKa_acid))
    return expit(-x), expit(x)


def _frac_base(pKa_base: Optional[float], pH) -> Tuple[np.ndarray, np.ndarray]:
    """(fraction neutral, fraction protonated) of the basic site (pKa of the conjugate acid)."""
    pH = np.asarray(pH, dtype=float)
    if pKa_base is None:
        return np.ones_like(pH), np.zeros_like(pH)
    x = LN10 * (float(pKa_base) - pH)
    return expit(-x), expit(x)


def _ionisation_arrays(pKa_acid: Optional[float], pKa_base: Optional[float], pH) -> Dict[str, np.ndarray]:
    fa_n, fa_i = _frac_acid(pKa_acid, pH)
    fb_n, fb_i = _frac_base(pKa_base, pH)
    neutral = fa_n * fb_n
    return {
        "neutral": neutral,
        "anion": fa_i * fb_n,
        "cation": fa_n * fb_i,
        "zwitterion": fa_i * fb_i,
        "ionised": 1.0 - neutral,
    }


def ionisation_fractions(pKa_acid: Optional[float], pKa_base: Optional[float], pH) -> Dict[str, Any]:
    """Species fractions at aqueous pH (independent-site Henderson-Hasselbalch).

    Returns dict ``neutral``, ``anion`` (acid deprotonated, base neutral), ``cation`` (base
    protonated, acid neutral), ``zwitterion`` (both groups ionised) and ``ionised`` (= 1 - neutral);
    floats for a scalar ``pH``, arrays (same shape as ``pH``) otherwise.  Fractions sum to 1.
    """
    out = _ionisation_arrays(pKa_acid, pKa_base, pH)
    if np.ndim(pH) == 0:
        return {k: float(v) for k, v in out.items()}
    return out


def _logD_core(logP, pKa_acid, pKa_base, pH, drop_anion: float, drop_cation: float):
    fr = _ionisation_arrays(pKa_acid, pKa_base, pH)
    d_both = max(drop_anion, drop_cation)
    rel = (fr["neutral"]
           + fr["anion"] * 10.0 ** (-drop_anion)
           + fr["cation"] * 10.0 ** (-drop_cation)
           + fr["zwitterion"] * 10.0 ** (-d_both))
    return np.asarray(logP, dtype=float) + np.log10(rel)


def _scalar_if_scalar(value, *inputs):
    if all(np.ndim(x) == 0 for x in inputs):
        return float(np.asarray(value))
    return np.asarray(value, dtype=float)


def logD(logP, pKa_acid, pKa_base, pH, *, ion_drop: float = ION_LOGP_DROP,
         cation_drop: Optional[float] = None):
    """Distribution coefficient logD(pH) = log10(D) of a solute with <= 1 acidic and <= 1 basic group.

    ``logP``       octanol/water logP of the neutral species
    ``pKa_acid``   aqueous pKa of the acidic group (None = no acid)
    ``pKa_base``   aqueous pKa of the conjugate acid of the basic group (None = no base)
    ``pH``         aqueous pH (scalar or array; a scalar returns a float, an array an ndarray)
    ``ion_drop``   log10 units by which every ionised species partitions below the neutral one
                   (documented assumption: 3-4; default 3.5)
    ``cation_drop`` optional separate drop for cations (default = ``ion_drop``)

    D = P_N f_N + sum_i P_N 10^-drop_i f_i  (see module docstring).  Limits: pH << pKa_acid or
    pH >> pKa_base -> logP; pH >> pKa_acid -> logP - ion_drop; at pH = pKa of a monoprotic
    acid/base logD = logP + log10((1 + 10^-drop)/2) ~ logP - 0.30.
    """
    d_c = ion_drop if cation_drop is None else cation_drop
    out = _logD_core(logP, pKa_acid, pKa_base, pH, float(ion_drop), float(d_c))
    return _scalar_if_scalar(out, pH, logP)


# --------------------------------------------------------------------------- #
# Mobile-phase pH from the additive
# --------------------------------------------------------------------------- #
def eluent_pH(cond: Any) -> Tuple[float, str]:
    """(pH of the AQUEOUS eluent for ``cond.additive``, note).

    Reads ``phases.ADDITIVES[cond.additive]['ph']``.  If the additive or its ``ph`` is missing or
    not a finite number, returns ``DEFAULT_ELUENT_PH`` (2.0) and a non-empty note; otherwise the
    note is ''.  The pH is that of the aqueous component; the apparent pH and pKa values in
    acetonitrile/water differ (not modelled).
    """
    key = getattr(cond, "additive", None)
    entry = getattr(phases, "ADDITIVES", {}).get(key) if key is not None else None
    if not isinstance(entry, dict):
        return DEFAULT_ELUENT_PH, (f"additive {key!r} not found in phases.ADDITIVES; "
                                   f"assumed aqueous pH {DEFAULT_ELUENT_PH:.1f}")
    try:
        pH = float(entry.get("ph"))
    except (TypeError, ValueError):
        pH = float("nan")
    if not math.isfinite(pH):
        return DEFAULT_ELUENT_PH, (f"no pH recorded for additive {key!r}; "
                                   f"assumed aqueous pH {DEFAULT_ELUENT_PH:.1f}")
    return pH, ""


def _ion_pair_strength(cond: Any) -> float:
    key = getattr(cond, "additive", None)
    entry = getattr(phases, "ADDITIVES", {}).get(key) if key is not None else None
    if not isinstance(entry, dict):
        return 0.0
    try:
        v = float(entry.get("ion_pair_strength", 0.0))
    except (TypeError, ValueError):
        return 0.0
    return min(max(v, 0.0), 3.0) if math.isfinite(v) else 0.0


# --------------------------------------------------------------------------- #
# Compound construction
# --------------------------------------------------------------------------- #
def _opt_float(name: str, v) -> Optional[float]:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number or None, got {v!r}") from None
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return f


def small_molecule_compound(name: str, *, logP: float, mw: float,
                            pKa_acid: Optional[float] = None, pKa_base: Optional[float] = None,
                            epsilon_254: Optional[float] = None, amount_nmol: float = 1.0,
                            void_marker: bool = False, **meta) -> Compound:
    """Build a ``kind='small'`` :class:`Compound` from logP / pKa.

    ``logP`` octanol/water logP of the neutral form; ``mw`` average molecular weight (Da);
    ``pKa_acid`` / ``pKa_base`` aqueous pKa (base = pKa of the conjugate acid), ``None`` if absent;
    ``epsilon_254`` illustrative molar absorptivity at 254 nm (M^-1 cm^-1; ``None`` -> generic 10000,
    flagged illustrative); ``amount_nmol`` injected amount; ``void_marker`` True -> retention
    log_kw = -4 (elutes at t0).  Extra keyword arguments are stored in ``Compound.meta``
    (``tailing_s`` and ``color`` are passed to the Compound itself).  Recognised ``meta`` keys:
    ``uv`` ({nm: epsilon}), ``log_kw_ref``, ``S_ref``, ``ion_logP_drop`` (overrides, see docstring).
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string")
    mw = float(mw)
    if not (math.isfinite(mw) and mw > 0.0):
        raise ValueError(f"mw must be a positive number (Da), got {mw!r}")
    logP_f = _opt_float("logP", logP)
    if logP_f is None:
        raise ValueError("logP is required")
    amount = float(amount_nmol)
    if not (math.isfinite(amount) and amount >= 0.0):
        raise ValueError("amount_nmol must be >= 0")
    tailing_s = float(meta.pop("tailing_s", 0.0))
    color = meta.pop("color", None)
    eps = _opt_float("epsilon_254", epsilon_254)
    if eps is not None and eps <= 0.0:
        raise ValueError("epsilon_254 must be > 0 or None")
    info = dict(meta)
    info.update({
        "logP": logP_f,
        "pKa_acid": _opt_float("pKa_acid", pKa_acid),
        "pKa_base": _opt_float("pKa_base", pKa_base),
        "epsilon_254": eps,
        "void_marker": bool(void_marker),
    })
    return Compound(name=name, kind="small", mw=mw, amount_nmol=amount, tailing_s=tailing_s,
                    color=color, meta=info)


def _need_logP(c: Compound) -> float:
    if c.kind != "small":
        raise ValueError(f"smallmol applies to kind='small' compounds, got {c.kind!r}")
    if not (math.isfinite(float(c.mw)) and c.mw > 0.0):
        raise ValueError(f"{c.name}: mw must be positive")
    v = c.meta.get("logP")
    if v is None:
        raise ValueError(f"{c.name}: small-molecule compound needs meta['logP'] "
                         f"(use smallmol.small_molecule_compound)")
    return float(v)


# --------------------------------------------------------------------------- #
# Retention parameters
# --------------------------------------------------------------------------- #
def _chrom_drops(c: Compound, cond: Any) -> Tuple[float, float]:
    """(anion drop, cation drop) in log10 units for retention; ``meta['ion_logP_drop']`` sets both."""
    if "ion_logP_drop" in c.meta:
        d_an = d_cat = float(c.meta["ion_logP_drop"])
    else:
        d_an, d_cat = ION_LOGP_DROP_CHROM, ION_LOGP_DROP_CHROM_CATION
    bonus = ION_PAIR_LOG_PER_UNIT * _ion_pair_strength(cond)
    return d_an, max(d_cat - bonus, 0.0)


def _lss_from_logD(c: Compound, ld) -> Tuple[np.ndarray, np.ndarray]:
    """(log_kw, S) from an effective logD (array); applies void-marker and meta overrides."""
    ld = np.asarray(ld, dtype=float)
    if c.meta.get("void_marker"):
        log_kw, S = np.full_like(ld, VOID_LOG_KW), np.full_like(ld, VOID_S)
    else:
        log_kw = A_LOGKW * ld + B_LOGKW
        S = S_SNYDER_COEF * math.sqrt(float(c.mw)) + S_HYD * np.maximum(ld, 0.0)
    if "log_kw_ref" in c.meta:
        log_kw = np.full_like(ld, float(c.meta["log_kw_ref"]))
    if "S_ref" in c.meta:
        S = np.full_like(ld, float(c.meta["S_ref"]))
    return np.asarray(log_kw, dtype=float), np.asarray(S, dtype=float)


def _retention_arrays(c: Compound, cond: Any, pH) -> Dict[str, np.ndarray]:
    """log_kw, S, logD_eff and species fractions on the reference system for an array of pH."""
    logP = _need_logP(c)
    pH = np.asarray(pH, dtype=float)
    pKa_a, pKa_b = c.meta.get("pKa_acid"), c.meta.get("pKa_base")
    fr = _ionisation_arrays(pKa_a, pKa_b, pH)
    d_an, d_cat = _chrom_drops(c, cond)
    ld = _logD_core(logP, pKa_a, pKa_b, pH, d_an, d_cat)
    log_kw, S = _lss_from_logD(c, ld)
    return {"log_kw": log_kw, "S": S, "logD": np.asarray(ld, dtype=float), **fr}


def ref_params(c: Compound, cond: Any) -> Tuple[float, float]:
    """(log_kw_ref, S_ref) on the reference system (C18, ACN/water, 25 degC) for ``cond``'s additive.

        logD_eff = chromatographic logD at the aqueous pH of ``cond.additive``
        log_kw   = 0.85 * logD_eff + 0.0
        S        = 0.25 * sqrt(MW) + 0.55 * max(logD_eff, 0)

    The aqueous pH is read from ``phases.ADDITIVES[cond.additive]['ph']`` (default 2.0 if the key is
    unknown); apparent pKa shifts in acetonitrile/water are ignored.  A void marker returns
    (-4.0, 1.0).  ``meta['log_kw_ref']`` / ``meta['S_ref']`` override the model values.

    Accuracy: not benchmarked; k values typically uncertain by a factor of 2-5 (more for polar or
    ionised solutes); trends (order within a homologous series, direction and size of pH effects)
    are the intended output.
    """
    pH, _ = eluent_pH(cond)
    arr = _retention_arrays(c, cond, np.array(pH))
    return float(arr["log_kw"]), float(arr["S"])


def k_ref(c: Compound, cond: Any, pct_b: float = 50.0) -> float:
    """Retention factor on the reference system (C18/ACN, 25 degC) at ``pct_b`` % acetonitrile (v/v)."""
    lkw, S = ref_params(c, cond)
    return float(10.0 ** (lkw - S * pct_b / 100.0))


def ph_scan(c: Compound, cond: Any, pH_values: Optional[Sequence[float]] = None,
            pct_b: float = 50.0) -> Dict[str, Any]:
    """log k versus aqueous pH at a fixed acetonitrile fraction (the classic pH lesson).

    ``pH_values``  aqueous pH values (default 1.5..11 in steps of 0.1)
    ``pct_b``      % acetonitrile (v/v) held constant; phi = pct_b/100.  Reference system
                   (C18/ACN, 25 degC); ``cond`` is used only for the additive's ion-pairing
                   strength (held at the value of ``cond.additive`` over the whole scan, although
                   a real buffer changes with pH).  At ``eluent_pH(cond)`` the result equals
                   ``ref_params``.

    Returns a dict with arrays over pH: ``pH``, ``logk``, ``k``, ``logD`` (effective), ``log_kw``,
    ``S``, ``frac_neutral``, ``frac_anion``, ``frac_cation``, ``frac_zwitterion``, ``frac_ionised``;
    scalars ``pct_b``, ``pKa_acid``, ``pKa_base``, ``logk_neutral`` (fully neutral species at
    ``pct_b``), ``eluent_pH`` / ``eluent_pH_note`` (aqueous pH of ``cond.additive``, for marking it
    on the plot; note is non-empty if the default 2.0 was substituted), ``name``; and ``note``
    (assumptions, plain text).  See ``ref_params`` for accuracy.
    """
    pH = np.asarray(DEFAULT_PH_GRID if pH_values is None else pH_values, dtype=float).ravel()
    if pH.size == 0 or not np.all(np.isfinite(pH)):
        raise ValueError("pH_values must be a non-empty array of finite numbers")
    pct = float(pct_b)
    if not (0.0 <= pct <= 100.0):
        raise ValueError("pct_b must be within 0..100")
    phi = pct / 100.0
    arr = _retention_arrays(c, cond, pH)
    logk = arr["log_kw"] - arr["S"] * phi
    p_eluent, p_note = eluent_pH(cond)
    lkw_n, S_n = _lss_from_logD(c, np.array(_need_logP(c)))          # fully neutral species
    logk_neutral = float(lkw_n - S_n * phi)
    return {
        "name": c.name,
        "pH": pH,
        "pct_b": pct,
        "logk": logk,
        "k": 10.0 ** logk,
        "logD": arr["logD"],
        "log_kw": arr["log_kw"],
        "S": arr["S"],
        "frac_neutral": arr["neutral"],
        "frac_anion": arr["anion"],
        "frac_cation": arr["cation"],
        "frac_zwitterion": arr["zwitterion"],
        "frac_ionised": arr["ionised"],
        "pKa_acid": c.meta.get("pKa_acid"),
        "pKa_base": c.meta.get("pKa_base"),
        "logk_neutral": logk_neutral,
        "eluent_pH": p_eluent,
        "eluent_pH_note": p_note,
        "note": ("Model scan on C18/ACN at 25 degC, fixed %ACN. pH is the aqueous-eluent pH; apparent "
                 "pKa values shift in acetonitrile/water (acids typically upward), which is not modelled, "
                 "so the real transition is usually seen at a somewhat different pH. Teaching-grade, "
                 "not benchmarked."),
    }


def effective_logD(c: Compound, cond: Any, pH: Optional[float] = None) -> float:
    """Chromatographic effective logD used by ``ref_params`` (default: at the eluent pH of ``cond``)."""
    p = eluent_pH(cond)[0] if pH is None else float(pH)
    return float(_retention_arrays(c, cond, np.array(p))["logD"])


def model_warnings(c: Compound, cond: Any = None) -> List[Dict[str, str]]:
    """Domain-of-validity flags of the logP-only retention model for ``c`` under ``cond``.

    Works for any ``kind='small'`` compound (library or user-defined; ``ValueError`` for other kinds or a
    missing ``meta['logP']``).  Returns a list of
    ``dict(code, level, text)`` (``level`` is always ``'warn'``; empty list = no flag).  Flags for
    compounds that are mostly NEUTRAL (neutral fraction >= 0.5) at the aqueous eluent pH:

    ``unretained_in_water``      log_kw < 0: predicted k < 1 even in pure water, i.e. unretained at every
                                 composition (consequence of intercept b = 0, see module docstring).
    ``polar_order``              effective logD < ``POLAR_LOGD_LIMIT`` (1.0): octanol logP does not capture
                                 the hydrogen-bonding effects that govern polar solutes on C18, so the
                                 ELUTION ORDER among polar solutes can be wrong (the model puts
                                 theophylline and paracetamol after caffeine).
    ``large_polar_underretained`` MW > ``LARGE_POLAR_MW`` (300 Da) and effective logD <
                                 ``LARGE_POLAR_LOGD_LIMIT`` (2.5): S grows as sqrt(MW) whatever the
                                 polarity, so k at moderate organic content is probably strongly
                                 under-predicted (hydrocortisone).  Also raised for cations.

    and, for mostly PROTONATED bases (cation fraction >= 0.5):

    ``polar_cation``             effective logD < ``POLAR_LOGD_LIMIT``: the model charges the full
                                 (tuned) ion drop, which probably under-estimates the C18 retention of
                                 protonated amines (ion pairing, silanol interactions).

    No flags for mostly anionic / zwitterionic compounds (their low retention in neutral or basic
    eluents is the intended pH lesson), for the void marker, or when ``meta['log_kw_ref']`` is given
    (measured/user value replaces the model); ``large_polar_underretained`` is also skipped when
    ``meta['S_ref']`` is given.  The thresholds are heuristic and were NOT validated against measured
    data.  ``cond=None`` uses the default eluent pH.  The flags depend on the additive through the
    eluent pH and the ion-pairing bonus (a protonated polar base is flagged at pH 2 but not at pH 10).
    """
    _need_logP(c)                                   # kind / logP validation
    if c.meta.get("void_marker") or "log_kw_ref" in c.meta:
        return []
    pH, _ = eluent_pH(cond)
    arr = _retention_arrays(c, cond, np.array(pH))
    log_kw, S, ld = float(arr["log_kw"]), float(arr["S"]), float(arr["logD"])
    f_neutral, f_cation = float(arr["neutral"]), float(arr["cation"])
    f_anionic = float(arr["anion"]) + float(arr["zwitterion"])
    if f_anionic >= 0.5:
        return []
    out: List[Dict[str, str]] = []
    if f_neutral >= 0.5:
        if log_kw < 0.0:
            out.append({"code": "unretained_in_water", "level": "warn", "text": (
                f"The model predicts k < 1 even in pure water (log kw = {log_kw:.2f}), i.e. practically no "
                f"retention at any mobile-phase composition. Polar solutes are the weakest part of this "
                f"logP-only model; on real C18 columns they are usually retained more in highly aqueous "
                f"eluents (not quantified here). Enter measured log_kw_ref / S_ref if you have them.")})
        if ld < POLAR_LOGD_LIMIT:
            out.append({"code": "polar_order", "level": "warn", "text": (
                f"Polar solute (effective logD {ld:.2f} at aqueous pH {pH:.1f}): octanol logP does not "
                f"capture the hydrogen-bonding effects that govern its C18 retention, so its elution ORDER "
                f"relative to other polar compounds can be wrong (e.g. the model puts theophylline and "
                f"paracetamol after caffeine, whereas on typical C18 columns they are usually eluted "
                f"before it).")})
    elif f_cation >= 0.5 and ld < POLAR_LOGD_LIMIT:
        k5 = 10.0 ** (log_kw - S * 0.05)
        out.append({"code": "polar_cation", "level": "warn", "text": (
            f"Protonated base with low effective logD ({ld:.2f} at aqueous pH {pH:.1f}): the model charges "
            f"the full ion drop, which probably under-estimates the C18 retention of protonated amines "
            f"(ion pairing, silanol interactions; not quantified here). Model: log kw = {log_kw:.2f}, "
            f"k = {k5:.2g} at 5 % ACN.")})
    if c.mw > LARGE_POLAR_MW and ld < LARGE_POLAR_LOGD_LIMIT and "S_ref" not in c.meta:
        k50 = 10.0 ** (log_kw - S * 0.5)
        pct_k1 = 100.0 * log_kw / S if S > 0 else float("nan")
        out.append({"code": "large_polar_underretained", "level": "warn", "text": (
            f"Large polar solute (MW {c.mw:.0f}, effective logD {ld:.2f}): in the model S grows as "
            f"sqrt(MW) whatever the polarity (here S = {S:.1f}), so retention at moderate organic content "
            f"is probably strongly under-predicted (model: k = {k50:.2g} at 50 % ACN, k = 1 at "
            f"{pct_k1:.0f} % ACN; not quantified against measurements).")})
    return out


def explain_retention(c: Compound, cond: Any, pct_b: float = 50.0) -> Dict[str, Any]:
    """Plain-language breakdown for the UI: pH, ionisation, logD, LSS parameters and k.

    Returns dict(pH, pH_note, logP, pKa_acid, pKa_base, frac_neutral, frac_anion, frac_cation,
    logD_eff, log_kw, S, k_at_pct_b, pct_b_for_k1 (composition where k = 1, may be <0 or >100),
    warnings (list of str: the texts of ``model_warnings``), model_warning (library caution text or
    None), lines (list of short sentences, including one "Caution:" line per warning)).  Same accuracy
    caveats as ``ref_params``.
    """
    pH, note = eluent_pH(cond)
    arr = _retention_arrays(c, cond, np.array(pH))
    log_kw, S, ld = float(arr["log_kw"]), float(arr["S"]), float(arr["logD"])
    phi = pct_b / 100.0
    k = 10.0 ** (log_kw - S * phi)
    pct_k1 = 100.0 * log_kw / S if S > 0 else float("nan")
    fn, fa, fc = float(arr["neutral"]), float(arr["anion"]), float(arr["cation"])
    warn_texts = [w["text"] for w in model_warnings(c, cond)]
    lines: List[str] = []
    if c.meta.get("void_marker"):
        lines.append("Void marker: treated as unretained (k ~ 1e-4), elutes at the column dead time t0.")
    else:
        if c.meta.get("pKa_acid") is None and c.meta.get("pKa_base") is None:
            lines.append("No ionisable group recorded: retention does not depend on pH in this model.")
        else:
            lines.append(f"At aqueous pH {pH:.1f}: {100 * fn:.0f} % neutral, {100 * fa:.0f} % anionic, "
                         f"{100 * fc:.0f} % cationic.")
            if fn > 0.95:
                lines.append("Essentially neutral at this pH, so retention is close to that of the neutral form.")
            elif fn < 0.05:
                lines.append(f"Almost fully ionised (effective logD {ld:.2f} versus logP {float(c.meta['logP']):.2f}): "
                             f"ionised forms are retained far less than the neutral form on C18.")
            else:
                lines.append(f"Partly ionised (effective logD {ld:.2f} versus logP {float(c.meta['logP']):.2f}): "
                             f"retention is intermediate and very sensitive to pH near the pKa.")
        lines.append(f"Model LSS parameters: log kw = {log_kw:.2f}, S = {S:.2f} -> k = {k:.2f} at "
                     f"{pct_b:.0f} % ACN (teaching-grade estimate).")
    for w in warn_texts:
        lines.append("Caution: " + w)
    if note:
        lines.append("Note: " + note + ".")
    return {"pH": pH, "pH_note": note, "logP": c.meta.get("logP"), "pKa_acid": c.meta.get("pKa_acid"),
            "pKa_base": c.meta.get("pKa_base"), "frac_neutral": fn, "frac_anion": fa, "frac_cation": fc,
            "logD_eff": ld, "log_kw": log_kw, "S": S, "pct_b": pct_b, "k_at_pct_b": float(k),
            "pct_b_for_k1": float(pct_k1), "warnings": warn_texts,
            "model_warning": c.meta.get("model_warning"), "lines": lines}


# --------------------------------------------------------------------------- #
# UV response (illustrative)
# --------------------------------------------------------------------------- #
def _uv_nodes(c: Compound) -> List[Tuple[float, float]]:
    nodes: Dict[float, float] = {}
    uv = c.meta.get("uv")
    if isinstance(uv, dict):
        for k, v in uv.items():
            try:
                kf, vf = float(k), float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(kf) and math.isfinite(vf) and vf > 0.0:
                nodes[kf] = vf
    if not nodes:
        e254 = c.meta.get("epsilon_254")
        e = DEFAULT_EPS_254 if e254 is None else float(e254)
        # generic fallback: same response at 214, 254 and 280 nm
        nodes = {214.0: e, 254.0: e, 280.0: e}
    elif 254.0 not in nodes and c.meta.get("epsilon_254") is not None:
        nodes[254.0] = float(c.meta["epsilon_254"])
    return sorted(nodes.items())


def epsilon_at(c: Compound, detect_nm: float) -> float:
    """ILLUSTRATIVE molar absorptivity (M^-1 cm^-1) at ``detect_nm`` for relative peak heights.

    Uses ``meta['uv']`` ({nm: epsilon}; library entries give 214, 254 and 280 nm) with log-linear
    interpolation between points.  Below the shortest tabulated wavelength the value is held
    constant; above the longest it decays by one decade per 30 nm (generic, not compound
    specific).  Compounds without ``uv`` use ``meta['epsilon_254']`` (default 10000) at all of
    214-280 nm.  Real spectra depend on solvent and pH (ionisation shifts phenol/aniline spectra);
    values are rounded recollections and can be off by +/-50 % or more.
    """
    nodes = _uv_nodes(c)
    lam = float(detect_nm)
    for x, v in nodes:                                   # exact at tabulated wavelengths
        if abs(lam - x) < 1e-9:
            return float(v)
    if lam < nodes[0][0]:
        return float(nodes[0][1])
    if lam > nodes[-1][0]:
        return float(nodes[-1][1] * 10.0 ** (-(lam - nodes[-1][0]) / _UV_FALLOFF_NM_PER_DECADE))
    for (x0, v0), (x1, v1) in zip(nodes[:-1], nodes[1:]):
        if x0 <= lam <= x1:
            if v0 == v1:
                return float(v0)
            w = (lam - x0) / (x1 - x0)
            return float(10.0 ** ((1.0 - w) * math.log10(v0) + w * math.log10(v1)))
    return float(nodes[-1][1])                           # unreachable; keeps the function total


# --------------------------------------------------------------------------- #
# Library
# --------------------------------------------------------------------------- #
_SRC_EXP = "experimental octanol/water logP of the neutral species (Hansch-Leo-type compilations; recalled, not re-checked offline)"
_SRC_EST = "estimated: homologous-series extrapolation (+0.54 per CH2 from valerophenone); no measured value recalled"
_PKA_SRC = "aqueous literature pKa (commonly quoted value; recalled, not re-checked offline)"
_AB_STEPS = np.diff(ALKYLBENZENE_LOGP_EXPERIMENTAL)
_SRC_REG = (
    f"series-regularised: least-squares straight line through the five recalled experimental logP values of "
    f"benzene..butylbenzene {tuple(ALKYLBENZENE_LOGP_EXPERIMENTAL)} (slope {ALKYLBENZENE_LOGP_PER_CH2:.2f} logP per CH2, "
    f"largest deviation from the recalled values {_AB_MAX_DEV:.2f}); the recalled value is kept in 'logP_experimental'. "
    f"Reason: the recalled octanol steps along this series are irregular ({_AB_STEPS.min():.2f}-{_AB_STEPS.max():.2f} "
    f"per CH2), whereas C18 retention of a homologous series is close to linear in carbon number, so using them "
    f"unchanged would give an irregular CH2 spacing that is an artefact of the logP table")

LIBRARY_CATEGORIES = ("void marker", "alkylbenzene", "alkylphenone", "neutral aromatic", "paraben",
                      "polar neutral", "neutral drug", "acid", "base")


def _e(smiles, mw, logP, logP_conf, category, desc, uv, *, pKa_acid=None, pKa_base=None,
       pKa_conf=None, pKa_note="", logP_src=_SRC_EXP, void=False, note="", logP_exp=None, warn=None):
    """Library entry.  ``logP_exp``: recalled experimental logP, given ONLY when ``logP`` was modified
    (series regularisation); ``warn``: user-facing model caution (see module docstring) or None."""
    return {
        "smiles": smiles, "mw": mw,
        "mw_source": "RDKit average molecular weight of the recorded SMILES (rounded to 0.01 Da)",
        "logP": logP, "logP_source": logP_src, "logP_confidence": logP_conf, "logP_experimental": logP_exp,
        "model_warning": warn,
        "pKa_acid": pKa_acid, "pKa_base": pKa_base,
        "pKa_source": _PKA_SRC if (pKa_acid is not None or pKa_base is not None) else "none recorded (treated as non-ionisable)",
        "pKa_confidence": pKa_conf, "pKa_note": pKa_note,
        "category": category, "description": desc, "note": note, "void_marker": void,
        "uv": {214.0: uv[0], 254.0: uv[1], 280.0: uv[2]}, "epsilon_254": uv[1],
        "uv_confidence": "illustrative",
    }


# User-facing cautions for compounds on which the logP-only model is known to be unreliable (module docstring,
# "Known limitations").  Statements about the model are checked in tests/test_smallmol.py; statements about
# typical C18 behaviour are general chromatographic experience and were NOT measured or benchmarked here.
_WARN_CAFFEINE = (
    "Polar xanthine, the weakest case for the logP-only model. In the model it is predicted unretained (k < 1) "
    "even in pure water, so it elutes close to t0 in any gradient, and it elutes BEFORE theophylline and "
    "paracetamol because its logP is the lowest of the three. On typical C18 columns caffeine is retained "
    "appreciably and usually elutes AFTER both (general chromatographic experience; not measured or benchmarked "
    "here), so this entry reproduces neither the retention level nor the elution order of that group. Supply "
    "measured log_kw_ref / S_ref to override.")
_WARN_THEOPHYLLINE = (
    "Polar xanthine. In the model log kw is slightly below zero (k < 1 in pure water), so it elutes close to t0, "
    "and it elutes AFTER caffeine (octanol logP -0.02 versus -0.07). On typical C18 columns theophylline usually "
    "elutes BEFORE caffeine (general chromatographic experience; not measured or benchmarked here), so the model "
    "reverses the order of this pair. Supply measured log_kw_ref / S_ref to override.")
_WARN_PARACETAMOL = (
    "Polar analgesic with two hydrogen-bond donors (phenolic OH, amide NH). Octanol logP (0.46) is higher than "
    "that of caffeine (-0.07), so the model elutes paracetamol AFTER caffeine, whereas on typical C18 columns "
    "paracetamol usually elutes BEFORE caffeine (general chromatographic experience; not measured or benchmarked "
    "here; octanol probably rewards hydrogen-bond donors more than C18 does). Its absolute retention is also "
    "probably under-predicted. Supply measured log_kw_ref / S_ref to override.")
_WARN_HYDROCORTISONE = (
    "Large polar corticosteroid, strongly under-retained by the model: S grows as sqrt(MW) whatever the polarity "
    "(S = 5.4, log kw = 1.37), giving k about 0.05 at 50 % ACN against about 1 for testosterone, a roughly "
    "23-fold gap that is probably much larger than on real columns (not quantified here). Expect it near t0 in "
    "isocratic 50 % ACN; use a gradient starting at 5-10 %B or isocratic 30 % ACN or less to see it, and treat "
    "its position as illustrative. Supply measured log_kw_ref / S_ref to override.")
_WARN_METOPROLOL = (
    "Polar secondary-amine base. While it is protonated (aqueous pH below about 9) the model charges the full ion "
    "drop and predicts it to be nearly unretained at moderate organic content (k below 0.1 at 50 % ACN); real C18 "
    "retention of polar protonated bases is probably higher (ion pairing, silanol interactions; not quantified "
    "here). At high pH the neutral form is modelled.")

_PHENONE_NOTE = ("Alkyl phenyl ketone homologue; absorptivity taken equal across the series (illustrative).")
_BENZENE_NOTE = ("Weak absorber at 254 nm (benzenoid B-band, epsilon of order 200) but strong near 205-214 nm; "
                 "use 214 nm to see it well.")

LIBRARY_SMALL: Dict[str, dict] = {
    # ---- void marker ---------------------------------------------------------------------------- #
    "Uracil": _e(
        "O=c1cc[nH]c(=O)[nH]1", 112.09, -1.07, "high", "void marker",
        "Widely used unretained marker for the column dead time t0. On some columns uracil is slightly "
        "retained or partly excluded, so the t0 it gives is approximate.",
        (4500, 7800, 3000), pKa_acid=9.5, pKa_conf="medium", void=True,
        pKa_note="Imide NH; irrelevant here because the compound is modelled as unretained."),
    # ---- alkylbenzene ladder -------------------------------------------------------------------- #
    "Benzene": _e("c1ccccc1", 78.11, ALKYLBENZENE_LOGP[0], "medium", "alkylbenzene",
                  "Smallest alkylbenzene; start of the methylene-selectivity ladder. logP is series-regularised "
                  f"(recalled experimental value {ALKYLBENZENE_LOGP_EXPERIMENTAL[0]}).",
                  (3000, 200, 10), note=_BENZENE_NOTE, logP_src=_SRC_REG,
                  logP_exp=ALKYLBENZENE_LOGP_EXPERIMENTAL[0]),
    "Toluene": _e("Cc1ccccc1", 92.14, ALKYLBENZENE_LOGP[1], "medium", "alkylbenzene",
                  "Alkylbenzene (CH3). logP is series-regularised "
                  f"(recalled experimental value {ALKYLBENZENE_LOGP_EXPERIMENTAL[1]}).",
                  (4500, 200, 10), note=_BENZENE_NOTE, logP_src=_SRC_REG,
                  logP_exp=ALKYLBENZENE_LOGP_EXPERIMENTAL[1]),
    "Ethylbenzene": _e("CCc1ccccc1", 106.17, ALKYLBENZENE_LOGP[2], "medium", "alkylbenzene",
                       "Alkylbenzene (C2). logP is series-regularised "
                       f"(recalled experimental value {ALKYLBENZENE_LOGP_EXPERIMENTAL[2]}).",
                       (4500, 200, 10), note=_BENZENE_NOTE, logP_src=_SRC_REG,
                       logP_exp=ALKYLBENZENE_LOGP_EXPERIMENTAL[2]),
    "Propylbenzene": _e("CCCc1ccccc1", 120.19, ALKYLBENZENE_LOGP[3], "medium", "alkylbenzene",
                        "Alkylbenzene (C3). logP is series-regularised "
                        f"(recalled experimental value {ALKYLBENZENE_LOGP_EXPERIMENTAL[3]}).",
                        (4500, 200, 10), note=_BENZENE_NOTE, logP_src=_SRC_REG,
                        logP_exp=ALKYLBENZENE_LOGP_EXPERIMENTAL[3]),
    "Butylbenzene": _e("CCCCc1ccccc1", 134.22, ALKYLBENZENE_LOGP[4], "medium", "alkylbenzene",
                       "Alkylbenzene (C4). logP is series-regularised "
                       f"(recalled experimental value {ALKYLBENZENE_LOGP_EXPERIMENTAL[4]}; literature values "
                       "range from about 4.3 to 4.4).",
                       (4500, 200, 10), note=_BENZENE_NOTE, logP_src=_SRC_REG,
                       logP_exp=ALKYLBENZENE_LOGP_EXPERIMENTAL[4]),
    # ---- alkylphenone ladder -------------------------------------------------------------------- #
    "Acetophenone": _e("CC(=O)c1ccccc1", 120.15, 1.58, "high", "alkylphenone",
                       "First member of the alkylphenone ladder (C2); strong 240-250 nm chromophore.",
                       (9000, 9000, 1000), note=_PHENONE_NOTE),
    "Propiophenone": _e("CCC(=O)c1ccccc1", 134.18, 2.19, "medium", "alkylphenone",
                        "Alkylphenone C3.", (9000, 9000, 1000), note=_PHENONE_NOTE),
    "Butyrophenone": _e("CCCC(=O)c1ccccc1", 148.20, 2.77, "medium", "alkylphenone",
                        "Alkylphenone C4.", (9000, 9000, 1000), note=_PHENONE_NOTE),
    "Valerophenone": _e("CCCCC(=O)c1ccccc1", 162.23, 3.38, "approx", "alkylphenone",
                        "Alkylphenone C5.", (9000, 9000, 1000), note=_PHENONE_NOTE),
    "Hexanophenone": _e("CCCCCC(=O)c1ccccc1", 176.26, 3.92, "approx", "alkylphenone",
                        "Alkylphenone C6; logP is an estimate (homologous-series extrapolation).",
                        (9000, 9000, 1000), logP_src=_SRC_EST, note=_PHENONE_NOTE),
    "Heptanophenone": _e("CCCCCCC(=O)c1ccccc1", 190.28, 4.46, "approx", "alkylphenone",
                         "Alkylphenone C7; logP is an estimate (homologous-series extrapolation).",
                         (9000, 9000, 1000), logP_src=_SRC_EST, note=_PHENONE_NOTE),
    "Octanophenone": _e("CCCCCCCC(=O)c1ccccc1", 204.31, 5.00, "approx", "alkylphenone",
                        "Alkylphenone C8; logP is an estimate (homologous-series extrapolation).",
                        (9000, 9000, 1000), logP_src=_SRC_EST, note=_PHENONE_NOTE),
    # ---- other neutral aromatics ---------------------------------------------------------------- #
    "Naphthalene": _e("c1ccc2ccccc2c1", 128.17, 3.30, "high", "neutral aromatic",
                      "Bicyclic aromatic hydrocarbon; weak at 254 nm, very strong near 220 nm.",
                      (60000, 600, 4500)),
    "Biphenyl": _e("c1ccc(cc1)-c1ccccc1", 154.21, 4.01, "high", "neutral aromatic",
                   "Two-ring aromatic hydrocarbon; good 254 nm absorber.", (18000, 14000, 2000)),
    "Nitrobenzene": _e("O=[N+]([O-])c1ccccc1", 123.11, 1.85, "high", "neutral aromatic",
                       "Neutral aromatic nitro compound.", (9000, 8500, 1800)),
    # ---- polar neutrals / xanthines ------------------------------------------------------------- #
    "Phenol": _e("Oc1ccccc1", 94.11, 1.46, "high", "polar neutral",
                 "Very weak acid (pKa ~10): neutral at all common acidic/neutral eluent pH values, partly "
                 "ionised at pH 10.", (5500, 300, 600),
                 pKa_acid=9.99, pKa_conf="high"),
    "Acetanilide": _e("CC(=O)Nc1ccccc1", 135.17, 1.16, "high", "polar neutral",
                      "Neutral anilide.", (9000, 5000, 100)),
    "Caffeine": _e("Cn1cnc2c1c(=O)n(C)c(=O)n2C", 194.19, -0.07, "high", "polar neutral",
                   "Polar xanthine. The logP-only model predicts it to be unretained (k < 1) even in pure water "
                   "and to elute before theophylline and paracetamol; on real C18 columns it is retained "
                   "appreciably and usually elutes after both (see the model warning).",
                   (13000, 5000, 8500),
                   pKa_note="Very weak base (conjugate-acid pKa about 0.6): treated as neutral.",
                   warn=_WARN_CAFFEINE),
    "Theophylline": _e("Cn1c(=O)c2[nH]cnc2n(C)c1=O", 180.17, -0.02, "high", "polar neutral",
                       "Polar xanthine, weak acid (pKa ~8.8): ionises only at the highest-pH eluents. The model "
                       "puts it slightly AFTER caffeine, the reverse of the usual C18 order (see the model warning).",
                       (12000, 5000, 8500), pKa_acid=8.8, pKa_conf="medium", warn=_WARN_THEOPHYLLINE),
    "Paracetamol": _e("CC(=O)Nc1ccc(O)cc1", 151.16, 0.46, "medium", "polar neutral",
                      "Polar analgesic; phenolic OH pKa ~9.5, so mostly neutral below pH 8. The model puts it AFTER "
                      "caffeine, the reverse of the usual C18 order (see the model warning).",
                      (9000, 8500, 1000), pKa_acid=9.5, pKa_conf="medium", warn=_WARN_PARACETAMOL),
    # ---- parabens ------------------------------------------------------------------------------- #
    "Methylparaben": _e("COC(=O)c1ccc(O)cc1", 152.15, 1.96, "medium", "paraben",
                        "Paraben ladder member (C1); phenolic pKa ~8.2.", (9000, 16000, 2000),
                        pKa_acid=8.2, pKa_conf="medium",
                        pKa_note="Phenolic OH; values of about 8.2-8.4 are quoted across the series."),
    "Ethylparaben": _e("CCOC(=O)c1ccc(O)cc1", 166.18, 2.47, "medium", "paraben",
                       "Paraben ladder member (C2).", (9000, 16000, 2000),
                       pKa_acid=8.2, pKa_conf="medium",
                       pKa_note="Phenolic OH; values of about 8.2-8.4 are quoted across the series."),
    "Propylparaben": _e("CCCOC(=O)c1ccc(O)cc1", 180.20, 3.04, "medium", "paraben",
                        "Paraben ladder member (C3).", (9000, 16000, 2000),
                        pKa_acid=8.2, pKa_conf="medium",
                        pKa_note="Phenolic OH; values of about 8.2-8.4 are quoted across the series."),
    "Butylparaben": _e("CCCCOC(=O)c1ccc(O)cc1", 194.23, 3.57, "medium", "paraben",
                       "Paraben ladder member (C4).", (9000, 16000, 2000),
                       pKa_acid=8.2, pKa_conf="medium",
                       pKa_note="Phenolic OH; values of about 8.2-8.4 are quoted across the series."),
    # ---- neutral drugs -------------------------------------------------------------------------- #
    "Hydrocortisone": _e(
        "C[C@]12CCC(=O)C=C1CC[C@@H]1[C@@H]2[C@@H](O)C[C@@]2(C)[C@H]1CC[C@]2(O)C(=O)CO",
        362.46, 1.61, "high", "neutral drug",
        "Polar corticosteroid (enone chromophore, absorbs near 240 nm). Strongly under-retained by the "
        "logP-only model (see the model warning).",
        (7000, 10500, 400), warn=_WARN_HYDROCORTISONE),
    "Testosterone": _e(
        "C[C@]12CC[C@H]3[C@H]([C@@H]1CC[C@@H]2O)CCC4=CC(=O)CC[C@]34C",
        288.43, 3.32, "high", "neutral drug", "Androgen steroid (enone chromophore).", (8000, 10500, 400)),
    "Progesterone": _e(
        "CC(=O)[C@H]1CC[C@@H]2[C@@]1(CC[C@H]3[C@H]2CCC4=CC(=O)CC[C@]34C)C",
        314.47, 3.87, "high", "neutral drug", "Progestogen steroid (enone chromophore).", (8000, 10500, 400)),
    "Carbamazepine": _e("NC(=O)N1c2ccccc2C=Cc2ccccc12", 236.27, 2.45, "high", "neutral drug",
                        "Neutral urea-type anticonvulsant; absorbs near 285 nm and strongly near 215 nm.",
                        (28000, 8000, 12000)),
    "Diazepam": _e("CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc12", 284.74, 2.82, "high", "neutral drug",
                   "Benzodiazepine, very weak base (conjugate-acid pKa about 3.4). Treated as neutral here "
                   "because the single ion-drop parameter would overstate its pH dependence.",
                   (28000, 13000, 1500),
                   pKa_note="Conjugate-acid pKa about 3.4; not used (see description)."),
    # ---- acids ---------------------------------------------------------------------------------- #
    "Benzoic acid": _e("O=C(O)c1ccccc1", 122.12, 1.87, "high", "acid",
                       "Aromatic carboxylic acid; retained as the neutral form at pH 2-3, ionised (poorly "
                       "retained) above pH ~5 in the model.", (7000, 400, 700),
                       pKa_acid=4.20, pKa_conf="high"),
    "Ibuprofen": _e("CC(C)Cc1ccc(cc1)C(C)C(=O)O", 206.28, 3.97, "high", "acid",
                    "Arylpropionic acid (racemate); hydrophobic when neutral, so the pH effect is large. "
                    "Weak chromophore at 254 nm; detect near 214-220 nm.", (9500, 250, 50),
                    pKa_acid=4.4, pKa_conf="medium", pKa_note="Values of about 4.4-4.5 are quoted."),
    "Naproxen": _e("COc1ccc2cc(ccc2c1)[C@H](C)C(=O)O", 230.26, 3.18, "high", "acid",
                   "(S)-Arylpropionic acid with a methoxynaphthalene chromophore.", (38000, 3000, 3500),
                   pKa_acid=4.15, pKa_conf="medium"),
    "Ketoprofen": _e("CC(C(=O)O)c1cccc(c1)C(=O)c1ccccc1", 254.28, 3.12, "high", "acid",
                     "Arylpropionic acid (racemate) with a benzophenone chromophore (good 254 nm absorber).",
                     (12000, 16000, 4000), pKa_acid=4.45, pKa_conf="medium"),
    # ---- bases ---------------------------------------------------------------------------------- #
    "Propranolol": _e("CC(C)NCC(O)COc1cccc2ccccc12", 259.35, 3.48, "medium", "base",
                      "Secondary-amine beta-blocker (racemate); mostly protonated below about pH 8.5. Tailing from "
                      "silanol interactions is common in practice but not modelled.", (60000, 2000, 4500),
                      pKa_base=9.5, pKa_conf="medium"),
    "Amitriptyline": _e("CN(C)CCC=C1c2ccccc2CCc2ccccc12", 277.41, 4.92, "high", "base",
                        "Tertiary-amine tricyclic; strongly hydrophobic when neutral.", (18000, 5000, 600),
                        pKa_base=9.4, pKa_conf="medium"),
    "Nortriptyline": _e("CNCCC=C1c2ccccc2CCc2ccccc12", 263.38, 4.51, "medium", "base",
                        "Secondary-amine tricyclic (demethylated amitriptyline).", (18000, 5000, 600),
                        pKa_base=10.1, pKa_conf="approx", pKa_note="Reported values range from about 9.7 to 10.1."),
    "Lidocaine": _e("CCN(CC)CC(=O)Nc1c(C)cccc1C", 234.34, 2.44, "high", "base",
                    "Tertiary-amine local anaesthetic with a moderate pKa: partly neutral near pH 7-8, "
                    "so it is a sensitive probe of mid-range pH. Weak 254 nm absorber.", (9000, 500, 100),
                    pKa_base=7.9, pKa_conf="medium", pKa_note="Values of about 7.7-7.9 are quoted."),
    "Diphenhydramine": _e("CN(C)CCOC(c1ccccc1)c1ccccc1", 255.36, 3.27, "high", "base",
                          "Tertiary-amine antihistamine; two isolated phenyl rings (weak 254 nm absorber).",
                          (9000, 450, 40), pKa_base=9.0, pKa_conf="medium"),
    "Metoprolol": _e("COCCc1ccc(OCC(O)CNC(C)C)cc1", 267.37, 1.88, "medium", "base",
                     "Secondary-amine beta-blocker (racemate); moderately polar. While protonated, the model "
                     "predicts it to be nearly unretained at moderate organic content (see the model warning).", (7500, 300, 1700),
                     pKa_base=9.6, pKa_conf="medium", warn=_WARN_METOPROLOL),
}

# NOTE (descriptions): "retained as the neutral form" etc. describe the MODEL; see module docstring.

MIXES: Dict[str, List[str]] = {
    "Neutral test mix": ["Uracil", "Acetanilide", "Acetophenone", "Nitrobenzene", "Naphthalene", "Biphenyl"],
    "Alkylphenone ladder": ["Uracil", "Acetophenone", "Propiophenone", "Butyrophenone", "Valerophenone",
                            "Hexanophenone", "Heptanophenone", "Octanophenone"],
    "Alkylbenzene ladder": ["Uracil", "Benzene", "Toluene", "Ethylbenzene", "Propylbenzene", "Butylbenzene"],
    "Paraben ladder": ["Uracil", "Methylparaben", "Ethylparaben", "Propylparaben", "Butylparaben"],
    "Acids & bases (pH demo)": ["Uracil", "Benzoic acid", "Ketoprofen", "Ibuprofen", "Naphthalene",
                                "Lidocaine", "Propranolol", "Amitriptyline"],
    "Drug-like mix": ["Uracil", "Paracetamol", "Caffeine", "Hydrocortisone", "Carbamazepine", "Diazepam",
                      "Testosterone", "Progesterone"],
}

MIX_DESCRIPTIONS: Dict[str, str] = {
    "Neutral test mix": "Neutral aromatics of increasing hydrophobicity plus a void marker; detect at 254 nm "
                        "(naphthalene is weak there, strong near 220 nm).",
    "Alkylphenone ladder": "Homologous series: in the model log k rises by an almost constant increment per CH2 "
                           "(the logP values of the three highest members are estimates).",
    "Alkylbenzene ladder": "Homologous series (benzene to butylbenzene); absorbs weakly at 254 nm, use 214 nm. "
                           "The library logP values are series-regularised (least-squares line through the recalled "
                           f"experimental values, {ALKYLBENZENE_LOGP_PER_CH2:.2f} logP per CH2) so that the CH2 spacing "
                           "is regular, as it is to a good approximation on real C18 columns; the recalled octanol "
                           f"steps ({', '.join(f'{d:.2f}' for d in _AB_STEPS)} per CH2) would otherwise give an "
                           "irregular ladder that is an artefact of the logP table.",
    "Paraben ladder": "Weakly acidic (pKa ~8.2) homologous series; shows the pH-10 effect on phenols.",
    "Acids & bases (pH demo)": "Acids, bases and a neutral reference: compare eluents of different pH to see the "
                               "classic elution-order changes (model pKa values are aqueous).",
    "Drug-like mix": "Neutral drugs and steroids spanning a wide polarity range. KNOWN MODEL LIMITS (logP-only "
                     "model): caffeine is predicted unretained even in pure water and paracetamol is placed AFTER "
                     "caffeine, whereas on typical C18 columns paracetamol usually elutes BEFORE caffeine and "
                     "caffeine is retained appreciably (general experience, not measured here; theophylline, not in "
                     "this mix, is reversed against caffeine in the same way); hydrocortisone is strongly "
                     "under-retained. In isocratic 50 % ACN four of the eight members (void marker, paracetamol, "
                     "caffeine, hydrocortisone) elute within ~ 6 % of t0. Use a gradient starting at 5 %B or "
                     "isocratic 30 % ACN or less to see the polar members, and treat their positions as "
                     "illustrative.",
}


def library_names(category: Optional[str] = None) -> List[str]:
    """Names in ``LIBRARY_SMALL`` (library order), optionally only one ``category``."""
    return [n for n, e in LIBRARY_SMALL.items() if category is None or e["category"] == category]


def library_compound(name: str, *, amount_nmol: float = 1.0) -> Compound:
    """Fresh :class:`Compound` for a library entry (case-insensitive name match).

    ``meta`` carries logP, pKa_acid, pKa_base, epsilon_254, ``uv``, ``void_marker``, SMILES, category,
    source/confidence flags and notes.  Raises ``KeyError`` (with close matches) for unknown names.
    """
    key = name if name in LIBRARY_SMALL else next((n for n in LIBRARY_SMALL if n.lower() == str(name).lower()), None)
    if key is None:
        close = difflib.get_close_matches(str(name), list(LIBRARY_SMALL), n=3, cutoff=0.5)
        raise KeyError(f"Unknown small molecule {name!r}" + (f"; did you mean {close}?" if close else ""))
    e = LIBRARY_SMALL[key]
    extra = {k: copy.deepcopy(e[k]) for k in (
        "smiles", "category", "description", "note", "uv", "uv_confidence", "logP_source", "logP_confidence",
        "logP_experimental", "model_warning", "pKa_source", "pKa_confidence", "pKa_note", "mw_source")}
    extra["library_key"] = key
    return small_molecule_compound(
        key, logP=e["logP"], mw=e["mw"], pKa_acid=e["pKa_acid"], pKa_base=e["pKa_base"],
        epsilon_254=e["epsilon_254"], amount_nmol=amount_nmol, void_marker=e["void_marker"], **extra)
