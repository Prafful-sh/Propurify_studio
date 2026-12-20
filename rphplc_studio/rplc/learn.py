"""
RP-HPLC Studio - educational content and rule-based method advisor.

Contents
--------
CONCEPTS         concept cards (markdown bodies, KaTeX-friendly LaTeX formulas *without* $ delimiters:
                 render with ``st.latex(card["formula"])``)
GLOSSARY         term -> short definition
QUIZ             bench-style scenario questions (4 options, one best answer, explanation)
TROUBLESHOOTING  symptom -> likely causes / checks / fixes
advise()         rule-based method advisor returning a sorted list of :class:`Advisory`

Scientific-integrity notes
--------------------------
* The text is teaching-grade.  Rules of thumb are labelled as such; numbers that come from the app's own
  model (pressure, k*, plate height, ...) are model estimates, not measurements.  Facts that could be checked
  offline were checked in tests/test_learn.py (k* = 1/(1.15 b) and the gradient retention-time formula against
  the exact engine, 0.1 % v/v additive molarities from density and molar mass, Pace-type 280 nm
  absorptivities against Biopython, Guo et al. residue coefficients against pyteomics, viscosity and
  diffusion ratios against ``physics.py``, formulas against the KaTeX build bundled with Streamlit).
  Figures that cannot be verified offline are worded as common practice or rules of thumb and never as
  measured results: typical solvent UV cutoffs, the 0.1 %/0.085 % TFA pair for baseline balancing, generic
  silica pH/temperature windows, 5-10 column volumes of equilibration, a few pH-unit safety margins.
  No citation is quoted beyond the author/year names already given in CONTRACT.md (Guo et al. 1986,
  Krokhin and co-workers, Pace-type absorptivities).
* Advisor thresholds are collected as module constants right below, each with its justification.  They are
  deliberately conservative *screening* thresholds, not validated acceptance criteria.
* The advisor only consumes documented attributes of ``engine.Method/Column/Simulation``, of
  ``phases.Conditions`` and (defensively, via ``.get``) of the ``phases`` catalogues.  If a catalogue key is
  missing, a generic built-in fallback is used and the message says so.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import engine
from . import physics as _phys
from . import phases

__all__ = [
    "CONCEPTS", "GLOSSARY", "QUIZ", "TROUBLESHOOTING", "Advisory", "advise", "RULES",
    "concept_by_id", "glossary_lookup", "LEVEL_ORDER",
]

# --------------------------------------------------------------------------- #
# Advisor thresholds (each one is a rule of thumb; see the justification beside it)
# --------------------------------------------------------------------------- #
# Pressure: warn above 80 % of the weakest limit.  Rationale: the pressure model is only good to ~+/-30 %,
# columns clog and age (pressure creeps up), and instruments are rated for continuous use below their maximum.
PRESSURE_WARN_FRAC = 0.80
PRESSURE_ERROR_FRAC = 1.00
# Generic limits if neither a column preset nor an instrument key supplies one: conventional HPLC pumps
# are commonly rated 400-600 bar, UHPLC ~1000+ bar; sub-3 um particles imply a UHPLC-class system.
PRESSURE_DEFAULT_HPLC_BAR = 400.0
PRESSURE_DEFAULT_UHPLC_BAR = 1000.0
UHPLC_DP_UM = 3.0
# Methanol/isopropanol: hint from 50 % of the limit, because MeOH/water peaks ~1.7x and IPA/water ~2.8x
# above acetonitrile/water in viscosity (physics.py values at 25-60 degC).
VISCOUS_ORGANIC_INFO_FRAC = 0.50
# pH: silica-based phases are generally specified for roughly pH 2-8 (manufacturer-specific; hybrid,
# sterically protected and polymeric phases extend it).  Marginal violations (<= PH_TOL) warn, larger ones
# are errors.  Alkaline pH combined with heat accelerates silica dissolution (T > 40 degC, pH > 7).
PH_TOL = 0.25
ALKALINE_PH = 7.0
ALKALINE_T_C = 40.0
HIGH_PH_STABLE = 10.0          # an effective upper pH limit >= this is treated as hybrid/polymeric
# Temperature: conventional silica C18 is commonly rated <= 60 degC; polymeric media ~80 degC (generic).
# Heat advice for proteins below 50 degC (diffusion/kinetics/recovery), suggested target 60 degC.
PROTEIN_HEAT_BELOW_C = 50.0
PROTEIN_HEAT_TARGET_C = 60.0
TEMP_LIMIT_MARGIN_C = 5.0
# Pores: small-pore means < 200 A; error when the (hydrated) protein diameter is >= half the nominal pore.
PORE_WIDE_A = 200.0
PORE_EXCLUSION_FRACTION = 0.5
PROTEIN_HYDRATION_FACTOR = 1.25     # real hydrodynamic diameters are ~20-30 % above the dry-sphere estimate
PROTEIN_DENSITY_RADIUS_COEFF_NM = 0.0665   # r = 0.0665 M^(1/3) nm for a dry sphere of density ~1.35 g/cm3 (derived)
PEPTIDE_BIG_DA = 5000.0             # S ~ 0.48 M^0.44 exceeds ~20 here; peptides start to behave like small proteins
# UV: baseline drift / background absorbance matter at <= 220 nm (peptide-bond region) with TFA/FA.
UV_LOW_NM = 220.0
LOW_EPSILON = 100.0                 # M^-1 cm^-1; ~1 % of a typical aromatic chromophore (~1e4)
# Retention: k0 < 1 -> elutes within ~2 t0 (no focusing); target k0 >= 5 when advising a lower start %B.
K0_MIN = 1.0
K0_TARGET = 5.0
# Gradient: a ramp that sweeps 60 %B in fewer than 5 void volumes (t0 = V0/F) is very fast, i.e. rises by more
# than 12 %B per column volume at the point where analytes elute (this form also covers multi-segment
# programs).  k* ~ 2-5 is the usual compromise (rule of thumb), k* < 1 steep, k* > 10 shallow (diminishing
# returns).  Proteins are exempt from the k* checks: with S ~ 30-100 their k* is below 1 in any practical
# gradient and they rely on on/off behaviour.
STEEP_PCT_PER_V0 = 12.0
KSTAR_LOW = 1.0
KSTAR_HIGH = 10.0
KSTAR_GOOD_LOW = 2.0
KSTAR_GOOD_HIGH = 5.0
MAX_PRACTICAL_GRADIENT_MIN = 120.0
# In a rising gradient k* can never exceed k0 (k at the starting composition): lengthening the ramp lifts k*
# towards k0 but not beyond it.  The advisor therefore asks the engine how long the ramp would have to be and
# gives up (-> "lower the starting %B") if k* >= KSTAR_GOOD_LOW is not reached with a ramp this many times longer.
RAMP_FACTOR_SEARCH_MAX = 100.0
# Dwell: t_D / t_G above 10 % (info) / 20 % (warn); the isocratic delay and instrument dependence become
# a sizeable part of the method.
DWELL_INFO_FRAC = 0.10
DWELL_WARN_FRAC = 0.20
# Re-equilibration: >= 10 column volumes (V0) recommended; < 5 V0 is a warning.
EQUIL_CV = 10.0
EQUIL_WARN_CV = 5.0
# Strong sample solvent: tolerate 2 % absolute excess organic (noise level); error when k_inj < 1.
SAMPLE_PHI_TOL = 0.02
SAMPLE_VOLUME_FRAC_V0 = 0.01        # conservative starting point for strong-solvent injections
# Van Deemter: flag if the modelled plate height is >= 2.5x (info) / 8x (warn) its minimum.  Surveying the
# catalogue presets with the engine's Knox constants, good small-molecule methods sit at ~1.1-1.8x, peptides at
# ~1.4-3x and even well-designed protein methods at ~2.5-7x, so lower thresholds would nag every protein run;
# the warn level is reserved for clearly mismatched operation (e.g. a large protein at 20 mL/min on a 10 um bed).
H_RATIO_INFO = 2.5
H_RATIO_WARN = 8.0
# Acid: 0.1 % TFA is pH ~2.0-2.1 -> "at or below ~pH 2" so that TFA is included; formic acid (~2.7) is not.
ACID_PH = 2.1
ACID_T_C = 40.0
# Carry-over: hydrophobic = eluting at >= 50 % acetonitrile-equivalent.
HYDROPHOBIC_PHI_ACN = 0.50
WASH_MIN_PCT_B = 90.0
WASH_MIN_V0 = 3.0
# Small-molecule pKa proximity: retention is strongly pH dependent within +/-1 pH unit of the pKa.
PKA_WINDOW = 1.0
# Ion-pairing story (TFA/HFBA/formate vs protonated basic peptides, silanols kept neutral): it applies to acid
# additives at low pH, where silanols are largely neutral and the acid's anion is the only counter-ion on offer.
# Above roughly pH 4 the eluent is a buffer (ionic strength is the relevant handle) or a high-pH eluent in which
# basic sites are partly or fully neutral, so the TFA/formate advice would be irrelevant or counter-productive.
ION_PAIR_ADVICE_PH_MAX = 4.0
# 0.05 % (v/v) TFA or less is already the "low-TFA" compromise used for MS; advising a lower TFA concentration
# is only meaningful above it.
LOW_TFA_PCT = 0.05

LEVEL_ORDER = {"error": 0, "warn": 1, "info": 2, "ok": 3}

_FALLBACK_LIMITS = {
    # generic conventional silica bonded phase; data sheets differ - used only if the catalogue has no value
    "silica": {"ph_min": 2.0, "ph_max": 8.0, "max_temp_C": 60.0},
    # generic polymeric (polystyrene/divinylbenzene-type) media
    "POLYMER": {"ph_min": 1.0, "ph_max": 13.0, "max_temp_C": 80.0},
}
_FALLBACK_UV_CUTOFF_ORGANIC_NM = {"ACN": 190.0, "MeOH": 205.0, "IPA": 205.0}   # common solvent-table values


@dataclass
class Advisory:
    """One advisor message.  ``topic`` is a CONCEPTS id (or None); ``rule`` names the producing rule."""
    level: str                      # 'error' | 'warn' | 'info' | 'ok'
    title: str
    detail: str
    topic: Optional[str] = None
    rule: Optional[str] = None


# --------------------------------------------------------------------------- #
# CONCEPT CARDS
# --------------------------------------------------------------------------- #
# body: markdown (no '$' characters: LaTeX lives only in 'formula', raw LaTeX without delimiters, for st.latex).
# Numbers quoted in the bodies are either generic rules of thumb (worded as such) or were re-derived from
# the app's own model while writing this module.
def _p(*blocks: str) -> str:
    return "\n\n".join(blocks)


def _card(cid: str, title: str, summary: str, body: str, formula: Optional[str], try_this: str, level: str) -> dict:
    return {"id": cid, "title": title, "summary": summary, "body": body, "formula": formula, "try_this": try_this, "level": level}


CONCEPTS: List[dict] = [
    _card("rp_mechanism", "How reversed-phase retention works",
          "Analytes stick to non-polar alkyl chains bonded to the particles because the aqueous mobile phase pushes their hydrophobic surface out of solution. Adding organic solvent weakens that effect and elutes them.",
          _p("A reversed-phase column is packed with porous particles (usually silica, sometimes a polymer) that carry bonded alkyl chains such as C18 (octadecyl) or C4 (butyl). The mobile phase is polar: water plus acetonitrile, methanol or isopropanol. 'Reversed' refers to classical normal-phase chromatography, where the stationary phase is polar and the eluent is not.",
             "Retention is driven mainly by the hydrophobic (solvophobic) effect: non-polar parts of an analyte are energetically unfavourable in water-rich eluent and associate with the bonded chains. Whether this is better described as partitioning into the chain layer or as adsorption at its surface is still discussed; for method development both pictures predict the same trends.",
             "- More and larger non-polar groups mean stronger retention (Leu, Ile, Phe, Trp, Val and Met side chains retain peptides strongly); charged and hydrogen-bonding groups weaken it.\n- More organic solvent in the mobile phase means weaker retention. This is the handle that gradients use.\n- Secondary interactions also exist: residual silanols (cation exchange with protonated bases), trace metals and, for proteins, the whole hydrophobic 'footprint' that touches the surface. Additives such as TFA are used partly to suppress them (see ion pairing)."),
          None, "Load a mixture that spans hydrophobicity (the alkylphenone ladder or several peptides) and check that the elution order follows hydrophobicity. Then change the ligand from C18 to C4 and watch retention fall.", "basics"),
    _card("k_and_t0", "Retention factor k and column dead time t0",
          "t0 is how long an unretained molecule needs to cross the column; k says how many extra t0 an analyte spends in the stationary phase. Almost every other quantity in HPLC is expressed through them.",
          _p("The dead time is t0 = V0 / F, where V0 is the mobile-phase volume inside the column (the total porosity, about 0.6-0.7 for fully porous particles, times the geometric volume π r² L) and F is the flow rate. A 4.6 × 150 mm column has V0 ≈ 1.6 mL, so t0 ≈ 1.6 min at 1 mL/min.",
             "The retention factor k = (tR − t0) / t0 is the ratio of the time an analyte spends in the stationary phase to the time it spends in the mobile phase, so tR = t0 (1 + k). To first order k does not depend on flow rate or column dimensions, which makes it the number to compare between methods.",
             "Rules of thumb for isocratic work: k < 1 means the analyte elutes near the void and is poorly resolved from unretained material; 2 < k < 10 is a good working range; k > 20 gives long runs and broad peaks. In a gradient k changes continuously: what matters is k at the start (k0, which decides whether the analyte is focused at the column head), k at elution and the average k* (see gradient steepness).",
             "A void marker (commonly uracil or thiourea) measures t0 approximately; different markers can give slightly different values, which matters mainly when k is small."),
          r"t_R = t_0\,(1 + k), \qquad k = \frac{t_R - t_0}{t_0}",
          "Halve the flow rate in an isocratic run: t0 and tR double, but k (and therefore the elution order and relative spacing) does not change.", "basics"),
    _card("isocratic_vs_gradient", "Isocratic vs gradient elution",
          "Isocratic elution keeps the mobile-phase composition constant; gradient elution ramps the organic fraction so that analytes of very different hydrophobicity all elute as reasonably sharp peaks in one run.",
          _p("In isocratic mode every analyte has a fixed k. Peak width grows with (1 + k), so late peaks are broad and low, and a mixture spanning a wide hydrophobicity range cannot be run with one composition: either the early peaks sit in the void or the late ones need hours. This is the 'general elution problem'.",
             "A gradient solves it because log k falls linearly with the organic fraction φ (see the LSS card). For a peptide with S ≈ 10, raising the acetonitrile fraction by 10 percentage points divides k by 10^(S × 0.1) = 10; for proteins the effect is far larger. A gradient therefore sweeps each analyte through its own elution window in turn, and peak widths stay roughly similar across the chromatogram.",
             "Costs of gradients: the column must be re-equilibrated between runs, the instrument's dwell volume delays the gradient, baselines drift as the solvent absorbance changes, and refractive-index detection cannot be used. Isocratic methods remain attractive for simple mixtures of similar analytes (QC assays of one compound and its impurities) because they are robust and need no re-equilibration."),
          None, "Run the same mixture with a 5 to 95 %B gradient and with a constant %B equal to the mid-gradient value. Compare the widths of the first and last peaks and note which analytes vanish into the void or never elute.", "basics"),
    _card("lss_model", "The LSS model: log k = log kw − S·φ",
          "Over the useful range of mobile-phase strengths, log k falls roughly linearly with the organic volume fraction φ. Each analyte on a given system is then described by two numbers, kw and S.",
          _p("φ is the organic volume fraction of the mobile phase (0-1). log kw is the value extrapolated to pure water (usually far too large to measure directly) and the slope S says how fast retention drops as organic solvent is added. This linear-solvent-strength (LSS) relation underlies the prediction of gradient retention from a few scouting runs.",
             "It is an approximation: real log k versus φ plots curve slightly (more with methanol and near the ends of the composition range), and S itself varies a little with column, organic solvent, temperature and additive. In this app both parameters are estimated for a reference system (C18, acetonitrile, 25 °C) from the analyte's structure or sequence, then corrected for the conditions you choose. They are teaching-grade estimates, not validated predictions, unless you calibrate them with measured retention times.",
             "Approximate magnitudes from the empirical size rules used here: S ≈ 3-5 for small molecules, roughly 7-15 for peptides of 0.5-2 kDa, and tens (30-100) for proteins."),
          r"\log_{10} k = \log_{10} k_w - S\,\varphi",
          "Open the LSS-lines plot: steeper lines belong to larger S. Look for lines that cross; at those points the elution order can change with gradient steepness.", "intermediate"),
    _card("s_and_size", "Why S grows with size: protein on/off behaviour",
          "Larger molecules transfer more non-polar surface onto the stationary phase, so their retention is far more sensitive to a few per cent of organic solvent. Proteins therefore behave almost like bind-and-release switches.",
          _p("S is roughly proportional to the amount of non-polar surface transferred from the mobile phase to the stationary phase on binding. For peptides and proteins the app uses an empirical, approximate size rule of the form S ≈ 0.48 M^0.44 (M in Da), which gives S ≈ 10 for 1 kDa and ≈ 60 for 66 kDa.",
             "Consequences: with S = 50 a change of one percentage point of organic solvent changes k by 10^(50 × 0.01) ≈ 3-fold, whereas for S = 4 the same change alters k by only about 10 %. (i) A protein's elution window is only a few per cent organic wide. (ii) Gradient band compression is extreme, so protein peaks can be much sharper than the plate count suggests. (iii) Isocratic elution of proteins is impractical. (iv) Because S differs between analytes, their LSS lines cross and elution order can change with gradient steepness, temperature or organic solvent.",
             "Caveat: the LSS picture treats the analyte as one rigid species. Real proteins can unfold on the surface, adsorb irreversibly or exist as several conformers, and the app ignores tertiary structure and the hydrophobic footprint, so protein predictions are coarse."),
          None, "Run a ~1 kDa peptide and a 20-60 kDa protein in the same gradient, then halve the gradient time and compare how far each elution %B moves and how the peak widths change.", "intermediate"),
    _card("gradient_steepness", "Gradient steepness b and the average retention factor k*",
          "b is the number of decades of log k lost per column void time; k* is the retention factor of a band midway down the column. Small k* means a steep gradient and poor resolution, large k* means resolution at the cost of time.",
          _p("For a linear gradient from φstart to φend over tG, with Δφ = φend − φstart, the steepness is b = S Δφ t0 / tG (dimensionless). Because t0 = V0 / F, b depends only on the gradient volume F·tG relative to the column volume V0, on the %B range and on S. This is why gradients are scaled between columns in column volumes.",
             "The average retention factor during migration is k* = 1/(1.15 b) = tG F / (1.15 Δφ S V0). In this app that relation was checked against the exact engine solution: the engine's k at mid-column agrees with 1/(1.15 b) to within about 1 % for bands that elute well inside the ramp (a few per cent more when elution is near the start or end of the ramp).",
             "Resolution in a gradient rises with k* and then saturates; a commonly used compromise is k* ≈ 2-5 (a rule of thumb, not a law). Every analyte has its own S and therefore its own b and k*: a gradient that is good for peptides (S ≈ 10) is steep for proteins (S ≈ 50), whose k* is then well below 1, which is acceptable only because their on/off behaviour keeps the bands sharp.",
             "Doubling tG (same flow, column and %B range) halves b and doubles k*. Changing flow or column volume is equivalent: what matters is tG·F/V0."),
          r"b = \frac{S\,\Delta\varphi\,t_0}{t_G}, \qquad k^{*} = \frac{1}{1.15\,b}",
          "Change only the gradient time and read k* for each analyte. Then change flow and gradient time together so that tG·F stays constant and confirm that the selectivity is preserved.", "intermediate"),
    _card("gradient_retention_time", "Gradient retention time",
          "For a single linear ramp the retention time follows from k at the start of the gradient, b, the dwell time and t0. Retention grows only logarithmically with k0.",
          _p("For an analyte that elutes inside a linear ramp starting at time 0 at the pump, the exact LSS result is given below, where k0 is the retention factor at the initial composition and tD = VD/F is the dwell time. It is valid while the band elutes inside the ramp and has not left the column during the dwell period. (Without the tD/t0 correction inside the logarithm it is the version often quoted when the dwell delay is neglected.) The app's engine does not use this closed form: it integrates the LSS migration exactly, segment by segment, so multi-segment gradients are handled too.",
             "Insight: when 2.303 b k0 ≫ 1, tR ≈ t0 + tD + (t0/b) log10(2.303 b k0). Raising k0 tenfold (log kw one unit higher) therefore adds only t0/b = tG/(S Δφ) to the retention time: for S = 10, Δφ = 0.6 and tG = 30 min that is 5 min per decade. This is why molecules of very different hydrophobicity elute within one gradient window, and why gradient retention is much less sensitive to hydrophobicity than isocratic retention."),
          r"t_R = t_0 + t_D + \frac{t_0}{b}\,\log_{10}\!\left[1 + 2.303\,b\left(k_0 - \frac{t_D}{t_0}\right)\right]",
          "Compare the effect of the same change in starting %B on an isocratic run (huge change in tR) and on a gradient run (small change).", "advanced"),
    _card("dwell_volume", "Dwell volume and gradient delay",
          "The dwell (gradient delay) volume is the plumbing between the point where the solvents are mixed and the column inlet. It delays the gradient by tD = VD/F and differs from instrument to instrument.",
          _p("The programmed gradient reaches the column only after the dwell volume VD (mixer, pump head, tubing and, in some designs, the sample loop) has been flushed: tD = VD / F. Consequences: all retention times move later by about tD; during tD the column still sees the initial composition, so poorly retained analytes migrate further than the method designer intended; and the gradient seen by the sample is a smoothed version of the programmed one.",
             "Dwell volumes range from a fraction of a millilitre to more than a millilitre depending on the pump design, so measure yours. When a method is moved between instruments with different VD, early peaks can shift or even change order. Compensate with an extra or shortened initial hold of ΔVD/F, or use a low-dwell configuration. It matters most for steep gradients on short, narrow columns, where tD is a large fraction of tG.",
             "To measure VD, replace the column with a union, run a gradient from water to water containing a UV tracer and read the delay of the response at half height; the exact procedure is instrument-specific."),
          r"t_D = \frac{V_D}{F}",
          "Switch from the UHPLC to the HPLC instrument preset (larger dwell volume) and compare: all peaks shift and early analytes change most.", "intermediate"),
    _card("band_compression", "Gradient band compression (focusing)",
          "In a gradient the rear of a band sits in stronger eluent than its front, so the back catches up with the front. Peaks are narrower than isocratic theory predicts for the same column.",
          _p("During a gradient the composition is not uniform along the column: positions nearer the inlet have received more recent, stronger eluent. The trailing edge of a band is nearer the inlet than its leading edge, so it experiences a smaller k and moves faster. The band is compressed, and the effect is larger when k changes steeply across the band width.",
             "Compression grows with S (a given spatial width spans a bigger change in k) and with gradient steepness. That is why large proteins can give very sharp peaks and why peptide peaks in a gradient are much narrower than the isocratic width at the same elution composition would be. The app's engine includes this effect through first-order dispersion theory and the compression plot compares isocratic-equivalent and actual widths.",
             "A related focusing effect occurs at the head of the column: when the sample is in a weaker solvent than the starting eluent, analytes with large k0 are concentrated into a narrow band at the inlet, which allows large-volume injection of dilute samples. Both effects are lost when the sample solvent is stronger than the starting eluent or when k0 < 1."),
          None, "Open the compression figure and compare the ratio of isocratic-equivalent width to actual width for a peptide and for a protein.", "intermediate"),
    _card("resolution", "Resolution Rs",
          "Rs measures how far apart two peaks are in units of their widths. Rs ≥ 1.5 is baseline resolution for peaks of similar size.",
          _p("Rs = Δ tR / (2 (σ1 + σ2)) = 2 Δ tR / (w1 + w2), with base width w = 4σ for Gaussian peaks. For two equal peaks Rs = 1.5 means the apexes are 6σ apart and the overlap is about 0.1 % of the area; Rs = 1.0 (4σ apart) leaves about 2 % overlap but is already hard to quantify if the peaks differ much in size.",
             "For isocratic elution the fundamental resolution equation separates three levers: the plate number N, the selectivity α (ratio of the two k values) and the retention factor k. Efficiency enters only as √N, so doubling the column length improves Rs by only about 41 %. Selectivity is far more powerful: raising α from 1.02 to 1.05 multiplies the (α − 1)/α term by about 2.4.",
             "In gradient elution the same logic holds with k replaced by k* and with compression-reduced widths. For crowded samples the practical order of attack is: change selectivity (organic solvent, additive, pH, temperature, ligand), then adjust k* (gradient time), and only then buy efficiency (longer column, smaller particles)."),
          r"R_s = \frac{t_{R,2} - t_{R,1}}{2\,(\sigma_1 + \sigma_2)}, \qquad R_s = \frac{\sqrt{N}}{4}\,\frac{\alpha - 1}{\alpha}\,\frac{k}{1 + k}\;\text{(isocratic)}",
          "Find the critical pair in the results table. Try (i) a longer column and (ii) a different organic solvent or additive, and compare the gain in Rs.", "basics"),
    _card("selectivity", "Selectivity: the levers that move peaks relative to each other",
          "Efficiency changes rescale all peak widths; selectivity changes move peaks relative to one another and are usually the most powerful way to separate a critical pair.",
          _p("- **Organic solvent:** acetonitrile, methanol and isopropanol interact differently with analytes (dipole, hydrogen bonding) and can reorder peaks.\n- **pH:** the strongest lever for ionisable small molecules, because the ionised and neutral forms are retained very differently.\n- **Ion-pairing additive:** TFA, formic acid and HFBA retain basic peptides to different degrees, so basic peptides move relative to neutral ones.\n- **Temperature:** changes selectivity most for ionisable analytes and for large solutes whose S shifts with temperature.\n- **Stationary phase:** C18, C8, C4 and phenyl differ in carbon load and in π-π interaction (phenyl).\n- **Gradient steepness:** analytes with different S change relative positions when tG changes, because their LSS lines cross.",
             "Practical strategy: change one variable at a time, keep a list of which pairs moved, and combine the changes that helped. A 'screening' of solvent × additive × temperature is often a better first move than a longer column."),
          None, "Pick the critical pair, then switch organic solvent (ACN to MeOH) and the additive (TFA to FA) separately and compare how Rs and the elution order respond.", "intermediate"),
    _card("peak_capacity", "Peak capacity",
          "Peak capacity is the number of peaks that could, at most, be placed side by side at Rs = 1 between the first and last retention times. Real mixtures resolve far fewer.",
          _p("In gradient work n_c ≈ 1 + tG / (4 σ̄), with σ̄ the average peak standard deviation in time units: gradient time divided by the typical 4σ peak width. It is an upper limit that assumes evenly spaced, equally wide peaks.",
             "Random mixtures resolve far fewer peaks than n_c because peaks cluster by chance (statistical overlap), so n_c must be several times larger than the number of components. In the app's model n_c grows with gradient time but with diminishing returns, because peaks broaden as the gradient becomes shallower (for a peptide-like analyte in a 5-95 % B gradient on the default 150 × 4.6 mm column the model gave about 220 at 20 min and about 290 at 40 min, not a doubling). More efficiency (a longer or better-packed column, higher temperature for large solutes) buys more capacity.",
             "Use n_c to compare methods (for example 30 min on a 150 mm column versus 10 min on a 50 mm UHPLC column) rather than as a guarantee of separating any particular mixture."),
          r"n_c = 1 + \frac{t_G}{4\,\bar{\sigma}}",
          "Double the gradient time and compare n_c: it increases by less than a factor of two.", "intermediate"),
    _card("plate_height", "Efficiency, plate height and the van Deemter / Knox curve",
          "Band broadening in the column is summarised by the plate height H = L/N. It has a minimum at an optimum flow; faster flows raise H through slow mass transfer, slower flows through diffusion along the column.",
          _p("N = (tR/σ)² in isocratic elution and H = L/N is the column length per theoretical plate. The van Deemter equation H = A + B/u + C u separates eddy dispersion (A: packing quality and particle size), longitudinal diffusion (B/u: matters at low flow) and mass-transfer resistance (C u: matters at high flow, grows with dp² and with slower diffusion). The Knox form uses reduced quantities, h = H/dp and ν = u dp/Dm, so columns of different particle size and solutes of different diffusivity fall on similar curves.",
             "Well-packed columns reach hmin ≈ 2-3 at ν of order 3; for 5 µm particles in a 150 × 4.6 mm column that corresponds to N of roughly 10-15 thousand for small molecules. In this app h is evaluated along the band's path (it changes with k and Dm as the gradient progresses) and gives the column variance; the Knox constants per solute class are generic engineering values, not fitted to a particular column.",
             "Smaller particles shift the optimum to higher flow and flatten the C branch, which is why UHPLC and core-shell particles keep efficiency at high speed, at the price of higher pressure (∝ 1/dp²)."),
          r"h = A\,\nu^{1/3} + \frac{B}{\nu} + C\,\nu, \qquad \nu = \frac{u\,d_p}{D_m}",
          "Plot van Deemter curves for a small molecule, a peptide and a protein: the minimum moves to lower flow as the analyte gets larger.", "intermediate"),
    _card("proteins_need_heat", "Why proteins need heat, short columns and wide pores",
          "Large solutes diffuse slowly, so at normal flow rates they run far to the right of the van Deemter minimum. Heat, wide pores, small or core-shell particles and lower flow bring them back.",
          _p("Diffusion coefficients fall with size (roughly ∝ M^(−1/3) for compact proteins). In the app's model a 66 kDa protein diffuses about 7 times more slowly than a 300 Da molecule and about 4 times more slowly than a 1 kDa peptide under the same conditions (the underlying correlations are good to roughly ±25 %). With Dm small, ν = u dp / Dm is large at ordinary flow and mass transfer dominates: at 1 mL/min on a 150 × 4.6 mm, 5 µm column the model gives h ≈ 20 for a 66 kDa protein versus ≈ 3 for a small molecule.",
             "Remedies, roughly in the order they are tried: (1) temperature of 60-80 °C where protein and column tolerate it: in the model Dm roughly doubles between 25 and 60 °C, viscosity and pressure fall, adsorption/desorption and conformer interconversion speed up (fewer split or broadened peaks) and recovery usually improves; (2) wide pores (about 300 Å or more) so the protein can enter the particle and diffuse in it; (3) core-shell or small particles to shorten the diffusion path; (4) short columns, which are often adequate because large-S solutes are focused by the gradient anyway; (5) lower flow when the instrument allows.",
             "Heat has limits: respect the column's temperature rating and the protein's stability, remember that acid plus heat can cleave labile bonds, and use an eluent pre-heater so the mobile phase enters the column at column temperature (a radial temperature gradient distorts peaks)."),
          None, "Plot van Deemter for a protein and move the temperature from 30 to 70 °C: at normal flow rates the curve drops and its minimum moves to higher flow.", "advanced"),
    _card("pore_size", "Pore size: 100 Å, 300 Å and beyond",
          "Almost all of a porous particle's surface is inside its pores, so the pores must be wide enough for the analyte to enter and move. Peptides above a few kDa and proteins need wide-pore (about 300 Å) packings.",
          _p("Retention happens mostly on the internal surface. A solute whose hydrodynamic diameter is a sizeable fraction of the pore diameter is partly excluded and diffuses slowly in the pores, and the bonded chains narrow the effective pore further. A compact protein of mass M has a dry-sphere diameter of about 2 × 0.0665 × M^(1/3) nm (protein density ≈ 1.35 g/cm³); hydrated diameters are typically 20-30 % larger. That gives roughly 4 nm for lysozyme (14 kDa) and 7 nm for serum albumin (66 kDa), against a nominal 10 nm pore in a '100 Å' packing.",
             "Rules of thumb (approximate and manufacturer-dependent): about 100-130 Å for small molecules and peptides up to a few kDa; about 300 Å for larger peptides and most proteins; 1000 Å or more (often polymeric or specially packed media) for very large proteins and assemblies.",
             "The price of wide pores is surface area: at a fixed pore volume the specific surface area scales as 1/dpore, so a 300 Å packing offers about one third of the surface (and loadability, and retention of small molecules) of a 100 Å one. Do not use wide-pore columns for small molecules unless you need to, and do not use 100 Å columns for proteins."),
          None, "Run a 66 kDa protein on the 100 Å and on the 300 Å column preset and compare peak widths and the advisor messages.", "intermediate"),
    _card("stationary_phase_choice", "Choosing the stationary phase: C18, C8, C4, phenyl, polymeric",
          "Shorter chains give weaker retention, which suits large hydrophobic molecules; phenyl phases add π-π selectivity; polymeric media tolerate extreme pH and high temperature.",
          _p("- **C18 (octadecyl):** the highest retention and the default for small molecules and for peptides up to a few kDa. Carbon load, end-capping and silica purity decide the peak shape of bases.\n- **C8:** noticeably lower retention (for small molecules often roughly half to two thirds of C18); useful when C18 over-retains hydrophobic compounds.\n- **C4:** short chains give weaker retention, faster desorption and often better recovery and peak shape for proteins and large hydrophobic peptides; usually combined with 300 Å pores.\n- **Phenyl:** π-π and dipole interactions change selectivity for aromatics; the effect is usually stronger with methanol than with acetonitrile, whose π electrons compete.\n- **Polymeric** (for example polystyrene-divinylbenzene): stable from about pH 1 to 13 and at higher temperatures, with lower plate counts than good silica but robust for peptide/protein preparative work and high-pH methods.",
             "Every silica phase has a pH and temperature window (generally about pH 2-8 and ≤ 60 °C for conventional silica; hybrid, sterically protected and polymeric phases extend it). Outside it the bonded phase hydrolyses (low pH, heat) or the silica dissolves (high pH, heat). The advisor checks your settings against the limits of the selected preset."),
          None, "Switch a protein from C18 to C4 at the same pore size and compare the elution %B and the peak widths.", "basics"),
    _card("organic_modifier", "Organic modifier: acetonitrile, methanol, isopropanol",
          "Acetonitrile is the default for peptides and proteins (low viscosity, low UV cutoff). Methanol is weaker and more viscous but offers different selectivity; isopropanol is strong and very viscous and is used for hydrophobic proteins.",
          _p("- **Acetonitrile:** UV cutoff about 190 nm, the lowest viscosity of the three (maximum about 1 cP in water mixtures at 25 °C), aprotic. The standard choice for 214 nm detection and low pressure.\n- **Methanol:** UV cutoff about 205 nm, protic (hydrogen-bond donor) and weaker eluting: roughly 1.2-1.3 times more methanol than acetonitrile is needed for similar retention (analyte-dependent). The methanol/water viscosity maximum is about 1.6 cP near 40 % methanol at 25 °C in the model, roughly 1.7 times the acetonitrile maximum, so pressure is correspondingly higher.\n- **Isopropanol:** a stronger eluent (less is needed), UV cutoff about 205 nm, viscosity maximum about 2.7 cP near 50 % (about 2.8 times acetonitrile). Use it hot and at lower flow; it improves elution and recovery of very hydrophobic peptides and proteins, often as a fraction of eluent B mixed with acetonitrile.",
             "Changing solvent is one of the strongest selectivity tools and can reorder peaks. The app expresses solvent strength through an acetonitrile-equivalent organic fraction with a scale factor per solvent, which is approximate."),
          None, "Switch acetonitrile to methanol and compare the pressure trace and the elution order.", "basics"),
    _card("ion_pairing", "Ion pairing: TFA vs formic acid vs HFBA",
          "At pH ≈ 2 basic groups are protonated and the additive's anion pairs with them. More hydrophobic anions (HFBA > TFA > formate) retain basic peptides more and sharpen peaks, but TFA and HFBA suppress electrospray MS signal.",
          _p("At the pH of 0.1 % TFA (about 2) the carboxylates of Asp, Glu and the C-terminus are largely protonated and neutral, while the N-terminus, Lys, Arg and His carry positive charges. The additive's anion pairs with these charges, neutralising them and adding a hydrophobic cap (CF3 or C3F7), which raises retention and, together with suppression of silanol interactions, sharpens peaks. Retention of basic peptides generally rises in the order formic acid < TFA < HFBA, and peptides rich in basic residues respond most.",
             "Concentrations: 0.1 % (v/v) corresponds to about 13 mM TFA, 26 mM formic acid and 7.7 mM HFBA (calculated from density and molar mass). Formic acid is a weaker acid and a much weaker ion-pairing agent, so peptide peaks are often broader, load capacity lower and retention shorter than with TFA; difluoroacetic acid is an intermediate compromise.",
             "Trade-offs: TFA gives the best peak shape for UV work but suppresses electrospray ionisation (strong gas-phase ion pairs; the extent depends on instrument and analyte) and absorbs strongly below about 220 nm. HFBA is stronger still, hard to wash out of LC and MS systems (dedicate hardware) and mainly used to retain very hydrophilic, basic peptides. TFA also remains as the counter-ion in lyophilised peptides (see the purification playbook)."),
          None, "Switch the additive from TFA to FA and compare retention and peak widths, then read the advisor's MS and baseline notes.", "intermediate"),
    _card("ph_ionisation", "Mobile-phase pH and ionisation (small molecules)",
          "The ionised form of an acid or base is far less retained than the neutral form, so retention changes sigmoidally with pH around the pKa. Work at least about two pH units away from the pKa for robust methods.",
          _p("For a monoprotic acid HA/A⁻ the observed retention factor is the population-weighted average given below; for a base replace pH − pKa by pKa − pH. Because the ionised form is often retained one to two orders of magnitude less than the neutral form, retention falls steeply within about ±1 pH unit of the pKa.",
             "Example: ibuprofen (pKa ≈ 4.4) is more than 98 % neutral at pH 2.5 and retained strongly, but less than 1 % neutral at pH 7 and elutes much earlier. For basic drugs the effect is reversed: they are retained as neutrals at high pH, which requires a pH-stable column. Near the pKa tiny pH errors (or the pH shift caused by organic solvent) give large retention changes, so use a buffer whose pKa is within ±1 of the eluent pH.",
             "Caveats: the pH refers to the aqueous eluent. In water/organic mixtures apparent pH and pKa values both shift (acid pKa values rise with organic content), so keep a safety margin. Peptides and proteins have many ionisable groups, but peptide RP-HPLC is usually run at low pH (TFA, formic acid); high pH (about 10) gives very different selectivity and is used for orthogonal fractionation on pH-stable columns."),
          r"k_{obs} = \frac{k_{HA} + k_{A^-}\,10^{\,pH - pK_a}}{1 + 10^{\,pH - pK_a}}",
          "Run the pH scan for the acids-and-bases mixture and note which compounds change retention between pH 2.5 and 7.", "intermediate"),
    _card("temperature", "Temperature",
          "Raising the column temperature lowers k, viscosity and pressure and raises diffusion; it also changes selectivity. For proteins it is often the most useful single parameter.",
          _p("Retention follows a van't Hoff relation, d ln k / dT = ΔH° / (R T²), where ΔH° is the (usually negative) enthalpy of transfer to the stationary phase. For |ΔH°| of 10-30 kJ/mol this is a decrease of k by about 1.3-4 % per °C near 300 K; peptides and proteins, with larger transfer enthalpies, often shift more. These are generic ranges and real values are analyte-specific. The app applies an approximate per-class van't Hoff correction relative to 25 °C: roughly −2 % per °C for small molecules, about −3 % for peptides and several per cent per °C for proteins (effective, unbenchmarked values).",
             "Viscosity falls by roughly 1.5-2.5 % per °C in typical aqueous-organic mixtures (model), which lowers back-pressure and raises diffusivity (efficiency, especially for large solutes). Selectivity can also change, most for ionisable compounds and for biomolecules whose conformation or S shifts with temperature, so temperature is a legitimate selectivity tool and must be controlled for reproducible methods.",
             "Practical limits: the column's temperature rating (generally ≤ 60 °C for conventional silica, higher for polymeric or stabilised phases), analyte stability (acid plus heat can cleave labile bonds) and eluent pre-heating: eluent entering a hot column at a lower temperature creates a radial temperature gradient and distorts peaks, mostly on wide-bore columns at high flow."),
          r"\frac{d\ln k}{dT} = \frac{\Delta H^{\circ}}{R\,T^{2}}",
          "Change the temperature from 30 to 60 °C and compare retention, selectivity, pressure and peak width for a mixture containing a protein.", "intermediate"),
    _card("sample_solvent", "Sample solvent and the strong-solvent effect",
          "The injected plug carries its own solvent. If it is stronger than the starting mobile phase, analytes are not focused at the column head and peaks broaden, front or split.",
          _p("Inside the plug, analyte retention is kinj = 10^(log kw − S φinj). If kinj ≫ 1 (weak sample solvent) the analyte is retained as soon as it enters the column and is focused into a narrow band at the inlet, even for large injection volumes. If φinj exceeds the starting φ and kinj approaches or falls below 1, part of the analyte travels with the plug, the injection band becomes wide, and distorted, fronting or split peaks appear, worst for early eluters.",
             "Typical culprits are peptides dissolved in DMSO, DMF, pure acetonitrile or HFIP because they are hydrophobic or poorly soluble. Fixes: dilute with the initial aqueous eluent as far as solubility allows (acid helps basic peptides), inject a smaller volume (a conservative starting point for strong solvents is about 1 % of V0 or less), start the gradient at a higher %B if the analytes are hydrophobic enough, or use an injection technique that mixes sample with aqueous eluent in the flow path (instrument-specific). The reverse also works: a weak sample solvent allows enrichment of dilute samples.",
             "The app penalises a stronger-than-initial sample solvent heuristically (injection variance scaled by ke/kinj, bounded), so treat it as a warning, not a quantitative width prediction."),
          r"k_{inj} = 10^{\,\log_{10} k_w - S\,\varphi_{inj}}",
          "Set the sample-solvent organic fraction above the starting %B and watch the widths of the early peaks.", "intermediate"),
    _card("equilibration", "Column equilibration and re-equilibration",
          "After a gradient the column must be returned to the starting composition and flushed long enough that every run starts from the same state. At least about 10 column volumes (V0) is a conservative target.",
          _p("At the end of a gradient the column is full of strong eluent. Before the next injection it needs a flush with the starting mobile phase: teq = n V0 / F. In this app one 'column volume' means V0, the mobile-phase volume in the column (about 65 % of the geometric volume π r² L). The advisor recommends n ≥ 10, which is 10 × 1.6 mL = 16 mL or about 16 min at 1 mL/min for a 4.6 × 150 mm column. Guidance in the literature commonly ranges from about 5 to 10 or more column volumes, and a shorter hold can work if you demonstrate reproducible retention.",
             "Signs of insufficient equilibration: the first injection after a break elutes at a different time from later ones, retention drifts in one direction over a sequence, and early peaks differ most. Ion-pairing and buffered eluents, additives that adsorb to the stationary phase, and protein columns (slow desorption of strongly bound material) may need longer. Some C18 phases lose retention after exposure to nearly 100 % aqueous eluent (dewetting); keep a few per cent organic solvent or use an aqueous-compatible phase.",
             "Use the time productively: a high-%B wash before the re-equilibration removes strongly retained material (see carry-over)."),
          r"t_{eq} = \frac{n_{CV}\,V_0}{F}",
          "Change the column dimensions or the flow rate and watch the re-equilibration time recommended by the advisor (10 V0) change; the simulation models a single run, so drift between runs must be tested at the bench.", "basics"),
    _card("backpressure", "Back-pressure, viscosity and column limits",
          "Pressure is proportional to flow, column length and eluent viscosity and inversely proportional to the square of the particle size. During a water/organic gradient the viscosity passes through a maximum.",
          _p("Darcy's law in the Kozeny-Carman form: ΔP = Φ η L u0 / dp², with Φ the flow resistance (about 500-1000 for well-packed beds), η the viscosity, L the length, u0 the linear velocity and dp the particle size. At the same L and u0, going from 5 µm to 1.7 µm particles raises the pressure by (5/1.7)² ≈ 8.7 times.",
             "Water/organic mixtures are more viscous than either pure component. In the model at 25 °C the maximum is about 0.97 cP near 20 % acetonitrile, 1.6 cP near 40 % methanol and 2.7 cP near 50 % isopropanol (pure water 0.89 cP), so pressure rises during the first part of a gradient, peaks and then falls. Higher temperature lowers viscosity (about 1.5-2.5 % per °C), which is one reason proteins are run hot with isopropanol.",
             "Keep the operating pressure comfortably below the weakest limit of column and instrument. The advisor warns above 80 % of it, to leave room for column ageing, frit clogging and the ±30 % uncertainty of the pressure model. A pressure that creeps up from run to run, independent of composition, indicates a blocked frit or guard."),
          r"\Delta P = \frac{\Phi\,\eta\,L\,u_0}{d_p^{2}}",
          "Switch the organic modifier to methanol and look at the pressure trace: the maximum rises and moves to a different %B.", "intermediate"),
    _card("detection_uv", "UV detection of peptides and proteins",
          "The peptide bond absorbs strongly at 205-220 nm, so 214 nm detects any peptide; 280 nm sees only Trp, Tyr (and cystine) and is selective but misses many peptides.",
          _p("Beer-Lambert: A = ε c l. At 214 nm every peptide bond contributes, plus several side chains (the aromatic ones most strongly), so the response scales roughly with chain length. At 280 nm the Pace-type estimate is ε ≈ 5500 M⁻¹cm⁻¹ per Trp, 1490 per Tyr and 125 per cystine; a peptide with none of these is invisible. 254 nm picks up aromatic residues and many small molecules, but its sensitivity for peptides is low.",
             "Trade-offs at 214 nm: mobile-phase additives (TFA, formate, acetate) and some solvents absorb there, so baselines are higher and drift during a gradient; use high-purity solvents and matched additive concentrations. The app computes peak area from the injected amount, an approximate ε at the detection wavelength and the flow rate, so heights are for relative comparison only."),
          r"A = \varepsilon\,c\,l",
          "Change the detection wavelength from 214 to 280 nm for a peptide mixture and see which peptides disappear.", "basics"),
    _card("peptide_retention", "What sets a peptide's retention?",
          "Composition (hydrophobic versus polar residues), chain length, terminal charges and the ion-pairing additive set retention; secondary structure and amphipathicity add effects that composition models miss.",
          _p("Additive residue-coefficient models (Guo et al. 1986, and later TFA and formic acid coefficient sets from Krokhin and co-workers) sum a coefficient per residue. In the Guo 0.1 % TFA set Trp, Leu, Phe, Ile, Met, Val and Tyr have the largest coefficients, whereas Lys, His, Asn, Arg, Gly, Ser, Asp and Gln are near zero or negative; the basic residues depend strongly on the ion-pairing additive. Terminal groups and chain length give corrections. The app uses such a model to estimate an elution composition and converts it to LSS parameters.",
             "Limits: composition models ignore sequence order and conformation. Amphipathic helices (with a hydrophobic face) can be retained more strongly than predicted, proline-containing peptides may show cis-trans isomers, and modifications matter (phosphorylation typically lowers retention). Predictions are good for ranking but are not benchmarked here: calibrate with two or three standards under your own conditions.",
             "Size also sets S (≈ 0.48 M^0.44, approximate), which controls how retention moves with gradient steepness."),
          None, "Calibrate the retention model with two standard peptides measured on your system and see how the predicted retention times for your target change.", "intermediate"),
    _card("scouting_lss", "Method scouting: two gradients give kw and S",
          "Running the same gradient at two different gradient times lets you solve for each analyte's log kw and S and then predict other gradients. Accuracy depends on how different the runs are and on knowing t0 and the dwell volume.",
          _p("Each run gives one retention time per analyte; two runs give two equations for the two LSS unknowns. A gradient-time ratio of about 3 (for example 10 and 30 min) is a common choice because it separates the information well while keeping runs short; closer ratios amplify the noise in S. t0 and the dwell time must be subtracted correctly, since errors in them appear directly as errors in S.",
             "Pitfalls: peak tracking between runs (elution order may change: use MS, standards, or peak shape and area), analytes eluting at the very start or in the final hold (they give only a bound on the parameters), LSS curvature that makes S from a narrow window mispredict outside it, and extra-column or dwell mismatches. The method-development tools flag such cases as 'extrapolated' or 'degenerate'.",
             "Use the fitted parameters to choose a shallow focused gradient or a two-dimensional (gradient time, temperature) optimisation, and always confirm with a real injection."),
          None, "Run the two scouting gradients in the method-development tools and compare the fitted S values with the model's own S.", "advanced"),
    _card("peptide_playbook", "Peptide purification playbook",
          "Scout analytically, focus the gradient around the target, scale up on the same chemistry, analyse fractions, pool and lyophilise. Remember that the product is usually a TFA salt.",
          _p("1. **Scout** on an analytical column with the same packing as the preparative column (C18, 100-300 Å depending on size, 0.1 % TFA, for example 5-95 % B in 20-30 min). Identify the target by mass (LC-MS or MALDI) and note the %B at which it elutes and which impurities flank it.\n2. **Focus** the gradient: a shallow ramp spanning roughly the target's elution %B ± a few to ten per cent. A common starting point is a slope 3-5 times shallower than the scouting gradient; optimise empirically. The aim is a larger k* for the critical pair.\n3. **Scale up** on the same stationary phase: keep the linear velocity (F_prep = F_analytical × (d_prep/d_analytical)² at the same column length) and keep the gradient constant in column volumes (tG·F/V0). Loading scales roughly with column cross-section, but find the real limit with a loading study: overloaded peaks turn triangular, shift earlier and merge with their neighbours. Dissolve the sample in the weakest solvent that keeps it soluble.\n4. **Collect and check:** allow for the delay between detector and fraction collector (delay time = V_delay / F), collect narrow fractions across the peak, analyse each by analytical HPLC and MS, then pool the fractions that meet the purity target.\n5. **Lyophilise:** dilute organic-rich pools with water so that they freeze properly, freeze and lyophilise.",
             "The product is generally a TFA salt. TFA counter-ions bind to the N-terminus and basic side chains, so the weighed mass overestimates the peptide (net peptide content is often well below 100 %), and residual TFA can interfere with some cell assays and structural work. Exchange to acetate or hydrochloride by ion exchange or by repeated lyophilisation from dilute acid (peptide-dependent), or purify with formic or acetic acid at the cost of resolution."),
          r"F_{prep} = F_{an}\left(\frac{d_{prep}}{d_{an}}\right)^{2}",
          "Pick a target peak, generate a focused gradient from it, and use the scale-up calculator for a 21.2 mm preparative column.", "intermediate"),
    _card("protein_rphplc", "Protein RP-HPLC: denaturation, recovery, carry-over",
          "RP-HPLC of proteins is a denaturing technique: expect unfolding, conformer broadening and stubborn adsorption, and counter them with heat, wide pores, short-chain phases and strong washes.",
          _p("- **Denaturation:** acidic, organic eluents unfold most proteins, so RP-HPLC is unsuitable when activity or native structure must be preserved (use SEC, IEX or HIC). It is well suited to purity checks, intact-mass analysis and subunit analysis (for example reduced antibody chains).\n- **Column:** wide pore (about 300 Å; larger for very big proteins); C4, or wide-pore C8/C18; core-shell or small particles for speed; polymeric media for robustness.\n- **Conditions:** 0.1 % TFA for the sharpest peaks (UV), formic or difluoroacetic acid for MS; 50-80 °C if protein and column tolerate it; shallow gradients.\n- **Recovery and peak shape:** slow kinetics, conformers and partial unfolding broaden or split peaks. Higher temperature, isopropanol or n-propanol in eluent B and a C4 phase help. Poor recovery shows up as ghost peaks in later blanks.\n- **Carry-over:** proteins stick to injectors, frits and column heads. Run blanks, finish gradients with a strong wash (high %B, optionally with isopropanol), use a strong needle-wash solvent and inspect the first blank after each sample.\n- **Model caveat:** the app's protein retention is coarse (tertiary structure and hydrophobic footprint are ignored); use it to plan gradients and columns, not to predict exact elution."),
          None, "Compare a protein on a 300 Å C4 column at 30 °C and at 60 °C: peak widths, retention and pressure.", "advanced"),
    _card("lcms_compat", "LC-MS compatibility of mobile phases",
          "Use volatile additives at low concentration: formic acid, acetic acid, ammonium formate/acetate/bicarbonate. Avoid non-volatile buffers such as phosphate and be cautious with TFA and HFBA.",
          _p("Electrospray needs analytes to be charged and desolvated. Non-volatile salts (phosphate, borate, sodium, potassium) foul the source and suppress the signal, and strong ion-pairing agents (TFA, HFBA) hold analytes as neutral gas-phase pairs and raise surface tension, reducing the signal by amounts that depend on instrument and analyte.",
             "Options: 0.1 % formic acid (good ionisation; weaker peak shape for peptides on some columns); difluoroacetic acid as a compromise; ammonium formate (typically 5-10 mM) together with formic acid to improve peak shape and loadability at modest cost in MS response; reduced TFA; or post-column addition of a weak acid or alcohol to recover signal (instrument-specific). HFBA contaminates LC-MS systems for a long time, so dedicate hardware.",
             "Other points: use LC-MS-grade solvents and additives (plasticisers and metal ions create adducts); prefer 2.1 mm or narrower columns when sensitivity matters, since ESI response is largely concentration-dependent; and remember that the volatile high-pH buffer (ammonium bicarbonate/ammonia) requires a pH-stable column."),
          None, "Switch from TFA to FA and read the advisor's MS and baseline notes.", "intermediate"),
    _card("artefacts", "Common artefacts: ghost peaks, drift, carry-over",
          "Many peaks in gradient runs come from the system, not the sample: contaminants enriched from the weak eluent, drifting additive absorbance, and carry-over from earlier injections.",
          _p("- **Ghost peaks:** trace impurities in the aqueous eluent (water, additive) accumulate at the column head during equilibration at low %B and elute as the gradient rises. They appear in blank gradients, grow with the equilibration time or volume (not with the injection volume) and are largest at high detector sensitivity (214 nm). Fixes: fresh high-purity water and additives, clean dedicated glassware, a shorter low-%B equilibration if retention allows, a trap or guard in the aqueous line.\n- **Baseline drift at 214 nm:** TFA, formic acid and solvents absorb at low wavelength and their absorbance differs between A and B, so the baseline moves with %B. With TFA a common remedy is to balance the absorbance by using slightly less TFA in B than in A (a frequently used pair is about 0.1 % in A and 0.085 % in B; optimise empirically), plus subtracting a blank gradient.\n- **Carry-over:** part of an earlier sample appears in later blanks at its original retention time. Fixes: a stronger wash and needle wash, injection-valve maintenance and, for proteins and hydrophobic peptides, a high-organic or isopropanol-containing wash.\n- **Pump ripple and spikes:** baseline oscillations synchronous with the pump strokes point to air, a failing check valve or a mixer problem; spikes are usually bubbles or electrical noise.\n- **Late hump:** a rise at the end of the gradient usually means strongly retained contaminants being washed off, not detector drift."),
          None, "Compare the baseline drift predicted for TFA and for FA at 214 nm, then raise the detection wavelength and see how the advisor's baseline note changes.", "intermediate"),
    _card("peak_shape", "Peak shape: tailing, fronting and overload",
          "Tailing usually means secondary interactions or overload; fronting and splitting point to a strong sample solvent, a column void or too much volume.",
          _p("- **Tailing of bases:** protonated amines interact with ionised silanols (which appear above roughly pH 3.5-4.5). Remedies: low pH, an ion-pairing additive (TFA), a modern high-purity end-capped or charged-surface phase, lower sample load, higher temperature.\n- **Mass overload:** in RP the peak becomes triangular (steep front, sloping tail) and shifts earlier as the injected mass rises. Test by diluting 5-10 times: if shape and retention improve, the sample was overloaded.\n- **Volume overload and strong-solvent effects:** broad, fronting or split early peaks (see the sample-solvent card).\n- **Extra-column volume** (tubing, fittings, flow cell, detector time constant) broadens early peaks of narrow-bore and UHPLC columns most; in the app's model its time variance is (σV/F)², where σV is the standard deviation of the extra-column volume.\n- **All peaks split or distorted:** a blocked inlet frit or a column void (for example after a pressure shock or high-pH exposure).\n- **Asymmetry factor** As = b/a at 10 % of the peak height; values above about 1.5 deserve investigation, and many methods accept up to about 2 (method-dependent)."),
          None, "Increase the injection volume with a strong sample solvent and watch the widths of the early peaks. The app does not model mass overload, so test that at the bench by diluting the sample.", "intermediate"),
]

# --------------------------------------------------------------------------- #
# GLOSSARY
# --------------------------------------------------------------------------- #
GLOSSARY: Dict[str, str] = {
    "t0 (dead time)": "Time an unretained molecule needs to cross the column, t0 = V0/F; also called void time or hold-up time.",
    "V0 (void volume)": "Mobile-phase volume inside the column (about 0.6-0.7 of the geometric volume π r² L for fully porous particles). The advisor's 'column volume' for re-equilibration.",
    "tR (retention time)": "Time from injection to the apex of a peak; it includes the dead time t0.",
    "k (retention factor)": "(tR − t0)/t0: time spent in the stationary phase relative to time in the mobile phase. To first order independent of flow rate and column size.",
    "k0": "Retention factor at the initial composition of a gradient. k0 < 1 means the analyte is not focused at the column head and elutes near the void.",
    "ke (k at elution)": "Instantaneous retention factor of a band as it leaves the column in a gradient; it sets the width of the peak.",
    "k* (average retention factor)": "Retention factor of a band at mid-column in a gradient, k* = 1/(1.15 b). A rule-of-thumb target is about 2-5.",
    "α (selectivity)": "Ratio of the retention factors of two neighbouring analytes (≥ 1). Changed by solvent, pH, additive, temperature and stationary phase.",
    "Rs (resolution)": "Distance between two peak apexes divided by the mean 4σ width, Rs = Δ tR / (2(σ1 + σ2)). Rs ≥ 1.5 is baseline resolution for similar peaks.",
    "N (plate number)": "Efficiency measure, N = (tR/σ)² for an isocratic Gaussian peak. In gradients only an 'apparent' N can be defined.",
    "H (plate height)": "Column length per theoretical plate, H = L/N. Smaller is better.",
    "h (reduced plate height)": "H divided by particle size, dimensionless. Well-packed columns reach about 2-3 at the optimum velocity.",
    "ν (reduced velocity)": "u dp/Dm: linear velocity times particle size divided by the solute's diffusion coefficient. Large for proteins at ordinary flow.",
    "Van Deemter / Knox equation": "H (or h) versus flow: A (eddy dispersion) + B/u (longitudinal diffusion) + C u (mass-transfer resistance). Gives an optimum flow.",
    "Eddy dispersion (A term)": "Band broadening from the multiple flow paths through the packed bed; depends on packing quality and particle size.",
    "Longitudinal diffusion (B term)": "Band spreading by diffusion along the column axis; dominates at low flow rates and for small, fast-diffusing molecules.",
    "Mass-transfer resistance (C term)": "Broadening because solutes need time to move into and out of the particles and the bonded phase; grows with flow, dp² and slow diffusion.",
    "Dm (diffusion coefficient)": "Molecular diffusion coefficient in the mobile phase; falls with molecular size and rises with temperature and with lower viscosity.",
    "LSS (linear solvent strength)": "Model in which log k is linear in the organic fraction φ: log k = log kw − S φ. Basis of gradient prediction.",
    "kw": "Retention factor extrapolated to pure water (φ = 0) in the LSS model; usually not directly measurable.",
    "S": "Slope of log k versus φ in the LSS model; increases with molecular size (about 3-5 for small molecules, tens for proteins).",
    "φ (organic fraction)": "Volume fraction of organic solvent in the mobile phase (0-1). Not the same as %B unless eluent A is pure water and B is pure organic.",
    "%B": "Percentage of eluent B delivered by the pump. The actual organic fraction depends on what is in eluents A and B.",
    "b (gradient steepness)": "Dimensionless b = S Δφ t0/tG: decades of log k lost per column void time. Larger b means a steeper gradient.",
    "tG (gradient time)": "Duration of the ramp between the start and end compositions of a linear gradient.",
    "Dwell volume": "Volume between the solvent mixing point and the column inlet. It delays the gradient by VD/F and differs between instruments.",
    "Band compression (gradient focusing)": "Narrowing of bands in a gradient because the rear of a band meets stronger eluent than the front. Larger for large S.",
    "Peak capacity (nc)": "Maximum number of peaks that fit at Rs = 1 within the gradient, nc ≈ 1 + tG/(4σ). An upper limit for real mixtures.",
    "Isocratic elution": "Constant mobile-phase composition during the run.",
    "Gradient elution": "Organic fraction changes with time (usually increases) so that analytes of different hydrophobicity elute in one run.",
    "General elution problem": "No single isocratic composition elutes all components of a wide-polarity mixture with 1 < k < 10; solved by a gradient.",
    "Re-equilibration": "Flushing the column back to the starting composition after a gradient. At least about 10 V0 is a conservative target.",
    "Stationary phase (ligand)": "The bonded phase on the particle surface, for example C18, C8, C4, phenyl; the chain provides the hydrophobic surface that retains analytes.",
    "C18 (octadecyl)": "Bonded phase with 18-carbon chains; the most retentive common reversed phase and the default for small molecules and peptides.",
    "C4 (butyl)": "Short-chain phase with weaker retention and faster desorption; often preferred for proteins and large hydrophobic peptides.",
    "Phenyl phase": "Bonded phenyl groups that add π-π interaction; changes selectivity for aromatic analytes, most strongly with methanol.",
    "Polymeric phase": "Particles made of an organic polymer (for example polystyrene-divinylbenzene) rather than silica; usable at extreme pH and higher temperature.",
    "Silanol": "Si-OH group on the silica surface. Acidic silanols ionise above roughly pH 3.5-4.5 and can bind protonated bases (tailing).",
    "End-capping": "Reaction that converts residual silanols into small, less polar groups after the main ligand is bonded, to reduce secondary interactions.",
    "Carbon load": "Mass percent of carbon on the bonded silica; a rough indicator of ligand density and retentivity.",
    "Pore size": "Nominal pore diameter in Å (10 Å = 1 nm). About 100-130 Å for small molecules, about 300 Å for larger peptides and proteins.",
    "Fully porous particle": "Particle that is porous throughout; high surface area and loadability, longer diffusion path than core-shell.",
    "Core-shell (superficially porous)": "Particle with a solid core and a thin porous shell (a few tenths of a µm); shorter diffusion path, so higher efficiency at speed.",
    "Particle size (dp)": "Particle diameter in µm; efficiency improves with smaller dp, pressure rises as 1/dp².",
    "Hydrophobic (solvophobic) effect": "Driving force that expels non-polar surface from water and onto the bonded chains; the main retention mechanism in RP-HPLC.",
    "Ion pairing": "Association of a charged analyte (for example a protonated peptide) with an oppositely charged additive such as trifluoroacetate, which increases retention.",
    "TFA (trifluoroacetic acid)": "Strong acid and ion-pairing agent (0.1 % v/v is about 13 mM, pH about 2). Sharp peptide peaks, but MS signal suppression and UV absorbance below 220 nm.",
    "FA (formic acid)": "Weak acid (0.1 % v/v is about 26 mM, pH about 2.7). MS-friendly, but weaker ion pairing and broader peptide peaks than TFA.",
    "DFA (difluoroacetic acid)": "Acid with ion-pairing strength between formic acid and TFA; a compromise between peak shape and MS sensitivity.",
    "HFBA (heptafluorobutyric acid)": "Strong, hydrophobic ion-pairing agent that increases retention of basic peptides; contaminates LC-MS systems.",
    "Buffer": "Acid/base pair that resists pH change; effective within about ±1 pH unit of its pKa.",
    "pH": "Negative logarithm of the hydrogen-ion activity of the aqueous eluent. It sets the charge of acids, bases, silanols and peptide side chains, and therefore retention; most silica phases are stable only from about pH 2 to 8.",
    "pKa": "pH at which half of an ionisable group is ionised. Retention of acids and bases changes steeply within about ±1 unit of the pKa.",
    "logP / logD": "Logarithm of the octanol-water partition coefficient of the neutral form (logP) or of all forms at a given pH (logD). Correlates with retention.",
    "Apparent pH": "pH measured after adding organic solvent; differs from the aqueous pH, and analyte pKa values shift too, so keep a safety margin.",
    "UV cutoff": "Wavelength below which a solvent or additive absorbs too strongly (about 1 AU in a 1 cm cell) for sensitive detection.",
    "Volatile additive": "Additive that evaporates in the MS source (formic and acetic acid, ammonium formate/acetate/bicarbonate). Phosphate is not volatile.",
    "Ion suppression": "Reduction of the electrospray signal of an analyte by co-eluting substances or by strongly ion-pairing additives such as TFA.",
    "Strong-solvent effect": "Distorted or split peaks (early ones most) when the sample solvent is stronger than the starting mobile phase.",
    "Extra-column volume": "Volume of injector, tubing, fittings and detector cell outside the column, which broadens peaks, most for narrow-bore columns.",
    "Detector time constant": "Electronic smoothing of the detector signal; a large value broadens and lowers narrow peaks.",
    "Asymmetry / tailing factor": "Measure of peak symmetry (rear half-width over front half-width at a given height). Values above about 1.5-2 usually need investigation.",
    "Mass overload": "Too much analyte mass for the column: peaks turn triangular and shift earlier. Fixed by diluting or using a larger column.",
    "Volume overload": "Injection volume too large (especially in a strong solvent) so that the injection band itself is wide.",
    "Ghost peak": "Peak not from the sample, often caused by impurities enriched from the weak eluent during equilibration; visible in blank gradients.",
    "Carry-over": "Appearance of a previous sample's analyte in later runs, typical for hydrophobic peptides and proteins.",
    "Baseline drift": "Slow baseline change during a gradient, caused for example by differing UV absorbance of eluents A and B at low wavelength.",
    "Blank run": "Injection of sample solvent only (or no injection) used to find ghost peaks, drift and carry-over.",
    "Focused gradient": "Shallow gradient segment placed around the elution %B of the target to increase k* and resolution for purification.",
    "Scale-up": "Transfer from analytical to preparative column keeping linear velocity (flow ∝ d²) and gradient length in column volumes.",
    "Fraction collection delay": "Time (delay volume divided by flow) between the detector and the fraction collector; must be allowed for when collecting peaks.",
    "Lyophilisation": "Freeze-drying: removal of water (and volatile eluents) from frozen pooled fractions to obtain the peptide as a solid.",
    "TFA salt": "Peptide form after purification in TFA: counter-ions bound to basic sites add mass, so net peptide content is below 100 %.",
    "Net peptide content": "Mass fraction of the lyophilised powder that is actual peptide (the rest is counter-ions and water).",
    "On-column denaturation": "Unfolding of a protein by organic solvent, low pH and surface contact; RP-HPLC does not preserve native structure.",
    "Hydrophobic footprint": "The non-polar surface area a protein presents to the stationary phase; sets its retention and S but is ignored by the app's coarse model.",
    "On/off behaviour": "Very large S (typical of proteins): retention collapses over a narrow range of organic fraction, so the protein elutes sharply once a critical %B is reached.",
    "Back-pressure": "Pressure drop across the column (plus system), proportional to flow, length and viscosity and inversely to dp².",
    "Viscosity maximum": "Water/organic mixtures are most viscous at intermediate composition (about 20 % ACN, 40 % MeOH, 50 % IPA at 25 °C), so pressure peaks mid-gradient.",
    "Wash step": "High-%B segment at the end of a gradient to remove strongly retained material before re-equilibration.",
    "Guard column": "Short cartridge in front of the analytical column that traps particulates and strongly retained contaminants.",
    "Dewetting (phase collapse)": "Loss of retention after exposure to nearly 100 % aqueous eluent on some C18 phases; reversed by flushing with organic solvent.",
}

# --------------------------------------------------------------------------- #
# QUIZ  (explanations name the reason and why the distractors fail)
# --------------------------------------------------------------------------- #
def _q(topic: str, question: str, options: List[str], answer_index: int, explanation: str) -> dict:
    return {"question": question, "options": options, "answer_index": answer_index, "explanation": explanation, "topic": topic}


QUIZ: List[dict] = [
    _q("retention", "A peptide elutes at 12.4 min isocratically on a column whose dead time is t0 = 1.6 min. What is its retention factor k?",
       ["7.75", "6.75", "10.8", "0.15"], 1,
       "k = (tR − t0)/t0 = (12.4 − 1.6)/1.6 = 6.75. The value 7.75 is tR/t0 = 1 + k (the dead time was not subtracted), 10.8 is the net retention time in minutes rather than a dimensionless ratio, and 0.15 is its inverse."),
    _q("lss", "You lower the isocratic acetonitrile content for a peptide (S = 10) from 30 % to 25 %. By roughly what factor does k change?",
       ["k rises about 1.5-fold", "k rises about 10-fold", "k rises about 3.2-fold", "k falls about 3.2-fold"], 2,
       "In the LSS model Δlog k = S Δφ = 10 × 0.05 = 0.5, a factor 10^0.5 ≈ 3.2, and a weaker eluent raises k. A five-point change is already large for a peptide, which is why isocratic conditions for peptides are so unforgiving."),
    _q("gradient", "You halve the gradient time (30 to 15 min) on the same column, flow and %B range. What happens to the steepness b and the average retention factor k*?",
       ["b is unchanged because the flow is unchanged", "b halves and k* doubles", "b and k* both double", "b doubles and k* halves"], 3,
       "b = S Δφ t0/tG is inversely proportional to tG, so b doubles, and k* = 1/(1.15 b) halves. The flow is unchanged but the gradient volume tG·F is halved, which is what counts. Expect lower k*, a narrower elution window and usually lower resolution."),
    _q("proteins", "Why do large proteins often elute as sharp peaks within a narrow %B window, even in shallow gradients?",
       ["Their S is large, so k falls by orders of magnitude within a few per cent organic solvent, and gradient compression adds focusing",
        "They diffuse faster than peptides, so mass transfer in the column never broadens their bands noticeably at all",
        "They are too large for the pores, so they touch only the outer particle surface, which is extremely uniform",
        "TFA binds to the protein and makes it so polar that it is released at one precise solvent composition"], 0,
       "S grows with molecular size (about 0.48 M^0.44 in this app), so retention collapses within a few per cent of organic solvent and the band is focused. Proteins diffuse more slowly than peptides, not faster, and on a suitable wide-pore column they are not excluded."),
    _q("sample solvent", "A hydrophobic peptide is dissolved in 100 % DMSO and 50 µL is injected onto a 4.6 × 150 mm column starting at 5 % B. The early peaks front and split. What is the most appropriate first fix?",
       ["Lengthen the gradient from 30 to 60 min so that the early peaks have time to re-focus on the column",
        "Raise the detection wavelength to 254 nm so that the solvent front no longer disturbs the early peaks",
        "Dilute the sample with the weak starting eluent as far as solubility allows, or inject much less",
        "Switch from C18 to C4 so that the peptide is retained less strongly and the plug matters less"], 2,
       "In the strong solvent the analyte is barely retained inside the injected plug, so it is not focused at the column head (strong-solvent effect). Dilution with the weak starting eluent or a smaller injection restores focusing. A longer gradient, another wavelength or another ligand do not address the cause."),
    _q("pressure", "In a 5-95 % methanol/water gradient the back-pressure rises to a maximum around 40 % B and then falls. What explains this?",
       ["The packed bed compresses at intermediate organic content, which narrows the flow paths",
        "Analytes precipitate in the middle of the gradient and partly block the column inlet",
        "The pump's compressibility correction changes with composition and over-reports the pressure",
        "The viscosity of methanol/water mixtures passes through a maximum near 40 % methanol"], 3,
       "Methanol/water mixtures are most viscous around 40 % methanol (about 1.6 cP at 25 °C, versus 0.89 cP for water and 0.55 cP for methanol), and the pressure follows the viscosity along the gradient. With acetonitrile the maximum is much smaller (about 1 cP) and lies near 20 %."),
    _q("ion pairing", "You switch from 0.1 % TFA to 0.1 % formic acid to improve ESI-MS sensitivity. What do you typically expect for basic peptides on C18?",
       ["Longer retention and sharper peaks, because formate is the stronger ion-pairing agent",
        "Shorter retention and often broader peaks and lower loadability, but a stronger MS signal",
        "Essentially identical chromatography, since both acids set a similar pH and only the MS response differs",
        "Retention unchanged, but the ESI signal falls because formic acid is less volatile"], 1,
       "Formate pairs much more weakly with protonated basic groups than trifluoroacetate, so retention drops and peaks are often broader, while ESI response is usually better because TFA suppresses ionisation. Formic acid is volatile, so the last option is wrong."),
    _q("pH", "Ibuprofen (a carboxylic acid, pKa about 4.4) is run on C18 with an eluent at pH 2.5 and again at pH 7. What do you expect?",
       ["Much longer retention at pH 2.5, where it is mostly neutral", "Longer retention at pH 7, because the anion is more hydrophobic",
        "Identical retention, since pH matters only for peptides", "Longer retention at pH 7, because charged silanols attract it"], 0,
       "At pH 2.5 (two units below the pKa) ibuprofen is more than 98 % neutral and strongly retained; at pH 7 it is more than 99 % ionised and elutes much earlier. The anion is less hydrophobic, not more, and the effect applies to every ionisable compound."),
    _q("columns", "A 66 kDa protein gives a broad, low-recovery peak on a 100 Å C18 column. What is the most sensible change?",
       ["Lower the temperature to 20 °C to keep the protein from unfolding on the column",
        "Use methanol instead of acetonitrile, which is gentler on proteins and elutes them sharply",
        "Use a 100 Å column with smaller particles to shorten the diffusion path inside the pores",
        "Use a 300 Å C4 or C8 column and raise the temperature if the protein tolerates it"], 3,
       "A protein about 7 nm across is partly excluded from 10 nm pores and diffuses slowly in them. A wide-pore C4/C8 phase gives access and weaker adsorption, and heat speeds diffusion and desorption. Smaller particles with the same pores do not cure exclusion, cooling worsens the kinetics, and methanol is a weaker eluent that does not address the cause."),
    _q("equilibration", "A gradient on a 4.6 × 150 mm column (V0 about 1.6 mL) runs at 1 mL/min and returns to the start composition for only 2 min before the next injection. Early peaks drift from run to run. What is the most likely cause and fix?",
       ["The detector lamp is ageing, so replace the lamp and recalibrate the detector wavelength",
        "Incomplete re-equilibration: hold for about 10 V0 (roughly 16 min here) or prove a shorter time is stable",
        "The sample is degrading in the autosampler, so cool the tray to 4 °C and prepare fresh vials for every run",
        "The gradient is too shallow; shorten the ramp and use a steeper slope to stabilise the retention times"], 1,
       "Systematic drift of early peaks is the classic sign of incomplete re-equilibration: 2 min is only about 1.2 V0. At least about 10 V0 (16 min at 1 mL/min) is the conservative target. The other causes would not give a monotonic run-to-run drift."),
    _q("resolution", "A critical pair has Rs = 0.8 in a 30 min gradient on a 150 mm column and you need Rs of at least 1.5. Which single change is the most promising?",
       ["Double the column length from 150 to 300 mm, which doubles the plate number and the run time",
        "Increase the flow rate so that the peaks elute earlier and the bands have less time to broaden",
        "Change the selectivity, for example by switching the organic solvent, additive, temperature or ligand",
        "Halve the injection volume so that volume overload no longer broadens the peaks"], 2,
       "Rs must rise by about 1.9-fold. Doubling the length gives only √2 ≈ 1.41 at twice the time, a higher flow usually lowers efficiency, and a smaller injection helps only if the peaks were overloaded. A selectivity change can move the peaks apart much more: raising α from 1.02 to 1.05 multiplies (α − 1)/α by about 2.4."),
    _q("dwell", "A gradient method developed on a low-dwell UHPLC is run on an HPLC with a much larger dwell volume. Retention times shift later and the first two peaks lose resolution. Why?",
       ["The gradient arrives late, so poorly retained analytes spend extra time at the initial composition",
        "The larger dwell volume makes the gradient steeper, which compresses the retention window of the early peaks",
        "HPLC columns always have larger particles than UHPLC columns, so all retention times are longer",
        "Dwell volume only affects isocratic methods, so a difference between the columns must be responsible"], 0,
       "The programmed gradient arrives tD = VD/F late, so early analytes migrate during extra isocratic time and their spacing changes. Dwell volume delays the gradient rather than steepening it and is irrelevant for isocratic methods. Compensate with an initial hold of ΔVD/F."),
    _q("proteins", "A 25 kDa protein on a wide-pore C4 column (4.6 mm ID, 1 mL/min, 30 °C) gives a peak that is broad for its retention time because the plate height is high. Which change most directly lowers the plate height?",
       ["Lower the temperature to 20 °C to keep the protein folded and improve its recovery",
        "Raise the flow rate to 2 mL/min so that the protein spends less time on the column",
        "Raise the temperature to about 60 °C if the protein and column tolerate it",
        "Use a longer column of the same type, which gives the protein more length to equilibrate with the phase"], 2,
       "A protein's small diffusion coefficient puts it in the mass-transfer-limited regime, so its plate height lies well above the minimum. Heating raises Dm (roughly twofold between 25 and 60 °C in the model), speeds adsorption/desorption and lowers viscosity: in the model the reduced plate height of a 25 kDa protein falls by about 30 % between 30 and 60 °C. "
       "A longer column of the same type adds plates in proportion to its length but leaves the plate height unchanged (H = L/N): resolution gains only about √2 for twice the length at about twice the run time, and the peak is wider in time (about 1.4-fold in the model at the same %B per column volume). "
       "Doubling the flow raises the plate height when mass transfer dominates (by about 65 % in the model, even though the run is twice as fast), and cooling to 20 °C raises it too (by about 15 %)."),
    _q("detection", "A synthetic peptide containing no Trp, Tyr or cystine gives no peak at 280 nm, although MS shows that it was injected. What should you do?",
       ["Monitor at 214-220 nm, where the peptide bond absorbs",
        "Raise the detector gain at 280 nm to amplify the weak signal of the peptide",
        "Add more TFA to the eluent so that the peptide ionises and absorbs more strongly",
        "Use a shorter column so that the peptide elutes in a narrower, taller peak"], 0,
       "Without Trp, Tyr or cystine the absorptivity at 280 nm is essentially zero, so more gain only amplifies noise. The peptide bond absorbs strongly near 205-220 nm, so 214 nm detects any peptide (with the baseline caveats of low-UV detection)."),
    _q("artefacts", "A blank gradient shows reproducible peaks whose areas grow when the column is held longer at the starting composition before the run. What is the best explanation?",
       ["Carry-over from the previous injection, which builds up while the column sits idle between runs",
        "Contaminants in the aqueous eluent concentrate at the column head at low %B and elute in the gradient",
        "Lamp instability that produces reproducible spikes whenever the lamp energy is low at the start",
        "Bleed of the C18 phase, which is released as the organic content rises and then adsorbs again"], 1,
       "Peaks that scale with the equilibration time, not with the injection, come from the eluent: impurities from water or additives accumulate on the column at low %B and elute as the gradient rises. Carry-over does not depend on equilibration time, and lamp noise is not reproducible peaks."),
    _q("baseline", "At 214 nm with 0.1 % TFA in both A and B, the baseline rises steadily during a 5-95 % B gradient. Which measure is commonly used to reduce this?",
       ["Increase the flow rate so that the absorbing baseline is swept out of the flow cell more quickly",
        "Add 10 mM phosphate to eluent A so that the absorbance of the aqueous phase is buffered",
        "Put slightly less TFA in B than in A (about 0.085 % versus 0.1 %) or subtract a blank gradient",
        "Reduce the injection volume so that less sample solvent reaches the flow cell"], 2,
       "TFA absorbs near 214 nm and its absorbance differs between the aqueous and organic eluents, so equal concentrations give a sloping baseline. A slightly lower concentration in B balances it (tune empirically) and a blank-gradient subtraction removes the remainder. Flow and injection volume do not change the solvent absorbance, and phosphate would change the ion pairing."),
    _q("scale-up", "An analytical method on a 4.6 mm ID column at 1.0 mL/min is scaled to a 21.2 mm ID column of the same length and packing. What flow gives the same linear velocity?",
       ["About 4.6 mL/min", "About 21 mL/min", "About 98 mL/min", "1.0 mL/min"], 1,
       "Linear velocity is flow divided by cross-sectional area, so the flow scales with d²: (21.2/4.6)² ≈ 21.2, giving about 21 mL/min. Scaling with the diameter ratio (4.6 mL/min) would leave the velocity about five times too low; 98 mL/min multiplies the two ratios."),
    _q("lss", "Two proteins elute in the order A then B in a 20 min gradient but B then A in a 60 min gradient on the same column. Which explanation fits?",
       ["Their dead times differ, so the gradient delay is different for each of the two proteins",
        "The detector response is non-linear, so the peak apexes move when the concentration changes",
        "The dwell volume changed between the runs, which shifts all retention times by the same amount",
        "Their S values differ, so their log k versus φ lines cross and the order can flip"], 3,
       "In log k = log kw − S φ, analytes with different S have lines that cross; changing the gradient time changes where each band elutes along those lines and can flip the order. t0 is the same for both analytes, dwell volume is a property of the system and detector response does not move retention times."),
    _q("pressure", "A UHPLC column (1.7 µm) runs at about 70 % of the pressure limit with acetonitrile/water. A colleague switches to methanol/water to save cost, keeping flow and temperature. What do you expect?",
       ["Pressure falls, because methanol is less viscous than acetonitrile",
        "The peak pressure rises by roughly 1.5-1.7 times and probably exceeds the limit",
        "No change, because only the particle size determines the pressure",
        "Pressure rises only at the very end of the gradient, where the methanol content is highest"], 1,
       "Methanol/water peaks at about 1.6 cP against about 1 cP for acetonitrile/water, a ratio near 1.7 in the model; 0.7 × 1.7 is about 1.2 times the limit. You would have to lower the flow, raise the temperature or return to acetonitrile."),
    _q("peptide playbook", "A scouting gradient (5-95 % B in 20 min) shows the target peptide at 34 % B with an impurity just before it. What is the sensible next step for purification?",
       ["Run isocratically at 34 % B, the composition at which the target peptide elutes",
        "Run an even steeper gradient so that the peaks become sharper and the run shorter",
        "Run a shallow focused gradient bracketing about 34 % B, several times longer than the scouting ramp",
        "Inject ten times more sample in the scouting gradient to see the impurity better"], 2,
       "A focused gradient several times shallower than the scouting slope, spanning a few to ten %B around the elution point, raises k* and therefore the resolution of the critical pair. Isocratic elution is unforgiving for peptides (k changes about tenfold per 10 % B when S is about 10), steeper gradients reduce resolution, and a larger scouting load says nothing about prep resolution."),
    _q("peptides", "A peptide purified in 0.1 % TFA and lyophilised weighs 10.0 mg. HPLC and MS purity are excellent, but the activity at the concentration calculated from this weight is lower than expected. What is the most likely contributor?",
       ["Net peptide content below 100 % because of TFA counter-ions and bound water",
        "The peptide aggregated during lyophilisation, so part of it is no longer active",
        "UV detection at 214 nm overestimated the peptide concentration of the stock solution",
        "A purity of 98 % by HPLC means that the other 2 % of the powder is water"], 0,
       "Lyophilised peptides carry TFA counter-ions on the N-terminus and basic side chains plus bound water, so net peptide content is typically well below 100 % even for a chromatographically pure peptide. Residual TFA can also affect some cell assays. HPLC area % is not mass content."),
    _q("carry-over", "After injecting a very hydrophobic peptide (eluting at about 60 % B), a blank run shows a small peak at the same retention time. Which change targets the problem most directly?",
       ["Lower the starting %B so that more of the peptide is retained at the start of the gradient",
        "Reduce the column temperature so that the peptide stays on the column during the wash",
        "Lengthen the re-equilibration at 5 % B before the next injection so the column is clean",
        "Add a stronger wash: longer high-%B hold (with isopropanol) and a stronger needle wash"], 3,
       "The analyte was not removed from the injector or column. A longer and stronger high-organic wash plus a stronger needle wash attack that directly. A lower starting %B, cooling or a longer equilibration at 5 % B cannot remove material that sticks at 60 % B."),
    _q("retention", "A small polar compound elutes at about 1.1 t0 in a gradient that starts at 5 % B. Which change is most likely to retain it better?",
       ["Lower the starting %B (even to 0-2 % on an aqueous-compatible column) or use a more retentive phase",
        "Raise the starting %B to 20 % so that the compound is carried through the column faster",
        "Raise the column temperature so that the compound interacts more strongly with the phase",
        "Use a much steeper gradient so that the compound is focused at the head of the column"], 0,
       "k0 is about 0.1: at 5 % B the compound hardly interacts with the phase. More water at the start, or a more retentive phase, raises k. A higher starting %B or temperature lowers k, and gradient steepness does not change k0."),
    _q("columns", "Which operating condition is most likely to destroy a conventional silica-based C18 column quickly?",
       ["0.1 % TFA in water/acetonitrile at 30 °C and 1 mL/min on conventional silica C18",
        "0.1 % formic acid in water/acetonitrile at 40 °C and 1 mL/min on conventional C18",
        "50 % acetonitrile in water at 25 °C and 1 mL/min, run continuously on silica C18",
        "10 mM ammonium bicarbonate at pH 10 and 60 °C on conventional silica C18"], 3,
       "Silica dissolves quickly in alkaline eluents, much faster when hot; conventional silica C18 is generally specified for about pH 2-8 and up to about 60 °C. pH 10 at 60 °C is outside both limits (use a hybrid or polymeric column for such conditions). The other conditions are normal."),
    _q("lc-ms", "Your LC-MS peptide signal is weak with 0.1 % TFA. Which change typically helps most with the smallest loss in chromatographic quality?",
       ["Add 0.1 % HFBA to the eluent, which gives even sharper peaks for basic peptides",
        "Switch to 20 mM phosphate buffer, which is transparent in the low UV and gives sharp peaks",
        "Switch to formic acid (or difluoroacetic acid as a compromise) and accept slightly broader peaks",
        "Increase the TFA concentration to 0.5 % so that the peptides are ionised more completely"], 2,
       "Formic acid suppresses ionisation much less than TFA, and difluoroacetic acid sits in between for peak shape. HFBA and more TFA suppress more, and phosphate is non-volatile and unsuitable for MS."),
    _q("gradient", "You move a method to a column with half the void volume V0 (same chemistry) and keep the flow rate. To keep the same gradient steepness b, how should the gradient time change?",
       ["Double it", "Keep it the same", "Quadruple it", "Halve it"], 3,
       "b = S Δφ t0/tG and t0 = V0/F halves at the same flow, so tG must halve to keep b constant (tG·F/V0 constant). Keeping tG would make the gradient twice as shallow."),
]

# --------------------------------------------------------------------------- #
# TROUBLESHOOTING
# --------------------------------------------------------------------------- #
def _t(symptom: str, category: str, causes: List[str], checks: List[str], fixes: List[str]) -> dict:
    return {"symptom": symptom, "category": category, "likely_causes": causes, "checks": checks, "fixes": fixes}


TROUBLESHOOTING: List[dict] = [
    _t("Back-pressure rises steadily over a sequence of injections", "pressure",
       ["Particulates from samples or eluents blocking the inlet frit or guard", "Hydrophobic peptide or protein precipitating on injection", "Buffer salt or contaminant build-up", "Microbial growth in an old aqueous eluent"],
       ["Disconnect the column and check the system pressure alone", "Compare pressure with the column's initial value at the same composition, flow and temperature", "Inspect the guard column and inline filter"],
       ["Filter or centrifuge samples (0.2 µm)", "Use a guard column and inline filter; replace them first", "Reverse-flush or replace the inlet frit only if the manufacturer allows it", "Make fresh aqueous eluent; do not top up old bottles"]),
    _t("Back-pressure peaks in the middle of a methanol (or isopropanol) gradient", "pressure",
       ["Expected viscosity maximum of water/organic mixtures (methanol near 40 %, isopropanol near 50 %)", "Cold column (viscosity rises as temperature falls)", "High flow for the particle size"],
       ["Compare the shape of the trace with the viscosity curve and the model's pressure trace", "Check headroom against the column and instrument limits"],
       ["Lower the flow or raise the temperature", "Switch to acetonitrile if the selectivity allows", "Narrow the %B range or use larger particles"]),
    _t("Pressure jumps or spikes when the gradient reaches high organic content", "pressure",
       ["Buffer salts (for example phosphate) precipitating in high acetonitrile", "Protein or peptide precipitating from the sample", "Partly blocked frit releasing material"],
       ["Look for white deposits at fittings and the pump outlet", "Check whether a non-volatile buffer is in use and at what concentration"],
       ["Flush with water-rich eluent before switching to organic", "Lower the buffer concentration or the final %B, or use a volatile additive", "Reduce the sample load or change the sample solvent"]),
    _t("Pressure oscillates in step with the pump strokes and the baseline shows ripple", "pressure",
       ["Air in a pump head", "Sticky or failing check valve", "Worn piston seal", "Poor degassing"],
       ["Watch the pressure trace for a periodic pattern", "Check for bubbles in the inlet line"],
       ["Purge or prime the pump (isopropanol helps to dislodge air)", "Degas the eluents", "Clean or replace the check valve and seals"]),
    _t("Pressure is low or zero and no flow reaches the detector", "pressure",
       ["Leak at a fitting or pump seal", "Empty reservoir or blocked inlet filter", "Air lock in the pump"],
       ["Look for drips and salt crusts", "Check the reservoir level and the inlet frit", "Measure the flow at the column outlet"],
       ["Tighten or replace fittings", "Refill and prime the pump", "Replace the seals if leaking"]),
    _t("Retention times drift in one direction over a sequence (early peaks most)", "retention",
       ["Incomplete re-equilibration between runs", "Evaporation of acetonitrile or TFA from the eluent bottles", "Uncontrolled column temperature", "Slow loss of bonded phase on an aged column"],
       ["Compare the first and later injections", "Prepare fresh eluents and compare", "Check the column oven setpoint and the room temperature"],
       ["Lengthen the re-equilibration to at least 10 V0 (the advisor gives the minutes)", "Cap the bottles and prepare eluents consistently", "Thermostat the column and pre-heat the eluent", "Replace the column if the standard retention has fallen"]),
    _t("The first injection after a break elutes at a different time from later ones", "retention",
       ["Column not equilibrated with the eluent", "Additive (TFA, ion-pair reagent) still adsorbing to the phase", "Solvent change from storage conditions"],
       ["Run several blank gradients and see when retention stabilises", "Compare with the same column after an overnight idle"],
       ["Condition with at least 10-20 V0 of the starting eluent, or two or three blank gradients", "Always run a conditioning injection at the start of a sequence"]),
    _t("Retention is suddenly lost after holding the column in almost 100 % aqueous eluent", "retention",
       ["Dewetting (phase collapse) of a C18 phase in 100 % water", "Pump stopped with the column in water for long"],
       ["Check whether retention returns after flushing with organic solvent", "Ask whether the loss followed a pump stop or a long idle period with water in the column"],
       ["Flush with 80-100 % organic solvent for 10-20 V0, then re-equilibrate", "Keep at least a few per cent organic solvent or choose an aqueous-compatible phase"]),
    _t("The same method gives different retention and selectivity on another instrument", "retention",
       ["Different dwell volume (gradient delay)", "Different column temperature or eluent pre-heating", "Different mixing accuracy at low %B", "Different column lot"],
       ["Measure the dwell volume of both systems", "Check the actual column temperature", "Run a standard on the same column on both instruments"],
       ["Add or remove an initial hold of ΔVD/F to match the gradient arrival time", "Match temperature and pre-heater settings", "Use the same column and lot where possible"]),
    _t("All peaks shift by about the same fraction (all earlier or all later)", "retention",
       ["Flow-rate error (leak, pump fault)", "Wrong mobile-phase composition", "Different column temperature"],
       ["Collect the column effluent for a timed interval to measure the true flow", "Check whether the t0 marker moved by the same fraction"],
       ["Repair the leak or service the pump", "Re-prepare the eluents", "Correct the temperature"]),
    _t("Peptide retention changes after preparing fresh mobile phase", "retention",
       ["Different additive concentration (for example 0.08 % instead of 0.1 % TFA)", "Aged or evaporated additive in the old bottle", "Different pH of a buffer"],
       ["Prepare the eluent by volume in the same way every time and compare with a standard peptide", "Check the pH of buffers before adding organic solvent"],
       ["Standardise the preparation (volume, order, same lot)", "Do not top up bottles", "Use calibration peptides to check the system"]),
    _t("Early peaks front or split when the sample is dissolved in 100 % DMSO or another strong solvent", "peak shape",
       ["Strong-solvent effect: the analyte is not focused at the column head", "Large injection volume in a strong solvent", "Sample solvent immiscible or very viscous"],
       ["Dilute the sample 1:1 or 1:4 with the starting eluent and re-inject", "Reduce the injection volume and compare"],
       ["Dilute with the aqueous starting eluent as far as solubility allows", "Inject much less (a conservative start is about 1 % of V0 or less)", "Raise the starting %B if the analytes are hydrophobic enough"]),
    _t("Broad peaks for a large peptide or protein on a 100 Å column", "peak shape",
       ["Pores too small: partial exclusion and slow diffusion", "Flow too fast for the solute's diffusion coefficient", "Temperature too low", "Slow adsorption/desorption kinetics on a long-chain phase"],
       ["Compare with a 300 Å column", "Repeat at higher temperature and lower flow"],
       ["Use a wide-pore (about 300 Å) packing, C4 or C8 for proteins", "Raise the temperature if the sample and column allow", "Use core-shell particles or reduce the flow"]),
    _t("Basic peptides or amines tail", "peak shape",
       ["Interaction with ionised silanols", "Weak ion pairing (formic acid instead of TFA)", "Trace metals in the system or silica", "Mass overload"],
       ["Dilute the sample 10-fold and compare the shape", "Compare 0.1 % TFA with 0.1 % formic acid"],
       ["Use low pH and a stronger ion-pairing additive if MS allows", "Use a modern high-purity, end-capped or charged-surface column", "Raise the temperature and lower the load"]),
    _t("Peaks become triangular and shift earlier as more sample is injected", "peak shape",
       ["Mass overload of the stationary phase", "Sample too concentrated or volume too large"],
       ["Inject 1/5 and 1/10 of the mass and compare shape and retention", "Check whether the retention time moves earlier as the injected mass increases"],
       ["Reduce the injected mass or use a larger column", "In preparative work accept some overload but keep the critical pair resolved"]),
    _t("All peaks split, shouldered or broadened after a pressure shock or long use", "peak shape",
       ["Void at the column inlet", "Partly blocked inlet frit", "Damaged guard or connection"],
       ["Replace the guard column and fittings and compare", "Check whether a neutral marker also splits"],
       ["Replace the frit, guard or column", "Avoid pressure shocks and high-pH exposure of silica"]),
    _t("Peaks are broader than expected for a UHPLC column", "peak shape",
       ["Extra-column volume: long or wide tubing, large flow cell, dead volume in fittings", "Detector time constant or data rate too slow", "Injection volume too large"],
       ["Compare with a very short low-volume connection in place of the column", "Check the detector settings"],
       ["Shorten and narrow the tubing and use proper low-dead-volume fittings", "Use a smaller flow cell and a faster response setting", "Reduce the injection volume"]),
    _t("Peak distortion at high temperature or high flow on a wide-bore column", "peak shape",
       ["Thermal mismatch: the eluent enters the column cooler than the column", "Radial temperature gradient"],
       ["Compare with a lower temperature or with a pre-heater in the flow path", "Check whether the distortion grows with temperature and flow rate and is worst for early peaks"],
       ["Use an eluent pre-heater or a column oven with a heat exchanger", "Lower the temperature or the flow"]),
    _t("Baseline rises (or falls) steadily during the gradient at 214 nm with TFA", "baseline",
       ["TFA absorbs more strongly in the organic eluent than in water", "Unbalanced TFA concentrations in A and B", "Impurities in the solvents"],
       ["Run a blank gradient and plot the baseline", "Compare detection at 214 and 230 nm"],
       ["Use slightly less TFA in B than in A (for example 0.085 % versus 0.1 %; tune empirically)", "Subtract a blank gradient", "Use higher-purity solvents or a longer wavelength if the sensitivity allows"]),
    _t("Ghost peaks appear in blank gradients", "baseline",
       ["Impurities in the aqueous eluent or additive concentrated on the column at low %B", "Contaminated glassware or bottles", "Carry-over from an earlier sample"],
       ["Run a blank gradient after different equilibration times: ghost peaks grow with the equilibration time", "Run a blank with no injection"],
       ["Prepare fresh high-purity water and additives", "Shorten the equilibration at low %B if retention allows", "Use a trap or guard in the aqueous line and clean the bottles"]),
    _t("Noisy baseline with spikes or random jumps", "baseline",
       ["Air bubbles in the flow cell or pump", "Failing lamp or dirty flow cell", "Poorly degassed eluent", "Electrical interference"],
       ["Look at the lamp energy and the age of the lamp", "Check for bubbles after the detector"],
       ["Degas the eluents and purge the system", "Flush or replace the flow cell and lamp", "Use a back-pressure restrictor after the detector"]),
    _t("A hump or rising baseline at the end of the gradient", "baseline",
       ["Strongly retained contaminants being washed off", "Impurities in eluent B", "Column bleed or phase degradation"],
       ["Compare with a fresh B eluent and a different column", "Check whether the hump appears in blank runs"],
       ["Add a high-%B wash and clean the column", "Use higher-purity organic solvent", "Replace the column if the bleed persists"]),
    _t("No peak for a peptide at 280 nm", "sensitivity",
       ["The peptide has no Trp or Tyr (nor cystine)", "Amount injected too low"],
       ["Check the sequence for Trp, Tyr and Cys", "Inject at 214 nm"],
       ["Detect at 214-220 nm", "Use MS or another detector if low-UV baselines are a problem"]),
    _t("Peak areas are low or irregular for hydrophobic or sticky peptides", "sensitivity",
       ["Adsorption to vials, caps or tubing", "Precipitation or poor solubility in the sample solvent", "Peptide loss in the autosampler wash"],
       ["Inject the same sample repeatedly from different vial types", "Compare with a sample in a more organic or acidified solvent"],
       ["Use low-binding vials", "Add organic solvent or acid to the sample diluent", "Check recovery with a spiked standard"]),
    _t("Weak MS signal when TFA is in the mobile phase", "sensitivity",
       ["Ion suppression by strong ion-pair formation and high surface tension", "Non-volatile additive in the eluent"],
       ["Compare the signal with 0.1 % formic acid", "Check whether phosphate or non-volatile salts were used"],
       ["Switch to formic acid or difluoroacetic acid", "Lower the TFA concentration", "Add a weak acid post-column (instrument-specific)"]),
    _t("A peak at the analyte's retention time appears in a blank after a hydrophobic peptide", "carryover",
       ["Hydrophobic peptide stuck in the injector, needle seat or column head", "Wash solvent too weak"],
       ["Run several consecutive blanks: carry-over decreases step by step", "Vary the needle wash composition and compare"],
       ["Add a high-%B (optionally isopropanol) wash at the end of the gradient", "Use a stronger needle wash (organic plus acid)", "Service the injection valve rotor seal and needle seat"]),
    _t("A protein appears in every following blank", "carryover",
       ["Irreversible adsorption to injector parts, frits and the column head", "Insufficient wash at the end of the gradient"],
       ["Run a blank gradient after a long wash and compare", "Check whether the carry-over peak is broad (a slow bleed)"],
       ["Wash with isopropanol-containing eluent at high temperature", "Use a C4 phase and a stronger needle wash", "Replace guard and frits"]),
    _t("A very polar peptide elutes at or near the void volume", "peptide",
       ["Starting %B too high (k0 < 1)", "Very hydrophilic sequence with little ion pairing", "Sample solvent too strong"],
       ["Check k0 and the elution %B in the simulation", "Start at 0-2 % B and compare"],
       ["Start at a lower %B on an aqueous-compatible column", "Use a stronger ion-pairing agent such as HFBA", "Consider HILIC for very polar peptides"]),
    _t("A very hydrophobic peptide elutes very late, broad, or not at all", "peptide",
       ["Aggregation or precipitation on the column", "Too retentive phase (C18) for the peptide", "Gradient ends before the peptide elutes"],
       ["Check the final %B and the hold at the end", "Inject a solution in stronger organic solvent"],
       ["Use C4 or C8 and raise the temperature", "Add isopropanol to eluent B", "Extend the gradient to higher %B and add a wash"]),
    _t("A single pure peptide gives two or more peaks", "peptide",
       ["Slowly interconverting cis/trans proline isomers", "Oxidation (for example Met +16 Da), deamidation or other modification", "Disulfide dimer or scrambling", "Diastereomers from racemisation"],
       ["Check each peak by MS", "Raise the column temperature and see whether peaks coalesce"],
       ["Raise the temperature to merge conformers", "Reduce with TCEP if disulfides are the cause", "Improve synthesis, storage and handling to prevent oxidation"]),
    _t("A single protein elutes as several peaks or as a broad hump", "protein",
       ["Slowly interconverting conformers or partial unfolding", "Real heterogeneity (glycoforms, oxidation, truncation)", "Slow kinetics at low temperature"],
       ["Check each peak by MS", "Repeat at 60-70 °C and see whether peaks sharpen or merge"],
       ["Raise the temperature if tolerated", "Use a C4 phase and add isopropanol to B", "Use a shallower gradient"]),
    _t("Low recovery of protein from the column", "protein",
       ["Irreversible adsorption", "Precipitation on injection (near the pI or at high concentration)", "Pores too small"],
       ["Run a blank after the sample and look for the protein", "Inject a standard protein under the same conditions"],
       ["Use wide-pore C4 at 60-80 °C", "Add isopropanol or n-propanol to eluent B", "Reduce the load and change the sample solvent"]),
    _t("Resolution is much worse on the preparative column than on the analytical column", "prep",
       ["Gradient not scaled in column volumes", "Overload of mass or volume", "Strong-solvent injection at large volume", "Different packing or particle size"],
       ["Check tG·F/V0 and the linear velocity for both columns", "Inject a lower load on the prep column and compare"],
       ["Scale flow with d² and the gradient time with the column volume", "Reduce the load or inject in a weaker solvent", "Keep the same packing chemistry"]),
    _t("The fraction collector misses the front or back of the peak", "prep",
       ["Delay volume between the detector and the collector not accounted for", "Peak broadening in the delay tubing"],
       ["Measure the delay with a dye or a tracer injection", "Compare the collected fraction against the detector trace"],
       ["Enter the delay volume (delay time = V_delay/F) in the collector settings", "Collect wider windows or use slower fractionation"]),
    _t("Pooled fractions do not freeze or lyophilise well and leave a sticky film", "prep",
       ["Too much organic solvent in the pool", "Residual TFA and salts", "Peptide solution too concentrated"],
       ["Check the organic fraction of the pool", "Test a small aliquot"],
       ["Dilute the pool with water before freezing", "Freeze in a thin layer and lyophilise from smaller volumes", "Re-dissolve and lyophilise again if needed"]),
    _t("Recovered mass or activity after purification is lower than expected", "prep",
       ["Peptide content below 100 % because of TFA counter-ions and water", "Losses from adsorption or cutting the peak too narrowly", "Poor solubility"],
       ["Determine peptide content by amino acid analysis or quantitative UV", "Analyse the discarded fractions"],
       ["Quantify by peptide content, not weight", "Exchange the counter-ion (acetate or hydrochloride) if TFA interferes", "Collect wider windows and reanalyse fractions"]),
]



# --------------------------------------------------------------------------- #
# Content helpers
# --------------------------------------------------------------------------- #
def concept_by_id(concept_id: str) -> Optional[dict]:
    """Return the concept card with this id (or None)."""
    for card in CONCEPTS:
        if card["id"] == concept_id:
            return card
    return None


def glossary_lookup(term: str) -> Optional[str]:
    """Case-insensitive glossary lookup by full key ("t0 (dead time)") or by its short form ("t0")."""
    t = term.strip().lower()
    for k, v in GLOSSARY.items():
        if k.lower() == t:
            return v
    for k, v in GLOSSARY.items():
        if k.split(" (")[0].strip().lower() == t:
            return v
    return None


# --------------------------------------------------------------------------- #
# Defensive catalogue access
# --------------------------------------------------------------------------- #
def _cat(name: str) -> Dict[str, dict]:
    d = getattr(phases, name, None)          # read at call time so tests/apps may monkeypatch the catalogue
    return d if isinstance(d, dict) else {}


def _entry(name: str, key: Optional[str]) -> dict:
    if key is None:
        return {}
    e = _cat(name).get(key)
    return e if isinstance(e, dict) else {}


def _num(d: Any, key: str, default: Optional[float] = None) -> Optional[float]:
    try:
        v = d.get(key, None)
        if v is None or isinstance(v, bool):
            return default
        v = float(v)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError, AttributeError):
        return default


def _additive_family(key: Optional[str]) -> str:
    """Coarse family from the (contract-fixed) additive keys."""
    k = (key or "").upper()
    for prefix, fam in (("TFA", "TFA"), ("HFBA", "HFBA"), ("DFA", "DFA"), ("NH4FA", "FORMATE_BUFFER"),
                        ("FA", "FA"), ("H3PO4", "PHOSPHATE"), ("NH4OAC", "ACETATE_BUFFER"),
                        ("NH4HCO3", "BICARBONATE_BUFFER")):
        if k.startswith(prefix):
            return fam
    return "OTHER"


def _is_ion_pair_acid(info: dict, family: str) -> bool:
    """True for an additive whose anion acts as an ion-pairing agent for protonated bases (TFA, DFA, HFBA).

    Decided by the catalogue ``kind`` ('ion_pair_acid') and not by the ordinal scores: a score such as
    ms_suppression = 3 also belongs to non-volatile phosphate, which is a different mechanism (and a different advisory).
    Without a catalogue ``kind`` the additive-key family is used."""
    kind = info.get("kind") if isinstance(info, dict) else None
    if isinstance(kind, str):
        return kind == "ion_pair_acid"
    return family in ("TFA", "HFBA", "DFA")


def _nominal_pct(key: Optional[str]) -> Optional[float]:
    """Nominal % (v/v) from a contract-style additive key such as 'TFA_0.05'; None if the key carries none."""
    m = re.search(r"_(\d+(?:\.\d+)?)$", key or "")
    return float(m.group(1)) if m else None


def _fmt_min(t: float) -> str:
    return ">1000 min" if (not math.isfinite(t) or t > 1000.0) else f"{t:.1f} min"


def _names(items: Sequence[str], n: int = 4) -> str:
    items = list(items)
    if len(items) <= n:
        return ", ".join(items)
    return ", ".join(items[:n]) + f" (+{len(items) - n} more)"


def _adv(level: str, rule: str, title: str, detail: str, topic: Optional[str]) -> Advisory:
    return Advisory(level=level, title=title, detail=detail, topic=topic, rule=rule)


# --------------------------------------------------------------------------- #
# Advisor context: everything a rule may need, computed lazily and cached
# --------------------------------------------------------------------------- #
@dataclass
class _Ent:
    name: str
    kind: str
    mw: float
    meta: dict
    idx: Optional[int] = None          # index into sim.analytes when a simulation is available
    epsilon: Optional[float] = None

    @property
    def is_void(self) -> bool:
        return bool(self.meta.get("void_marker"))


def _kstar_mid(sim, i: int) -> float:
    """k* of analyte ``i``: the retention factor of its band at mid-column (x = 0.5), from the engine's exact band path."""
    prof = sim.band_profile(i, 200)
    return float(np.interp(0.5, prof["x"], prof["k"]))


def _rise_window(m) -> Optional[Tuple[float, float]]:
    """(start, end) in min of the first monotonic %B ramp: from the first %B change to the first breakpoint that
    reaches the programme's extreme in the direction of that change (the maximum for the usual rising gradient).
    A later hold, return step and re-equilibration are not part of it.  None for an isocratic programme."""
    pts = m.gradient.points
    first = next((i for i in range(len(pts) - 1) if abs(pts[i + 1][1] - pts[i][1]) > 1e-9), None)
    if first is None:
        return None
    rising = pts[first + 1][1] > pts[first][1]
    extreme = max(b for _, b in pts) if rising else min(b for _, b in pts)
    t_end = next(t for t, b in pts[first + 1:] if abs(b - extreme) <= 1e-9)
    return pts[first][0], t_end


def _lengthened_ramp_method(m, f: float):
    """Copy of ``m`` whose first ramp (see ``_rise_window``) is ``f`` times longer.

    Breakpoints inside the ramp are stretched about its start; later breakpoints (hold, return step, re-equilibration)
    are shifted by the added time so that their own durations are unchanged."""
    win = _rise_window(m)
    if win is None:
        return m
    t_a, t_b = win
    shift = (f - 1.0) * (t_b - t_a)
    new = []
    for t, b in m.gradient.points:
        if t <= t_a:
            new.append((t, b))
        elif t <= t_b:
            new.append((t_a + f * (t - t_a), b))
        else:
            new.append((t + shift, b))
    return m.replace(gradient=engine.Gradient(new))


def _ramp_factor_for_kstar(m, analyte, target: float) -> Optional[float]:
    """Smallest ramp-lengthening factor f >= 1 for which k* of ``analyte`` reaches ``target`` (exact engine path,
    log-bisection; k* rises monotonically with the ramp length in a rising gradient).  None if k* stays below
    ``target`` even for f = RAMP_FACTOR_SEARCH_MAX, i.e. if the target lies at or above the k0 ceiling."""
    def k_of(f: float) -> float:
        return _kstar_mid(engine.simulate(_lengthened_ramp_method(m, f), [analyte]), 0)

    if k_of(1.0) >= target:
        return 1.0
    lo, hi = 1.0, RAMP_FACTOR_SEARCH_MAX
    if k_of(hi) < target:
        return None
    for _ in range(40):
        mid = math.sqrt(lo * hi)
        if k_of(mid) >= target:
            hi = mid
        else:
            lo = mid
        if hi / lo < 1.005:
            break
    return hi


def _start_pct_for_k0(m, analyte, k0_target: float = K0_TARGET) -> float:
    """%B of the initial composition at which ``analyte`` has k0 = ``k0_target`` (negative: not reachable even in pure water)."""
    phi_t = (analyte.log_kw - math.log10(k0_target)) / analyte.S if analyte.S > 0 else -1.0
    return float(m.pct_from_phi(phi_t))


class _Ctx:
    def __init__(self, method, sim, cond, compounds, detect_nm, column_key, instrument_key, ms_detection):
        self.method = method
        self.sim = sim
        self.cond = cond
        self.compounds = list(compounds or [])
        self.detect_nm = float(detect_nm)
        self.column_key = column_key
        self.instrument_key = instrument_key
        self.ms_detection = ms_detection

    # -- catalogue entries ------------------------------------------------------------------- #
    @cached_property
    def ligand_key(self) -> str:
        return str(getattr(self.method.column, "ligand", "") or getattr(self.cond, "ligand", "C18"))

    @cached_property
    def ligand_info(self) -> dict:
        return _entry("LIGANDS", self.ligand_key)

    @cached_property
    def column_info(self) -> dict:
        return _entry("COLUMNS", self.column_key)

    @cached_property
    def instrument_info(self) -> dict:
        return _entry("INSTRUMENTS", self.instrument_key)

    @cached_property
    def additive_info(self) -> dict:
        return _entry("ADDITIVES", getattr(self.cond, "additive", None))

    @cached_property
    def organic_info(self) -> dict:
        return _entry("ORGANICS", self.method.organic)

    @cached_property
    def family(self) -> str:
        return _additive_family(getattr(self.cond, "additive", None))

    @cached_property
    def ph(self) -> Optional[float]:
        return _num(self.additive_info, "ph")

    # -- entities (analytes / compounds) ----------------------------------------------------------- #
    @cached_property
    def entities(self) -> List[_Ent]:
        out: List[_Ent] = []
        if self.sim is not None:
            same = len(self.compounds) == len(self.sim.analytes)
            for i, a in enumerate(self.sim.analytes):
                meta: dict = {}
                if same:
                    meta.update(getattr(self.compounds[i], "meta", None) or {})
                meta.update(getattr(a, "meta", None) or {})
                out.append(_Ent(a.name, a.kind, float(a.mw), meta, i, float(a.epsilon)))
        else:
            for c in self.compounds:
                out.append(_Ent(str(getattr(c, "name", "?")), str(getattr(c, "kind", "small")),
                                float(getattr(c, "mw", 0.0) or 0.0), dict(getattr(c, "meta", None) or {})))
        return out

    @cached_property
    def analytes(self) -> List[_Ent]:
        return [e for e in self.entities if not e.is_void]

    def of_kind(self, *kinds: str) -> List[_Ent]:
        return [e for e in self.analytes if e.kind in kinds]

    # -- limits ---------------------------------------------------------------------------------- #
    def _limit(self, key: str) -> Tuple[float, str]:
        """pH / temperature limit: the column preset (specific) wins over the ligand catalogue (generic class value)."""
        for src, info in ((f"column preset '{self.column_key}'", self.column_info),
                          (f"ligand '{self.ligand_key}' catalogue entry", self.ligand_info)):
            v = _num(info, key)
            if v is not None:
                return v, src
        fam = "POLYMER" if self.ligand_key.upper().startswith("POLY") else "silica"
        label = "generic polymeric-media default" if fam == "POLYMER" else "generic silica-phase default"
        return _FALLBACK_LIMITS[fam][key], f"{label}; no catalogue value"

    @cached_property
    def ph_lo(self) -> Tuple[float, str]:
        return self._limit("ph_min")

    @cached_property
    def ph_hi(self) -> Tuple[float, str]:
        return self._limit("ph_max")

    @cached_property
    def t_max(self) -> Tuple[float, str]:
        return self._limit("max_temp_C")

    @cached_property
    def p_limit(self) -> Tuple[float, str]:
        vals = []
        v = _num(self.column_info, "max_pressure_bar")
        if v is not None:
            vals.append((v, f"column preset '{self.column_key}'"))
        v = _num(self.instrument_info, "max_pressure_bar")
        if v is not None:
            vals.append((v, f"instrument '{self.instrument_key}'"))
        if vals:
            return min(vals, key=lambda t: t[0])
        if float(self.method.column.dp_um) < UHPLC_DP_UM:
            return PRESSURE_DEFAULT_UHPLC_BAR, "generic UHPLC-class default (sub-3 um particles); no catalogue key given"
        return PRESSURE_DEFAULT_HPLC_BAR, "generic HPLC default; no catalogue key given"

    # -- derived method quantities ------------------------------------------------------------------ #
    @cached_property
    def phi_init(self) -> float:
        return float(self.method.phi_from_pct(self.method.gradient.b_initial))

    @cached_property
    def b_end(self) -> float:
        return float(max(b for _, b in self.method.gradient.points))

    def pressure_peak(self, organic: Optional[str] = None) -> float:
        """Peak column pressure (bar) over the run; same formula as ``Simulation.pressure_trace``."""
        m = self.method
        if organic is None and self.sim is not None:
            return float(np.max(self.sim.pressure_trace()[1]))
        org = organic or m.organic
        t = np.linspace(0.0, m.effective_run_time, 600)
        xs = (np.arange(24) + 0.5) / 24.0
        phi = m.phi_inlet(t[:, None] - m.t0_min * xs[None, :])
        eta = _phys.viscosity_cP(phi, m.temp_C, org).mean(axis=1)
        dp = _phys.pressure_drop_bar(eta, m.flow_mL_min, m.column.length_mm, m.column.id_mm,
                                     m.column.dp_um, m.column.eps_t, m.column.flow_resistance)
        return float(np.max(dp))

    @cached_property
    def kstar(self) -> List[Tuple[_Ent, float]]:
        """(entity, k*) for eluted, non-void analytes: k at mid-column from the engine's exact band path."""
        out: List[Tuple[_Ent, float]] = []
        if self.sim is None:
            return out
        for e in self.analytes:
            if e.idx is None or not bool(self.sim.eluted[e.idx]):
                continue
            out.append((e, _kstar_mid(self.sim, e.idx)))
        return out


# --------------------------------------------------------------------------- #
# Rules.  Each takes a _Ctx and returns a (possibly empty) list of Advisory.
# --------------------------------------------------------------------------- #
def rule_conditions_mismatch(c: _Ctx) -> List[Advisory]:
    """Conditions object and Method disagree (the retention model and the physics would use different values)."""
    m, cond = c.method, c.cond
    diffs = []
    if getattr(cond, "ligand", None) and getattr(m.column, "ligand", None) and cond.ligand != m.column.ligand:
        diffs.append(f"ligand: conditions '{cond.ligand}' vs column '{m.column.ligand}'")
    if getattr(cond, "organic", None) and cond.organic != m.organic:
        diffs.append(f"organic modifier: conditions '{cond.organic}' vs method '{m.organic}'")
    if abs(float(getattr(cond, "temp_C", m.temp_C)) - float(m.temp_C)) > 0.5:
        diffs.append(f"temperature: conditions {cond.temp_C:.0f} degC vs method {m.temp_C:.0f} degC")
    if not diffs:
        return []
    return [_adv("warn", "conditions_mismatch", "Conditions and method disagree",
                 "Retention parameters are derived from the Conditions object while band broadening and pressure use the "
                 "Method, so the prediction mixes two systems. Differences: " + "; ".join(diffs) +
                 ". Make both agree (rebuild the analytes from the same Conditions that the Method uses).", None)]


def rule_pressure(c: _Ctx) -> List[Advisory]:
    """Peak back-pressure above 80 % (warn) / 100 % (error) of the weakest known limit."""
    m = c.method
    p = c.pressure_peak()
    lim, src = c.p_limit
    frac = p / lim
    if frac <= PRESSURE_WARN_FRAC:
        return []
    level = "error" if frac > PRESSURE_ERROR_FRAC else "warn"
    f_safe = m.flow_mL_min * PRESSURE_WARN_FRAC / frac
    acts = [f"Reduce the flow to about {f_safe:.2f} mL/min (pressure is roughly proportional to flow; this targets 80 % of the limit) "
            f"and multiply the gradient time by {m.flow_mL_min / f_safe:.2f} to keep the same gradient steepness (t_G x F constant)."]
    acts.append("Raise the column temperature if analytes and column allow it: viscosity falls by roughly 1.5-2.5 % per degC "
                f"(about 15-20 % per +10 degC; column limit {c.t_max[0]:.0f} degC).")
    if m.organic != "ACN":
        p_acn = c.pressure_peak("ACN")
        if p_acn < p:
            acts.append(f"Switch from {m.organic} to acetonitrile: the same %B program would peak near {p_acn:.0f} bar "
                        f"({100 * (1 - p_acn / p):.0f} % lower) because {m.organic}/water mixtures are more viscous.")
    acts.append("Or use a shorter column / larger particles (pressure scales with L / d_p^2).")
    verb = "exceeds" if level == "error" else "is close to"
    return [_adv(level, "pressure", f"Back-pressure {verb} the limit",
                 f"Modelled peak column back-pressure is {p:.0f} bar = {100 * frac:.0f} % of the {lim:.0f} bar limit ({src}); the "
                 "model is accurate to only about +/-30 %, so confirm on the instrument. " + " ".join(acts), "backpressure")]


def rule_methanol_pressure(c: _Ctx) -> List[Advisory]:
    """MeOH/IPA at moderate-to-high pressure (the >80 % case is handled inside rule_pressure)."""
    m = c.method
    if m.organic not in ("MeOH", "IPA"):
        return []
    p = c.pressure_peak()
    lim, src = c.p_limit
    frac = p / lim
    if not (VISCOUS_ORGANIC_INFO_FRAC <= frac <= PRESSURE_WARN_FRAC):
        return []
    p_acn = c.pressure_peak("ACN")
    name = "Methanol" if m.organic == "MeOH" else "Isopropanol"
    return [_adv("info", "methanol_pressure", f"{name} gradients run at high pressure",
                 f"Peak back-pressure is {p:.0f} bar ({100 * frac:.0f} % of the {lim:.0f} bar limit, {src}). {name}/water mixtures peak "
                 f"at a much higher viscosity than acetonitrile/water, so the same program with acetonitrile would be about {p_acn:.0f} bar. "
                 "You have little headroom for flow increases, colder operation or a column that ages: use acetonitrile if the "
                 "selectivity allows, or keep the temperature high.", "organic_modifier")]


def rule_ph_range(c: _Ctx) -> List[Advisory]:
    """Eluent pH outside the phase's pH window (error beyond PH_TOL, warn for marginal)."""
    pH = c.ph
    if pH is None:
        return []
    lo, lo_src = c.ph_lo
    hi, hi_src = c.ph_hi
    if pH > hi + PH_TOL:
        level = "error"
    elif pH < lo - PH_TOL:
        level = "error"
    elif pH > hi or pH < lo:
        level = "warn"
    else:
        return []
    if pH > hi:
        detail = (f"The eluent pH is about {pH:.1f}, above the stable range of this phase (pH {lo:g}-{hi:g}; upper limit from {hi_src}). "
                  "Silica dissolves in alkaline eluents and the bed collapses (voids, rising pressure, lost efficiency), faster when hot. "
                  f"Lower the pH to {hi:g} or below (e.g. a formate or TFA eluent), or use a high-pH-stable hybrid or polymeric column.")
    else:
        detail = (f"The eluent pH is about {pH:.1f}, below the stable range of this phase (pH {lo:g}-{hi:g}; lower limit from {lo_src}). "
                  "Strongly acidic eluents slowly hydrolyse the siloxane bond that holds the bonded ligand, so retention drifts down over the "
                  f"column's life. Choose an additive with pH >= {lo:g} (0.1 % formic acid is about pH 2.7) or a sterically protected / "
                  "low-pH-rated column.")
    return [_adv(level, "ph_range", "Mobile-phase pH outside the column's stable range", detail, "stationary_phase_choice")]


def rule_alkaline_temperature(c: _Ctx) -> List[Advisory]:
    """pH > 7 with T > 40 degC on a phase whose upper pH limit is below 10 (silica dissolution accelerates)."""
    pH = c.ph
    hi, _ = c.ph_hi
    if pH is None or pH > hi or pH <= ALKALINE_PH or hi >= HIGH_PH_STABLE or c.method.temp_C <= ALKALINE_T_C:
        return []
    return [_adv("warn", "alkaline_temperature", "Neutral/alkaline eluent at elevated temperature",
                 f"pH {pH:.1f} at {c.method.temp_C:.0f} degC is inside the rated window (pH <= {hi:g}) but silica solubility rises steeply with both "
                 f"pH and temperature, so column life can be much shorter than at 25-30 degC. Keep T <= {ALKALINE_T_C:.0f} degC at this pH, "
                 "or use a hybrid-silica or polymeric column rated for it.", "stationary_phase_choice")]


def rule_temperature_limit(c: _Ctx) -> List[Advisory]:
    """Column temperature above the phase / column rating."""
    tmax, src = c.t_max
    T = c.method.temp_C
    if T <= tmax:
        return []
    return [_adv("error", "temperature_limit", "Column temperature above the phase rating",
                 f"The method runs at {T:.0f} degC but the limit is {tmax:.0f} degC ({src}). Heat accelerates hydrolysis of the bonded phase and "
                 f"dissolution of the silica. Reduce the temperature to <= {tmax - TEMP_LIMIT_MARGIN_C:.0f} degC (a few degrees of margin), or "
                 "pick a column rated for higher temperature (polymeric or specially stabilised silica); expect k to rise by roughly 1-4 % per degC "
                 "of cooling, more for peptides and proteins.", "temperature")]


def _protein_diameter_nm(mw: float) -> float:
    """Rough hydrodynamic diameter of a compact globular protein (nm): dry sphere x hydration factor (approximate)."""
    return 2.0 * PROTEIN_DENSITY_RADIUS_COEFF_NM * max(mw, 1.0) ** (1.0 / 3.0) * PROTEIN_HYDRATION_FACTOR


def rule_protein_small_pore(c: _Ctx) -> List[Advisory]:
    """Proteins on a column with pore size < 200 A."""
    pore = float(c.method.column.pore_A)
    prot = c.of_kind("protein")
    if not prot or pore >= PORE_WIDE_A:
        return []
    worst = max(prot, key=lambda e: e.mw)
    d_nm = _protein_diameter_nm(worst.mw)
    frac = d_nm / (pore / 10.0)
    level = "error" if frac >= PORE_EXCLUSION_FRACTION else "warn"
    return [_adv(level, "protein_small_pore", "Protein on a small-pore column",
                 f"{_names([e.name for e in prot])}: the largest ({worst.name}, {worst.mw / 1000:.1f} kDa) has an estimated hydrated diameter of "
                 f"about {d_nm:.1f} nm (rough compact-sphere estimate) versus a nominal {pore / 10:.0f} nm pore, i.e. {100 * frac:.0f} % of the pore; the bonded "
                 "chains narrow the effective pore further. Large solutes are partly excluded and diffuse slowly in such pores, giving broad peaks, "
                 "low capacity and poor recovery. Use a wide-pore packing (about 300 A; 1000 A or more for very large proteins) with C4/C8 or "
                 "wide-pore C18.", "pore_size")]


def rule_large_peptide_ligand(c: _Ctx) -> List[Advisory]:
    """Peptides/proteins above ~5 kDa on C18: suggest C4/C8 (and a wide pore for peptides)."""
    if not c.ligand_key.upper().startswith("C18"):
        return []
    big = [e for e in c.of_kind("peptide", "protein") if e.mw > PEPTIDE_BIG_DA]
    if not big:
        return []
    s_est = 0.48 * max(e.mw for e in big) ** 0.44
    pore = float(c.method.column.pore_A)
    pore_note = ""
    if pore < PORE_WIDE_A and not c.of_kind("protein"):
        pore_note = f" The pore is only {pore:.0f} A: a wide-pore (about 300 A) packing is the safer default at this size."
    return [_adv("info", "large_peptide_ligand", "Large peptides/proteins on C18: consider C4 or C8",
                 f"{_names([e.name for e in big])}: above {PEPTIDE_BIG_DA / 1000:.0f} kDa S is large (the app's size rule gives "
                 f"S of roughly {s_est:.0f} for the largest), retention is very strong and kinetics are slow, so C18 often gives broad peaks and lower recovery. A "
                 "C4 (or C8) phase of the same pore size lowers retention (elution at lower %B) and usually improves peak shape and recovery; "
                 "if you stay on C18, use a wide pore and 50-60 degC if the sample allows." + pore_note, "stationary_phase_choice")]


def rule_small_molecule_wide_pore(c: _Ctx) -> List[Advisory]:
    """Only small molecules on a wide-pore column."""
    pore = float(c.method.column.pore_A)
    if pore < PORE_WIDE_A or not c.analytes or any(e.kind != "small" for e in c.analytes):
        return []
    return [_adv("info", "small_molecule_wide_pore", "Wide-pore column for small molecules",
                 f"The column has {pore:.0f} A pores but the sample contains only small molecules. At similar pore volume the surface area scales "
                 "roughly with 1/d_pore, so a 300 A packing has about one third of the surface of a 100 A packing: expect lower k, lower "
                 "loadability and less selectivity. Wide pores are only needed for large peptides and proteins; a 100-130 A column is the usual choice here.",
                 "pore_size")]


def _ms_strong_suppressor(c: _Ctx) -> Tuple[bool, str]:
    """(True, note) for an ion-pairing acid (TFA/HFBA type) that suppresses electrospray strongly.

    Only additives of kind 'ion_pair_acid' qualify.  A high ms_suppression score on another kind (phosphate: non-volatile)
    is a different problem handled by rule_nonvolatile_ms, and its text about gas-phase ion pairs would be wrong."""
    if not _is_ion_pair_acid(c.additive_info, c.family):
        return False, ""
    r = _num(c.additive_info, "ms_suppression")
    if r is not None:
        return r >= 2.0, f" (catalogue ms_suppression rating {r:g}/3)"
    return c.family in ("TFA", "HFBA"), ""


def rule_tfa_ms(c: _Ctx) -> List[Advisory]:
    """Strong ion-pairing additive (TFA/HFBA) and electrospray MS."""
    strong, note = _ms_strong_suppressor(c)
    if not strong or c.ms_detection is False:
        return []
    label = c.additive_info.get("label") or getattr(c.cond, "additive", "additive")
    level = "warn" if c.ms_detection else "info"
    lead = "MS detection is planned and " if c.ms_detection else "If this method will be coupled to MS: "
    pct = _nominal_pct(getattr(c.cond, "additive", None))
    already_low = c.family == "TFA" and pct is not None and pct <= LOW_TFA_PCT
    options = ("0.1 % formic acid (expect shorter retention and often broader peaks for basic peptides), difluoroacetic acid as a "
               "compromise, " + ("" if already_low else "a lower additive concentration, ") + "or post-column addition of a weak acid/alcohol.")
    hfba = " HFBA additionally contaminates LC-MS systems for a long time." if c.family == "HFBA" else ""
    return [_adv(level, "tfa_ms", "Ion-pairing additive suppresses electrospray MS signal",
                 f"{lead}{label}{note} forms strong ion pairs with basic sites that persist in the gas phase and raises droplet surface tension, "
                 "which typically reduces ESI response considerably (the factor depends on instrument and analyte and is not quantified here). "
                 "Options: " + options + hfba, "lcms_compat")]


def rule_nonvolatile_ms(c: _Ctx) -> List[Advisory]:
    """Non-volatile additive (phosphate) with MS."""
    v = c.additive_info.get("volatile")
    nonvol = (not v) if isinstance(v, bool) else c.family == "PHOSPHATE"
    if not nonvol or c.ms_detection is False:
        return []
    label = c.additive_info.get("label") or getattr(c.cond, "additive", "additive")
    level = "error" if c.ms_detection else "info"
    lead = "MS detection is planned but " if c.ms_detection else "If this method will be coupled to MS: "
    return [_adv(level, "nonvolatile_ms", "Non-volatile additive is incompatible with LC-MS",
                 f"{lead}{label} is not volatile. It deposits in the ion source, suppresses ionisation and forces frequent cleaning. For MS use "
                 "volatile eluents (0.1 % formic acid, ammonium formate/acetate, ammonium bicarbonate); keep the phosphate method for UV only.",
                 "lcms_compat")]


def rule_uv_cutoff(c: _Ctx) -> List[Advisory]:
    """Detection wavelength below the UV cutoff of the organic modifier or additive."""
    org_cut = _num(c.organic_info, "uv_cutoff_nm", _FALLBACK_UV_CUTOFF_ORGANIC_NM.get(c.method.organic))
    add_cut = _num(c.additive_info, "uv_cutoff_nm")
    hits = []
    if org_cut is not None and c.detect_nm < org_cut:
        hits.append((f"the organic modifier {c.method.organic}", org_cut))
    if add_cut is not None and c.detect_nm < add_cut:
        hits.append((f"the additive {c.cond.additive}", add_cut))
    if not hits:
        return []
    what = "; ".join(f"{w} (cutoff about {nm:.0f} nm)" for w, nm in hits)
    return [_adv("warn", "uv_cutoff", "Detection wavelength is below the UV cutoff of the mobile phase",
                 f"At {c.detect_nm:.0f} nm the mobile phase itself absorbs strongly: {what}. The baseline will be high, noisy and drift during "
                 f"the gradient. Detect at a longer wavelength (>= {max(n for _, n in hits) + 5:.0f} nm), change solvent/additive, or use a "
                 "non-UV detector (MS, CAD, ELSD).", "detection_uv")]


def _drift_info(c: _Ctx) -> Tuple[Optional[float], str]:
    """Predicted baseline change over the gradient (mAU) and its source; (None, '') if unknown."""
    per_phi = float(getattr(c.method.detector, "drift_mAU_per_phi", 0.0) or 0.0)
    src = "the detector drift setting"
    if per_phi == 0.0:
        f = getattr(phases, "baseline_drift_mAU_per_phi", None)
        if callable(f):
            try:
                per_phi = float(f(c.cond.additive, c.detect_nm, c.method.organic))
                src = "the phases drift estimate (illustrative)"
            except Exception:  # noqa: BLE001 - catalogue function may reject unknown keys
                per_phi = 0.0
    if per_phi == 0.0:
        return None, ""
    pcts = [b for _, b in c.method.gradient.points]
    dphi = float(c.method.phi_from_pct(max(pcts)) - c.method.phi_from_pct(min(pcts)))
    return abs(per_phi) * dphi, src


def _drift_level_and_text(c: _Ctx) -> Tuple[str, str]:
    drift, src = _drift_info(c)
    if drift is None:
        return "info", ""
    text = f" The model predicts a baseline change of about {drift:.0f} mAU over the gradient (from {src})."
    if c.sim is not None:
        heights = [float(c.sim.height_mAU[e.idx]) for e in c.analytes if e.idx is not None and bool(c.sim.eluted[e.idx])]
        if heights and drift > min(heights):
            return "warn", text + f" That exceeds the smallest peak height ({min(heights):.1f} mAU), so small peaks will sit on a sloping baseline."
    return "info", text


def _uv_cutoff_covered(c: _Ctx) -> bool:
    """True if rule_uv_cutoff already speaks about this additive (avoid duplicate drift advice)."""
    cut = _num(c.additive_info, "uv_cutoff_nm")
    return cut is not None and c.detect_nm < cut


def rule_baseline_drift_tfa(c: _Ctx) -> List[Advisory]:
    """TFA at <= 220 nm: gradient baseline drift."""
    if c.family != "TFA" or c.detect_nm > UV_LOW_NM or _uv_cutoff_covered(c):
        return []
    level, text = _drift_level_and_text(c)
    return [_adv(level, "baseline_drift_tfa", "TFA baseline drift at low UV wavelength",
                 f"TFA absorbs strongly near {c.detect_nm:.0f} nm and its absorbance differs between the aqueous and the organic eluent, so the "
                 "baseline moves with %B during the gradient." + text + " Remedies: put slightly less TFA in B than in A to balance absorbance "
                 "(a frequently used pair is about 0.1 % in A and 0.085 % in B; tune empirically), subtract a blank gradient, use "
                 "high-purity solvents, or detect at 220-230 nm if the sensitivity allows.", "artefacts")]


def rule_baseline_drift_formic(c: _Ctx) -> List[Advisory]:
    """Formic-acid-type eluents at <= 220 nm: high, drifting background."""
    if c.family not in ("FA", "DFA", "FORMATE_BUFFER") or c.detect_nm > UV_LOW_NM or _uv_cutoff_covered(c):
        return []
    level, text = _drift_level_and_text(c)
    label = c.additive_info.get("label") or getattr(c.cond, "additive", "The additive")
    cut = _num(c.additive_info, "uv_cutoff_nm", 210.0)
    return [_adv(level, "baseline_drift_formic", "Formic-acid-type eluent absorbs at low UV wavelength",
                 f"{label} has a UV cutoff around {cut:.0f} nm, so at {c.detect_nm:.0f} nm the background is high and shifts "
                 "with %B, which lowers sensitivity and worsens quantitation of small peaks." + text + " If UV at low wavelength is the main "
                 "detector, consider TFA (changes selectivity and suppresses MS), a longer wavelength where the analytes still absorb "
                 "(254/280 nm for aromatic residues), a blank-gradient subtraction, or rely on MS/CAD detection.", "detection_uv")]


def rule_strong_sample_solvent(c: _Ctx) -> List[Advisory]:
    """Sample solvent stronger than the initial mobile phase."""
    m = c.method
    sp = m.sample_phi
    if sp is None or float(sp) <= c.phi_init + SAMPLE_PHI_TOL:
        return []
    sp = float(sp)
    level = "warn"
    extra = ""
    if c.sim is not None:
        worst = None
        for e in c.analytes:
            a = c.sim.analytes[e.idx]
            k_inj = 10.0 ** (a.log_kw - a.S * sp)
            if k_inj < K0_MIN and (worst is None or k_inj < worst[1]):
                worst = (e.name, k_inj)
        if worst:
            level = "error"
            extra = (f" In the strong sample solvent {worst[0]} has k = {worst[1]:.2f} < 1, so it is carried along with the plug "
                     "instead of being focused at the column head (expect fronting or split peaks).")
    v_lim = SAMPLE_VOLUME_FRAC_V0 * m.column.v0_mL * 1000.0
    return [_adv(level, "strong_sample_solvent", "Sample solvent is stronger than the initial mobile phase",
                 f"The sample is in {100 * sp:.0f} % organic but the gradient starts at {100 * c.phi_init:.0f} %.{extra} Early-eluting peaks "
                 "broaden, front or split. Dilute the sample with the initial aqueous eluent as far as solubility allows, and/or reduce the "
                 f"injection from {m.inj_uL:.0f} uL (a conservative starting point for strong solvents is about 1 % of V0, i.e. {v_lim:.0f} uL "
                 "on this column).", "sample_solvent")]


def _non_void_with_sim(c: _Ctx):
    return [e for e in c.analytes if e.idx is not None] if c.sim is not None else []


def rule_not_eluted(c: _Ctx) -> List[Advisory]:
    """Analytes predicted to elute after the end of the run."""
    bad = [e for e in _non_void_with_sim(c) if not bool(c.sim.eluted[e.idx])]
    if not bad:
        return []
    m = c.method
    lines, reach = [], []
    for e in bad[:5]:
        a = c.sim.analytes[e.idx]
        pct1 = float(m.pct_from_phi(a.log_kw / a.S)) if a.S > 0 else float("inf")
        reach.append(pct1)
        where = f"k = 1 only at about {pct1:.0f} %B" if pct1 <= 100.0 else "k stays above 1 even in 100 % B"
        lines.append(f"{e.name}: predicted t_R {_fmt_min(float(c.sim.t_R[e.idx]))}, {where}")
    ok = [p for p in reach if p <= 100.0]
    if ok and len(ok) == len(reach):
        fix = (f"Extend the gradient to at least {min(100.0, math.ceil(max(ok)) + 5):.0f} %B (it ends at {c.b_end:.0f} %B) and hold "
               f"for several column volumes (1 V0 = {m.t0_min:.1f} min), or lengthen the run time.")
    else:
        fix = ("Even 100 % B does not release at least one analyte at this temperature: raise the temperature, put isopropanol in B, or "
               "use a less retentive phase (C8/C4).")
    return [_adv("error", "not_eluted", f"{len(bad)} analyte(s) not eluted within the run",
                 f"Run time is {c.sim.run_time:.1f} min. " + "; ".join(lines) + ". " + fix, "isocratic_vs_gradient")]


def _first_change_inlet_time(m) -> Optional[float]:
    """Column-inlet time at which the programmed %B first changes (None for an isocratic program)."""
    pts = m.gradient.points
    for i in range(len(pts) - 1):
        if abs(pts[i + 1][1] - pts[i][1]) > 1e-9:
            return pts[i][0] + m.t_dwell_min
    return None


def _local_pct_slope(m, s_inlet: float) -> float:
    """d(%B)/dt (per min) of the composition entering the column at inlet time ``s_inlet``."""
    d = 0.02
    return float((m.pct_from_phi(m.phi_inlet(s_inlet + d)) - m.pct_from_phi(m.phi_inlet(s_inlet - d))) / (2.0 * d))


def rule_elutes_after_gradient(c: _Ctx) -> List[Advisory]:
    """Analytes that elute during an isocratic hold after the gradient has started (not inside a ramp)."""
    m = c.method
    t_first = _first_change_inlet_time(m)
    if t_first is None:
        return []
    late = []
    for e in _non_void_with_sim(c):
        if not bool(c.sim.eluted[e.idx]):
            continue
        s_e = float(c.sim.s_e[e.idx])
        if s_e > t_first + 0.05 and abs(_local_pct_slope(m, s_e)) < 1e-6:
            late.append((e, float(c.sim.t_R[e.idx]), float(c.sim.pct_b_e[e.idx])))
    if not late:
        return []
    hold_pct = max(p for _, _, p in late)
    if hold_pct < 95.0:
        fix = (f"Raise the %B reached by the ramp (the hold is at {hold_pct:.0f} %B; e.g. ramp to 95 %B) and/or extend the ramp so that "
               "these analytes elute inside the gradient.")
    else:
        fix = (f"The hold is already at {hold_pct:.0f} %B, so these analytes are very strongly retained: raise the temperature, add "
               "isopropanol to B, or use a less retentive phase.")
    return [_adv("warn", "elutes_after_gradient", "Analytes elute during an isocratic hold, not in the gradient",
                 f"{_names([f'{e.name} ({t:.1f} min)' for e, t, _ in late])} elute while the composition is held constant after the ramp, where band "
                 "compression no longer helps: peaks are broader and tail, and retention is very sensitive to the hold composition. " + fix,
                 "band_compression")]


def _start_advice(m, analytes: Sequence[Any]) -> str:
    """How to raise k0 of the given engine analytes to >= K0_TARGET by lowering the starting composition (or why that is impossible)."""
    need = min(_start_pct_for_k0(m, a) for a in analytes)
    if need >= 0.0:
        return (f"Start at about {need:.0f} %B or lower (k0 >= {K0_TARGET:g} there); below roughly 5 %B check that the column is "
                "aqueous-compatible.")
    return (f"Even 0 %B gives k0 < {K0_TARGET:g}: use a more retentive phase (C18, higher carbon load), an ion-pairing additive such as HFBA for "
            "charged peptides, a lower temperature, or a different mode (HILIC) for very polar analytes.")


def rule_unretained(c: _Ctx) -> List[Advisory]:
    """k at the initial composition below 1 (analyte elutes near the void, no focusing)."""
    low = [e for e in _non_void_with_sim(c) if float(c.sim.k0[e.idx]) < K0_MIN]
    if not low:
        return []
    one = len(low) == 1
    fix = _start_advice(c.method, [c.sim.analytes[e.idx] for e in low])
    desc = _names([f"{e.name} (k0 = {c.sim.k0[e.idx]:.2f})" for e in low])
    return [_adv("warn", "unretained", f"{len(low)} analyte(s) barely retained at the start (k0 < 1)",
                 f"{desc} {'elutes' if one else 'elute'} within about two void times and {'is' if one else 'are'} not focused at the column "
                 f"head, so {'it is' if one else 'they are'} poorly resolved from unretained matrix, and a gradient cannot help: in a rising "
                 "gradient k only falls below its starting value k0. " + fix, "k_and_t0")]


def rule_dwell_volume(c: _Ctx) -> List[Advisory]:
    """Dwell time large compared with the gradient time."""
    m = c.method
    tg = m.gradient.ramp_time()
    if tg <= 0:
        return []
    ratio = m.t_dwell_min / tg
    if ratio < DWELL_INFO_FRAC:
        return []
    level = "warn" if ratio >= DWELL_WARN_FRAC else "info"
    return [_adv(level, "dwell_volume", "Dwell volume is large compared with the gradient",
                 f"The dwell volume of {m.dwell_mL:.2f} mL ({m.dwell_mL / m.column.v0_mL:.1f} x V0) delays the gradient by {m.t_dwell_min:.2f} min, "
                 f"{100 * ratio:.0f} % of the {tg:.1f} min ramp. All retention times shift, poorly retained analytes migrate during the isocratic "
                 "delay, and the method will transfer poorly to an instrument with a different dwell volume. Use a smaller mixer or low-dwell "
                 "configuration if available, or compensate with an initial hold of about the dwell-volume difference divided by the flow "
                 "(delta V_D / F) when moving between instruments.", "dwell_volume")]


def rule_gradient_steep(c: _Ctx) -> List[Advisory]:
    """Ramp rising > 12 %B per column volume where the analytes elute, or k* < 1 for small molecules/peptides.

    The k* branch only speaks about analytes whose retention the *ramp* controls.  Analytes with k0 < 1 are the business
    of rule_unretained (they leave the column before the gradient reaches them, k* ~ k0 whatever the ramp length).  For the
    others k* is bounded above by k0, so the lengthening factor is taken from the exact engine (not from a proportional
    law, which holds only while k* << k0) and analytes whose k* cannot reach the target by a longer ramp get start-%B advice."""
    m = c.method
    tg = m.gradient.ramp_time()
    if tg <= 0:
        return []
    t0 = m.t0_min
    slopes: List[Tuple[float, str]] = []                  # (%B per V0, analyte) at the elution point of each eluted analyte
    if c.sim is not None:
        # only analytes the ramp controls (k0 >= K0_MIN): the others are rule_unretained's business and are never named here
        slopes = [(abs(_local_pct_slope(m, float(c.sim.s_e[e.idx]))) * t0, e.name) for e in _non_void_with_sim(c)
                  if bool(c.sim.eluted[e.idx]) and float(c.sim.k0[e.idx]) >= K0_MIN]
    if not slopes:
        pts = m.gradient.points
        rising = [(b1 - b0) / (t1 - ta) for (ta, b0), (t1, b1) in zip(pts, pts[1:]) if b1 > b0 and t1 > ta]
        slopes = [(rising[0] * t0, "the first ramp")] if rising else []
    fast = max(slopes) if slopes and max(slopes)[0] > STEEP_PCT_PER_V0 else None
    # k* < 1 (small molecules / peptides), excluding what rule_unretained reports (k0 < K0_MIN: the ramp is irrelevant for them)
    low = [(e, k) for e, k in c.kstar if e.kind != "protein" and k < KSTAR_LOW and float(c.sim.k0[e.idx]) >= K0_MIN]
    ramp_f: List[float] = []                              # lengthening factors that bring each fixable analyte to k* >= KSTAR_GOOD_LOW
    ramp_who: List[str] = []
    start_limited: List[Tuple[_Ent, float]] = []          # k* cannot reach the target by a longer ramp (ceiling k0)
    for e, k in low:
        f_i = _ramp_factor_for_kstar(m, c.sim.analytes[e.idx], KSTAR_GOOD_LOW)
        if f_i is None:
            start_limited.append((e, k))
        else:
            ramp_f.append(f_i)
            ramp_who.append(e.name)
    if not fast and not low:
        return []
    msgs = []
    if fast:
        sv, who = fast
        msgs.append(f"At {who} the gradient rises {sv / t0:.1f} %B/min = {sv:.0f} %B per column volume (V0 = {m.column.v0_mL:.2f} mL, t0 = {t0:.2f} min), "
                    f"so a 60 %B ramp would take only {60.0 / sv:.1f} V0; above about {STEEP_PCT_PER_V0:g} %B per V0 almost any sample is poorly resolved.")
    if low:
        msgs.append("Average retention factors during migration are low: " + _names([f"{e.name} k* = {k:.2f}" for e, k in low]) +
                    f" (aim for k* of about {KSTAR_GOOD_LOW:g}-{KSTAR_GOOD_HIGH:g}).")
    factors = []
    reasons = []
    if fast:
        factors.append(fast[0] / STEEP_PCT_PER_V0)
        reasons.append(f"the slope falls to about {STEEP_PCT_PER_V0:g} %B per column volume")
    if ramp_f:
        factors.append(max(ramp_f))
        reasons.append(f"k* of {_names(ramp_who)} reaches about {KSTAR_GOOD_LOW:g} (engine estimate)")
    fixes = []
    if factors:
        f = max(factors)
        t_a, t_b = _rise_window(m)
        ramp_min = t_b - t_a
        long_ = ramp_min * f > MAX_PRACTICAL_GRADIENT_MIN
        fixes.append(f"A longer ramp lowers the slope and raises k*: make it about {f:.1f} times longer (the {ramp_min:.0f} min ramp, from the first "
                     f"%B change to the maximum %B, would become about {ramp_min * f:.0f} min) so that {' and '.join(reasons)}"
                     + ("; that is impractically long, so narrow the %B range instead (a focused gradient: k* scales inversely with the %B span)." if long_ else "."))
    if start_limited:
        fixes.append(f"For {_names([e.name for e, _ in start_limited])} a longer ramp cannot reach k* of {KSTAR_GOOD_LOW:g}: in a rising gradient k* can never "
                     "exceed k0, the retention factor at the starting composition "
                     f"({_names([f'{e.name} k0 = {c.sim.k0[e.idx]:.2f}' for e, _ in start_limited])}). "
                     + _start_advice(m, [c.sim.analytes[e.idx] for e, _ in start_limited]))
    return [_adv("warn" if fast else "info", "gradient_steep", "Gradient is steep", " ".join(msgs) + " " + " ".join(fixes), "gradient_steepness")]


def rule_gradient_shallow(c: _Ctx) -> List[Advisory]:
    """All small-molecule/peptide analytes have k* > 10: the gradient is shallower than needed."""
    tg = c.method.gradient.ramp_time()
    ks = [(e, k) for e, k in c.kstar if e.kind != "protein"]
    if tg <= 0 or not ks or any(k <= KSTAR_HIGH for _, k in ks):
        return []
    kmin = min(k for _, k in ks)
    t_new = tg * KSTAR_GOOD_HIGH / kmin
    return [_adv("info", "gradient_shallow", "Gradient is shallower than necessary",
                 f"All analytes have k* above {KSTAR_HIGH:g} (lowest {kmin:.1f}). Beyond about k* = {KSTAR_GOOD_HIGH:g} extra gradient time buys little "
                 f"resolution (peaks broaden as the gradient flattens) but dilutes peaks and lengthens the run. The ramp could be shortened to about "
                 f"{t_new:.0f} min (k* ~ {KSTAR_GOOD_HIGH:g}). Ignore this if the gradient is deliberately shallow, e.g. a focused preparative gradient.",
                 "gradient_steepness")]


def _final_hold_min(g) -> Tuple[float, float]:
    """(final %B, minutes spent at it at the end of the program)."""
    pts = g.points
    bn = pts[-1][1]
    t_start = pts[-1][0]
    for t, b in reversed(pts[:-1]):
        if abs(b - bn) > 0.5:
            break
        t_start = t
    return bn, pts[-1][0] - t_start


def rule_reequilibration(c: _Ctx) -> List[Advisory]:
    """No (or too short) re-equilibration at the initial composition; recommends >= 10 V0."""
    m = c.method
    g = m.gradient
    if g.ramp_time() <= 0:
        return []
    t0 = m.t0_min
    b0 = g.b_initial
    bn, hold = _final_hold_min(g)
    t_eq = EQUIL_CV * t0
    vol = EQUIL_CV * m.column.v0_mL
    if abs(bn - b0) > 1.0:
        return [_adv("info", "reequilibration", "No re-equilibration step in the program",
                     f"The program ends at {bn:.0f} %B and never returns to the starting {b0:.0f} %B. Before the next injection add a return "
                     f"to {b0:.0f} %B and hold for at least {EQUIL_CV:g} column volumes (V0 = {m.column.v0_mL:.2f} mL): {vol:.1f} mL = {t_eq:.1f} min at "
                     f"{m.flow_mL_min:g} mL/min. Peptide/protein columns and ion-pairing or buffered eluents may need more; shorter holds are "
                     "acceptable only if retention is demonstrably stable.", "equilibration")]
    n_cv = hold / t0
    if n_cv >= EQUIL_CV:
        return []
    level = "warn" if n_cv < EQUIL_WARN_CV else "info"
    return [_adv(level, "reequilibration", "Short re-equilibration at the initial composition",
                 f"The program holds the starting {b0:.0f} %B for {hold:.1f} min = {n_cv:.1f} column volumes. At least {EQUIL_CV:g} V0 is "
                 f"recommended ({t_eq:.1f} min at {m.flow_mL_min:g} mL/min); symptoms of too little are retention drifting from run to run and "
                 "different first injections. Extend the hold, or show stable retention over a sequence before shortening it.", "equilibration")]


def _knox_optimum(kind: str, k: float) -> Tuple[float, float]:
    nus = np.logspace(math.log10(0.5), 4.0, 700)
    h = _phys.reduced_plate_height(nus, k, kind)
    i = int(np.argmin(h))
    return float(nus[i]), float(h[i])


def rule_flow_van_deemter(c: _Ctx) -> List[Advisory]:
    """Flow far from the Knox/van Deemter optimum for the analyte class (model estimate)."""
    m = c.method
    ents = c.analytes
    if not ents:
        return []
    kmap = {id(e): k for e, k in c.kstar}
    rows = []
    for e in ents:
        k = min(max(kmap.get(id(e), 3.0), 0.5), 20.0)
        phi = 0.3
        if c.sim is not None and e.idx is not None:
            prof = c.sim.band_profile(e.idx, 100)
            phi = float(np.interp(0.5, prof["x"], prof["phi"]))
        kind = e.kind if e.kind in ("small", "peptide", "protein") else "small"
        D = float(_phys.diffusion_cm2_s(max(e.mw, 1.0), kind, phi, m.temp_C, m.organic))
        nu = m.u0_cm_s * m.column.dp_um * 1e-4 / D
        nu_opt, h_min = _knox_optimum(kind, k)
        h = float(_phys.reduced_plate_height(nu, k, kind))
        rows.append((h / h_min, e, kind, k, phi, D, nu, nu_opt, h_min))
    ratio, e, kind, k, phi, D, nu, nu_opt, h_min = max(rows, key=lambda r: r[0])
    if ratio < H_RATIO_INFO:
        return []
    level = "warn" if ratio >= H_RATIO_WARN else "info"
    f_opt = m.flow_mL_min * nu_opt / nu
    n_more = sum(1 for r in rows if r[0] >= H_RATIO_INFO) - 1
    more = f" ({n_more} more analyte(s) are also affected)" if n_more > 0 else ""
    if nu > nu_opt:
        half = float(_phys.reduced_plate_height(nu / 2.0, k, kind)) / h_min
        opts = [f"halving the flow (to {m.flow_mL_min / 2:g} mL/min, if the run time allows) would lower the ratio to about {half:.1f}"]
        dT = max(0.0, min(20.0, c.t_max[0] - m.temp_C - TEMP_LIMIT_MARGIN_C))
        if kind == "protein" and m.temp_C < PROTEIN_HEAT_BELOW_C:
            opts.append("heating is covered in the separate protein-temperature note")
        elif dT >= 5.0:
            D2 = float(_phys.diffusion_cm2_s(max(e.mw, 1.0), kind, phi, m.temp_C + dT, m.organic))
            r2 = float(_phys.reduced_plate_height(nu * D / D2, k, kind)) / h_min
            opts.append(f"raising the temperature by {dT:.0f} degC raises D_m by x{D2 / D:.1f} in the model and lowers it to about {r2:.1f}")
        opts.append("core-shell or smaller particles (C term ~ d_p^2) or a shorter, narrower column keep efficiency at speed")
        fix = ("Mass transfer (the C term) dominates; in the model " + "; ".join(opts) + ". Peak width scales roughly with the square root of h, "
               "so the gain is real but smaller than the h ratio suggests.")
    else:
        fix = (f"Longitudinal diffusion dominates (flow below the optimum): raising the flow towards {f_opt:.2f} mL/min would sharpen peaks "
               "and shorten the run, if pressure allows.")
    return [_adv(level, "flow_van_deemter", "Flow rate is far from the plate-height optimum",
                 f"For {e.name} ({kind}, {e.mw:.0f} Da) the modelled plate height at {m.flow_mL_min:g} mL/min is about {ratio:.1f} x its minimum "
                 f"(reduced velocity nu = {nu:.0f} versus an optimum near {nu_opt:.1f}; the model's minimum lies near {f_opt:.2f} mL/min on this "
                 f"column{', rarely a practical flow' if f_opt < 0.25 * m.flow_mL_min else ''}){more}. " + fix, "plate_height")]


def rule_protein_heat(c: _Ctx) -> List[Advisory]:
    """Proteins at < 50 degC: suggest heating."""
    prot = c.of_kind("protein")
    T = c.method.temp_C
    if not prot or T >= PROTEIN_HEAT_BELOW_C:
        return []
    tmax, src = c.t_max
    target = min(PROTEIN_HEAT_TARGET_C, tmax - TEMP_LIMIT_MARGIN_C)
    acid = ""
    if c.ph is not None and c.ph <= ACID_PH:
        acid = " Acidic eluent plus heat can cleave labile bonds (e.g. Asp-Pro) over hours; keep collected fractions cold and process promptly."
    if target > T + 5.0:
        act = (f"Raise the column temperature to about {target:.0f} degC (limit {tmax:.0f} degC, {src}); in the model D_m roughly doubles "
               "between 25 and 60 degC. Use an eluent pre-heater so the mobile phase enters the column at column temperature.")
    else:
        act = (f"The column limit ({tmax:.0f} degC, {src}) leaves no room to heat; for proteins consider a polymeric or temperature-stabilised "
               "column rated for 60-80 degC.")
    return [_adv("info", "protein_heat", "Proteins usually separate better hot",
                 f"{_names([e.name for e in prot])} at {T:.0f} degC: heat speeds diffusion and adsorption/desorption, lowers viscosity and pressure, "
                 "merges conformer peaks and usually improves recovery and peak shape. " + act + acid + " Check the protein tolerates it.",
                 "proteins_need_heat")]


def rule_acid_hydrolysis(c: _Ctx) -> List[Advisory]:
    """pH <= ~2 with T > 40 degC: hydrolysis of the bonded phase and acid-labile analyte bonds."""
    if c.ph is None or c.ph > ACID_PH or c.method.temp_C <= ACID_T_C:
        return []
    lo, _ = c.ph_lo
    return [_adv("info", "acid_hydrolysis", "Acidic eluent at elevated temperature",
                 f"pH {c.ph:.1f} at {c.method.temp_C:.0f} degC accelerates two slow processes: hydrolysis of the siloxane bond that anchors the "
                 f"bonded phase (column rated down to pH {lo:g}; retention drifts down over the column's life) and acid-catalysed cleavage or "
                 "modification of labile analytes (e.g. Asp-Pro bonds in peptides over hours). Use a sterically protected / low-pH-rated column, "
                 "keep T as low as the separation allows, and keep fractions cold and lyophilise promptly.", "temperature")]


def _wash_plateau(g) -> Tuple[float, float]:
    """(highest %B reached, minutes spent at it) - the 'wash' of a program that later returns to the start."""
    pts = g.points
    bmax = max(b for _, b in pts)
    hold = sum(t1 - ta for (ta, b0), (t1, b1) in zip(pts, pts[1:]) if b0 >= bmax - 0.5 and b1 >= bmax - 0.5)
    return bmax, hold


def rule_carryover(c: _Ctx) -> List[Advisory]:
    """Hydrophobic (>= 50 % ACN-equivalent) peptides/proteins: carry-over risk and wash adequacy."""
    if c.sim is None:
        return []
    m = c.method
    scale = _num(c.organic_info, "phi_scale", 1.0) or 1.0
    hyd = []
    for e in c.of_kind("peptide", "protein"):
        if e.idx is None or not bool(c.sim.eluted[e.idx]):
            continue
        if float(c.sim.phi_e[e.idx]) / scale >= HYDROPHOBIC_PHI_ACN:
            hyd.append((e, float(c.sim.pct_b_e[e.idx])))
    if not hyd:
        return []
    bmax, hold = _wash_plateau(m.gradient)
    weak_wash = bmax < WASH_MIN_PCT_B or hold < WASH_MIN_V0 * m.t0_min
    wash = f"The program reaches at most {bmax:.0f} %B and stays there {hold:.1f} min ({hold / m.t0_min:.1f} V0)"
    wash += ", which is not an effective wash. " if weak_wash else ". "
    return [_adv("warn" if weak_wash else "info", "carryover", "Hydrophobic analytes: carry-over risk",
                 f"{_names([f'{e.name} ({p:.0f} %B)' for e, p in hyd])} elute(s) at >= {100 * HYDROPHOBIC_PHI_ACN:.0f} % acetonitrile-equivalent. Such "
                 "peptides and proteins stick to injector parts, frits and the column head and re-appear in later blanks. " + wash +
                 f"Finish the analysis with at least {WASH_MIN_V0:g}-5 V0 ({WASH_MIN_V0 * m.t0_min:.0f}-{5 * m.t0_min:.0f} min) at 90-95 %B (isopropanol in "
                 "the wash helps for stubborn material), use a strong needle wash, and run a blank after the highest-concentration sample.", "artefacts")]


def rule_ionisable_ph_pka(c: _Ctx) -> List[Advisory]:
    """Small molecules whose pKa is within +/-1 of the eluent pH."""
    pH = c.ph
    if pH is None:
        return []
    hits = []
    for e in c.of_kind("small"):
        for key, label in (("pKa_acid", "acid"), ("pKa_base", "base")):
            pka = e.meta.get(key)
            try:
                pka = float(pka)
            except (TypeError, ValueError):
                continue
            if math.isfinite(pka) and abs(pH - pka) < PKA_WINDOW:
                ion = 1.0 / (1.0 + 10.0 ** (pka - pH)) if label == "acid" else 1.0 / (1.0 + 10.0 ** (pH - pka))
                hits.append((e.name, label, pka, ion))
    if not hits:
        return []
    desc = _names([f"{n} ({lab}, pKa {p:.1f}, {100 * ion:.0f} % ionised)" for n, lab, p, ion in hits])
    return [_adv("warn", "ionisable_ph_pka", "Eluent pH is close to an analyte pKa",
                 f"At pH about {pH:.1f}: {desc}. Within about one pH unit of the pKa the neutral/ionised ratio, and therefore retention, changes "
                 "steeply, so small pH errors, buffer-capacity limits or the pH shift on adding organic solvent move peaks and can change elution "
                 "order. For robustness choose a pH at least two units away from the pKa (acids: pH <= pKa - 2 retains them; bases: pH >= pKa + 2 "
                 "retains them but needs a pH-stable column) and a buffer whose own pKa is within +/-1 of that pH.", "ph_ionisation")]


def rule_low_uv_response(c: _Ctx) -> List[Advisory]:
    """Analytes with negligible absorptivity at the detection wavelength."""
    if c.sim is None:
        return []
    low = [e for e in c.analytes if e.epsilon is not None and e.epsilon < LOW_EPSILON]
    if not low:
        return []
    has_peptide = any(e.kind in ("peptide", "protein") for e in low)
    tip = ("Peptide bonds absorb at 205-220 nm: detect at 214-220 nm (Trp/Tyr are only needed for 280 nm)."
           if has_peptide else "Detect near the analyte's absorption maximum, or use MS, CAD or ELSD.")
    return [_adv("warn", "low_uv_response", "Analytes barely absorb at the detection wavelength",
                 f"{_names([f'{e.name} (eps about {e.epsilon:.0f} M^-1 cm^-1)' for e in low])} at {c.detect_nm:.0f} nm (below {LOW_EPSILON:g}, roughly 1 % of "
                 "a typical aromatic chromophore): the peak will be tiny or invisible. " + tip, "detection_uv")]


def _weak_ion_pairing_applies(c: _Ctx) -> bool:
    """Low-pH, low-ionic-strength acid eluent whose anion pairs only weakly with protonated bases (formic-acid type).

    Not applicable to (i) buffers (ammonium formate/acetate/bicarbonate: ionic strength is already supplied, and at
    near-neutral or high pH most basic sites are partly or fully neutral, so TFA/formate advice would be irrelevant or
    would defeat the purpose of the eluent), (ii) non-volatile phosphate (20 mM; the catalogue notes that its ionic
    strength gives good peak shape for bases) and (iii) any eluent above ION_PAIR_ADVICE_PH_MAX."""
    info = c.additive_info
    ph = c.ph
    if ph is not None and ph > ION_PAIR_ADVICE_PH_MAX:
        return False
    kind = info.get("kind")
    if isinstance(kind, str):
        if kind not in ("acid", "ion_pair_acid"):
            return False
        if info.get("volatile") is False:
            return False
    elif c.family != "FA":
        return False                      # no catalogue kind: only the plain formic-acid key is recognised
    ips = _num(info, "ion_pair_strength")
    return ips <= 1.0 if ips is not None else c.family == "FA"


def rule_weak_ion_pairing(c: _Ctx) -> List[Advisory]:
    """Peptides/proteins with a weak ion-pairing acid eluent (formic acid type)."""
    ents = c.of_kind("peptide", "protein")
    if not ents or not _weak_ion_pairing_applies(c):
        return []
    label = c.additive_info.get("label") or getattr(c.cond, "additive", "additive")
    return [_adv("info", "weak_ion_pairing", "Weak ion pairing for peptides/proteins",
                 f"{label} pairs only weakly with protonated basic groups, so basic peptides and proteins often give broader, more tailing peaks, shorter "
                 "retention and lower loadability than with TFA (the effect depends on the column; modern high-purity or charged-surface silica "
                 "copes better). Options: 5-10 mM ammonium formate with the acid for ionic strength, a higher temperature, difluoroacetic acid or "
                 "TFA when MS sensitivity allows, and lower sample load.", "ion_pairing")]


RULES: List[Tuple[str, Callable[[_Ctx], List[Advisory]]]] = [
    ("conditions_mismatch", rule_conditions_mismatch),
    ("pressure", rule_pressure),
    ("methanol_pressure", rule_methanol_pressure),
    ("ph_range", rule_ph_range),
    ("alkaline_temperature", rule_alkaline_temperature),
    ("temperature_limit", rule_temperature_limit),
    ("protein_small_pore", rule_protein_small_pore),
    ("large_peptide_ligand", rule_large_peptide_ligand),
    ("small_molecule_wide_pore", rule_small_molecule_wide_pore),
    ("tfa_ms", rule_tfa_ms),
    ("nonvolatile_ms", rule_nonvolatile_ms),
    ("uv_cutoff", rule_uv_cutoff),
    ("baseline_drift_tfa", rule_baseline_drift_tfa),
    ("baseline_drift_formic", rule_baseline_drift_formic),
    ("strong_sample_solvent", rule_strong_sample_solvent),
    ("not_eluted", rule_not_eluted),
    ("elutes_after_gradient", rule_elutes_after_gradient),
    ("unretained", rule_unretained),
    ("dwell_volume", rule_dwell_volume),
    ("gradient_steep", rule_gradient_steep),
    ("gradient_shallow", rule_gradient_shallow),
    ("reequilibration", rule_reequilibration),
    ("flow_van_deemter", rule_flow_van_deemter),
    ("protein_heat", rule_protein_heat),
    ("acid_hydrolysis", rule_acid_hydrolysis),
    ("carryover", rule_carryover),
    ("ionisable_ph_pka", rule_ionisable_ph_pka),
    ("low_uv_response", rule_low_uv_response),
    ("weak_ion_pairing", rule_weak_ion_pairing),
]


def advise(method: "engine.Method", sim: Optional["engine.Simulation"], cond: "phases.Conditions", compounds: Sequence[Any],
           detect_nm: float = 214.0, column_key: Optional[str] = None, instrument_key: Optional[str] = None,
           *, ms_detection: Optional[bool] = None) -> List[Advisory]:
    """Rule-based method advice (screening level, advisory only).

    Parameters
    ----------
    method, sim, cond : the current engine.Method, its engine.Simulation (may be None: rules that need
        simulated retention are then skipped) and the phases.Conditions used to build the analytes.
    compounds : sequence of compounds.Compound (only ``name``, ``kind``, ``mw``, ``meta`` are read).
    detect_nm : detection wavelength (nm).
    column_key, instrument_key : optional keys into ``phases.COLUMNS`` / ``phases.INSTRUMENTS`` (limits).
    ms_detection : optional extension (not in the original contract signature).  None = unknown (MS rules
        give 'info'), True = MS is used (MS rules escalate), False = MS rules are silent.

    Returns a list sorted errors first (then warn, info, ok); within a level, rule order.  A single 'ok'
    advisory is returned when there is no error or warning.  A rule that raises is reported as an 'info'
    advisory instead of breaking the app.  All thresholds are module constants documented above; model-based
    numbers (pressure +/-30 %, k*, plate height) are teaching-grade estimates.
    """
    ctx = _Ctx(method, sim, cond, compounds, detect_nm, column_key, instrument_key, ms_detection)
    out: List[Advisory] = []
    failed = False
    for rid, fn in RULES:
        try:
            out.extend(fn(ctx))
        except Exception as exc:  # noqa: BLE001 - advisor must never break the UI
            failed = True
            out.append(Advisory("info", f"Advisor check '{rid}' could not be evaluated", f"{type(exc).__name__}: {exc}", None, rid))
    seen, uniq = set(), []
    for a in out:
        key = (a.level, a.title)
        if key not in seen:
            seen.add(key)
            uniq.append(a)
    uniq.sort(key=lambda a: LEVEL_ORDER.get(a.level, 9))
    if not failed and not any(a.level in ("error", "warn") for a in uniq):
        uniq.append(Advisory("ok", "No problems found by the automatic checks",
                             f"{len(RULES)} rule-based checks (pressure, pH, temperature, column choice, gradient, sample solvent, detection, "
                             "re-equilibration, ...) raised no error or warning. These are screening rules on a simplified model, not a "
                             "validation: confirm with a real injection.", None, "ok"))
    return uniq
