"""
Physical-property models for RP-HPLC simulation (pure NumPy / SciPy, offline).

Everything here is an *engineering approximation* intended for teaching and for
order-of-magnitude method planning. Accuracy is stated per function.

Units (used consistently across the package)
--------------------------------------------
time            minutes (min)            flow        mL/min
volume          mL (µL where named _uL)  length      mm (column), cm (diffusion)
pressure        bar                      viscosity   cP (= mPa·s)
temperature     °C at the API, K inside formulas
phi             organic-solvent volume fraction, 0..1

References (formulas only; constants are rounded engineering values)
--------------------------------------------------------------------
* Wilke C.R., Chang P. (1955) AIChE J. 1, 264 - diffusion of small solutes.
* Young M.E., Carroad P.A., Bell R.L. (1980) Biotechnol. Bioeng. 22, 947 -
  D = 8.34e-8 * T / (eta * M^(1/3)) for globular proteins (cm^2/s, K, cP, Da).
* Kozeny-Carman / Darcy: dP = Phi * eta * L * u0 / dp^2 (Neue, HPLC Columns, 1997).
* Knox J.H. (1977) J. Chromatogr. Sci. 15, 352 - reduced plate height equation.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
from scipy.interpolate import PchipInterpolator

R_GAS = 8.314462618  # J / (mol K)
LN10 = math.log(10.0)

# --------------------------------------------------------------------------- #
# Organic modifiers
# --------------------------------------------------------------------------- #
# viscosity of organic/water mixtures at 25 degC vs organic volume fraction
# (cP).  Rounded literature-style values (+/- ~5 %); the maxima at ~20 % ACN,
# ~40 % MeOH and ~50 % IPA are the physically important features.
_PHI_GRID = np.linspace(0.0, 1.0, 11)
_VISC25 = {
    "ACN": [0.89, 0.94, 0.97, 0.96, 0.90, 0.80, 0.69, 0.58, 0.48, 0.40, 0.34],
    "MeOH": [0.89, 1.12, 1.38, 1.56, 1.62, 1.55, 1.38, 1.16, 0.93, 0.72, 0.545],
    "IPA": [0.89, 1.46, 2.00, 2.45, 2.70, 2.75, 2.65, 2.50, 2.30, 2.15, 2.04],
}
# Arrhenius-type temperature coefficient B in eta(T)=eta25*exp(B*(1/T-1/298.15)), K
_VISC_B = {"water": 1830.0, "ACN": 900.0, "MeOH": 1400.0, "IPA": 2500.0}

ORGANIC_INFO: Dict[str, Dict[str, float]] = {
    # name -> molar mass (g/mol), liquid molar volume (cm3/mol), Wilke-Chang association factor
    "ACN": {"mw": 41.05, "vm": 52.2, "psi": 1.0},
    "MeOH": {"mw": 32.04, "vm": 40.5, "psi": 1.9},
    "IPA": {"mw": 60.10, "vm": 76.5, "psi": 1.2},
}
WATER = {"mw": 18.015, "vm": 18.07, "psi": 2.6}

_VISC_INTERP = {k: PchipInterpolator(_PHI_GRID, np.asarray(v)) for k, v in _VISC25.items()}


def _check_organic(organic: str) -> str:
    if organic not in _VISC25:
        raise ValueError(f"Unknown organic modifier {organic!r}; use one of {sorted(_VISC25)}")
    return organic


def viscosity_cP(phi, temp_C: float = 25.0, organic: str = "ACN"):
    """Dynamic viscosity (cP) of an organic/water mixture. Vectorised in ``phi``.

    Accuracy ~ +/-5-8 % over 15-70 degC. Reproduces the viscosity maximum of
    ACN/water (~20 % ACN), MeOH/water (~40 %) and IPA/water (~50 %) - the reason
    column back-pressure *rises* then falls during a water->ACN gradient.
    """
    organic = _check_organic(organic)
    phi = np.clip(np.asarray(phi, dtype=float), 0.0, 1.0)
    eta25 = _VISC_INTERP[organic](phi)
    b_mix = _VISC_B["water"] * (1.0 - phi) + _VISC_B[organic] * phi
    t_k = float(temp_C) + 273.15
    return eta25 * np.exp(b_mix * (1.0 / t_k - 1.0 / 298.15))


# --------------------------------------------------------------------------- #
# Diffusion
# --------------------------------------------------------------------------- #
def _mixture_psi_m(phi, organic: str):
    """Wilke-Chang (psi*M_solvent) for a volume-fraction mixture, mole-fraction weighted."""
    info = ORGANIC_INFO[organic]
    phi = np.clip(np.asarray(phi, dtype=float), 0.0, 1.0)
    n_org = phi / info["vm"]
    n_w = (1.0 - phi) / WATER["vm"]
    x_org = n_org / (n_org + n_w)
    psi_m = x_org * info["psi"] * info["mw"] + (1.0 - x_org) * WATER["psi"] * WATER["mw"]
    return psi_m


def diffusion_cm2_s(mw, kind: str, phi, temp_C: float = 25.0, organic: str = "ACN"):
    """Molecular diffusion coefficient D_m (cm^2/s) in the mobile phase.

    kind == 'small'            Wilke-Chang with V_A ~ 1.2*M (cm3/mol at Tb)
    kind in {'peptide','protein'}  Young et al. 1980 (valid >~ 500 Da, globular)
    Accuracy ~ +/-25 %. Both forms are proportional to T/eta, so heating a
    column or moving to a thinner mobile phase raises D_m.
    """
    mw = np.asarray(mw, dtype=float)
    t_k = float(temp_C) + 273.15
    eta = viscosity_cP(phi, temp_C, organic)
    if kind == "small":
        v_a = 1.2 * np.maximum(mw, 30.0)
        psi_m = _mixture_psi_m(phi, organic)
        return 7.4e-8 * np.sqrt(psi_m) * t_k / (eta * v_a ** 0.6)
    return 8.34e-8 * t_k / (eta * np.maximum(mw, 300.0) ** (1.0 / 3.0))


# --------------------------------------------------------------------------- #
# Column hydraulics
# --------------------------------------------------------------------------- #
def void_volume_mL(length_mm: float, id_mm: float, eps_t: float = 0.65) -> float:
    """Total mobile-phase volume of the column, V0 = eps_T * pi * r^2 * L (mL)."""
    return eps_t * math.pi * (id_mm / 2.0) ** 2 * length_mm / 1000.0  # mm3 -> mL


def linear_velocity_cm_s(flow_mL_min: float, length_mm: float, id_mm: float, eps_t: float = 0.65) -> float:
    """u0 = L / t0 (cm/s) based on total porosity."""
    t0_s = void_volume_mL(length_mm, id_mm, eps_t) / flow_mL_min * 60.0
    return (length_mm / 10.0) / t0_s


def pressure_drop_bar(eta_cP, flow_mL_min: float, length_mm: float, id_mm: float,
                      dp_um: float, eps_t: float = 0.65, flow_resistance: float = 800.0):
    """Column pressure drop (bar), Darcy / Kozeny-Carman form.

        dP = Phi * eta * L * u0 / dp^2      (SI inside)

    ``flow_resistance`` Phi is typically 500-1000 for well packed beds; the
    result is only good to roughly +/-30 % because real columns differ in
    permeability, frits and temperature gradients.
    """
    area_m2 = math.pi * (id_mm * 1e-3 / 2.0) ** 2
    u0 = (flow_mL_min * 1e-6 / 60.0) / (area_m2 * eps_t)  # m/s
    dp_pa = flow_resistance * (np.asarray(eta_cP, dtype=float) * 1e-3) * (length_mm * 1e-3) * u0 / (dp_um * 1e-6) ** 2
    return dp_pa / 1e5


# --------------------------------------------------------------------------- #
# Band broadening (Knox-type reduced plate height)
# --------------------------------------------------------------------------- #
# (A, B, c_mobile, c_stationary) per solute class.  The classes differ mainly in
# the C term because large solutes equilibrate slowly with the bonded phase and
# pore liquid.  Values chosen so that h_min ~ 2 for small molecules (N ~ 12-15k
# for 150 x 4.6 mm, 5 um) and N falls several-fold for proteins at the same
# flow - the well-known reason proteins need heat, short columns and shallow
# gradients.
_KNOX = {
    "small": (1.0, 2.0, 0.02, 0.03),
    "peptide": (1.0, 2.0, 0.03, 0.07),
    "protein": (1.2, 2.0, 0.05, 0.15),
}


def hydrodynamic_radius_nm(mw) -> np.ndarray:
    """Stokes radius (nm) of a compact solute, consistent with the Young et al. diffusion law used in
    :func:`diffusion_cm2_s`:  R_h = kT / (6 pi eta D)  with  D = 8.34e-8 T / (eta M^(1/3))  ->  R_h = 0.0878 M^(1/3) nm.
    Gives ~2.1 nm for lysozyme and ~3.6 nm for serum albumin (literature ~1.9-2.2 and ~3.5 nm)."""
    return 0.0878 * np.maximum(np.asarray(mw, dtype=float), 30.0) ** (1.0 / 3.0)


def pore_diffusion_hindrance(mw, pore_A: float):
    """Renkin hindrance factor K_d (0..1) for diffusion of a rigid sphere of radius R_h inside a cylindrical
    pore of diameter ``pore_A`` (Angstrom):  K_d = 1 - 2.104 l + 2.09 l^3 - 0.95 l^5,  l = R_h / r_pore.

    It multiplies the free diffusivity inside the particle, so the intraparticle (stagnant mobile-phase)
    mass-transfer term of the Knox equation grows as 1/K_d.  ~1 for small molecules, ~0.7 for a 14 kDa protein in
    300 A pores, ~0.25 in 100 A pores - why proteins need wide-pore packings.  Clamped to >= 0.03 (solutes larger than
    ~0.8 of the pore radius are practically excluded).  Teaching-grade: pores are not uniform cylinders; the
    accompanying loss of accessible surface (retention) is NOT modelled."""
    lam = np.clip(hydrodynamic_radius_nm(mw) / (0.05 * float(pore_A)), 0.0, 1.0)
    kd = 1.0 - 2.104 * lam + 2.09 * lam ** 3 - 0.95 * lam ** 5
    return np.maximum(kd, 0.03)


def reduced_plate_height(nu, k, kind: str = "small", hindrance=1.0):
    """Knox reduced plate height h = H/dp as a function of reduced velocity nu = u dp / D_m.

        h = A nu^(1/3) + B / nu + [c_m / K_d + c_s (k/(1+k))^2] nu

    ``hindrance`` = K_d from :func:`pore_diffusion_hindrance` (1 = unhindered, the default).
    """
    a, b, c_m, c_s = _KNOX.get(kind, _KNOX["small"])
    nu = np.maximum(np.asarray(nu, dtype=float), 0.05)
    k = np.maximum(np.asarray(k, dtype=float), 0.0)
    kd = np.maximum(np.asarray(hindrance, dtype=float), 0.03)
    return a * nu ** (1.0 / 3.0) + b / nu + (c_m / kd + c_s * (k / (1.0 + k)) ** 2) * nu
