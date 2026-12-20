"""
RP-HPLC gradient engine: exact Linear-Solvent-Strength (LSS) migration, band
broadening with gradient compression, chromatogram synthesis.

Model summary
-------------
Retention (LSS, Snyder):           log10 k(phi) = log_kw - S * phi        phi = organic volume fraction
Mobile-phase element that is at column position x (0 inlet .. 1 outlet) at time t
entered the column at inlet-time  s = t - t0 * x.  A band moves at
dx/dt = 1 / (t0 (1 + k)), hence in the s-frame

        dx/ds = 1 / (t0 * k(phi_in(s)))          (exact, no approximation)

so the migration fraction x(s) is a plain integral of 1/k over inlet-time and
elution (x = 1) happens at  t_R = s_e + t0.  For piecewise-linear gradient
programs the integral is analytic per segment, therefore retention times here
carry **no numerical-integration error** (tests compare against a brute-force
ODE and the textbook closed form incl. dwell-volume correction).

Band width (first-order dispersion theory): a random displacement xi of the
band at position x1 shifts elution time by  dt = -xi * t0 * k_e * (1+k1)/k1.
With plate-height variance source (H/L) dx this gives

        sigma_col^2 = t0^2 * k_e^2 * INT_0^1 (H(x)/L) ((1+k(x))/k(x))^2 dx

which reduces to the textbook isocratic  t0^2 (1+k)^2 / N  for constant k and
contains the gradient *band compression* automatically (tests verify this by
Monte-Carlo random-walk simulation).  H follows a Knox equation with
retention- and size-dependent mass-transfer terms (physics.py).

Further variance contributions (added in quadrature, all in time units):
injection (V_inj focused by k_e/k_inj; heuristic strong-solvent penalty),
extra-column volume, detector time constant; optional exponential tailing.

Units: minutes, mL, mL/min, mm, cP, bar; phi as a 0..1 volume fraction.
All outputs are teaching-grade predictions, not validated vendor-grade values.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import physics as ph

LN10 = ph.LN10
SQRT2PI = math.sqrt(2.0 * math.pi)

__all__ = [
    "Column", "Gradient", "Detector", "Method", "Analyte", "Simulation",
    "simulate", "retention_times", "isocratic_k", "analytic_linear_tR",
]


# --------------------------------------------------------------------------- #
# Data classes
# --------------------------------------------------------------------------- #
@dataclass
class Column:
    length_mm: float = 150.0
    id_mm: float = 4.6
    dp_um: float = 5.0
    pore_A: float = 100.0
    eps_t: float = 0.65            # total porosity (fully porous ~0.65-0.70, core-shell ~0.5-0.55)
    flow_resistance: float = 800.0 # Phi in dP = Phi*eta*L*u0/dp^2
    ligand: str = "C18"
    name: str = ""

    @property
    def v0_mL(self) -> float:
        return ph.void_volume_mL(self.length_mm, self.id_mm, self.eps_t)


@dataclass
class Gradient:
    """Pump program: list of (time_min, percent_B) breakpoints, linear in between,
    held at the last value afterwards.  Duplicate times make a step."""
    points: List[Tuple[float, float]]

    def __post_init__(self):
        pts = [(float(t), float(b)) for t, b in self.points]
        if not pts:
            raise ValueError("Gradient needs at least one point")
        pts.sort(key=lambda p: p[0])
        if pts[0][0] > 0.0:
            pts.insert(0, (0.0, pts[0][1]))
        if pts[0][0] < 0.0:
            raise ValueError("Gradient times must be >= 0")
        for _, b in pts:
            if not (0.0 <= b <= 100.0):
                raise ValueError("%B must be within 0..100")
        self.points = pts

    # -- constructors ------------------------------------------------------ #
    @classmethod
    def linear(cls, b_start: float, b_end: float, t_gradient: float,
               initial_hold: float = 0.0, final_hold: float = 0.0) -> "Gradient":
        pts = [(0.0, b_start)]
        t = 0.0
        if initial_hold > 0:
            t += initial_hold
            pts.append((t, b_start))
        t += t_gradient
        pts.append((t, b_end))
        if final_hold > 0:
            t += final_hold
            pts.append((t, b_end))
        return cls(pts)

    @classmethod
    def isocratic(cls, pct_b: float, duration: float) -> "Gradient":
        return cls([(0.0, pct_b), (duration, pct_b)])

    # -- evaluation -------------------------------------------------------- #
    @property
    def t_end(self) -> float:
        return self.points[-1][0]

    @property
    def b_initial(self) -> float:
        return self.points[0][1]

    def pct_at(self, t):
        """%B delivered by the pump at pump-time t (clamped at both ends)."""
        arr = np.asarray(self.points)
        return np.interp(np.asarray(t, dtype=float), arr[:, 0], arr[:, 1])

    def main_ramp(self):
        """The main gradient ramp as ``(t_start, t_end, b_start, b_end)`` (min, min, %B, %B), or ``None``
        for an isocratic program.

        It runs from the first change in %B to the *first time the largest excursion from the initial %B is
        reached*, so washing at high %B and returning to the starting composition for re-equilibration
        (e.g. 5 -> 60 -> 95 -> hold -> 5) does not make the ramp look flat or inflate its duration.
        A pure step (no time between the change and the extreme) returns ``t_end == t_start``."""
        arr = np.asarray(self.points)
        t, b = arr[:, 0], arr[:, 1]
        ch = np.nonzero(np.abs(np.diff(b)) > 1e-12)[0]
        if ch.size == 0:
            return None
        i0 = int(ch[0])
        j = max(int(np.argmax(np.abs(b - b[0]))), i0 + 1)
        return float(t[i0]), float(t[j]), float(b[i0]), float(b[j])

    def ramp_time(self) -> float:
        """Duration (min) of the main ramp (see :meth:`main_ramp`); 0 for isocratic or pure-step programs."""
        r = self.main_ramp()
        return 0.0 if r is None else float(r[1] - r[0])


@dataclass
class Detector:
    wavelength_nm: float = 214.0
    path_cm: float = 1.0
    tau_s: float = 0.1                      # electronic time constant
    noise_mAU: float = 0.0                  # rms white noise
    baseline_mAU: float = 0.0
    drift_mAU_per_phi: float = 0.0          # baseline shift for a 0->1 organic change at the flow cell


@dataclass
class Method:
    column: Column = field(default_factory=Column)
    gradient: Gradient = field(default_factory=lambda: Gradient.linear(5, 65, 30))
    flow_mL_min: float = 1.0
    temp_C: float = 30.0
    organic: str = "ACN"
    phi_A: float = 0.0               # organic fraction in eluent A (0 = pure aqueous)
    phi_B: float = 1.0               # organic fraction in eluent B (0.95 = 95 % organic)
    dwell_mL: float = 0.6            # gradient dwell volume (pump mixer -> column inlet)
    inj_uL: float = 10.0
    sample_phi: Optional[float] = None   # organic fraction of the sample solvent (None -> weak)
    sigma_ec_uL: float = 8.0         # extra-column volume std-dev (injector, tubing, flow cell)
    detector: Detector = field(default_factory=Detector)
    run_time_min: Optional[float] = None

    # -- derived quantities -------------------------------------------------- #
    @property
    def t0_min(self) -> float:
        return self.column.v0_mL / self.flow_mL_min

    @property
    def t_dwell_min(self) -> float:
        return self.dwell_mL / self.flow_mL_min

    @property
    def u0_cm_s(self) -> float:
        return ph.linear_velocity_cm_s(self.flow_mL_min, self.column.length_mm,
                                       self.column.id_mm, self.column.eps_t)

    @property
    def effective_run_time(self) -> float:
        if self.run_time_min is not None:
            return float(self.run_time_min)
        return self.gradient.t_end + self.t_dwell_min + 2.0 * self.t0_min

    def phi_from_pct(self, pct_b):
        return self.phi_A + (self.phi_B - self.phi_A) * np.asarray(pct_b, dtype=float) / 100.0

    def pct_from_phi(self, phi):
        span = self.phi_B - self.phi_A
        return 100.0 * (np.asarray(phi, dtype=float) - self.phi_A) / span if span != 0 else np.zeros_like(phi)

    def phi_inlet(self, t):
        """Organic fraction entering the column at time t (after the dwell volume)."""
        return self.phi_from_pct(self.gradient.pct_at(np.asarray(t, dtype=float) - self.t_dwell_min))

    def phi_outlet(self, t):
        """Organic fraction leaving the column at time t (inlet composition t0 earlier)."""
        return self.phi_inlet(np.asarray(t, dtype=float) - self.t0_min)

    def replace(self, **kw) -> "Method":
        return dataclasses.replace(self, **kw)


@dataclass
class Analyte:
    """One solute with *effective* LSS parameters under the method's conditions.

    log_kw / S must already include stationary-phase, organic, additive and
    temperature effects (see analytes.apply_conditions); the engine is pure physics.
    """
    name: str
    log_kw: float
    S: float
    mw: float = 1000.0
    kind: str = "peptide"            # 'small' | 'peptide' | 'protein'  (band-broadening class)
    amount_nmol: float = 1.0
    epsilon: float = 10000.0         # M^-1 cm^-1 at the detection wavelength
    tailing_s: float = 0.0           # exponential tail time constant (seconds); 0 = Gaussian
    color: Optional[str] = None
    meta: Dict = field(default_factory=dict)

    def k_at(self, phi):
        return 10.0 ** (self.log_kw - self.S * np.asarray(phi, dtype=float))


# --------------------------------------------------------------------------- #
# LSS helpers
# --------------------------------------------------------------------------- #
def isocratic_k(analyte: Analyte, phi) -> np.ndarray:
    return analyte.k_at(phi)


def analytic_linear_tR(log_kw: float, S: float, t0: float, t_dwell: float,
                       phi0: float, phi1: float, t_grad: float) -> float:
    """Textbook closed form for a single linear ramp starting at t=0 (valid while
    the band elutes *inside* the ramp and t_dwell < t0*k0):

        t_R = t0 + t_D + (t0/b) log10[ 1 + 2.303 b (k0 - t_D/t0) ],   b = S (phi1-phi0) t0 / t_G
    """
    k0 = 10.0 ** (log_kw - S * phi0)
    b = S * (phi1 - phi0) * t0 / t_grad
    return t0 + t_dwell + (t0 / b) * math.log10(1.0 + LN10 * b * (k0 - t_dwell / t0))


# --------------------------------------------------------------------------- #
# Exact piecewise-analytic solution of  x(s) = INT ds / (t0 k)
# --------------------------------------------------------------------------- #
def _inlet_program(method: Method):
    """Breakpoints (s_b, phi_b), per-segment slopes m (d phi/ds) and durations ds.
    The last segment extends to +inf at constant composition."""
    tD = method.t_dwell_min
    pts = np.asarray(method.gradient.points, dtype=float)
    s_pts = pts[:, 0] + tD
    phi_pts = method.phi_from_pct(pts[:, 1])
    if tD > 1e-12:
        s_b = np.concatenate([[0.0], s_pts])
        phi_b = np.concatenate([[phi_pts[0]], phi_pts])
    else:
        s_b, phi_b = s_pts, phi_pts
    n = s_b.size
    ds = np.empty(n)
    ds[:-1] = np.diff(s_b)
    ds[-1] = np.inf
    m = np.zeros(n)
    dphi = np.diff(phi_b)
    ok = ds[:-1] > 1e-12
    m[:-1][ok] = dphi[ok] / ds[:-1][ok]
    return s_b, phi_b, m, ds


class _Mig:
    """Vectorised migration tables for A analytes over J gradient segments."""

    def __init__(self, method: Method, log_kw: np.ndarray, S: np.ndarray):
        self.method = method
        self.t0 = method.t0_min
        self.log_kw = np.asarray(log_kw, dtype=float)
        self.S = np.asarray(S, dtype=float)
        self.s_b, self.phi_b, self.m, self.ds = _inlet_program(method)
        t0 = self.t0
        ex = (self.S[:, None] * self.phi_b[None, :] - self.log_kw[:, None]) * LN10   # ln(1/k_j)
        self.inv_k = np.maximum(np.exp(np.clip(ex, -700.0, 700.0)), 1e-300)          # (A,J)
        self.a = self.S[:, None] * self.m[None, :] * LN10                           # d ln(1/k)/ds
        dur = self.ds.copy()
        dur[-1] = 0.0
        x = self.a * dur[None, :]
        small = np.abs(x) < 1e-9
        xs = np.where(small, 1.0, np.clip(x, -700.0, 700.0))
        g = np.where(small, 1.0, np.expm1(xs) / xs)
        dF = self.inv_k / t0 * dur[None, :] * g
        dF[:, -1] = np.inf
        self.F_end = np.cumsum(dF, axis=1)
        self.F_start = np.concatenate([np.zeros((dF.shape[0], 1)), self.F_end[:, :-1]], axis=1)

    # x -> (s, phi)
    def invert(self, target: np.ndarray):
        """target: (A, T) migration fractions in (0, 1]. Returns s, phi, seg (A, T)."""
        t = np.asarray(target, dtype=float)
        j = (self.F_end[:, None, :] < t[:, :, None]).sum(axis=2)
        j = np.minimum(j, self.F_end.shape[1] - 1)
        take = lambda arr: np.take_along_axis(arr, j, axis=1)
        F_j = take(self.F_start)
        k_j = 1.0 / take(self.inv_k)
        a_j = take(self.a)
        s_j = self.s_b[j]
        phi_j = self.phi_b[j]
        m_j = self.m[j]
        rem = np.maximum(t - F_j, 0.0)
        small = np.abs(a_j) < 1e-12
        a_safe = np.where(small, 1.0, a_j)
        arg = np.maximum(rem * self.t0 * k_j * a_j, -1.0 + 1e-15)
        delta = np.where(small, rem * self.t0 * k_j, np.log1p(arg) / a_safe)
        return s_j + delta, phi_j + m_j * delta, j

    # s -> x   (forward map, used for trajectories)
    def forward(self, s: np.ndarray):
        s = np.asarray(s, dtype=float)
        j = np.searchsorted(self.s_b, s, side="right") - 1
        j = np.clip(j, 0, self.s_b.size - 1)
        take = lambda arr: np.take_along_axis(arr, j, axis=1)
        u = s - self.s_b[j]
        a_j = take(self.a)
        x = a_j * u
        small = np.abs(x) < 1e-9
        xs = np.where(small, 1.0, np.clip(x, -700.0, 700.0))
        g = np.where(small, 1.0, np.expm1(xs) / xs)
        F = take(self.F_start) + take(self.inv_k) / self.t0 * u * g
        return F, self.phi_b[j] + self.m[j] * u


# --------------------------------------------------------------------------- #
# Chromatographic peak shapes
# --------------------------------------------------------------------------- #
def _emg_pdf(t, mu, sigma, tau):
    """Exponentially modified Gaussian density (1/min), numerically stable."""
    from scipy.special import erfc, erfcx
    t = np.asarray(t, dtype=float)
    shape = t.shape
    t = np.atleast_1d(t)
    z = (t - mu) / sigma
    b = (sigma / tau - z) / math.sqrt(2.0)
    out = np.empty_like(z)
    # b >= 0 (before / around the apex): erfcx form is stable.
    # b <  0 (far in the tail): erfcx would overflow (inf*0 = nan); use the direct form whose
    # exponent sigma^2/(2 tau^2) - (t-mu)/tau is always <= 0 on this branch.
    pos = b >= 0.0
    out[pos] = np.exp(-0.5 * z[pos] ** 2) * erfcx(b[pos]) / (2.0 * tau)
    neg = ~pos
    expo = sigma ** 2 / (2.0 * tau ** 2) - (t[neg] - mu) / tau
    out[neg] = np.exp(expo) * erfc(b[neg]) / (2.0 * tau)
    return out.reshape(shape)


def _emg_apex_offset(sigma: float, tau: float) -> float:
    """Distance (min) from the Gaussian centre mu to the EMG apex."""
    lo, hi = 0.0, sigma + 3.0 * tau
    grid = np.linspace(lo, hi, 2001)
    return float(grid[np.argmax(_emg_pdf(grid, 0.0, sigma, tau))])


# --------------------------------------------------------------------------- #
# Simulation result
# --------------------------------------------------------------------------- #
@dataclass
class Simulation:
    method: Method
    analytes: List[Analyte]
    t0: float
    t_dwell: float
    t_R: np.ndarray
    s_e: np.ndarray
    phi_e: np.ndarray
    pct_b_e: np.ndarray           # pump %B corresponding to the elution composition
    k0: np.ndarray                # k at the initial composition
    k_e: np.ndarray               # k at elution (instantaneous)
    sigma_col: np.ndarray
    sigma_inj: np.ndarray
    sigma_ec: float
    sigma_det: float
    sigma_g: np.ndarray           # Gaussian core std-dev (min)
    tau_tail: np.ndarray          # exponential tail (min)
    sigma_t: np.ndarray           # total second-moment std-dev incl. tail
    w4: np.ndarray                # 4 sigma_t (min)
    area_mAU_min: np.ndarray
    height_mAU: np.ndarray
    h_eff: np.ndarray             # mean reduced plate height along migration (dimensionless)
    N_app: np.ndarray             # apparent efficiency (t_R - t0)^2 / sigma^2 style, informational
    eluted: np.ndarray           # bool: elutes within the run time
    rs_next: np.ndarray           # resolution to the next-eluting neighbour (NaN for the last)
    order: np.ndarray             # indices sorted by t_R
    peak_capacity: float
    _mig: _Mig = field(repr=False, default=None)

    # ------------------------------------------------------------------ #
    @property
    def run_time(self) -> float:
        return self.method.effective_run_time

    @property
    def min_rs(self) -> float:
        v = self.rs_next[np.isfinite(self.rs_next)]
        return float(v.min()) if v.size else float("nan")

    def critical_pair(self) -> Optional[Tuple[int, int]]:
        """Indices (i, j) of the least-resolved adjacent pair among eluted peaks."""
        best, pair = float("inf"), None
        for idx in range(len(self.order) - 1):
            i, j = int(self.order[idx]), int(self.order[idx + 1])
            if not (self.eluted[i] and self.eluted[j]):
                continue
            if self.rs_next[i] < best:
                best, pair = float(self.rs_next[i]), (i, j)
        return pair

    def resolution(self, i: int, j: int) -> float:
        """Rs between any two analytes: |dt| / (2 (sigma_i + sigma_j))."""
        return float(abs(self.t_R[i] - self.t_R[j]) / (2.0 * (self.sigma_t[i] + self.sigma_t[j])))

    # ------------------------------------------------------------------ #
    def trajectory(self, i: int, n: int = 400):
        """Band path of analyte i: arrays (t, x) with x the migrated column fraction (0..1)."""
        s_e = float(self.s_e[i])
        s = np.linspace(0.0, s_e, n)[None, :]
        mig = _Mig(self.method, np.array([self.analytes[i].log_kw]), np.array([self.analytes[i].S]))
        F, _ = mig.forward(s)
        x = np.clip(F[0], 0.0, 1.0)
        x[-1] = 1.0
        t = s[0] + self.t0 * x
        return t, x

    def band_positions(self, times) -> np.ndarray:
        """x_i(t) for all analytes (A, T): 0 before injection motion, 1 once eluted."""
        times = np.asarray(times, dtype=float)
        out = np.zeros((len(self.analytes), times.size))
        for i in range(len(self.analytes)):
            t, x = self.trajectory(i, 600)
            out[i] = np.interp(times, t, x, left=0.0, right=1.0)
        return out

    def band_profile(self, i: int, n: int = 120):
        """Along-column profile for animation: dict(x, k, phi, sigma_x) where sigma_x is the
        spatial std-dev (column fraction) of band i when its centre is at x."""
        a = self.analytes[i]
        mig = _Mig(self.method, np.array([a.log_kw]), np.array([a.S]))
        xg = (np.arange(n) + 0.5) / n
        s, phi, _ = mig.invert(xg[None, :])
        k = 10.0 ** (a.log_kw - a.S * phi[0])
        h = _plate_height_tilde(self.method, a, phi[0], k)
        integ = h * ((1.0 + k) / k) ** 2
        cum = np.cumsum(integ) / n
        sigma_x = (k / (1.0 + k)) * np.sqrt(cum)
        t = s[0] + self.t0 * xg
        return {"x": xg, "t": t, "k": k, "phi": phi[0], "sigma_x": sigma_x}

    # ------------------------------------------------------------------ #
    def inlet_phi(self, t):
        return self.method.phi_inlet(t)

    def outlet_phi(self, t):
        return self.method.phi_outlet(t)

    def pressure_trace(self, t=None, n: int = 600):
        """Column pressure drop (bar) vs time, integrating viscosity along the column."""
        m = self.method
        t = np.linspace(0.0, self.run_time, n) if t is None else np.asarray(t, dtype=float)
        xs = (np.arange(24) + 0.5) / 24.0
        phi = m.phi_inlet(t[:, None] - self.t0 * xs[None, :])
        eta = ph.viscosity_cP(phi, m.temp_C, m.organic).mean(axis=1)
        dp = ph.pressure_drop_bar(eta, m.flow_mL_min, m.column.length_mm, m.column.id_mm,
                                  m.column.dp_um, m.column.eps_t, m.column.flow_resistance)
        return t, np.asarray(dp)

    def chromatogram(self, t=None, n: int = 4000, noise: bool = False, seed: int = 7,
                     baseline: bool = True, per_peak: bool = False):
        """Synthesise the detector trace (mAU). Returns (t, signal) or (t, signal, [peaks])."""
        m = self.method
        t = np.linspace(0.0, self.run_time, n) if t is None else np.asarray(t, dtype=float)
        sig = np.zeros_like(t)
        peaks = []
        for i, a in enumerate(self.analytes):
            tau = float(self.tau_tail[i])
            sg = float(self.sigma_g[i])
            if tau > 1e-9:
                mu = self.t_R[i] - _emg_apex_offset(sg, tau)
                y = _emg_pdf(t, mu, sg, tau)
            else:
                y = np.exp(-0.5 * ((t - self.t_R[i]) / sg) ** 2) / (sg * SQRT2PI)
            y = y * self.area_mAU_min[i]
            peaks.append(y)
            sig += y
        base = np.zeros_like(t)
        if baseline:
            d = m.detector
            phi_o = m.phi_outlet(t)
            base = d.baseline_mAU + d.drift_mAU_per_phi * (phi_o - float(m.phi_outlet(0.0)))
        out = sig + base
        if noise and m.detector.noise_mAU > 0:
            rng = np.random.default_rng(seed)
            out = out + rng.normal(0.0, m.detector.noise_mAU, size=t.shape)
        return (t, out, peaks) if per_peak else (t, out)

    def to_dataframe(self):
        import pandas as pd
        rows = []
        for i, a in enumerate(self.analytes):
            rows.append({
                "Analyte": a.name,
                "tR (min)": self.t_R[i],
                "%B at elution": self.pct_b_e[i],
                "k at start": self.k0[i],
                "k at elution": self.k_e[i],
                "σ (s)": self.sigma_t[i] * 60.0,
                "Width 4σ (s)": self.w4[i] * 60.0,
                "Height (mAU)": self.height_mAU[i],
                "Area (mAU·min)": self.area_mAU_min[i],
                "Rs to next": self.rs_next[i],
                "Eluted in run": bool(self.eluted[i]),
            })
        return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Plate height along the migration path
# --------------------------------------------------------------------------- #
def _plate_height_tilde(method: Method, analyte: Analyte, phi, k) -> np.ndarray:
    """H/L (dimensionless) for one analyte at composition phi and retention k."""
    col = method.column
    u = method.u0_cm_s
    dp_cm = col.dp_um * 1e-4
    D = ph.diffusion_cm2_s(analyte.mw, analyte.kind, phi, method.temp_C, method.organic)
    nu = u * dp_cm / D
    kd = float(ph.pore_diffusion_hindrance(analyte.mw, col.pore_A))      # restricted diffusion in the pores
    h = ph.reduced_plate_height(nu, k, analyte.kind, kd)
    return h * (col.dp_um * 1e-3) / col.length_mm


# --------------------------------------------------------------------------- #
# Main entry points
# --------------------------------------------------------------------------- #
def retention_times(method: Method, log_kw, S) -> np.ndarray:
    """Fast path: exact retention times only (min) for arrays of (log_kw, S)."""
    log_kw = np.atleast_1d(np.asarray(log_kw, dtype=float))
    S = np.atleast_1d(np.asarray(S, dtype=float))
    mig = _Mig(method, log_kw, S)
    s_e, _, _ = mig.invert(np.ones((log_kw.size, 1)))
    return s_e[:, 0] + method.t0_min


def simulate(method: Method, analytes: Sequence[Analyte], nx: int = 120) -> Simulation:
    analytes = list(analytes)
    A = len(analytes)
    t0, tD = method.t0_min, method.t_dwell_min
    F = method.flow_mL_min
    if A == 0:
        raise ValueError("simulate() needs at least one analyte")

    log_kw = np.array([a.log_kw for a in analytes])
    S = np.array([a.S for a in analytes])
    mig = _Mig(method, log_kw, S)

    # --- elution -------------------------------------------------------- #
    s_e, phi_e, _ = mig.invert(np.ones((A, 1)))
    s_e, phi_e = s_e[:, 0], phi_e[:, 0]
    t_R = s_e + t0
    k_e = 10.0 ** (log_kw - S * phi_e)
    phi_init = float(mig.phi_b[0])
    k0 = 10.0 ** (log_kw - S * phi_init)
    pct_b_e = method.pct_from_phi(phi_e)

    # --- column band broadening ------------------------------------------ #
    xg = (np.arange(nx) + 0.5) / nx
    s_x, phi_x, _ = mig.invert(np.tile(xg, (A, 1)))
    k_x = 10.0 ** (log_kw[:, None] - S[:, None] * phi_x)
    integ = np.empty_like(k_x)
    hmean = np.empty(A)
    for i, a in enumerate(analytes):
        ht = _plate_height_tilde(method, a, phi_x[i], k_x[i])
        integ[i] = ht * ((1.0 + k_x[i]) / k_x[i]) ** 2
        hmean[i] = float(np.mean(ht)) * method.column.length_mm / (method.column.dp_um * 1e-3)
    sigma_col = t0 * k_e * np.sqrt(np.mean(integ, axis=1))

    # --- other variance sources (time units, minutes) ------------------------ #
    sigma_s0 = (method.inj_uL / 1000.0 / F) / math.sqrt(12.0)
    sample_phi = phi_init if method.sample_phi is None else max(float(method.sample_phi), phi_init)
    k_inj = 10.0 ** (log_kw - S * sample_phi)
    sigma_inj = (k_e / np.maximum(k_inj, 1e-12)) * sigma_s0
    sigma_inj = np.minimum(sigma_inj, 20.0 * sigma_s0 + 1e-9)       # keep heuristic bounded
    sigma_ec = (method.sigma_ec_uL / 1000.0) / F
    sigma_det = method.detector.tau_s / 60.0
    sigma_g = np.sqrt(sigma_col ** 2 + sigma_inj ** 2 + sigma_ec ** 2 + sigma_det ** 2)
    tau_tail = np.array([a.tailing_s for a in analytes]) / 60.0
    sigma_t = np.sqrt(sigma_g ** 2 + tau_tail ** 2)
    w4 = 4.0 * sigma_t

    # --- response -------------------------------------------------------- #
    det = method.detector
    amount_mol = np.array([a.amount_nmol for a in analytes]) * 1e-9
    eps = np.array([a.epsilon for a in analytes])
    area = eps * det.path_cm * amount_mol / (F / 1000.0) * 1000.0            # mAU * min
    height = area / (sigma_g * SQRT2PI)
    for i in range(A):
        if tau_tail[i] > 1e-9:
            off = _emg_apex_offset(float(sigma_g[i]), float(tau_tail[i]))
            height[i] = area[i] * float(_emg_pdf(np.array([off]), 0.0, float(sigma_g[i]), float(tau_tail[i]))[0])

    # --- ordering, resolution, capacity --------------------------------------- #
    run = method.effective_run_time
    eluted = t_R <= run
    order = np.argsort(t_R)
    rs_next = np.full(A, np.nan)
    for idx in range(A - 1):
        i, j = order[idx], order[idx + 1]
        rs_next[i] = (t_R[j] - t_R[i]) / (2.0 * (sigma_t[i] + sigma_t[j]))
    tg = method.gradient.ramp_time()
    sig_mean = float(np.mean(sigma_t[eluted])) if eluted.any() else float(np.mean(sigma_t))
    peak_capacity = 1.0 + (tg / (4.0 * sig_mean) if tg > 0 else (run - t0) / (4.0 * sig_mean))
    n_app = ((t_R - t0) / np.maximum(sigma_t, 1e-12)) ** 2

    return Simulation(
        method=method, analytes=analytes, t0=t0, t_dwell=tD, t_R=t_R, s_e=s_e, phi_e=phi_e,
        pct_b_e=pct_b_e, k0=k0, k_e=k_e, sigma_col=sigma_col, sigma_inj=sigma_inj,
        sigma_ec=sigma_ec, sigma_det=sigma_det, sigma_g=sigma_g, tau_tail=tau_tail,
        sigma_t=sigma_t, w4=w4, area_mAU_min=area, height_mAU=height, h_eff=hmean,
        N_app=n_app, eluted=eluted, rs_next=rs_next, order=order,
        peak_capacity=float(peak_capacity), _mig=mig,
    )
