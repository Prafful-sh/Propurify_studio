"""
Golden regression tests for the RP-HPLC gradient engine and physics layer.

Run:  python tests/test_engine.py     or     python -m pytest tests/test_engine.py -q

What is verified (all numerically, nothing hard-coded from the literature unless stated):
  1. exact retention times == textbook closed form (incl. dwell-volume correction)
  2. exact retention times == brute-force RK4 integration of the migration ODE
  3. isocratic limit: tR = t0(1+k), sigma = t0(1+k)/sqrt(N)
  4. band widths == independent Monte-Carlo random-walk simulation (gradient compression)
  5. gradient compression factor == Snyder closed form  G^2 = 1 - q + q^2/3,  q = 2.3 b k_e/(1+k_e)
  6. physical-property sanity (viscosity maxima, Young diffusion of lysozyme, pressure plausibility, Knox h_min)
  7. edge cases: unretained solute, never-eluting solute, step / reverse gradients, tailing, chromatogram area
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from rplc import engine as E  # noqa: E402
from rplc import physics as ph  # noqa: E402

COL = E.Column(150, 4.6, 5.0)


def _quiet_method(**kw):
    m = E.Method(column=kw.pop("column", COL), **kw)
    m.detector.tau_s = 0.0
    return m


# ---------------------------------------------------------------- 1. closed form
def test_exact_matches_closed_form_linear_ramp():
    rng = np.random.default_rng(11)
    checked = 0
    for _ in range(300):
        F = rng.uniform(0.3, 1.5)
        tG = rng.uniform(5, 60)
        phi0 = rng.uniform(0.02, 0.2)
        phi1 = phi0 + rng.uniform(0.3, 0.8)
        dw = float(rng.choice([0.0, rng.uniform(0.1, 1.0)]))
        S = rng.uniform(3, 40)
        phi_pick = phi0 + rng.uniform(0.15, 0.85) * (phi1 - phi0)
        logkw = S * phi_pick + rng.uniform(-0.5, 0.8)
        m = E.Method(column=COL, gradient=E.Gradient.linear(100 * phi0, 100 * phi1, tG), flow_mL_min=F, dwell_mL=dw)
        t0, tD = m.t0_min, m.t_dwell_min
        k0 = 10 ** (logkw - S * phi0)
        if not tD < t0 * k0:
            continue
        ta = E.analytic_linear_tR(logkw, S, t0, tD, phi0, phi1, tG)
        if ta > tD + tG + t0:
            continue
        te = E.retention_times(m, [logkw], [S])[0]
        assert abs(te - ta) / ta < 1e-9, (te, ta)
        checked += 1
    assert checked > 100


# ---------------------------------------------------------------- 2. RK4
def _rk4_tR(m, logkw, S, dt=1e-3):
    t0 = m.t0_min

    def v(t, x):
        phi = float(m.phi_inlet(t - t0 * x))
        return 1.0 / (t0 * (1 + 10 ** (logkw - S * phi)))

    t, x = 0.0, 0.0
    while x < 1.0:
        k1 = v(t, x); k2 = v(t + dt / 2, x + dt / 2 * k1); k3 = v(t + dt / 2, x + dt / 2 * k2); k4 = v(t + dt, x + dt * k3)
        xn = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if xn >= 1.0:
            return t + dt * (1 - x) / (xn - x)
        t, x = t + dt, xn
        if t > 3000:
            return float("nan")


def test_exact_matches_rk4_for_complex_programs():
    cases = [
        (E.Gradient.linear(5, 95, 20), 0.0, 2.8, 12.0),
        (E.Gradient.linear(5, 95, 20), 0.8, 2.8, 12.0),
        (E.Gradient.linear(10, 60, 30, initial_hold=3, final_hold=5), 0.6, 4.0, 25.0),
        (E.Gradient([(0, 5), (5, 5), (5, 40), (25, 70), (30, 95), (35, 95)]), 0.5, 5.5, 20.0),
        (E.Gradient.isocratic(30, 60), 0.4, 1.5, 6.0),
        (E.Gradient.linear(5, 95, 10), 0.3, 12.0, 40.0),
        (E.Gradient([(0, 80), (10, 20), (20, 20)]), 0.3, 1.2, 4.0),      # reverse ramp: k increases
    ]
    for g, dw, logkw, S in cases:
        m = E.Method(column=COL, gradient=g, dwell_mL=dw)
        ta = E.retention_times(m, [logkw], [S])[0]
        tb = _rk4_tR(m, logkw, S)
        assert abs(ta - tb) / tb < 2e-4, (g.points, ta, tb)


# ---------------------------------------------------------------- 3. isocratic limit
def test_isocratic_limit():
    a = E.Analyte("iso", 2.0, 8.0, mw=1200, kind="peptide")
    m = _quiet_method(gradient=E.Gradient.isocratic(20, 100), dwell_mL=0.0, inj_uL=0.0, sigma_ec_uL=0.0, run_time_min=100)
    sim = E.simulate(m, [a])
    k = float(a.k_at(0.2))
    t0 = m.t0_min
    assert abs(sim.t_R[0] - t0 * (1 + k)) < 1e-9
    ht = float(E._plate_height_tilde(m, a, 0.2, k))
    assert abs(sim.sigma_col[0] - t0 * (1 + k) * math.sqrt(ht)) < 1e-9
    assert abs(sim.k_e[0] - k) < 1e-9


# ---------------------------------------------------------------- 4. Monte-Carlo widths
def _mc_sigma(m, a, n=2500, dt=4e-3, seed=3):
    rng = np.random.default_rng(seed)
    t0 = m.t0_min
    x = np.zeros(n); done = np.zeros(n, bool); tR = np.full(n, np.nan); t = 0.0
    while not done.all() and t < 200:
        phi = m.phi_inlet(t - t0 * x)
        k = 10 ** (a.log_kw - a.S * phi)
        v = 1.0 / (t0 * (1 + k))
        ht = E._plate_height_tilde(m, a, phi, k)
        step = v * dt
        xn = np.where(done, x, x + step + np.sqrt(ht * step) * rng.standard_normal(n))
        newly = (~done) & (xn >= 1.0)
        frac = np.where(newly, (1.0 - x) / np.maximum(xn - x, 1e-15), 0.0)
        tR[newly] = t + dt * frac[newly]
        done |= newly
        x = xn; t += dt
    return np.nanmean(tR), np.nanstd(tR)


def test_widths_match_monte_carlo_random_walk():
    cases = [
        (E.Gradient.linear(5, 65, 30), 10.0, 2.6, "peptide", 1200),
        (E.Gradient.linear(5, 95, 5), 30.0, 8.0, "protein", 12000),     # strong band compression
        (E.Gradient.linear(10, 50, 60), 4.0, 1.9, "small", 250),
    ]
    for g, S, logkw, kind, mw in cases:
        m = _quiet_method(gradient=g, dwell_mL=0.5, inj_uL=0.0, sigma_ec_uL=0.0)
        a = E.Analyte("x", logkw, S, mw=mw, kind=kind)
        sim = E.simulate(m, [a])
        tmc, smc = _mc_sigma(m, a)
        assert abs(sim.t_R[0] - tmc) / tmc < 5e-3
        assert abs(sim.sigma_col[0] / smc - 1.0) < 0.07, (kind, sim.sigma_col[0], smc)   # MC noise ~1.5 %


# ---------------------------------------------------------------- 5. Snyder compression factor
def test_gradient_compression_matches_snyder_form():
    """With constant plate height the engine's compression factor must equal the closed form
    G^2 = 1 - q + q^2/3 (q = 2.3 b k_e/(1+k_e), no dwell) - derived independently from the LSS integral."""
    col = E.Column(150, 4.6, 5.0)
    for S, logkw, tG, (b0, b1) in [(10.0, 2.6, 30, (5, 65)), (6.0, 2.2, 20, (5, 95)), (15.0, 3.8, 40, (5, 65))]:
        m = _quiet_method(column=col, gradient=E.Gradient.linear(b0, b1, tG), dwell_mL=0.0, inj_uL=0.0, sigma_ec_uL=0.0)
        a = E.Analyte("x", logkw, S, mw=1000, kind="peptide")
        orig = E._plate_height_tilde
        E._plate_height_tilde = lambda method, an, phi, k: np.full_like(np.asarray(k, dtype=float), 2e-4)
        try:
            sim = E.simulate(m, [a], nx=600)
        finally:
            E._plate_height_tilde = orig
        t0, ke = m.t0_min, sim.k_e[0]
        b = S * (b1 - b0) / 100 * t0 / tG
        q = LN10_ * b * ke / (1 + ke)
        G_closed = math.sqrt(max(1 - q + q * q / 3, 0.0))
        iso = t0 * (1 + ke) * math.sqrt(2e-4)
        G_engine = sim.sigma_col[0] / iso
        assert abs(G_engine / G_closed - 1) < 0.01, (S, G_engine, G_closed)


LN10_ = math.log(10.0)


# ---------------------------------------------------------------- 6. physics sanity
def test_viscosity_maxima_and_endpoints():
    phi = np.linspace(0, 1, 101)
    for org, lo, hi in [("ACN", 0.10, 0.30), ("MeOH", 0.30, 0.50), ("IPA", 0.40, 0.65)]:
        eta = ph.viscosity_cP(phi, 25.0, org)
        assert lo <= phi[int(np.argmax(eta))] <= hi, org
    assert abs(float(ph.viscosity_cP(0.0, 25.0)) - 0.89) < 0.01
    assert abs(float(ph.viscosity_cP(0.0, 40.0)) - 0.653) < 0.03          # literature water 40 C ~0.653 cP
    assert abs(float(ph.viscosity_cP(1.0, 25.0, "ACN")) - 0.34) < 0.02
    assert ph.viscosity_cP(0.5, 60.0) < ph.viscosity_cP(0.5, 25.0)


def test_diffusion_lysozyme_and_small_molecule():
    d_lys = float(ph.diffusion_cm2_s(14313.0, "protein", 0.0, 25.0))
    assert 0.9e-6 < d_lys < 1.4e-6                                         # lysozyme D(25 C) ~ 1.1e-6 cm2/s
    d_bz = float(ph.diffusion_cm2_s(78.1, "small", 0.0, 25.0))
    assert 0.8e-5 < d_bz < 1.3e-5                                          # benzene in water ~ 1.0e-5 cm2/s
    assert ph.diffusion_cm2_s(14313.0, "protein", 0.0, 60.0) > 2 * d_lys    # heating speeds diffusion


def test_pressure_plausible():
    p_hplc = float(ph.pressure_drop_bar(float(ph.viscosity_cP(0.5, 25)), 1.0, 150, 4.6, 5.0))
    assert 35 < p_hplc < 120


def test_knox_minimum_for_small_molecule():
    nu = np.linspace(0.5, 40, 800)
    h = ph.reduced_plate_height(nu, 2.0, "small")
    assert 1.8 < h.min() < 3.2
    assert ph.reduced_plate_height(30.0, 2.0, "protein") > ph.reduced_plate_height(30.0, 2.0, "small")


# ---------------------------------------------------------------- 7. behaviour & edge cases
def test_unretained_and_never_eluting():
    m = E.Method(column=COL, gradient=E.Gradient.linear(5, 65, 30))
    ana = [E.Analyte("void", -4.0, 2.0, mw=112, kind="small"), E.Analyte("sticky", 14.0, 8.0, mw=1000)]
    sim = E.simulate(m, ana)
    assert abs(sim.t_R[0] - m.t0_min) < 0.01
    assert not sim.eluted[1] and np.isfinite(sim.t_R[1]) and sim.t_R[1] > m.effective_run_time
    t, y = sim.chromatogram()
    assert np.all(np.isfinite(y))


def test_steeper_gradient_elutes_earlier_and_higher_S_gives_narrower_peaks():
    a = [E.Analyte("p", 2.6, 10.0, mw=1200)]
    t_fast = E.retention_times(E.Method(column=COL, gradient=E.Gradient.linear(5, 65, 10)), [2.6], [10.0])[0]
    t_slow = E.retention_times(E.Method(column=COL, gradient=E.Gradient.linear(5, 65, 60)), [2.6], [10.0])[0]
    assert t_fast < t_slow
    w_fast = E.simulate(E.Method(column=COL, gradient=E.Gradient.linear(5, 65, 10)), a).sigma_t[0]
    w_slow = E.simulate(E.Method(column=COL, gradient=E.Gradient.linear(5, 65, 60)), a).sigma_t[0]
    assert w_fast < w_slow                        # steeper gradient -> narrower peaks (in time)


def test_resolution_and_peak_capacity_consistency():
    m = E.Method(column=COL, gradient=E.Gradient.linear(5, 65, 30))
    ana = [E.Analyte(f"a{i}", 2.0 + 0.15 * i, 9.0, mw=1100) for i in range(6)]
    sim = E.simulate(m, ana)
    o = sim.order
    for idx in range(len(o) - 1):
        i, j = o[idx], o[idx + 1]
        assert abs(sim.rs_next[i] - sim.resolution(i, j)) < 1e-12
    assert sim.min_rs == np.nanmin(sim.rs_next)
    assert sim.peak_capacity > 20


def test_chromatogram_area_and_tailing():
    m = _quiet_method(gradient=E.Gradient.linear(5, 65, 30))
    a = E.Analyte("gauss", 2.6, 10.0, mw=1200, amount_nmol=2.0, epsilon=8000)
    b = E.Analyte("tail", 2.9, 10.0, mw=1200, amount_nmol=2.0, epsilon=8000, tailing_s=6.0)
    sim = E.simulate(m, [a, b])
    t = np.linspace(0, sim.run_time, 40000)
    _, y, peaks = sim.chromatogram(t, baseline=False, per_peak=True)
    for i in range(2):
        area = np.trapezoid(peaks[i], t) if hasattr(np, "trapezoid") else np.trapz(peaks[i], t)
        assert abs(area / sim.area_mAU_min[i] - 1) < 2e-3
    apex = t[np.argmax(peaks[1])]
    assert abs(apex - sim.t_R[1]) < 0.01                      # apex aligned to tR even when tailing
    assert sim.height_mAU[1] < sim.area_mAU_min[1] / (sim.sigma_g[1] * math.sqrt(2 * math.pi))


def test_trajectories_and_band_positions_monotone():
    m = E.Method(column=COL, gradient=E.Gradient.linear(5, 65, 30), dwell_mL=0.6)
    ana = [E.Analyte("a", 2.4, 9.0), E.Analyte("b", 3.0, 11.0, mw=2500)]
    sim = E.simulate(m, ana)
    tt = np.linspace(0, sim.run_time, 200)
    pos = sim.band_positions(tt)
    assert np.all(np.diff(pos, axis=1) >= -1e-12)
    assert pos[:, 0].max() == 0.0 and np.all(pos[:, -1] == 1.0)
    t, x = sim.trajectory(0)
    assert abs(t[-1] - sim.t_R[0]) < 1e-9 and abs(x[-1] - 1.0) < 1e-12
    prof = sim.band_profile(0)
    assert np.all(prof["sigma_x"] > 0) and np.all(np.diff(prof["t"]) > 0)


def test_pressure_trace_shows_viscosity_hump_and_dataframe():
    m = E.Method(column=COL, gradient=E.Gradient.linear(2, 98, 20), temp_C=25.0)
    sim = E.simulate(m, [E.Analyte("a", 2.0, 8.0)])
    t, p = sim.pressure_trace()
    assert p.max() > 1.05 * p[0]          # ACN/water viscosity maximum -> pressure rises early in the gradient
    assert p[np.searchsorted(t, 22.0)] < p.max()
    df = sim.to_dataframe()
    assert list(df["Analyte"]) == ["a"] and np.isfinite(df["tR (min)"]).all()


def test_gradient_validation():
    for bad in ([], [(0, -5)], [(0, 120)]):
        try:
            E.Gradient(bad)
            raise AssertionError("should have raised")
        except ValueError:
            pass
    g = E.Gradient([(2.0, 10), (12.0, 50)])           # missing t=0 -> auto-prepended hold
    assert g.points[0] == (0.0, 10.0)
    assert abs(float(g.pct_at(7.0)) - 30.0) < 1e-12 and g.ramp_time() == 10.0


def test_main_ramp_survives_wash_and_reequilibration():
    g = E.Gradient([(0, 5), (2, 5), (25, 60), (26, 95), (30, 95), (31, 5), (40, 5)])
    assert g.main_ramp() == (2.0, 26.0, 5.0, 95.0)          # from the first change to the largest excursion
    assert g.ramp_time() == 24.0                            # not 38 min: the return to 5 %B is not part of the ramp
    assert E.Gradient([(0, 10), (10, 10), (10, 40), (30, 40)]).ramp_time() == 0.0    # pure step: no ramp
    assert E.Gradient.isocratic(30, 10).main_ramp() is None
    assert E.Gradient([(0, 80), (10, 20), (20, 20)]).main_ramp() == (0.0, 10.0, 80.0, 20.0)   # reverse ramp
    lin = E.Gradient.linear(5, 65, 30, initial_hold=2, final_hold=3)
    assert lin.main_ramp() == (2.0, 32.0, 5.0, 65.0)


def test_pore_size_hinders_large_solutes_only():
    rh_lys, rh_bsa = float(ph.hydrodynamic_radius_nm(14313.0)), float(ph.hydrodynamic_radius_nm(66463.0))
    assert 1.9 < rh_lys < 2.3 and 3.3 < rh_bsa < 3.8                   # literature Stokes radii ~2.0-2.2 and ~3.5 nm
    kd = lambda mw, pore: float(ph.pore_diffusion_hindrance(mw, pore))
    assert kd(14313.0, 100) < kd(14313.0, 300) < kd(14313.0, 1000) <= 1.0
    assert kd(200.0, 100) > 0.7 and kd(200.0, 300) > 0.9                # small molecules barely feel the pores
    assert kd(66463.0, 100) < 0.1                                       # BSA in 100 A pores: practically excluded
    sig = {}
    for pore in (100, 300):
        m = E.Method(column=E.Column(250, 4.6, 5.0, pore_A=pore), gradient=E.Gradient.linear(5, 95, 30), temp_C=40.0)
        for kind, mw, lkw, S in (("protein", 14313.0, 18.0, 40.0), ("small", 200.0, 1.8, 3.5)):
            sig[(kind, pore)] = E.simulate(m, [E.Analyte("x", lkw, S, mw=mw, kind=kind)]).h_eff[0]
    assert sig[("protein", 100)] > 1.4 * sig[("protein", 300)]          # proteins need wide pores
    assert sig[("small", 100)] < 1.05 * sig[("small", 300)]


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\n{len(fns)} engine tests passed")
