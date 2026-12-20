"""
Re-computes the engine validation numbers shown in the app's "Validation & scope" tab and
writes them to data/engine_validation.json.  Nothing here is hard-coded from the literature:
every figure is the result of running this script.

    python scripts/validate_engine.py
"""
from __future__ import annotations

import datetime
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from rplc import engine as E  # noqa: E402
import test_engine as T  # noqa: E402  (re-use the reference implementations: RK4 and Monte-Carlo)

COL = E.Column(150, 4.6, 5.0)
out: dict = {"generated": datetime.date.today().isoformat(), "numpy": np.__version__}

# 1 ------------------------------------------------------------- closed form
rng = np.random.default_rng(2024)
errs, n_checked = [], 0
while n_checked < 2000:
    F = rng.uniform(0.2, 2.0); tG = rng.uniform(3, 90); phi0 = rng.uniform(0.0, 0.25); phi1 = phi0 + rng.uniform(0.2, 0.75)
    dw = float(rng.choice([0.0, rng.uniform(0.05, 1.5)])); S = rng.uniform(2, 60)
    phi_pick = phi0 + rng.uniform(0.1, 0.9) * (phi1 - phi0)
    logkw = S * phi_pick + rng.uniform(-0.6, 1.0)
    m = E.Method(column=COL, gradient=E.Gradient.linear(100 * phi0, 100 * phi1, tG), flow_mL_min=F, dwell_mL=dw)
    t0, tD = m.t0_min, m.t_dwell_min
    if not tD < t0 * 10 ** (logkw - S * phi0):
        continue
    ta = E.analytic_linear_tR(logkw, S, t0, tD, phi0, phi1, tG)
    if ta > tD + tG + t0:
        continue
    errs.append(abs(E.retention_times(m, [logkw], [S])[0] - ta) / ta); n_checked += 1
out["closed_form"] = {"n_cases": n_checked, "max_rel_error": float(max(errs)), "median_rel_error": float(np.median(errs))}

# 2 ------------------------------------------------------------- RK4
cases = [
    ("linear 5-95 % / 20 min, no dwell", E.Gradient.linear(5, 95, 20), 0.0, 2.8, 12.0),
    ("linear 5-95 % / 20 min, dwell 0.8 mL", E.Gradient.linear(5, 95, 20), 0.8, 2.8, 12.0),
    ("hold-ramp-hold, dwell 0.6 mL", E.Gradient.linear(10, 60, 30, initial_hold=3, final_hold=5), 0.6, 4.0, 25.0),
    ("step + two ramps, dwell 0.5 mL", E.Gradient([(0, 5), (5, 5), (5, 40), (25, 70), (30, 95), (35, 95)]), 0.5, 5.5, 20.0),
    ("isocratic 30 %", E.Gradient.isocratic(30, 60), 0.4, 1.5, 6.0),
    ("protein-like S=40, steep ramp", E.Gradient.linear(5, 95, 10), 0.3, 12.0, 40.0),
    ("reverse ramp 80->20 %", E.Gradient([(0, 80), (10, 20), (20, 20)]), 0.3, 1.2, 4.0),
]
rk = []
for name, g, dw, lkw, S in cases:
    m = E.Method(column=COL, gradient=g, dwell_mL=dw)
    ta = float(E.retention_times(m, [lkw], [S])[0]); tb = float(T._rk4_tR(m, lkw, S, dt=5e-4))
    rk.append({"case": name, "tR_exact_min": ta, "tR_rk4_min": tb, "rel_error": abs(ta - tb) / tb})
out["rk4"] = rk

# 3 ------------------------------------------------------------- Monte-Carlo widths
mc = []
for label, g, S, lkw, kind, mw in [
    ("peptide, 5-65 % / 30 min", E.Gradient.linear(5, 65, 30), 10.0, 2.6, "peptide", 1200),
    ("protein S=30, steep 5-95 % / 5 min", E.Gradient.linear(5, 95, 5), 30.0, 8.0, "protein", 12000),
    ("small molecule, shallow 10-50 % / 60 min", E.Gradient.linear(10, 50, 60), 4.0, 1.9, "small", 250),
]:
    m = T._quiet_method(gradient=g, dwell_mL=0.5, inj_uL=0.0, sigma_ec_uL=0.0)
    a = E.Analyte("x", lkw, S, mw=mw, kind=kind)
    sim = E.simulate(m, [a]); tmc, smc = T._mc_sigma(m, a, n=6000, dt=2e-3)
    iso = m.t0_min * (1 + sim.k_e[0]) * math.sqrt(sim.h_eff[0] * m.column.dp_um * 1e-3 / m.column.length_mm)
    mc.append({"case": label, "sigma_theory_s": float(sim.sigma_col[0] * 60), "sigma_montecarlo_s": float(smc * 60),
               "ratio": float(sim.sigma_col[0] / smc), "compression_G": float(sim.sigma_col[0] / iso), "n_molecules": 6000})
out["monte_carlo"] = mc

# 4 ------------------------------------------------------------- Snyder compression factor
sn = []
for S, lkw, tG, (b0, b1) in [(10.0, 2.6, 30, (5, 65)), (6.0, 2.2, 20, (5, 95)), (15.0, 3.8, 40, (5, 65)), (25.0, 5.0, 25, (5, 65))]:
    m = T._quiet_method(gradient=E.Gradient.linear(b0, b1, tG), dwell_mL=0.0, inj_uL=0.0, sigma_ec_uL=0.0)
    a = E.Analyte("x", lkw, S, mw=1000, kind="peptide")
    orig = E._plate_height_tilde
    E._plate_height_tilde = lambda method, an, phi, k: np.full_like(np.asarray(k, dtype=float), 2e-4)
    try:
        sim = E.simulate(m, [a], nx=800)
    finally:
        E._plate_height_tilde = orig
    ke, t0 = sim.k_e[0], m.t0_min
    b = S * (b1 - b0) / 100 * t0 / tG
    q = math.log(10) * b * ke / (1 + ke)
    Gc = math.sqrt(max(1 - q + q * q / 3, 0)); Ge = sim.sigma_col[0] / (t0 * (1 + ke) * math.sqrt(2e-4))
    sn.append({"S": S, "b": float(b), "k_e": float(ke), "G_engine": float(Ge), "G_closed_form": float(Gc), "rel_diff": float(abs(Ge / Gc - 1))})
out["snyder_G"] = sn

here = os.path.join(ROOT, "data"); os.makedirs(here, exist_ok=True)
with open(os.path.join(here, "engine_validation.json"), "w") as fh:
    json.dump(out, fh, indent=2)
print(json.dumps({"closed_form": out["closed_form"], "rk4_worst": max(r["rel_error"] for r in rk),
                  "mc_ratios": [round(r["ratio"], 3) for r in mc], "snyder_worst": max(r["rel_diff"] for r in sn)}, indent=1))
