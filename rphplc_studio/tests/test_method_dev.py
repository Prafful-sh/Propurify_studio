"""Tests for rplc.method_dev (plain asserts; also runnable as ``python tests/test_method_dev.py``).

Fixtures use engine.Analyte directly (no phases/peptides/smallmol dependency), except the clearly marked
``*_library_*`` regression tests at the end, which replay the independent reviewer's scenarios with the app's own
compound libraries and skip themselves when those modules cannot be imported.  Reference values are always
computed independently with engine.retention_times / engine.simulate, never with method_dev internals.
"""
import json
import math
import re
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from rplc import engine, method_dev as md

LN10 = math.log(10.0)


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
def _col(**kw):
    base = dict(length_mm=150.0, id_mm=4.6, dp_um=5.0, pore_A=300.0, eps_t=0.65, flow_resistance=800.0,
                ligand="C18", name="test C18")
    base.update(kw)
    return engine.Column(**base)


def _method(**kw):
    base = dict(column=_col(), gradient=engine.Gradient.linear(5, 65, 30), flow_mL_min=1.0, dwell_mL=0.6,
                temp_C=30.0, inj_uL=10.0)
    base.update(kw)
    return engine.Method(**base)


def _ramp_analytes(n, seed, lk0=(0.8, 3.5), S=(12.0, 45.0), phi0=0.05, kind="peptide", mw=2000.0):
    """Analytes with log10 k0 (at the initial composition phi0) in a range that guarantees they are retained at the
    start (k0 >> t_dwell/t0) and elute inside a 5->95 %B ramp."""
    rng = np.random.default_rng(seed)
    k = rng.uniform(*lk0, n)
    s = rng.uniform(*S, n)
    return [engine.Analyte(f"r{i:02d}", float(k[i] + s[i] * phi0), float(s[i]), mw=mw, kind=kind) for i in range(n)]


def _random_analytes(n, seed, lkw=(1.0, 4.0), S=(8.0, 60.0), kind="peptide", mw=2000.0):
    rng = np.random.default_rng(seed)
    a = rng.uniform(*lkw, n)
    s = rng.uniform(*S, n)
    return [engine.Analyte(f"a{i:02d}", float(a[i]), float(s[i]), mw=mw, kind=kind, amount_nmol=1.0 + i % 3)
            for i in range(n)]


_HARD_PHI = np.array([0.150, 0.168, 0.200, 0.213, 0.245, 0.262, 0.290, 0.305, 0.345, 0.358, 0.400, 0.412])
_HARD_S = np.array([22, 25, 28, 24, 30, 26, 32, 27, 29, 31, 25, 28.0])
_HARD_H = np.array([0.2, .9, .1, .7, .3, .8, .4, 1.0, .0, .5, .6, .2])


def hard_builder():
    """12 peptide-like analytes with close pairs; T changes retention AND selectivity; MeOH changes S."""
    calls = []

    def builder(method):
        calls.append((method.temp_C, method.organic))
        dT = method.temp_C - 30.0
        out = []
        for i, (pe, s, h) in enumerate(zip(_HARD_PHI, _HARD_S, _HARD_H)):
            lk = s * pe + 0.45 - (0.004 + 0.012 * h) * dT
            ss = s * (1 - 0.002 * dT)
            if method.organic == "MeOH":
                lk, ss = lk * 0.92, ss / 1.25
            out.append(engine.Analyte(f"pep{i:02d}", lk, ss, mw=2000.0, kind="peptide"))
        return out

    builder.calls = calls
    return builder


def static_builder(analytes):
    def builder(method):
        return list(analytes)
    return builder


def _whole_peaks_eluted(sim, margin_sigma=4.0):
    """Independent check (plain engine arrays, no method_dev internals): every peak is recorded completely, i.e.
    t_R + margin_sigma * sigma_t <= run time.  The engine's own ``sim.eluted`` only needs the peak *centre* inside the run."""
    return bool(np.all(sim.t_R + margin_sigma * sim.sigma_t <= sim.run_time + 1e-9))


def _score(builder, m, target, max_rt=None, max_p=None, min_k0=None):
    """Independent objective: (feasible, reached, value) computed with plain engine calls."""
    an = builder(m)
    sim = engine.simulate(m, an)
    pmax = float(np.max(sim.pressure_trace(n=240)[1]))
    feas = _whole_peaks_eluted(sim)
    if max_rt is not None:
        feas &= sim.run_time <= max_rt * (1 + 1e-9)
    if max_p is not None:
        feas &= pmax <= max_p
    if min_k0 is not None:
        feas &= bool(sim.k0.min() >= min_k0)
    rs = sim.min_rs
    reached = bool(target is not None and rs >= target)
    return (feas, reached, -round(sim.run_time, 4) if reached else rs), sim, pmax


def _jsonable(o):
    """Drop engine objects so a result dict can be JSON-serialised (checks everything else is plain data)."""
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()
                if not isinstance(v, (engine.Method, engine.Analyte, engine.Gradient, engine.Simulation))
                and not (isinstance(v, list) and v and isinstance(v[0], (engine.Method, engine.Analyte)))}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# --------------------------------------------------------------------------- #
# gradient parameterisation
# --------------------------------------------------------------------------- #
def test_parse_linear_gradient_roundtrip_and_rejections():
    g = engine.Gradient.linear(5, 65, 30, initial_hold=2.0, final_hold=3.0)
    spec = md.parse_linear_gradient(g)
    assert (spec.b_start, spec.b_end, spec.t_gradient, spec.initial_hold, spec.final_hold) == (5, 65, 30, 2, 3)
    assert md.parse_linear_gradient(spec.to_gradient()) == spec
    assert md.parse_linear_gradient(engine.Gradient.linear(5, 65, 30)).initial_hold == 0.0
    assert md.parse_linear_gradient(engine.Gradient.isocratic(30, 10)) is None
    two_slopes = engine.Gradient([(0, 5), (10, 20), (30, 60)])
    assert md.parse_linear_gradient(two_slopes) is None
    washed = engine.Gradient([(0, 5), (30, 65), (32, 95), (35, 95), (35.1, 5), (45, 5)])
    assert md.parse_linear_gradient(washed) is None
    collinear = engine.Gradient([(0, 5), (10, 15), (20, 25), (30, 35)])           # same slope in 3 pieces
    assert md.parse_linear_gradient(collinear).t_gradient == 30


def test_with_parameters_names_and_errors():
    m = _method()
    m2 = md.with_parameters(m, {"t_gradient": 45, "b_end": 80, "temp_C": 50, "flow": 0.8, "organic": "MeOH", "dwell": 0.3})
    spec = md.parse_linear_gradient(m2.gradient)
    assert (spec.t_gradient, spec.b_start, spec.b_end) == (45, 5, 80)
    assert m2.temp_C == 50 and m2.flow_mL_min == 0.8 and m2.organic == "MeOH" and m2.dwell_mL == 0.3
    assert m.temp_C == 30 and md.parse_linear_gradient(m.gradient).t_gradient == 30      # original untouched
    # column and generic fields
    m3 = md.with_parameters(m, {"length_mm": 100, "column.id_mm": 2.1, "inj_uL": 2.0, "detector.tau_s": 0.5})
    assert m3.column.length_mm == 100 and m3.column.id_mm == 2.1 and m3.inj_uL == 2.0 and m3.detector.tau_s == 0.5
    # gradient length in column volumes uses the *modified* t0
    m4 = md.with_parameters(m, {"gradient_cv": 20.0, "flow": 2.0})
    assert abs(md.parse_linear_gradient(m4.gradient).t_gradient - 20.0 * m4.t0_min) < 1e-12
    assert abs(md.get_parameter(m4, "gradient_cv") - 20.0) < 1e-12
    for bad in ({"nonsense": 1}, {"flow": 0.0}, {"t_gradient": -1}):
        try:
            md.with_parameters(m, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad}")
    iso = m.replace(gradient=engine.Gradient.isocratic(30, 10))
    try:
        md.with_parameters(iso, {"t_gradient": 10})
    except ValueError:
        pass
    else:
        raise AssertionError("gradient names must need a simple linear gradient")
    assert md.with_parameters(iso, {"temp_C": 40}).temp_C == 40                            # non-gradient names are fine


# --------------------------------------------------------------------------- #
# closed form vs engine (guards the fit's starting values and the derivation)
# --------------------------------------------------------------------------- #
def test_closed_form_retention_equals_engine_all_regions():
    m = _method()
    an = _random_analytes(60, 1, lkw=(-0.5, 6.0), S=(4.0, 60.0))
    lkw = np.array([a.log_kw for a in an])
    S = np.array([a.S for a in an])
    seen = set()
    for tG in (3.0, 20.0, 90.0):
        for hold in (0.0, 1.5):
            g = md._geom(m, 5, 45, tG, hold)
            truth = engine.retention_times(g.method, lkw, S)
            a0 = lkw - S * g.phi0
            for i in range(len(an)):
                reg, t = md._region_and_tR(a0[i], S[i], g)
                seen.add(reg)
                assert abs(t - truth[i]) < 1e-9 * max(1.0, truth[i]), (tG, hold, i, reg, t, truth[i])
    assert seen == {"initial", "ramp", "tail"}


# --------------------------------------------------------------------------- #
# scouting + LSS fit
# --------------------------------------------------------------------------- #
def test_scouting_runs_structure_and_flags():
    m = _method()
    an = _random_analytes(8, 2, lkw=(1.0, 3.0), S=(10, 30))
    an.append(engine.Analyte("never", 9.0, 8.0, mw=2000))         # log k at 95 %B = 9 - 7.6 > 0: stays on the column
    sc = md.scouting_runs(m, an, (10, 30), 5, 95)
    assert np.array(sc["tR"]).shape == (2, 9)
    assert sc["names"][-1] == "never"
    obs = np.array(sc["observed"])
    assert np.isnan(obs[:, -1]).all() and not np.array(sc["eluted"])[:, -1].any()
    assert np.isfinite(obs[:, :-1]).all()
    assert any("never" in w and "did not elute" in w for w in sc["warnings"])
    # exact engine times
    for j, tG in enumerate((10, 30)):
        mm = m.replace(gradient=engine.Gradient.linear(5, 95, tG))
        ref = engine.retention_times(mm, [a.log_kw for a in an], [a.S for a in an])
        assert np.allclose(sc["tR"][j], ref, rtol=0, atol=1e-12)
    assert set(np.array(sc["phase"]).ravel()) <= {"initial", "ramp", "tail"}
    assert sc["t0"] == sc["t0_min"] == m.t0_min and len(sc["colors"]) == len(an)          # keys viz.fig_tR_vs_tG reads
    # a final hold lets late analytes elute
    sc2 = md.scouting_runs(m, an[:-1] + [engine.Analyte("late", 3.2 + 0.95 * 12.0 - 0.9 * 12.0 + 8.0, 12.0)], (10, 30), 5, 95,
                           final_hold_min=0.0)
    assert sc2["b_start"] == 5 and sc2["b_end"] == 95
    # defaults taken from the method gradient
    sc3 = md.scouting_runs(m, an[:3], (10, 20))
    assert (sc3["b_start"], sc3["b_end"]) == (5, 65)
    # JSON-friendly apart from engine objects
    json.dumps(_jsonable(sc))


def test_fit_recovers_50_random_analytes_and_predicts_third_gradient():
    m = _method()
    rng = np.random.default_rng(42)
    n = 50
    # log k0 >= 0.8 and S >= 8 guarantee elution inside the ramp for 5->95 %B at 10 and 30 min
    lk0 = rng.uniform(0.8, 4.0, n)
    S = rng.uniform(8.0, 60.0, n)
    phi0 = float(m.phi_from_pct(5.0))
    truth = [engine.Analyte(f"a{i}", float(lk0[i] + S[i] * phi0), float(S[i]), mw=1500.0, kind="peptide",
                            amount_nmol=2.0) for i in range(n)]
    tR = np.array([engine.retention_times(m.replace(gradient=engine.Gradient.linear(5, 95, tG)),
                                          [a.log_kw for a in truth], [a.S for a in truth]) for tG in (10.0, 30.0)])
    fit = md.fit_lss(tR, [10.0, 30.0], m, 5, 95)                       # exact contract call signature
    assert fit["n_ok"] == n and fit["n_degenerate"] == 0
    assert np.abs(np.array(fit["log_kw"]) - [a.log_kw for a in truth]).max() < 1e-6
    assert np.abs(np.array(fit["S"]) - [a.S for a in truth]).max() < 1e-6
    assert all(s == "ok" for s in fit["status"])
    # third gradient (different gradient time AND %B range AND flow): equals engine truth
    for kw in (dict(gradient=engine.Gradient.linear(5, 95, 20)),
               dict(gradient=engine.Gradient.linear(10, 80, 45), flow_mL_min=1.4),
               dict(gradient=engine.Gradient.linear(5, 95, 20), column=_col(length_mm=250.0))):
        m3 = m.replace(**kw)
        pred = md.predict_tR(fit, m3)
        ref = engine.retention_times(m3, [a.log_kw for a in truth], [a.S for a in truth])
        assert np.abs(pred - ref).max() < 1e-7
    # predict_from_fit -> analytes -> simulate reproduces truth
    templ_fit = md.fit_lss(tR, [10.0, 30.0], m, 5, 95, analytes=truth)
    pa = md.predict_from_fit(templ_fit, m)
    assert len(pa) == n and pa[3].kind == "peptide" and pa[3].mw == 1500.0 and pa[3].amount_nmol == truth[3].amount_nmol
    m3 = m.replace(gradient=engine.Gradient.linear(5, 95, 20))
    s_pred, s_true = engine.simulate(m3, pa), engine.simulate(m3, truth)
    assert np.abs(s_pred.t_R - s_true.t_R).max() < 1e-7
    assert abs(s_pred.min_rs - s_true.min_rs) < 1e-5
    assert pa[0].meta["lss_fit"]["status"] == "ok"


def test_fit_with_three_runs_initial_hold_and_scouting_dict():
    m = _method(dwell_mL=0.9)
    an = _random_analytes(15, 7, lkw=(1.0, 4.0), S=(10, 50))
    sc = md.scouting_runs(m, an, (8, 20, 60), 5, 95, initial_hold_min=1.0)
    fit = md.fit_lss(sc, None, m)                                       # dict input: times, b range, hold, names from dict
    assert fit["initial_hold_min"] == 1.0 and fit["names"] == [a.name for a in an]
    good = [i for i, s in enumerate(fit["status"]) if s == "ok"]
    assert len(good) >= 12
    for i in good:
        assert abs(fit["log_kw"][i] - an[i].log_kw) < 1e-6 and abs(fit["S"][i] - an[i].S) < 1e-6
    assert max(abs(v) for row in fit["residuals_min"] for v in row if np.isfinite(v)) < 1e-9
    assert fit["analytes"] is not None and fit["analytes"][0].name == an[0].name


def test_fit_regimes_tail_initial_void_single_never():
    m = _method(dwell_mL=0.6)
    phi_hi = float(m.phi_from_pct(40.0))
    tail = [engine.Analyte("tail1", 0.8 + 20 * phi_hi, 20.0), engine.Analyte("tail2", 1.5 + 30 * phi_hi, 30.0)]
    initial = engine.Analyte("early", 0.05 + 25 * 0.1, 25.0)           # k0 = 1.1 at 10 %B, but t0*k0 < dwell? see assert
    void = engine.Analyte("void", -4.0, 10.0, meta={"void_marker": True})
    never = engine.Analyte("never", 2.6 + 15 * phi_hi, 15.0)
    normal = engine.Analyte("normal", 3.0, 20.0)
    an = tail + [initial, void, never, normal]
    sc = md.scouting_runs(m, an, (10, 30, 90), 10, 40, final_hold_min=150.0)
    obs = np.array(sc["observed"])
    assert np.isnan(obs[:, an.index(never)]).all()
    fit = md.fit_lss(sc, None, m)
    st = dict(zip(fit["names"], fit["status"]))
    assert st["tail1"] == "extrapolated" and st["tail2"] == "extrapolated"
    for a in tail:                                                       # exact data -> exact recovery even in the tail
        i = fit["names"].index(a.name)
        assert abs(fit["log_kw"][i] - a.log_kw) < 1e-6 and abs(fit["S"][i] - a.S) < 1e-6
        assert any("isocratic hold" in r for r in fit["reasons"][i])
    i = fit["names"].index("never")
    assert st["never"] == "degenerate" and not np.isfinite(fit["log_kw"][i])
    assert any("never observed" in w for w in fit["warnings"])
    i = fit["names"].index("void")
    assert st["void"] == "degenerate" and fit["unretained"][i] and fit["log_kw"][i] < 0.0
    assert st["normal"] in ("ok", "extrapolated")
    # initial-region analyte: eluted before the gradient reached the column -> only k0 known
    k0_req = 0.3                                                         # t0*k0 = 0.49 < dwell 0.6 min
    early = engine.Analyte("early", math.log10(k0_req) + 30.0 * float(m.phi_from_pct(10.0)), 30.0)
    sc2 = md.scouting_runs(m, [early, normal], (10, 30), 10, 40)
    assert (np.array(sc2["phase"])[:, 0] == "initial").all()
    f2 = md.fit_lss(sc2, None, m, s_prior=22.0)
    assert f2["status"][0] == "degenerate" and f2["S"][0] == 22.0 and abs(f2["log_k0"][0] - math.log10(k0_req)) < 1e-9
    assert any("lower the initial %B" in r for r in f2["reasons"][0])
    # single usable run -> S from the prior; k at the elution composition still reproduces the observation
    t_normal = sc2["observed"][0][1]                                       # the 'normal' analyte in the 10-min run
    f3 = md.fit_lss(np.array([[t_normal], [np.nan]]), [10, 30], m, 10, 40, s_prior=25.0, names=["normal"])
    assert f3["status"][0] == "extrapolated" and f3["S"][0] == 25.0 and f3["n_runs_used"][0] == 1
    mm = m.replace(gradient=engine.Gradient.linear(10, 40, 10))
    assert abs(engine.retention_times(mm, [f3["log_kw"][0]], [25.0])[0] - t_normal) < 1e-9
    assert any("only one gradient time" in r for r in f3["reasons"][0])
    # replicates of the same gradient time also count as one gradient time (S cannot be determined)
    f4 = md.fit_lss(np.array([[t_normal], [t_normal + 0.01]]), [10, 10], m, 10, 40, s_prior=25.0, names=["normal"])
    assert f4["status"][0] == "extrapolated" and f4["n_runs_used"][0] == 2 and f4["S"][0] == 25.0
    # a column with no observation at all is reported, not fitted
    f5 = md.fit_lss(np.array([[t_normal, np.nan], [np.nan, np.nan]]), [10, 30], m, 10, 40, s_prior=25.0, names=["a", "b"])
    assert f5["status"] == ["extrapolated", "degenerate"] and not np.isfinite(f5["log_kw"][1])


def test_fit_noise_residuals_and_standard_errors():
    m = _method()
    an = _ramp_analytes(20, 5)
    gts = [10.0, 20.0, 40.0, 80.0]
    sc = md.scouting_runs(m, an, gts, 5, 95)
    sigma = 0.02
    rng = np.random.default_rng(0)
    noisy = np.array(sc["observed"]) + rng.normal(0.0, sigma, (4, 20))
    fit = md.fit_lss(noisy, gts, m, 5, 95, analytes=an)
    rms = np.array(fit["rms_resid_min"])
    assert 0.25 * sigma < np.median(rms) < 1.2 * sigma                  # 4 runs, 2 parameters: E[rms] ~ 0.7 sigma
    assert np.isfinite(fit["S_se"]).all() and np.isfinite(fit["log_kw_se"]).all()
    corr = np.array(fit["corr_log_kw_S"])
    assert (corr > 0.9).mean() > 0.8                                    # log_kw and S errors are strongly correlated
    err_s = np.abs(np.array(fit["S"]) - [a.S for a in an])
    assert np.median(err_s / np.array(fit["S_se"])) < 2.5               # SEs are the right order of magnitude
    # held-out gradient inside the scouted range is predicted to within a few times the noise
    m3 = m.replace(gradient=engine.Gradient.linear(5, 95, 30))
    pred = md.predict_tR(fit, m3)
    ref = engine.retention_times(m3, [a.log_kw for a in an], [a.S for a in an])
    assert np.median(np.abs(pred - ref)) < 2.0 * sigma
    # two runs: zero residuals, SE only when sigma is supplied
    f2 = md.fit_lss(noisy[:2], gts[:2], m, 5, 95)
    assert np.isnan(f2["S_se"]).all() and np.nanmax(np.abs(f2["residuals_min"])) < 1e-9
    f2s = md.fit_lss(noisy[:2], gts[:2], m, 5, 95, sigma_tR_min=sigma)
    assert np.isfinite(f2s["S_se"]).all()
    assert any("exactly" in w for w in f2["warnings"])
    # large residuals are reported
    bad = noisy.copy()
    bad[2, 3] += 0.5
    f4 = md.fit_lss(bad, gts, m, 5, 95)
    assert any("residual up to" in w for w in f4["warnings"])


def test_fit_fuzz_no_false_ok_and_no_crash():
    """Random columns, dwell volumes, %B ranges, gradient-time sets, dropouts and holds: whatever the fit labels 'ok'
    (or 'extrapolated' from several runs) must reproduce the truth; nothing may raise or emit numpy warnings."""
    import warnings
    rng = np.random.default_rng(77)
    n_ok = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for trial in range(25):
            col = _col(length_mm=float(rng.choice([50, 100, 150, 250])), id_mm=float(rng.choice([2.1, 3.0, 4.6])),
                       eps_t=float(rng.uniform(0.5, 0.7)))
            m = _method(column=col, flow_mL_min=float(rng.uniform(0.2, 1.5)), dwell_mL=float(rng.uniform(0.0, 1.5)))
            b0 = float(rng.uniform(0, 20))
            b1 = float(rng.uniform(b0 + 25, 100))
            tgs = sorted(rng.choice([3, 5, 10, 20, 40, 80], size=int(rng.choice([2, 3, 4])), replace=False).astype(float))
            S = rng.uniform(5, 80, 8)
            lk0 = rng.uniform(0.0, 4.0, 8)
            an = [engine.Analyte(f"a{i}", float(lk0[i] + S[i] * b0 / 100.0), float(S[i]), mw=1500.0) for i in range(8)]
            sc = md.scouting_runs(m, an, tgs, b0, b1, final_hold_min=float(rng.choice([0.0, 100.0])))
            obs = np.array(sc["observed"])
            fit = md.fit_lss(obs, tgs, m, b0, b1, analytes=an)
            ph = np.array(sc["phase"])
            for i, a in enumerate(an):
                st = fit["status"][i]
                if st in ("ok", "extrapolated") and not fit["per_analyte"][i]["s_from_prior"]:
                    assert abs(fit["log_kw"][i] - a.log_kw) < 1e-4 and abs(fit["S"][i] - a.S) < 1e-4, (trial, i, st)
                    n_ok += 1
                if st == "degenerate":                      # only legitimate reasons: never observed / before the gradient arrived
                    n_obs = int(np.isfinite(obs[:, i]).sum())
                    assert n_obs < 2 or (ph[:, i] == "initial").all(), (trial, i, fit["reasons"][i])
    assert n_ok > 100


def test_fit_void_marker_by_design_and_include_degenerate():
    m = _method()
    void = engine.Analyte("t0 marker", -4.0, 5.0, mw=100.0, kind="small", meta={"void_marker": True})
    an = [void] + _ramp_analytes(3, 4)
    fit = md.fit_lss(md.scouting_runs(m, an, (10, 30), 5, 95), None, m)
    assert fit["status"][0] == "degenerate" and fit["unretained"][0]
    assert not any("t0 marker" in w for w in fit["warnings"])                  # a flagged void marker is expected, no warning
    assert len(md.predict_from_fit(fit, m)) == 4 and len(md.predict_from_fit(fit, m, include_degenerate=False)) == 3
    kept = md.predict_from_fit(fit, m)[0]
    assert kept.meta["void_marker"] and kept.meta["lss_fit"]["status"] == "degenerate"
    sim = engine.simulate(m, md.predict_from_fit(fit, m))
    assert abs(sim.t_R[0] - m.t0_min) < 1e-3                                         # stays at t0 under the new gradient


def test_fit_input_validation_and_condition_mismatch():
    m = _method()
    an = _random_analytes(3, 9)
    sc = md.scouting_runs(m, an, (10, 30), 5, 95)
    for args in ((np.array(sc["observed"][:1]), [10.0], m, 5, 95),         # one run
                 (np.array(sc["observed"]), [10.0, 30.0, 60.0], m, 5, 95),  # times do not match rows
                 (np.array(sc["observed"]), [10.0, 30.0], m, 50, 40),       # b_end <= b_start
                 (np.array(sc["observed"]), [10.0, -30.0], m, 5, 95)):      # negative time
        try:
            md.fit_lss(*args)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {args[1:]}")
    fit = md.fit_lss(sc, None, m)
    assert md.fit_condition_mismatch(fit, m) == []
    other = m.replace(temp_C=45.0, organic="MeOH")
    mism = md.fit_condition_mismatch(fit, other)
    assert len(mism) == 2 and any("temperature" in t for t in mism) and any("organic" in t for t in mism)
    pa = md.predict_from_fit(md.fit_lss(sc, None, m, analytes=an), other)
    assert len(pa[0].meta["lss_fit"]["mismatch"]) == 2
    # never-observed analytes are skipped, kept as placeholders on request
    obs = np.array(sc["observed"])
    obs[:, 1] = np.nan
    f = md.fit_lss(obs, [10, 30], m, 5, 95, analytes=an)
    assert len(md.predict_from_fit(f, m)) == 2
    assert len(md.predict_from_fit(f, m, keep_all=True)) == 3
    assert np.isnan(md.predict_tR(f, m)[1])
    json.dumps(_jsonable(f))


# --------------------------------------------------------------------------- #
# metrics and sweeps
# --------------------------------------------------------------------------- #
def test_method_metrics_pairs_void_and_few_peaks():
    m = _method(gradient=engine.Gradient.linear(5, 95, 20))
    b = hard_builder()
    mm = md.method_metrics(b, m)
    sim = engine.simulate(m, b(m))
    order = [int(i) for i in sim.order if sim.eluted[int(i)]]
    rs = [(sim.t_R[j] - sim.t_R[i]) / (2 * (sim.sigma_t[i] + sim.sigma_t[j])) for i, j in zip(order[:-1], order[1:])]
    assert abs(mm["min_rs"] - min(rs)) < 1e-12 and mm["n_resolved"] == sum(r >= 1.5 for r in rs)
    assert mm["n_pairs"] == len(rs) and mm["n_eluted"] == 12 and abs(mm["peak_capacity"] - sim.peak_capacity) < 1e-12
    assert mm["pressure_max"] == float(np.max(sim.pressure_trace(n=240)[1]))
    assert mm["run_time"] == sim.run_time and abs(mm["min_k0"] - sim.k0.min()) < 1e-12
    # a single analyte has no pair
    one = md.method_metrics(static_builder([engine.Analyte("x", 3.0, 20.0)]), m)
    assert math.isnan(one["min_rs"]) and one["n_pairs"] == 0 and one["n_resolved"] == 0
    # void marker excluded from pair statistics by default
    an = b(m)
    void = engine.Analyte("t0", -4.0, 5.0, mw=100, kind="small", meta={"void_marker": True})
    withvoid = static_builder([void] + an)
    ex = md.method_metrics(withvoid, m)
    inc = md.method_metrics(withvoid, m, exclude_void=False)
    assert abs(ex["min_rs"] - mm["min_rs"]) < 1e-9 and ex["n_pairs"] == mm["n_pairs"]
    assert inc["n_pairs"] == mm["n_pairs"] + 1 and ex["n_total"] == 12 and inc["n_total"] == 13
    # not-eluted peaks do not form pairs
    short = _method(gradient=engine.Gradient.linear(5, 20, 10))
    sm = md.method_metrics(b, short)
    assert sm["n_eluted"] < 12 and sm["n_pairs"] == max(sm["n_eluted"] - 1, 0)
    # cheap metrics need no analytes at all
    cheap = md.method_metrics(None, m, metrics=("run_time", "cycle_time"))
    assert cheap["cycle_time"] > cheap["run_time"]


def test_sweep_2d_shape_values_and_builder_roundtrip():
    m = _method()
    b = hard_builder()
    tg = [10.0, 20.0, 40.0]
    temps = [25.0, 40.0, 55.0, 70.0]
    res = md.sweep_2d(b, m, {"name": "t_gradient", "values": tg}, {"name": "temp_C", "values": temps}, "min_rs",
                      also=("pressure_max", "run_time", "n_resolved", "peak_capacity"))
    Z = np.array(res["Z"])
    assert Z.shape == (len(temps), len(tg)) and res["X"] == tg and res["Y"] == temps
    assert res["labels"]["x"].startswith("Gradient time") and res["labels"]["y"].startswith("Temperature")
    assert res["x_name"] == "t_gradient" and res["y_name"] == "temp_C" and res["base"] == {"x": 30.0, "y": 30.0}
    for iy, T in enumerate(temps):
        for ix, g in enumerate(tg):
            mm = m.replace(temp_C=T, gradient=engine.Gradient.linear(5, 65, g))
            sim = engine.simulate(mm, b(mm))                           # temperature goes through the builder
            assert abs(Z[iy, ix] - sim.min_rs) < 1e-12
            assert abs(res["extra"]["run_time"][iy][ix] - sim.run_time) < 1e-12
            assert abs(res["extra"]["pressure_max"][iy][ix] - float(np.max(sim.pressure_trace(n=240)[1]))) < 1e-9
    # temperature really changes the answer (builder dependence), pressure falls with temperature
    assert np.ptp(Z[:, 0]) > 0.05
    pm = np.array(res["extra"]["pressure_max"])
    assert (np.diff(pm, axis=0) < 0).all()
    assert res["best"]["z"] == float(np.nanmax(Z)) and res["higher_is_better"]
    json.dumps(_jsonable(res))
    # builder is called once per distinct (temperature, organic), not once per grid point
    b2 = hard_builder()
    md.sweep_2d(b2, m, {"name": "t_gradient", "values": np.linspace(10, 40, 9)}, {"name": "temp_C", "values": temps}, "min_rs")
    assert len(b2.calls) == len(temps)


def test_sweep_2d_names_metrics_and_invalid_points():
    m = _method()
    b = hard_builder()
    r = md.sweep_2d(b, m, {"name": "b_start", "values": [0, 10, 20, 70]}, {"name": "b_end", "values": [10, 40, 90]}, "min_rs")
    Z = np.array(r["Z"])
    # rows = b_end (10, 40, 90), columns = b_start (0, 10, 20, 70): invalid wherever b_end - b_start < 0.5
    expect_invalid = [[e - s0 < 0.5 for s0 in (0, 10, 20, 70)] for e in (10, 40, 90)]
    assert np.array_equal(np.isnan(Z) & np.array(expect_invalid), np.array(expect_invalid))
    # b_start 10 -> b_end 40 is a valid method but leaves peaks on the column, so by default (require_all_eluted) its
    # Rs is blank; the legacy behaviour (pairs among whatever eluted) is still available and gives a number there
    assert r["n_invalid"] == 4 and np.isnan(Z[1, 1]) and r["feasible"][1][1] is False
    legacy = md.sweep_2d(b, m, {"name": "b_start", "values": [0, 10, 20, 70]}, {"name": "b_end", "values": [10, 40, 90]},
                         "min_rs", require_all_eluted=False)
    Zl = np.array(legacy["Z"])
    assert legacy["n_invalid"] == 4 and not np.isnan(Zl[1, 1]) and not np.isnan(Zl[2, 3])
    # other names: flow / dwell / organic (categorical axis) / gradient_cv
    r2 = md.sweep_2d(b, m, {"name": "flow", "values": [0.5, 1.0, 2.0]}, {"name": "organic", "values": ["ACN", "MeOH"]},
                     "pressure_max")
    P = np.array(r2["Z"])
    assert r2["Y"] == ["ACN", "MeOH"] and P.shape == (2, 3)
    assert (np.diff(P, axis=1) > 0).all() and P[1, 1] > P[0, 1]                 # MeOH/water is more viscous than ACN/water
    r3 = md.sweep_2d(b, m, {"name": "gradient_cv", "values": [10, 20, 40]}, {"name": "dwell", "values": [0.1, 1.5]}, "run_time")
    R = np.array(r3["Z"])
    assert (np.diff(R, axis=1) > 0).all() and (R[1] > R[0]).all()
    # every metric works; unknown metric / identical axes rejected
    for metric in md.METRICS:
        out = md.sweep_2d(b, m, {"name": "t_gradient", "values": [15, 30]}, {"name": "temp_C", "values": [30, 50]}, metric)
        assert np.array(out["Z"]).shape == (2, 2) and out["labels"]["z"]
    for kw in (dict(metric="bogus"),):
        try:
            md.sweep_2d(b, m, {"name": "t_gradient", "values": [10]}, {"name": "temp_C", "values": [30]}, **kw)
        except ValueError:
            pass
        else:
            raise AssertionError("bad metric accepted")
    try:
        md.sweep_2d(b, m, {"name": "flow", "values": [1]}, {"name": "flow_mL_min", "values": [1]})
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate axes accepted")
    # fewer than two eluted peaks -> NaN min Rs, not an exception
    r4 = md.sweep_2d(static_builder([engine.Analyte("x", 3.0, 20.0)]), m, {"name": "t_gradient", "values": [10, 20]},
                     {"name": "temp_C", "values": [30]}, "min_rs")
    assert np.isnan(np.array(r4["Z"])).all() and r4["best"] is None
    # a method with run_time_min set: gradient sweeps drop it so run time follows the gradient
    fixed = _method(run_time_min=12.0)
    r5 = md.sweep_2d(b, fixed, {"name": "t_gradient", "values": [10, 40]}, {"name": "temp_C", "values": [30]}, "run_time")
    assert r5["Z"][0][1] > r5["Z"][0][0] > 12.0


def test_sweep_speed_40x40():
    m = _method()
    b = hard_builder()
    t = time.perf_counter()
    r = md.sweep_2d(b, m, {"name": "t_gradient", "values": np.linspace(8, 60, 20)},
                    {"name": "b_end", "values": np.linspace(30, 100, 20)}, "min_rs")
    dt = time.perf_counter() - t
    assert np.isfinite(np.array(r["Z"])).sum() > 100 and dt < 6.0, dt


# --------------------------------------------------------------------------- #
# optimisation
# --------------------------------------------------------------------------- #
def _check_never_worse(builder, start, res, target, max_rt=None, max_p=None, min_k0=None):
    s0, _, _ = _score(builder, start.replace(run_time_min=None), target, max_rt, max_p, min_k0)
    s1, sim1, p1 = _score(builder, res["best_method"], target, max_rt, max_p, min_k0)
    assert s1 >= s0, (s0, s1)
    return s0, s1, sim1, p1


def test_optimize_never_worse_and_constraints_hold():
    m = _method(gradient=engine.Gradient.linear(5, 95, 8))
    b = hard_builder()
    t = time.perf_counter()
    res = md.optimize_gradient(b, m, target_rs=1.5, max_run_time=40.0, max_pressure=150.0)
    assert time.perf_counter() - t < 8.0
    s0, s1, sim1, p1 = _check_never_worse(b, m, res, 1.5, 40.0, 150.0, 1.0)
    assert s1[0], "result must be feasible"
    assert sim1.run_time <= 40.0 + 1e-9 and p1 <= 150.0 and sim1.eluted.all()
    assert _whole_peaks_eluted(sim1)                  # not just the apex: the whole last peak is inside the run
    assert res["feasible"] and res["improved"] and res["best_value"] > engine.simulate(m, b(m)).min_rs
    assert abs(res["best_value"] - sim1.min_rs) < 1e-9
    assert res["history"][0]["stage"] == "start" and len(res["history"]) >= 50 and res["n_evals"] <= 500
    assert set(res["best_params"]) == {"t_gradient", "b_start", "b_end", "temp_C"}
    lo, hi = res["bounds"]["t_gradient"]
    assert lo <= res["best_params"]["t_gradient"] <= hi
    assert isinstance(res["landscape_hint"], str) and "Engine-based" in res["landscape_hint"]
    assert set(res["sensitivity"]) == {"t_gradient", "b_start", "b_end", "temp_C"}
    assert res["start_metrics"]["min_rs"] == res["history"][0]["min_rs"]
    json.dumps(_jsonable({k: v for k, v in res.items() if k != "best_method"}))
    # determinism
    res2 = md.optimize_gradient(b, m, target_rs=1.5, max_run_time=40.0, max_pressure=150.0)
    assert res2["best_params"] == res["best_params"]


def test_optimize_target_mode_minimises_run_time_and_maximise_mode():
    b = hard_builder()
    long_start = _method(gradient=engine.Gradient.linear(5, 95, 60))
    res = md.optimize_gradient(b, long_start, target_rs=1.5, free=("t_gradient", "b_start", "b_end"), max_run_time=90.0)
    s0, s1, sim1, _ = _check_never_worse(b, long_start, res, 1.5, 90.0, None, 1.0)
    assert res["reached_target"] and sim1.min_rs >= 1.5
    assert sim1.run_time < long_start.replace(run_time_min=None).effective_run_time      # faster than the 60-min start
    # unreachable target -> maximise min Rs instead; never worse than the start
    start = _method(gradient=engine.Gradient.linear(5, 95, 10))
    res2 = md.optimize_gradient(b, start, target_rs=50.0, free=("t_gradient", "b_start", "b_end"), max_run_time=30.0)
    _check_never_worse(b, start, res2, 50.0, 30.0, None, 1.0)
    assert not res2["reached_target"] and res2["best_value"] >= engine.simulate(start, b(start)).min_rs
    assert "not reached" in res2["landscape_hint"]
    res3 = md.optimize_gradient(b, start, target_rs=None, free=("t_gradient",), max_run_time=30.0)
    assert res3["best_value"] >= engine.simulate(start, b(start)).min_rs - 1e-12 and "maximise" in res3["objective"]
    assert res3["best_params"]["t_gradient"] <= 30.0


def test_optimize_infeasible_start_and_limits():
    b = hard_builder()
    m = _method(gradient=engine.Gradient.linear(5, 95, 10), flow_mL_min=1.0)
    p_start = md.method_metrics(b, m, metrics=("pressure_max",))["pressure_max"]
    # start violates the pressure limit; temperature and flow are free -> must become feasible
    res = md.optimize_gradient(b, m, target_rs=1.0, max_pressure=0.6 * p_start, free=("t_gradient", "flow", "temp_C"),
                               bounds={"t_gradient": (5, 30), "flow": (0.3, 1.0), "temp_C": (25, 70)})
    assert not res["start_feasible"] and res["feasible"]
    _, s1, sim1, p1 = _check_never_worse(b, m, res, 1.0, None, 0.6 * p_start, 1.0)
    assert p1 <= 0.6 * p_start
    # impossible limit -> least-violating method returned, flagged infeasible, hint says so
    res2 = md.optimize_gradient(b, m, max_pressure=1.0, free=("t_gradient",), bounds={"t_gradient": (5, 20)})
    assert not res2["feasible"] and "No candidate met all constraints" in res2["landscape_hint"]
    # run-time limit taken from method.run_time_min when not given
    capped = _method(gradient=engine.Gradient.linear(5, 95, 10), run_time_min=25.0)
    res3 = md.optimize_gradient(b, capped, free=("t_gradient",), target_rs=None)
    assert res3["limits"]["max_run_time"] == 25.0 and res3["best_method"].effective_run_time <= 25.0 + 1e-9
    # min_k0: raising b_start so high that early analytes are barely retained is not allowed
    res4 = md.optimize_gradient(b, m, free=("t_gradient", "b_start", "b_end"), target_rs=None, max_run_time=40.0)
    sim4 = engine.simulate(res4["best_method"], b(res4["best_method"]))
    assert sim4.k0.min() >= 1.0 - 1e-9
    res5 = md.optimize_gradient(b, m, free=("t_gradient", "b_start", "b_end"), target_rs=None, max_run_time=40.0, min_k0=None)
    assert res5["limits"]["min_k0"] is None


def test_optimize_k0_floor_is_relative_to_start_for_polar_analytes():
    """A polar analyte with k0 < 1 even at 0 %B must not make the k0 floor unattainable (regression: the optimiser used to
    chase the impossible floor and return a worse method than the start)."""
    polar = engine.Analyte("polar", -0.1, 3.4, mw=194.0, kind="small")                     # k0 = 0.7 at 0 %B
    others = [engine.Analyte(f"x{i}", lk, 5.0, mw=300.0, kind="small") for i, lk in enumerate((1.5, 2.0, 2.6, 3.1))]
    b = static_builder([polar] + others)
    m = _method(gradient=engine.Gradient.linear(5, 95, 15), column=_col(pore_A=100.0))
    k0_start = engine.simulate(m, b(m)).k0.min()
    assert k0_start < 1.0
    res = md.optimize_gradient(b, m, free=("t_gradient", "b_start", "b_end"), target_rs=1.5, max_run_time=30.0)
    assert res["feasible"] and res["limits"]["min_k0"] == k0_start and res["limits"]["min_k0_requested"] == 1.0
    assert any("weakly retained" in w for w in res["warnings"])
    sim = engine.simulate(res["best_method"], b(res["best_method"]))
    assert sim.k0.min() >= k0_start * (1 - 1e-9) and sim.eluted.all() and _whole_peaks_eluted(sim)
    _check_never_worse(b, m, res, 1.5, 30.0, None, k0_start * (1 - 1e-9))
    assert res["best_value"] >= engine.simulate(m, b(m)).min_rs - 1e-9 or res["reached_target"]


def test_optimize_categorical_organic_and_errors():
    b = hard_builder()
    m = _method(gradient=engine.Gradient.linear(5, 95, 15))
    res = md.optimize_gradient(b, m, free=("t_gradient", "organic"), target_rs=None, max_run_time=40.0,
                               bounds={"organic": ["ACN", "MeOH"]}, max_evals=200)
    assert res["best_params"]["organic"] in ("ACN", "MeOH") and res["best_method"].organic == res["best_params"]["organic"]
    _check_never_worse(b, m, res, None, 40.0, None, 1.0)
    for kw in (dict(free=()), dict(free=("t_gradient", "t_gradient")), dict(free=("sigma_ec_uL",)),
               dict(free=("t_gradient",), bounds={"t_gradient": (20, 10)})):
        try:
            md.optimize_gradient(b, m, **kw)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kw}")
    iso = _method(gradient=engine.Gradient.isocratic(30, 10))
    try:
        md.optimize_gradient(b, iso)
    except ValueError:
        pass
    else:
        raise AssertionError("optimising gradient parameters needs a simple linear gradient")
    one = md.optimize_gradient(static_builder([engine.Analyte("x", 3.0, 20.0)]), m, free=("t_gradient",))
    assert any("Fewer than two" in w for w in one["warnings"])


# --------------------------------------------------------------------------- #
# focused gradient
# --------------------------------------------------------------------------- #
def _crowded_sim():
    # a target with close neighbours on both sides inside a typical mixture
    phi = np.array([0.15, 0.22, 0.290, 0.310, 0.330, 0.42, 0.50])
    S = np.array([22, 25, 26.0, 27, 28, 30, 29])
    an = [engine.Analyte(f"pep{i}", float(S[i] * phi[i] + 0.4), float(S[i]), mw=2000.0, kind="peptide")
          for i in range(len(S))]
    m = _method(gradient=engine.Gradient.linear(5, 65, 30), inj_uL=20.0)
    return engine.simulate(m, an), 3


def test_focused_gradient_structure_slope_and_prediction():
    sim, tgt = _crowded_sim()
    plan = md.focused_gradient_plan(sim, tgt)
    g = plan["gradient"]
    assert isinstance(g, engine.Gradient) and isinstance(md.focused_gradient(sim, tgt), engine.Gradient)
    t = [p[0] for p in g.points]
    assert all(b >= a for a, b in zip(t, t[1:])) and g.points[0][0] == 0.0
    segs = {s["name"]: s for s in plan["segments"]}
    assert set(segs) >= {"fast ramp to window", "shallow window", "fast ramp to wash", "wash hold", "return to start",
                         "re-equilibration"}
    m_s = 60.0 / 30.0
    assert abs(segs["shallow window"]["slope_pct_per_min"] - 0.25 * m_s) < 1e-9          # steepness_factor x scouting slope
    assert abs(segs["fast ramp to window"]["slope_pct_per_min"] - 3.0 * m_s) < 1e-9
    lo, hi = plan["predicted"]["window_pct_b"]
    assert abs((hi - lo) - 6.0) < 1e-9                                                   # +/- window_pct
    assert segs["wash hold"]["pct_end"] == 95.0 and g.points[-1][1] == 5.0              # ends re-equilibrating at the start %B
    assert abs(segs["wash hold"]["t_end"] - segs["wash hold"]["t_start"] - 3.0 * sim.t0) < 1e-9
    assert abs(segs["re-equilibration"]["t_end"] - segs["re-equilibration"]["t_start"] - 10.0 * sim.t0) < 1e-9
    # engine confirmation: the target elutes inside the shallow window, near its centre, having barely moved before it
    fm = sim.method.replace(gradient=g, run_time_min=None)
    sf = engine.simulate(fm, sim.analytes)
    assert lo <= sf.pct_b_e[tgt] <= hi and abs(sf.pct_b_e[tgt] - plan["window_centre_pct_b"]) < 0.05
    assert abs(sf.t_R[tgt] - plan["predicted"]["tR_min"]) < 1e-9 and sf.eluted.all()
    assert plan["predicted"]["migration_fraction_at_window_start"] < 0.1 and plan["predicted"]["converged"]
    assert plan["predicted"]["k_at_window_start"] > 3.0
    # shallower gradient elutes at a lower %B than the scouting run (this is what re-centring corrects for)
    assert sf.pct_b_e[tgt] < sim.pct_b_e[tgt]
    # more resolution to both neighbours than scouting
    nb_s, nb_f = plan["predicted"]["neighbours_scouting"], plan["predicted"]["neighbours_focused"]
    assert nb_f["before"]["rs"] > nb_s["before"]["rs"] and nb_f["after"]["rs"] > nb_s["after"]["rs"]
    json.dumps(_jsonable(plan))


def test_focused_gradient_options_and_edge_cases():
    sim, tgt = _crowded_sim()
    shallow = md.focused_gradient_plan(sim, tgt, steepness_factor=0.1, window_pct=4.0)
    default = md.focused_gradient_plan(sim, tgt)
    assert shallow["predicted"]["focused_slope_pct_per_min"] < default["predicted"]["focused_slope_pct_per_min"]
    assert shallow["predicted"]["run_time_min"] > default["predicted"]["run_time_min"]
    # without re-centring the window is centred on the scouting elution %B
    nr = md.focused_gradient_plan(sim, tgt, recentre=False)
    lo, hi = nr["predicted"]["window_pct_b"]
    assert abs(0.5 * (lo + hi) - sim.pct_b_e[tgt]) < 1e-9
    # window starting below the initial %B is clipped; initial hold is honoured
    early = md.focused_gradient_plan(sim, 1, window_pct=12.0, initial_hold_min=2.0)
    assert early["gradient"].points[1] == (2.0, 5.0) and early["predicted"]["window_pct_b"][0] >= 5.0
    for kw in (dict(wash_to=20.0), dict(window_pct=0.0), dict(steepness_factor=-1.0)):
        try:
            md.focused_gradient_plan(sim, tgt, **kw)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kw}")
    try:
        md.focused_gradient_plan(sim, 99)
    except ValueError:
        pass
    else:
        raise AssertionError("bad target index accepted")
    # a target that elutes in the isocratic hold after the ramp: warned (elution %B only known as <= final %B)
    an = list(sim.analytes) + [engine.Analyte("sticky", 2.0 + 26 * 0.65, 26.0, mw=2000)]
    sim2 = engine.simulate(sim.method.replace(gradient=engine.Gradient.linear(5, 65, 30, final_hold=60.0)), an)
    p2 = md.focused_gradient_plan(sim2, len(an) - 1, wash_to=100.0)
    assert any("isocratic hold" in w for w in p2["warnings"])


# --------------------------------------------------------------------------- #
# scale-up
# --------------------------------------------------------------------------- #
def test_scale_up_invariants_and_exact_time_scaling():
    m = _method(gradient=engine.Gradient.linear(5, 65, 30, final_hold=5.0), inj_uL=20.0, dwell_mL=0.6, sigma_ec_uL=8.0)
    r = md.scale_up(m, prep_id_mm=21.2, prep_length_mm=250.0, prep_dp_um=10.0, loading_factor=None,
                    prep_dwell_mL=0.6 * (21.2 / 4.6) ** 2 * (250.0 / 150.0), prep_sigma_ec_uL=8.0)
    new = r["method"]
    assert new.column.id_mm == 21.2 and new.column.length_mm == 250.0 and new.column.dp_um == 10.0
    assert new.column.ligand == m.column.ligand and new.column.pore_A == m.column.pore_A
    assert abs(r["flow_mL_min"] - 1.0 * (21.2 / 4.6) ** 2) < 1e-12 and new.flow_mL_min == r["flow_mL_min"]
    assert abs(new.u0_cm_s / m.u0_cm_s * (250.0 / 150.0) ** 0 - 1.0) < 1e-12                 # same linear velocity
    # gradient volume in column volumes preserved (for every segment)
    v_a, v_b = m.column.v0_mL, new.column.v0_mL
    for (t_a, b_a), (t_b, b_b) in zip(m.gradient.points, new.gradient.points):
        assert b_a == b_b and abs(t_a * m.flow_mL_min / v_a - t_b * new.flow_mL_min / v_b) < 1e-12
    assert abs(r["gradient_column_volumes_analytical"] - r["gradient_column_volumes_prep"]) < 1e-12
    assert abs(r["time_scale"] - 250.0 / 150.0) < 1e-12                                        # same u -> t0 ~ L
    # injection ~ column volume
    assert abs(r["inj_uL"] - 20.0 * v_b / v_a) < 1e-9 and r["inj_uL"] == r["inj_uL_geometric"]
    # with dwell scaled in column volumes the whole chromatogram scales exactly with t0 (dimensionless model)
    an = _random_analytes(20, 3, lkw=(1.0, 4.0), S=(10, 40))
    s_a, s_b = engine.simulate(m, an), engine.simulate(new, an)
    assert np.abs(s_b.t_R - s_a.t_R * r["time_scale"]).max() < 1e-9
    assert np.abs(s_b.pct_b_e - s_a.pct_b_e).max() < 1e-9
    assert r["suggested_initial_hold_min"] == 0.0 or r["suggested_initial_hold_min"] < 1e-9
    assert r["pressure_max_bar_prep"] < r["pressure_max_bar_analytical"]                        # 10 um particle
    assert any("Particle size" in w for w in r["warnings"])
    json.dumps(_jsonable(r))


def test_scale_up_loading_dwell_and_warnings():
    m = _method(inj_uL=20.0)
    r = md.scale_up(m, prep_id_mm=21.2, loading_factor=10.0)
    ratio = (21.2 / 4.6) ** 2
    assert abs(r["inj_uL_geometric"] - 20.0 * ratio) < 1e-9 and abs(r["inj_uL"] - 200.0 * ratio) < 1e-9
    assert abs(r["mass_scale"] - 10.0 * ratio) < 1e-9 and abs(r["time_scale"] - 1.0) < 1e-12    # same length, same u
    txt = " ".join(r["warnings"])
    assert "NOT scaled" in txt and "mass-overload" in txt and "Extra-column" in txt
    r2 = md.scale_up(m, prep_id_mm=21.2, prep_dwell_mL=3.0, prep_sigma_ec_uL=40.0, max_pressure_bar=10.0)
    assert r2["method"].dwell_mL == 3.0 and r2["method"].sigma_ec_uL == 40.0
    assert r2["dwell_cv_prep"] < r2["dwell_cv_analytical"] and r2["suggested_initial_hold_min"] > 0
    assert any("initial hold" in w for w in r2["warnings"]) and any("exceeds the limit" in w for w in r2["warnings"])
    assert not any("NOT scaled" in w for w in r2["warnings"])
    # prep dwell larger than the scaled analytical dwell -> different advice
    r3 = md.scale_up(m, prep_id_mm=10.0, prep_dwell_mL=50.0)
    assert any("exceeds the analytical dwell" in w for w in r3["warnings"]) and r3["suggested_initial_hold_min"] == 0.0
    # explicit run_time_min is scaled with t0
    r4 = md.scale_up(m.replace(run_time_min=40.0), prep_id_mm=21.2, prep_length_mm=300.0)
    assert abs(r4["method"].run_time_min - 40.0 * 2.0) < 1e-9
    try:
        md.scale_up(m, prep_id_mm=0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("prep_id_mm <= 0 accepted")


# --------------------------------------------------------------------------- #
# steepness / rule of thumb (numerically verified against the engine)
# --------------------------------------------------------------------------- #
def test_gradient_slope_in_column_volumes():
    m = _method()
    v = md.gradient_slope_in_column_volumes(m)
    assert abs(v - 60.0 * m.t0_min / 30.0) < 1e-12
    # independent of flow when t_G is given in column volumes: halve the flow, t0 doubles -> same steepness per CV only
    # if t_G is doubled too
    m2 = m.replace(flow_mL_min=0.5, gradient=engine.Gradient.linear(5, 65, 60))
    assert abs(md.gradient_slope_in_column_volumes(m2) - v) < 1e-12
    assert md.gradient_slope_in_column_volumes(m.replace(gradient=engine.Gradient.isocratic(30, 10))) == 0.0
    multi = m.replace(gradient=engine.Gradient([(0, 5), (10, 15), (30, 65)]))
    assert abs(md.gradient_slope_in_column_volumes(multi) - 60.0 * m.t0_min / 30.0) < 1e-12
    # Snyder b = S * dphi_per_CV
    an = [engine.Analyte("x", 6.0, 33.0)]
    st = md.snyder_steepness(m, an)
    assert abs(st["b"][0] - 33.0 * st["dphi_per_column_volume"]) < 1e-12
    m_meoh = m.replace(phi_B=0.9)
    st2 = md.snyder_steepness(m_meoh, an)
    assert abs(st2["b"][0] - 33.0 * st2["dphi_per_column_volume"]) < 1e-12


def test_snyder_ke_rule_matches_engine():
    for dwell in (0.0, 0.6, 2.0):
        for S in (10.0, 25.0, 50.0, 100.0):
            for tG in (5.0, 30.0, 90.0):
                m = _method(gradient=engine.Gradient.linear(5, 95, tG), dwell_mL=dwell)
                a = engine.Analyte("x", S * 0.5 + 1.0, S, mw=1500.0)
                sim = engine.simulate(m, [a])
                st = md.snyder_steepness(m, [a])
                b = st["b"][0]
                assert abs(b - S * 0.9 * m.t0_min / tG) < 1e-12
                assert abs(sim.k_e[0] - st["k_e_exact"][0]) < 1e-9 * max(1.0, sim.k_e[0])           # exact closed form
                assert abs(sim.k_e[0] * LN10 * b - 1.0) < 1e-3                                       # k_e = 1/(2.303 b), k0 >> 1
                assert abs(st["k_star_median"][0] - 2.0 * st["k_e_rule"][0]) < 1e-12
                assert st["rows"][0]["rule_valid"]
    # for a weakly retained analyte the simple rule fails and the exact form (with k0 and dwell) is needed
    m = _method(gradient=engine.Gradient.linear(5, 95, 10), dwell_mL=0.0)
    weak = engine.Analyte("weak", 0.0 + 8.0 * 0.05, 8.0)       # k0 = 1 at 5 %B, elutes early in the ramp
    sim = engine.simulate(m, [weak])
    st = md.snyder_steepness(m, [weak])
    assert abs(sim.k_e[0] - st["k_e_exact"][0]) < 1e-9 and not st["rows"][0]["rule_valid"]
    assert abs(st["k_e_rule"][0] / st["k_e_exact"][0] - 1.0) > 0.1                          # simple rule off by > 10 %
    # with a dwell volume the exact form also needs the dwell term
    md_dw = _method(gradient=engine.Gradient.linear(5, 95, 10), dwell_mL=1.2)
    sim_dw = engine.simulate(md_dw, [weak])
    assert abs(sim_dw.k_e[0] - md.snyder_steepness(md_dw, [weak])["k_e_exact"][0]) < 1e-9
    # analyte eluting after the ramp: no exact value claimed
    sticky = engine.Analyte("sticky", 12.0, 8.0)
    st_sticky = md.snyder_steepness(m, [sticky])
    assert not np.isfinite(st_sticky["k_e_exact"][0]) and st_sticky["band"][0] == "n/a"
    assert "does not elute inside the ramp" in st_sticky["rows"][0]["hint"]
    early_a = engine.Analyte("early", 0.1, 8.0)                                      # eluted before the gradient arrives
    assert md.snyder_steepness(_method(gradient=engine.Gradient.linear(5, 95, 10), dwell_mL=3.0), [early_a])["band"][0] == "n/a"
    assert md.snyder_steepness(m, [weak])["band"][0] in ("steep", "moderately steep", "recommended", "shallow")
    try:
        md.snyder_steepness(_method(gradient=engine.Gradient.isocratic(30, 10)), [weak])
    except ValueError:
        pass
    else:
        raise AssertionError("isocratic gradient has no steepness")


def _local_exponent_curve(col, kind, S, flow, mw, sec_uL=3.0):
    """Rs and k_e of a close pair (equal S, same composition offset) vs gradient time, engine only."""
    tGs = np.geomspace(1.0, 3000.0, 60)
    rs, ke = [], []
    for tG in tGs:
        m = engine.Method(column=col, gradient=engine.Gradient.linear(5, 95, tG), flow_mL_min=flow, dwell_mL=0.2,
                          sigma_ec_uL=sec_uL, inj_uL=1.0)
        lk = S * 0.5 + 1.0
        sim = engine.simulate(m, [engine.Analyte("a", lk, S, mw=mw, kind=kind),
                                  engine.Analyte("b", lk + 2.5 / S, S, mw=mw, kind=kind)])
        rs.append(sim.min_rs)
        ke.append(sim.k_e[0])
    p = np.gradient(np.log(rs), np.log(tGs))
    return np.array(ke), p


def test_rule_of_thumb_bands_verified_against_engine():
    """The numbers quoted in the module docstring / KE_BANDS hint text."""
    cols = {"4.6x150": (engine.Column(150, 4.6, 5, 100, 0.65, 800), 1.0),
            "2.1x100": (engine.Column(100, 2.1, 1.7, 100, 0.65, 700), 0.4),
            "4.6x250w": (engine.Column(250, 4.6, 5, 300, 0.65, 800), 1.0)}
    cases = [("small", 8.0, 250.0), ("peptide", 20.0, 1500.0), ("peptide", 40.0, 3000.0), ("protein", 60.0, 20000.0)]
    p_at = {k: [] for k in (0.15, 1.0, 2.5, 5.0)}
    for col, flow in cols.values():
        for kind, S, mw in cases:
            ke, p = _local_exponent_curve(col, kind, S, flow, mw)
            for k in p_at:
                if ke.min() <= k <= ke.max():
                    p_at[k].append(float(np.interp(np.log(k), np.log(ke), p)))
    assert all(len(v) >= 8 for v in p_at.values())
    thr = md.KE_BANDS
    assert min(p_at[0.15]) >= 0.75 and thr["steep_below"] <= 0.15              # resolution ~ proportional to t_G below this
    assert max(p_at[1.0]) <= 0.80 and max(p_at[1.0]) < 1.0                      # clearly sub-proportional by k_e = 1
    assert max(p_at[2.5]) <= 0.45 and max(p_at[5.0]) <= 0.25                    # strongly diminishing returns
    assert thr["recommended"] == (1.0, 5.0) and thr["moderate_below"] == 1.0
    # band labels follow KE_BANDS
    assert [md._ke_band(k) for k in (0.05, 0.5, 2.0, 8.0)] == ["steep", "moderately steep", "recommended", "shallow"]
    # gradient time needed for a target k_e reproduces it in the engine (k0 >> 1)
    m = _method(gradient=engine.Gradient.linear(5, 95, 10), dwell_mL=0.0)
    a = engine.Analyte("x", 30.0 * 0.5 + 2.0, 30.0, mw=2000.0)
    tG = md.gradient_time_for_ke(30.0, 0.9, m.t0_min, 1.0)
    sim = engine.simulate(m.replace(gradient=engine.Gradient.linear(5, 95, tG)), [a])
    assert abs(sim.k_e[0] - 1.0) < 2e-3
    st = md.snyder_steepness(m, [a])
    assert abs(st["rows"][0]["tG_for_ke1_min"] - tG) < 1e-9 and st["rule"].startswith("b = S*dphi*t0/tG")


# --------------------------------------------------------------------------- #
# resolution summary
# --------------------------------------------------------------------------- #
def test_resolution_summary_structure_and_what_if_consistency():
    b = hard_builder()
    m = _method(gradient=engine.Gradient.linear(5, 65, 10))
    sim = engine.simulate(m, b(m))
    rs = md.resolution_summary(sim)
    assert rs["n_pairs"] == 11 and len(rs["rs_list"]) == 11 and abs(rs["min_rs"] - sim.min_rs) < 1e-12
    crit = sim.critical_pair()
    assert (rs["critical_pair"]["i"], rs["critical_pair"]["j"]) == crit
    assert rs["critical_pair"]["rs"] == rs["min_rs"] and rs["critical_pair"]["status"] in ("baseline", "partial", "poor")
    assert rs["n_resolved"] + rs["n_partial"] + rs["n_poor"] == rs["n_pairs"]
    assert [p["tR_i"] <= p["tR_j"] for p in rs["pairs"]] == [True] * 11
    assert rs["limiting_factor"] in ("none", "gradient steepness", "selectivity") and rs["actions"] and rs["text"]
    # every what-if entry equals a direct re-simulation with the same analytes
    wi = {w["action"]: w for w in rs["what_if"]}
    w2 = wi["gradient time x2"]
    g2 = engine.Gradient([(t * 2.0, v) for t, v in m.gradient.points])
    s2 = engine.simulate(m.replace(gradient=g2, run_time_min=None), sim.analytes)
    assert abs(w2["min_rs"] - s2.min_rs) < 1e-12 and abs(w2["run_time_min"] - s2.run_time) < 1e-12
    assert w2["critical_pair_rs"] == s2.resolution(*crit) and w2["min_rs"] > rs["min_rs"]
    longer = [w for w in rs["what_if"] if w["kind"] == "column_length"][0]
    assert longer["pressure_max_bar"] > 0 and any(w["kind"] == "segment" for w in rs["what_if"])
    json.dumps(_jsonable(rs))
    assert md.resolution_summary(sim, with_what_if=False)["what_if"] == []


def test_resolution_summary_limiting_factor_cases():
    m = _method(gradient=engine.Gradient.linear(5, 65, 10))
    # (1) isomers: same S, log_kw differs by 0.002 -> no gradient time helps: selectivity-limited
    iso = [engine.Analyte("A", 5.00, 25.0), engine.Analyte("B", 5.002, 25.0), engine.Analyte("C", 6.5, 25.0)]
    r1 = md.resolution_summary(engine.simulate(m, iso))
    assert r1["limiting_factor"] == "selectivity" and r1["critical_pair"]["name_i"] in ("A", "B")
    assert "Change chemistry" in r1["text"] and r1["min_rs"] < 0.5
    # (2) a pair that a longer gradient does resolve
    step = [engine.Analyte("A", 5.0, 25.0), engine.Analyte("B", 5.0 + 0.09, 25.0), engine.Analyte("C", 6.5, 25.0)]
    sim2 = engine.simulate(m, step)
    r2 = md.resolution_summary(sim2)
    assert sim2.min_rs < 1.5
    assert r2["limiting_factor"] == "gradient steepness" and "gradient time x" in r2["text"]
    reach = [w for w in r2["what_if"] if w["kind"] == "gradient_time" and w["min_rs"] >= 1.5]
    assert reach and r2["min_rs"] < 1.5
    # (3) well separated: nothing to fix, shorter gradient is offered
    easy = [engine.Analyte("A", 4.0, 25.0), engine.Analyte("B", 5.0, 25.0), engine.Analyte("C", 6.5, 25.0)]
    r3 = md.resolution_summary(engine.simulate(m, easy))
    assert r3["limiting_factor"] == "none" and r3["min_time_factor"] < 1.0 and "shortened" in r3["text"]
    # (4) not eluted / unretained / too few peaks
    mixed = [engine.Analyte("A", 4.0, 25.0), engine.Analyte("late", 20.0, 6.0), engine.Analyte("early", 0.2, 25.0)]
    r4 = md.resolution_summary(engine.simulate(m, mixed))
    assert "late" in r4["not_eluted"] and "early" in r4["low_retention_at_start"]
    assert "Not eluted" in r4["text"] and "Weakly retained" in r4["text"]
    r5 = md.resolution_summary(engine.simulate(m, [engine.Analyte("A", 4.0, 25.0)]))
    assert r5["critical_pair"] is None and r5["n_pairs"] == 0 and "Fewer than two" in r5["text"]


# =========================================================================== #
# Regression tests for the independent review (one block per finding)
# =========================================================================== #
def _uhplc_method(**kw):
    """Short 2.1 mm column, 0.5 mL/min: t0 = 0.225 min, so 0.01 min of t_R noise is 4.4 % of t0 (the reviewer's case)."""
    base = dict(column=_col(length_mm=50.0, id_mm=2.1, dp_um=1.7, pore_A=100.0), flow_mL_min=0.5, dwell_mL=0.6,
                sigma_ec_uL=3.0, inj_uL=1.0)
    base.update(kw)
    return _method(**base)


# ---- finding 1: fit_lss must not crash on noisy void / weakly retained analytes --------------------------- #
def test_fit_noisy_void_and_weakly_retained_analytes_do_not_crash():
    """Noise can put the MEAN t_R of an unretained analyte at or below t0 while one observation still exceeds
    t0 (1 + void_tol).  The analyte was then not classed 'void', but k0 = mean/t0 - 1 <= 0 and log10(k0) raised
    ValueError('math domain error')."""
    m = _uhplc_method()
    t0 = m.t0_min
    assert abs(t0 - 0.2251) < 1e-3
    # (a) minimal deterministic repro: mean t_R below t0, one observation above t0 (1 + void_tol)
    f = md.fit_lss(np.array([[1.04 * t0], [0.90 * t0]]), [5.0, 15.0], m, 5, 95)
    assert f["status"] == ["degenerate"] and f["unretained"] == [True] and f["k0_known"] == [True]
    assert np.isfinite(f["log_kw"][0]) and abs(f["log_k0"][0] - math.log10(1e-4)) < 1e-12      # k0 floored, finite
    assert any("unretained" in r for r in f["reasons"][0])
    # (b) the reviewer's scenario: flagged uracil-like marker + two real analytes, 4.4 % t_R noise, many draws
    void = engine.Analyte("uracil", -4.0, 10.0, mw=112.0, kind="small", meta={"void_marker": True})
    an = [void, engine.Analyte("x", 3.0, 20.0, mw=2000.0), engine.Analyte("y", 3.5, 25.0, mw=2000.0)]
    sc = md.scouting_runs(m, an, (5, 15), 5, 95)
    clean = np.array(sc["observed"])
    n_pattern = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for seed in range(120):
            noisy = clean + np.random.default_rng(seed).normal(0.0, 0.01, clean.shape)
            v = noisy[:, 0]
            n_pattern += int(v.mean() <= t0 and v.max() > t0 * 1.03)                # exactly the formerly crashing draws
            for kw in (dict(analytes=an), dict(), dict(analytes=an, sigma_tR_min=0.01)):
                f = md.fit_lss(noisy, [5.0, 15.0], m, 5, 95, **kw)                  # must not raise
                assert f["status"][0] == "degenerate" and f["k0_known"][0] and np.isfinite(f["log_kw"][0])
                for i in (1, 2):
                    assert f["status"][i] != "degenerate" or not np.isfinite(f["log_kw"][i]) or f["k0_known"][i]
    assert n_pattern >= 10, n_pattern                                               # the loop really exercised the failing pattern
    # (c) noise-aware decision: an analyte with k0 = 0.2 (t_R = 1.2 t0, before the gradient arrives) is a k0-only
    #     'initial' analyte for exact times, but cannot be told from an unretained one when sigma_tR is large
    weak = engine.Analyte("weak", math.log10(0.2) + 20.0 * float(m.phi_from_pct(5.0)), 20.0, mw=2000.0)
    obs2 = np.array(md.scouting_runs(m, [weak, an[1]], (5, 15), 5, 95)["observed"])
    assert abs(obs2[0, 0] / t0 - 1.2) < 1e-6
    plain = md.fit_lss(obs2, [5.0, 15.0], m, 5, 95)
    assert plain["status"][0] == "degenerate" and not plain["unretained"][0] and abs(plain["log_k0"][0] - math.log10(0.2)) < 1e-9
    blurred = md.fit_lss(obs2, [5.0, 15.0], m, 5, 95, sigma_tR_min=0.2 * t0)
    assert blurred["unretained"][0] and blurred["k0_known"][0]


def test_fit_noisy_fuzz_with_void_like_analytes_never_raises():
    """Random HPLC/UHPLC columns, dwell volumes and %B ranges; analytes from void-like to well retained; t_R noise
    of 0 - 50 s fraction of a minute; optional sigma_tR_min; random drop-outs.  Nothing may raise or warn, and only
    interior solutions may be reported as numbers."""
    rng = np.random.default_rng(2025)
    cols = [_col(length_mm=150.0, id_mm=4.6, dp_um=5.0), _col(length_mm=50.0, id_mm=2.1, dp_um=1.7),
            _col(length_mm=100.0, id_mm=2.1, dp_um=1.7)]
    n_fit = n_void = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for trial in range(21):
            m = _method(column=cols[trial % 3], flow_mL_min=float(rng.choice([0.3, 0.5, 1.0])),
                        dwell_mL=float(rng.choice([0.0, 0.2, 0.6])))
            b0, b1 = float(rng.choice([0.0, 5.0, 10.0])), float(rng.choice([60.0, 95.0]))
            tgs = sorted(rng.choice([3.0, 5.0, 10.0, 20.0, 45.0], size=int(rng.choice([2, 3])), replace=False).tolist())
            S = rng.uniform(5.0, 60.0, 6)
            lk0 = rng.uniform(-3.0, 2.5, 6)                                         # log10 k0: unretained ... well retained
            lk0[1] = rng.uniform(-3.0, -1.5)                                        # one unflagged, essentially unretained analyte
            an = [engine.Analyte(f"a{i}", float(lk0[i] + S[i] * b0 / 100.0), float(S[i]), mw=1500.0) for i in range(6)]
            an[0] = engine.Analyte("void", -4.0, 10.0, mw=112.0, kind="small", meta={"void_marker": True})
            clean = np.array(md.scouting_runs(m, an, tgs, b0, b1)["observed"])
            sigma = float(rng.choice([0.0, 0.01, 0.05, 0.05]))
            noisy = clean + rng.normal(0.0, sigma, clean.shape)
            noisy = np.where(rng.random(noisy.shape) < 0.08, np.nan, noisy)
            kw = dict(analytes=an, sigma_tR_min=sigma or None) if trial % 2 else {}
            f = md.fit_lss(noisy, tgs, m, b0, b1, **kw)
            n_fit += 1
            for i in range(6):
                st = f["status"][i]
                if st in ("ok", "extrapolated"):
                    assert np.isfinite(f["log_kw"][i]) and md._S_BOUNDS[0] < f["S"][i] < md._S_BOUNDS[1]
                elif np.isfinite(f["log_kw"][i]):
                    assert f["k0_known"][i], (trial, i, f["reasons"][i])            # finite degenerate numbers only with k0 known
            n_void += int(f["unretained"][0])
            for a in md.predict_from_fit(f, m):
                assert np.isfinite(a.log_kw) and np.isfinite(a.S)
    assert n_fit == 21 and n_void >= 5


# ---- finding 4: no solver-bound parameters ------------------------------------------------------------------ #
def test_fit_never_publishes_solver_bound_parameters_and_predict_skips_them():
    m = _method()
    an = [engine.Analyte("good", 4.0, 20.0, mw=2000.0), engine.Analyte("bad", 5.0, 30.0, mw=2000.0)]
    obs = np.array(md.scouting_runs(m, an, (10, 30), 5, 95)["observed"])
    obs[:, 1] = obs[::-1, 1]                              # t_R DEcreases with gradient time (e.g. sample / column mix-up)
    assert obs[0, 1] > obs[1, 1]
    f = md.fit_lss(obs, [10.0, 30.0], m, 5, 95, analytes=an)
    assert f["status"] == ["ok", "degenerate"]
    assert abs(f["log_kw"][0] - 4.0) < 1e-6 and abs(f["S"][0] - 20.0) < 1e-6                # the good neighbour is unaffected
    assert np.isnan(f["log_kw"][1]) and np.isnan(f["S"][1]) and f["k0_known"] == [False, False]
    solver = f["per_analyte"][1]["solver_estimate"]
    assert solver is not None and solver["S"] <= md._S_BOUNDS[0] * 1.01                     # artefact kept for diagnosis only
    assert "not separately identifiable" in f["reasons"][1][0] and any(w.startswith("bad:") for w in f["warnings"])
    # predict_from_fit: the artefact is neither returned by default nor with include_degenerate=False
    assert [a.name for a in md.predict_from_fit(f, m)] == ["good"]
    assert [a.name for a in md.predict_from_fit(f, m, include_degenerate=False)] == ["good"]
    kept = md.predict_from_fit(f, m, keep_all=True)                                          # flagged placeholder on request
    assert [a.name for a in kept] == ["good", "bad"] and (kept[1].log_kw, kept[1].S) == (12.0, 20.0)
    assert kept[1].meta["lss_fit"]["status"] == "degenerate"
    assert np.isnan(md.predict_tR(f, m)[1]) and np.isfinite(md.predict_tR(f, m)[0])
    sim = engine.simulate(m, md.predict_from_fit(f, m))                                      # no nonsense peak at S = 0.05
    assert len(sim.analytes) == 1 and sim.analytes[0].S == f["S"][0]
    json.dumps(_jsonable(f))
    # known-k0 degenerate cases (unretained / eluted before the gradient arrived) are still kept by default
    void = engine.Analyte("void", -4.0, 10.0, mw=100.0, kind="small", meta={"void_marker": True})
    fv = md.fit_lss(md.scouting_runs(m, [void, an[0]], (10, 30), 5, 95), None, m)
    assert fv["status"][0] == "degenerate" and fv["k0_known"][0]
    assert len(md.predict_from_fit(fv, m)) == 2 and len(md.predict_from_fit(fv, m, include_degenerate=False)) == 1


def test_fit_garbage_times_only_yield_interior_numbers_or_nan():
    """Random (mostly LSS-inconsistent) t_R matrices: a fit is either an interior solution or NaN - never a number that
    is just the solver's bound - and predict_from_fit never hands such a number to the engine."""
    m = _method()
    rng = np.random.default_rng(11)
    lo_s, hi_s = md._S_BOUNDS
    lo_a, hi_a = md._A_BOUNDS
    n_nan = n_num = 0
    for trial in range(30):
        n_runs = int(rng.choice([2, 3, 4]))
        tgs = sorted(rng.choice([3.0, 6.0, 10.0, 20.0, 40.0, 80.0], size=n_runs, replace=False).tolist())
        mat = rng.uniform(1.0, 90.0, (n_runs, 6))
        mat = np.where(rng.random(mat.shape) < 0.05, np.nan, mat)
        f = md.fit_lss(mat, tgs, m, 5, 95)
        for i in range(6):
            st = f["status"][i]
            if st in ("ok", "extrapolated"):
                assert lo_s * 1.001 < f["S"][i] < hi_s * 0.999 and lo_a + 1e-3 < f["log_k0"][i] < hi_a - 1e-3, (trial, i)
                n_num += 1
            elif np.isfinite(f["log_kw"][i]):
                assert f["k0_known"][i]
            else:
                assert np.isnan(f["S"][i])
                n_nan += 1
        for a in md.predict_from_fit(f, m):                # (inconsistent data may still give an interior, flagged fit)
            assert np.isfinite(a.log_kw) and np.isfinite(a.S) and lo_s * 1.001 < a.S < hi_s * 0.999
    assert n_nan > 20 and n_num > 10


# ---- finding 2: complete elution in the optimiser ----------------------------------------------------------- #
def test_metrics_count_cut_off_peaks_and_margin_is_adjustable():
    m = _method(gradient=engine.Gradient.linear(5, 65, 30))
    an = [engine.Analyte("A", 3.0, 20.0, mw=2000.0), engine.Analyte("B", 4.0, 25.0, mw=2000.0)]
    sim = engine.simulate(m, an)
    j = int(np.argmax(sim.t_R))
    cut = m.replace(run_time_min=float(sim.t_R[j] + 1.0 * sim.sigma_t[j]))      # run ends 1 sigma after the apex of B
    s_cut = engine.simulate(cut, an)
    assert s_cut.eluted.all() and not _whole_peaks_eluted(s_cut)                  # the engine flag alone says 'fine'
    mm = md.method_metrics(static_builder(an), cut)
    assert mm["n_eluted"] == 1 and mm["n_cut_off"] == 1 and mm["n_total"] == 2 and mm["n_pairs"] == 0
    assert math.isnan(mm["min_rs"]) and mm["last_tR"] == float(s_cut.t_R[1 - j])
    m0 = md.method_metrics(static_builder(an), cut, elution_margin_sigma=0.0)     # 0 = engine criterion
    assert m0["n_eluted"] == 2 and m0["n_cut_off"] == 0 and abs(m0["min_rs"] - s_cut.min_rs) < 1e-12
    ok = cut.replace(run_time_min=float(sim.t_R[j] + 4.0 * sim.sigma_t[j]))
    assert md.method_metrics(static_builder(an), ok)["n_eluted"] == 2
    # a peak that ends in the isocratic final hold is reported as such
    held = md.method_metrics(static_builder([engine.Analyte("late", 1.0 + 25 * 0.55, 25.0)]),
                             _method(gradient=engine.Gradient.linear(5, 40, 20, final_hold=40.0)))
    assert held["n_in_final_hold"] == 1 and abs(held["max_pct_b_e"] - 40.0) < 1e-6 and held["final_pct_b"] == 40.0
    with_ramp = md.method_metrics(static_builder(an), m)
    assert with_ramp["n_in_final_hold"] == 0 and with_ramp["max_pct_b_e"] < with_ramp["final_pct_b"]


def test_optimize_returns_completely_eluted_methods_with_margin():
    """With b_end fixed too low to bracket the last peak and only t_gradient free, the shortest run drives the last peak to
    the end of the run.  The engine's centre-in-run flag accepted a margin of 0.05 sigma here (about half of the peak
    cut off); the default now demands t_R + 4 sigma <= run time."""
    b = hard_builder()
    m = _method(gradient=engine.Gradient.linear(5, 42, 20))
    kw = dict(target_rs=1.0, max_run_time=60.0, free=("t_gradient",), bounds={"t_gradient": (3.0, 60.0)})
    res = md.optimize_gradient(b, m, **kw)
    bm = res["best_method"]
    sim = engine.simulate(bm, b(bm))
    margin = float(np.min((sim.run_time - sim.t_R) / sim.sigma_t))
    assert res["feasible"] and res["reached_target"] and margin >= md.ELUTION_MARGIN_SIGMA - 1e-9, margin
    assert _whole_peaks_eluted(sim) and res["best_metrics"]["n_cut_off"] == 0
    assert res["limits"]["elution_margin_sigma"] == 4.0 and "completely eluted" in res["objective"]
    # the peak is still in the isocratic final hold (b_end could not be changed): said, not hidden
    assert res["best_metrics"]["n_in_final_hold"] >= 1
    assert any("final hold" in w for w in res["warnings"]) and "final hold" in res["landscape_hint"]
    assert "All-eluted test" in res["landscape_hint"]
    # the old criterion (0 sigma) is still selectable and reproduces the defect: last peak at the very end of the run
    old = md.optimize_gradient(b, m, elution_margin_sigma=0.0, **kw)
    s_old = engine.simulate(old["best_method"], b(old["best_method"]))
    old_margin = float(np.min((s_old.run_time - s_old.t_R) / s_old.sigma_t))
    assert old["feasible"] and 0.0 <= old_margin < 1.0 and old["best_method"].effective_run_time < bm.effective_run_time
    with np.errstate(all="raise"):                                                  # argument validation
        for bad in (dict(elution_margin_sigma=-1.0), dict(min_final_margin_pct=-1.0)):
            try:
                md.optimize_gradient(b, m, **kw, **bad)
            except ValueError:
                continue
            raise AssertionError(f"expected ValueError for {bad}")


def test_optimize_prefers_a_ramp_that_brackets_every_analyte_and_final_margin_option():
    b = hard_builder()
    m = _method(gradient=engine.Gradient.linear(5, 95, 8))
    res = md.optimize_gradient(b, m, target_rs=1.5, max_run_time=40.0)
    bm = res["best_method"]
    assert res["feasible"] and res["best_metrics"]["n_in_final_hold"] == 0              # b_end is free: bracket every peak
    sim = engine.simulate(bm, b(bm))
    assert _whole_peaks_eluted(sim) and float(np.max(sim.pct_b_e)) <= md.parse_linear_gradient(bm.gradient).b_end + 1e-6
    assert not any("final hold" in w for w in res["warnings"])
    # optional hard requirement: the last analyte must elute at least 5 %B below the final %B
    res5 = md.optimize_gradient(b, m, target_rs=1.5, max_run_time=40.0, min_final_margin_pct=5.0)
    bm5 = res5["best_method"]
    sim5 = engine.simulate(bm5, b(bm5))
    assert res5["feasible"] and md.parse_linear_gradient(bm5.gradient).b_end - float(np.max(sim5.pct_b_e)) >= 5.0 - 1e-6
    assert res5["limits"]["min_final_margin_pct"] == 5.0
    assert res5["best_metrics"]["final_pct_b"] - res5["best_metrics"]["max_pct_b_e"] >= 5.0 - 1e-6
    # b_end fixed too low for that margin -> flagged infeasible, said so
    low = _method(gradient=engine.Gradient.linear(5, 42, 20))
    res_low = md.optimize_gradient(b, low, target_rs=1.0, max_run_time=60.0, free=("t_gradient",),
                                   bounds={"t_gradient": (3.0, 60.0)}, min_final_margin_pct=5.0)
    assert not res_low["feasible"] and "No candidate met all constraints" in res_low["landscape_hint"]


# ---- finding 3: sweep feasibility -------------------------------------------------------------------------- #
def test_sweep_blanks_infeasible_points_and_best_is_feasible():
    m = _method()
    b = hard_builder()
    bx, ty = [18, 22, 26, 30, 35, 45, 65], [10, 20, 40]
    r = md.sweep_2d(b, m, {"name": "b_end", "values": bx}, {"name": "t_gradient", "values": ty}, "min_rs",
                    also=("run_time",))
    Z = np.array(r["Z"])
    NE = np.array(r["extra"]["n_eluted"])                                           # n_eluted is always reported
    assert r["n_total"] == 12 and NE.shape == Z.shape == (3, 7)
    all_el = NE == 12
    assert (~all_el).sum() > 5 and all_el.sum() > 5                                  # the grid really has both kinds of points
    assert np.array_equal(np.isfinite(Z), all_el)                                    # Rs only where everything eluted
    assert np.array_equal(np.array(r["feasible"]), all_el) and np.array_equal(np.array(r["all_eluted"]), all_el)
    assert r["n_infeasible"] == int((~all_el).sum()) and r["require_all_eluted"] and r["warnings"]
    assert "not completely eluted" in r["labels"]["z_note"]
    for iy, ix in ((0, 0), (2, 3), (1, 5), (2, 6)):                                  # independent re-simulation
        mm = m.replace(gradient=engine.Gradient.linear(5, bx[ix], ty[iy]))
        sim = engine.simulate(mm, b(mm))
        assert NE[iy, ix] == int(np.sum(sim.t_R + 4.0 * sim.sigma_t <= sim.run_time))
        if all_el[iy, ix]:
            assert abs(Z[iy, ix] - sim.min_rs) < 1e-12
    best = r["best"]
    assert best["n_eluted"] == 12 and best["n_total"] == 12 and all_el[best["iy"], best["ix"]]
    assert best["z"] == float(np.nanmax(Z)) and bx[best["ix"]] >= 30
    # the legacy mode shows the defect: 'best' sits where most analytes are still on the column
    old = md.sweep_2d(b, m, {"name": "b_end", "values": bx}, {"name": "t_gradient", "values": ty}, "min_rs",
                      also=("n_eluted",), require_all_eluted=False)
    assert old["best"]["n_eluted"] < 12 and old["best"]["z"] > best["z"] and old["n_infeasible"] == r["n_infeasible"]
    assert np.isfinite(np.array(old["Z"])).all() and not old["warnings"] and "z_note" not in old["labels"]
    # sample-independent metrics are not blanked, but 'best' is still restricted to feasible points
    rt = md.sweep_2d(b, m, {"name": "b_end", "values": bx}, {"name": "t_gradient", "values": ty}, "run_time")
    assert np.isfinite(np.array(rt["Z"])).all() and rt["best"]["n_eluted"] == 12
    assert rt["best"]["y"] == 10 and rt["best"]["x"] >= 30 and rt["best"]["z"] == float(np.min(rt["Z"]))
    # the diagnostic metric itself is never blanked and has its own best
    ne = md.sweep_2d(b, m, {"name": "b_end", "values": bx}, {"name": "t_gradient", "values": ty}, "n_eluted")
    assert np.array_equal(np.array(ne["Z"]), NE) and ne["best"]["z"] == 12
    # no feasible point at all -> no best, and the warning says what to do
    none = md.sweep_2d(b, m, {"name": "b_end", "values": [18, 22]}, {"name": "t_gradient", "values": [10, 20]}, "min_rs")
    assert none["best"] is None and np.isnan(np.array(none["Z"])).all() and any("No grid point" in w for w in none["warnings"])
    json.dumps(_jsonable(r))


def test_sweep_treats_a_cut_off_peak_as_infeasible_and_margin_is_adjustable():
    m = _method(gradient=engine.Gradient.linear(5, 65, 30))
    an = [engine.Analyte("A", 3.0, 20.0, mw=2000.0), engine.Analyte("B", 4.0, 25.0, mw=2000.0)]
    sim = engine.simulate(m, an)
    j = int(np.argmax(sim.t_R))
    grid = ({"name": "temp_C", "values": [30.0]}, {"name": "inj_uL", "values": [10.0]})
    cut = m.replace(run_time_min=float(sim.t_R[j] + 1.0 * sim.sigma_t[j]))            # apex inside the run, ~16 % of B lost
    assert engine.simulate(cut, an).eluted.all()
    r = md.sweep_2d(static_builder(an), cut, *grid, "min_rs")
    assert np.isnan(np.array(r["Z"])).all() and r["feasible"] == [[False]] and r["best"] is None
    assert r["extra"]["n_eluted"] == [[1.0]] and r["n_infeasible"] == 1 and any("cut" in w for w in r["warnings"])
    r0 = md.sweep_2d(static_builder(an), cut, *grid, "min_rs", elution_margin_sigma=0.0)          # engine criterion
    assert r0["feasible"] == [[True]] and abs(r0["Z"][0][0] - engine.simulate(cut, an).min_rs) < 1e-12
    assert r0["best"]["n_eluted"] == 2 and r0["elution_margin_sigma"] == 0.0
    ok = cut.replace(run_time_min=float(sim.t_R[j] + 6.0 * sim.sigma_t[j]))
    rk = md.sweep_2d(static_builder(an), ok, *grid, "min_rs")
    assert rk["feasible"] == [[True]] and np.isfinite(rk["Z"][0][0])
    try:
        md.sweep_2d(static_builder(an), ok, *grid, "min_rs", elution_margin_sigma=-1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("negative margin accepted")


# ---- finding 5: categorical sweep axes can be plotted ------------------------------------------------------- #
def test_sweep_categorical_axis_has_numeric_positions_for_plotting():
    m = _method()
    b = hard_builder()
    r = md.sweep_2d(b, m, {"name": "t_gradient", "values": [10.0, 20.0, 40.0]},
                    {"name": "organic", "values": ["ACN", "MeOH"]}, "min_rs")
    assert r["Y"] == ["ACN", "MeOH"] and r["X"] == [10.0, 20.0, 40.0]                  # raw values unchanged (API)
    assert r["Y_index"] == [0.0, 1.0] and r["Y_labels"] == ["ACN", "MeOH"] and r["y_categorical"] is True
    assert r["X_index"] == [10.0, 20.0, 40.0] and r["x_categorical"] is False and r["X_labels"] == ["10", "20", "40"]
    assert all(isinstance(v, float) for v in r["Y_index"] + r["X_index"])               # plain floats, JSON- and plot-ready
    assert r["base"] == {"x": 30.0, "y": "ACN"} and r["base_index"] == {"x": 30.0, "y": 0.0}
    h = md.heatmap_axes(r)
    assert h["X"] == [10.0, 20.0, 40.0] and h["Y"] == [0.0, 1.0] and h["xaxis"] == {} and h["marker"] == (30.0, 0.0)
    assert h["yaxis"] == {"tickmode": "array", "tickvals": [0.0, 1.0], "ticktext": ["ACN", "MeOH"]}
    json.dumps(_jsonable(r)), json.dumps(_jsonable(h))
    # categorical axis on x, numeric on y; a method whose organic is not on the grid has no marker
    r2 = md.sweep_2d(b, m.replace(organic="IPA"), {"name": "organic", "values": ["ACN", "MeOH"]},
                     {"name": "temp_C", "values": [25.0, 40.0]}, "pressure_max")
    h2 = md.heatmap_axes(r2)
    assert r2["x_categorical"] and not r2["y_categorical"] and h2["X"] == [0.0, 1.0] and h2["Y"] == [25.0, 40.0]
    assert h2["xaxis"]["ticktext"] == ["ACN", "MeOH"] and h2["yaxis"] == {} and h2["marker"] is None
    # numeric-only sweeps are unaffected
    r3 = md.sweep_2d(b, m, {"name": "t_gradient", "values": [10, 20]}, {"name": "temp_C", "values": [30, 50]}, "min_rs")
    h3 = md.heatmap_axes(r3)
    assert h3["xaxis"] == {} and h3["yaxis"] == {} and h3["X"] == [10.0, 20.0] and h3["marker"] == (30.0, 30.0)
    # the documented recipe works with the app's own heat-map builder (skipped when viz is unavailable)
    try:
        from rplc import viz
    except Exception:                                                                  # pragma: no cover
        return
    fig = viz.fig_heatmap(h["X"], h["Y"], r["Z"], x_label=r["labels"]["x"], y_label=r["labels"]["y"],
                          z_label=r["labels"]["z"], marker=h["marker"])
    fig.update_layout(xaxis=h["xaxis"], yaxis=h["yaxis"])
    assert list(fig.layout.yaxis.ticktext) == ["ACN", "MeOH"]


# ---- finding 6: honest action text -------------------------------------------------------------------------- #
_SEG_RE = re.compile(r"A half-slope segment across the critical pair (raises|lowers|leaves unchanged) its Rs from "
                     r"([0-9.]+) to ([0-9.]+)")
_REVERSE_NOTE = "(note: the critical pair reverses its elution order in that case)"


def _swap_mix():
    """D and B (different S) are the critical pair; a shallower segment makes them cross and Rs falls."""
    return [engine.Analyte("A", 6.0, 16.0, mw=2000.0), engine.Analyte("B", 5.82, 12.0, mw=2000.0),
            engine.Analyte("C", 3.5, 14.0, mw=2000.0), engine.Analyte("D", 8.5, 18.0, mw=2000.0)]


def test_resolution_text_does_not_claim_a_rise_when_rs_falls_or_order_reverses():
    m = _method(gradient=engine.Gradient.linear(5, 65, 30))
    r = md.resolution_summary(engine.simulate(m, _swap_mix()))
    crit = r["critical_pair"]
    seg = next(w for w in r["what_if"] if w["kind"] == "segment")
    assert seg["order_swapped"] and seg["critical_pair_rs"] < crit["rs"] - 0.1          # the fixture really lowers Rs
    mt = _SEG_RE.search(r["text"])
    assert mt and mt.group(1) == "lowers" and "raises its Rs" not in r["text"]
    assert abs(float(mt.group(2)) - crit["rs"]) < 0.006 and abs(float(mt.group(3)) - seg["critical_pair_rs"]) < 0.006
    assert "reverses its elution order there" in r["text"] and "not a safe lever" in r["text"]
    # every quoted what-if that swaps the critical pair says so (here the gradient-time lever)
    q = re.search(r"in the model '([^']+)' gives min Rs", r["text"])
    assert q is not None
    rec = next(w for w in r["what_if"] if w["action"] == q.group(1))
    assert rec["order_swapped"] and _REVERSE_NOTE in r["text"][q.end():].split(". ")[0] + ")."


def test_resolution_text_verbs_follow_the_numbers_for_random_mixtures():
    m = _method(gradient=engine.Gradient.linear(5, 65, 30))
    rng = np.random.default_rng(4)
    seen = {"raises": 0, "lowers": 0}
    for _ in range(120):                                  # peptide-like mixtures with crowded elution windows
        S, phi = rng.uniform(12.0, 32.0, 5), rng.uniform(0.15, 0.42, 5)
        an = [engine.Analyte(f"p{i}", float(S[i] * phi[i] + 0.45), float(S[i]), mw=2000.0) for i in range(5)]
        r = md.resolution_summary(engine.simulate(m, an))
        mt = _SEG_RE.search(r["text"])
        if mt is None:
            continue
        verb, old, new = mt.group(1), float(mt.group(2)), float(mt.group(3))
        crit, seg = r["critical_pair"], next(w for w in r["what_if"] if w["kind"] == "segment")
        assert abs(old - crit["rs"]) < 0.006 and abs(new - seg["critical_pair_rs"]) < 0.006
        if seg["critical_pair_rs"] > crit["rs"] + 5e-3:
            assert verb == "raises"
        elif seg["critical_pair_rs"] < crit["rs"] - 5e-3:
            assert verb == "lowers"
        else:
            assert verb == "leaves unchanged"
        seen[verb] = seen.get(verb, 0) + 1
        assert ("reverses its elution order there" in r["text"]) == bool(seg["order_swapped"])
        q = re.search(r"in the model '([^']+)' gives min Rs", r["text"])
        if q is not None:                                                              # quoted lever carries its own swap note
            rec = next(w for w in r["what_if"] if w["action"] == q.group(1))
            assert (_REVERSE_NOTE in r["text"][q.end():].split(". ")[0] + ")." ) == bool(rec["order_swapped"])
    assert seen["raises"] >= 5 and seen["lowers"] >= 2, seen                          # both directions really occur


# ---- finding 7: statements about peptides / proteins and column length -------------------------------------- #
def test_steepness_statements_match_engine_numbers():
    wrong = ("usually sit well below", "unavoidable", "on short columns", "typical for peptides and proteins")
    texts = [md.__doc__, md.snyder_steepness.__doc__] + list(md._BAND_TEXT.values()) + [md.snyder_steepness(
        _method(), [engine.Analyte("x", 9.0, 25.0)])["rule"]]
    for w in wrong:
        assert not any(w in t for t in texts), w
    assert "long or large-volume" in md._BAND_TEXT["moderately steep"]
    # k_e = t_G / (2.303 S dphi t0) GROWS as the column gets shorter (t0 falls): the engine numbers quoted in the module
    # docstring for a 5-65 %B ramp (dphi = 0.6), k0 >> 1
    cols = {"250x4.6": (engine.Column(250, 4.6, 5, 300, 0.65, 800), 1.0),
            "150x4.6": (engine.Column(150, 4.6, 5, 100, 0.65, 800), 1.0),
            "100x2.1": (engine.Column(100, 2.1, 1.7, 100, 0.65, 700), 0.4)}
    quoted = {("250x4.6", 12, 30): 0.7, ("250x4.6", 12, 60): 1.3, ("150x4.6", 12, 30): 1.1, ("150x4.6", 12, 60): 2.2,
              ("100x2.1", 12, 30): 3.2, ("100x2.1", 12, 60): 6.4, ("250x4.6", 40, 30): 0.2, ("250x4.6", 40, 60): 0.4,
              ("100x2.1", 40, 30): 1.0}
    got = {}
    for (name, S, tG), val in quoted.items():
        col, flow = cols[name]
        m = engine.Method(column=col, gradient=engine.Gradient.linear(5, 65, tG), flow_mL_min=flow, dwell_mL=0.2)
        a = engine.Analyte("x", S * 0.33 + 1.0, S, mw=2000.0)                           # elutes inside the ramp, k0 >> 1
        sim = engine.simulate(m, [a])
        assert abs(sim.k_e[0] - val) <= 0.05, (name, S, tG, sim.k_e[0], val)
        got[(name, S, tG)] = float(sim.k_e[0])
    for S in (12, 40):                                                                  # shorter column -> larger k_e
        assert got[("250x4.6", S, 30)] < got[("150x4.6", S, 30)] if S == 12 else True
        assert got[("250x4.6", S, 30)] < got[("100x2.1", S, 30)]
    assert got[("250x4.6", 40, 30)] < 0.5 < got[("250x4.6", 12, 30)]                   # proteins (large S) steeper than peptides


def test_library_scenarios_from_the_review_are_fixed():
    """The reviewer's failing scenarios replayed with the app's own libraries (skipped if they cannot be imported)."""
    try:
        from rplc import compounds, peptides, phases, smallmol
        cond = phases.Conditions()
        lib_pep = list(peptides.LIBRARY_PEPTIDES)
        lib_prot = list(peptides.LIBRARY_PROTEINS)
        lib_sm = list(smallmol.LIBRARY_SMALL)
        uhplc50 = phases.make_method("C18_2.1x50_1.7um_UHPLC", "UHPLC")
        uhplc100 = phases.make_method("C18_2.1x100_1.7um_UHPLC", "UHPLC")
        hplc150 = phases.make_method("C18_4.6x150_5um_100A", "HPLC")
        hplc250 = phases.make_method("C18_4.6x250_5um_100A", "HPLC")
    except Exception:                                                                    # pragma: no cover
        return
    # (1) noisy fits on a 2.1 x 50 mm column used to raise ValueError in 20-40 % of the draws
    sm = [smallmol.library_compound(n) for n in lib_sm[:6]]
    ans = compounds.make_builder(sm, cond)(uhplc50)
    sc = md.scouting_runs(uhplc50, ans, (5, 15, 45), 5, 95)
    clean = np.array(sc["observed"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for sig, n_draws in ((0.01, 20), (0.05, 10)):                  # crash rate was 20 % / 39 % per draw: >= 99.9 % detection
            for seed in range(n_draws):
                noisy = clean + np.random.default_rng(seed).normal(0.0, sig, clean.shape)
                md.fit_lss(noisy, [5.0, 15.0, 45.0], uhplc50, 5, 95, analytes=ans)
    # (2) optimiser: the last peak used to sit at the end of the run (0 - 5 sigma margin) in 4 of 8 scenarios
    for sl, base in ((slice(0, 10), uhplc100), (slice(0, 10), hplc150), (slice(5, 15), hplc150), (slice(8, 20), uhplc100)):
        b = compounds.make_builder([peptides.library_compound(n) for n in lib_pep[sl]], cond)
        res = md.optimize_gradient(b, base, target_rs=1.5, max_run_time=40.0)
        bm = res["best_method"]
        sim = engine.simulate(bm, b(bm))
        assert res["feasible"] and _whole_peaks_eluted(sim), (sl, float(np.min((sim.run_time - sim.t_R) / sim.sigma_t)))
    # (3) the map of minimum Rs no longer rewards methods that leave peaks on the column
    b10 = compounds.make_builder([peptides.library_compound(n) for n in lib_pep[:10]], cond)
    m30 = phases.make_method("C18_4.6x150_5um_100A", "HPLC", gradient=engine.Gradient.linear(5, 65, 30))
    r = md.sweep_2d(b10, m30, {"name": "b_end", "values": [15, 20, 25, 30, 40, 65]},
                    {"name": "t_gradient", "values": [10, 20, 40]}, "min_rs")
    NE = np.array(r["extra"]["n_eluted"])
    assert r["best"]["n_eluted"] == r["best"]["n_total"] == 10 and np.array_equal(np.isfinite(np.array(r["Z"])), NE == 10)
    # (4) text of the advice
    mt = _SEG_RE.search(md.resolution_summary(engine.simulate(m30, b10(m30)))["text"])
    assert mt is not None and "raises its Rs to" not in md.resolution_summary(engine.simulate(m30, b10(m30)))["text"]
    # (5) k_e of library peptides / proteins in a 5-65 %B ramp (the evidence behind the rewritten statements)
    pept = compounds.make_builder([peptides.library_compound(n) for n in lib_pep], cond)
    prot = compounds.make_builder([peptides.library_compound(n) for n in lib_prot], cond)

    def median_ke(col_method, builder, tG):
        mm = col_method.replace(gradient=engine.Gradient.linear(5, 65, tG), run_time_min=None)
        return float(np.nanmedian(md.snyder_steepness(mm, builder(mm))["k_e_exact"]))

    ke_long = median_ke(hplc250, pept, 60.0)
    ke_short = median_ke(uhplc100, pept, 60.0)
    assert 0.9 < ke_long < 2.0 and ke_short > 3.5 and ke_short > 2.0 * ke_long          # peptides: in/above the 1-5 window
    assert median_ke(hplc250, prot, 30.0) < 0.5                                          # proteins on a 4.6 mm column: k_e < 1


# --------------------------------------------------------------------------- #
# misc contract points
# --------------------------------------------------------------------------- #
def test_labels_and_public_names():
    for n in ("t_gradient", "temp_C", "b_start", "b_end", "flow", "organic", "dwell", "gradient_cv"):
        assert md.parameter_label(n)
    for name in ("scouting_runs", "fit_lss", "predict_from_fit", "sweep_2d", "optimize_gradient", "focused_gradient",
                 "scale_up", "gradient_slope_in_column_volumes", "resolution_summary"):
        assert callable(getattr(md, name))
    # module does not import the verification-only libraries or anything outside engine
    src = (Path(__file__).resolve().parents[1] / "rplc" / "method_dev.py").read_text()
    for banned in ("import pyteomics", "import Bio", "import rdkit", "from rdkit", "from Bio", "requests", "urllib", "socket"):
        assert banned not in src, banned
    assert "from . import engine" in src


if __name__ == "__main__":
    t_all = time.perf_counter()
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            t = time.perf_counter()
            try:
                fn()
                print(f"PASS {name} ({time.perf_counter() - t:.2f}s)")
            except Exception as exc:                                      # noqa: BLE001
                failures += 1
                print(f"FAIL {name}: {exc!r}")
    print(f"total {time.perf_counter() - t_all:.1f}s, failures: {failures}")
    sys.exit(1 if failures else 0)
