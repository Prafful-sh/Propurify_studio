"""
Tests for rplc.viz: Plotly figures, SVG schematics and the self-contained "inside the column" studio.

Run:  python tests/test_viz.py     or     python -m pytest tests/test_viz.py -q

Simulations are built by hand with engine.Analyte (no peptides / smallmol / phases needed).
Besides structure and edge cases, the tests check numbers against independent calculations:
  * every elution marker lies on its LSS line, outlet %B at tR equals pct_b_e,
  * variance fractions add to 100 %, isocratic G = 1 and the helper equals engine._plate_height_tilde,
  * studio band paths equal Simulation.band_positions and end exactly at tR,
  * the extra-column sigma shown in the system diagram is converted uL -> s correctly,
  * studio HTML is self-contained (no URL at all), script-safe and < 2 MB; it loads in headless
    Chromium without console errors or network requests (skipped when no browser is installed).
"""

from __future__ import annotations

import glob
import html as _html
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import plotly.graph_objects as go  # noqa: E402

from rplc import engine as E  # noqa: E402
from rplc import physics as ph  # noqa: E402
from rplc import theme, viz  # noqa: E402
from rplc.compounds import PALETTE  # noqa: E402

SVG_NS = "{http://www.w3.org/2000/svg}"


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
def make_sim(*, unelutable=False, tailing=False, single=False, noise=0.0, iso=False, colors=True, void=False, close=False):
    col = E.Column(length_mm=150, id_mm=4.6, dp_um=5, pore_A=100, eps_t=0.65, flow_resistance=800, ligand="C18", name="test C18 4.6x150")
    grad = E.Gradient.isocratic(40, 20) if iso else E.Gradient.linear(5, 65, 30)
    m = E.Method(column=col, gradient=grad, flow_mL_min=1.0, dwell_mL=0.6, inj_uL=10,
                 detector=E.Detector(wavelength_nm=214, tau_s=0.1, noise_mAU=noise, drift_mAU_per_phi=20.0))
    cl = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"] if colors else [None] * 5
    A = [
        E.Analyte("Angiotensin II", 3.7, 9.5, mw=1046, kind="peptide", amount_nmol=1.0, epsilon=15000, color=cl[0]),
        E.Analyte("Bradykinin", 3.4, 9.0, mw=1060, kind="peptide", amount_nmol=1.0, epsilon=12000, color=cl[1]),
        E.Analyte("Neurotensin", 4.2, 10.5, mw=1672, kind="peptide", amount_nmol=1.0, epsilon=20000, color=cl[2]),
        E.Analyte("Insulin", 12.5, 28.0, mw=5808, kind="protein", amount_nmol=0.5, epsilon=60000, color=cl[3]),
        E.Analyte("Caffeine", 1.6, 3.8, mw=194, kind="small", amount_nmol=2.0, epsilon=9000, color=cl[4]),
    ]
    if close:                                                    # many closely eluting peptides (label stress test)
        A = [E.Analyte(f"peptide number {i}", 3.3 + 0.05 * i, 9.0, mw=1000, kind="peptide", amount_nmol=1.0, epsilon=12000) for i in range(10)]
    if single:
        A = A[:1]
    if tailing:
        A[0].tailing_s = 2.0
    if void:
        A.append(E.Analyte("Uracil", -4.0, 3.0, mw=112, kind="small", amount_nmol=1.0, epsilon=8000, meta={"void_marker": True}))
    if unelutable:
        A.append(E.Analyte("Sticky", 14.0, 15.0, mw=3000, kind="peptide", amount_nmol=1.0, epsilon=15000))
    return E.simulate(m, A)


def _trace(fig, name_prefix):
    for tr in fig.data:
        if (tr.name or "").startswith(name_prefix):
            return tr
    raise AssertionError(f"no trace starting with {name_prefix!r}: {[t.name for t in fig.data]}")


def _annotations_text(fig):
    """All annotation text; <br> (caption wrap points) read as spaces so a phrase may span a line break."""
    return " ".join((a.text or "").replace("<br>", " ") for a in fig.layout.annotations)


# --------------------------------------------------------------------------- #
# chromatogram
# --------------------------------------------------------------------------- #
def test_chromatogram_typical():
    sim = make_sim(unelutable=True)
    fig = viz.fig_chromatogram(sim)
    assert isinstance(fig, go.Figure)
    tot = _trace(fig, "Total signal")
    assert len(tot.x) >= 3000 and np.all(np.isfinite(tot.y))
    eluted = [i for i in range(len(sim.analytes)) if sim.eluted[i]]
    markers = [tr for tr in fig.data if tr.mode == "markers" and tr.x is not None and tr.x[0] is not None and tr.yaxis != "y2"]
    assert len(markers) == len(eluted)
    # apex marker carries the numbers asked for in the brief
    tip = markers[0].text[0]
    for key in ("tR =", "%B at elution", "k at elution", "\u03c3 ="):
        assert key in tip, key
    # units on the axes, gradient on a secondary amber axis
    assert "min" in fig.layout.xaxis.title.text and "mAU" in fig.layout.yaxis.title.text
    assert fig.layout.yaxis2.title.font.color == theme.AMBER
    grads = [tr for tr in fig.data if tr.yaxis == "y2"]
    assert len(grads) == 2 and all(tr.line.color == theme.GRADIENT_COLOR for tr in grads)
    # t0 and dwell markers
    assert any("t0 =" in (tr.name or "") for tr in fig.data) and any("t_D =" in (tr.name or "") for tr in fig.data)
    # Rs annotation for the critical pair
    i, j = sim.critical_pair()
    assert "Rs = " in _annotations_text(fig) and sim.analytes[i].name.split()[0] in _annotations_text(fig)
    # theme consistency
    assert fig.layout.paper_bgcolor == theme.BG_SURFACE and fig.layout.font.family == theme.FONT_FAMILY
    # serialisable
    json.loads(fig.to_json())


def test_chromatogram_apex_markers_match_retention_times():
    for tailing in (False, True):
        sim = make_sim(tailing=tailing)
        fig = viz.fig_chromatogram(sim)
        got = {tr.name.split(" (")[0]: tr.x[0] for tr in fig.data if tr.mode == "markers" and tr.x[0] is not None and tr.yaxis != "y2"}
        for i, a in enumerate(sim.analytes):
            assert abs(got[a.name] - sim.t_R[i]) < 0.02, (a.name, got[a.name], sim.t_R[i])   # apex of (EMG) peak = tR


def test_chromatogram_not_eluted_and_single_and_void():
    sim = make_sim(unelutable=True)
    fig = viz.fig_chromatogram(sim)
    names = [tr.name or "" for tr in fig.data]
    assert any(n.startswith("Sticky: not eluted") for n in names)
    assert "Not eluted within" in _annotations_text(fig) and "Sticky" in _annotations_text(fig)
    assert ">10000" in " ".join(names)                                  # absurd tR is printed as a bound, not 28845.21
    # single analyte: no critical pair -> no Rs annotation, still renders
    f1 = viz.fig_chromatogram(make_sim(single=True))
    assert "Rs = " not in _annotations_text(f1)
    # void marker: legend says so and no text label is drawn for it
    fv = viz.fig_chromatogram(make_sim(void=True))
    assert any("Uracil (void marker)" == (tr.name or "") for tr in fv.data)
    assert not any("Uracil" in (a.text or "") for a in fv.layout.annotations)


def test_chromatogram_options():
    sim = make_sim(noise=0.5)
    a = viz.fig_chromatogram(sim, noise=True)
    b = viz.fig_chromatogram(sim, noise=True)
    ya, yb = np.asarray(_trace(a, "Total signal").y), np.asarray(_trace(b, "Total signal").y)
    assert np.array_equal(ya, yb)                                       # deterministic noise
    t = np.asarray(_trace(a, "Total signal").x)
    base = (t > 3.0) & (t < 12.0)                                       # peak-free stretch (first peak at ~14 min)
    est = float(np.std(np.diff(ya[base])) / math.sqrt(2.0))             # white-noise sigma from successive differences
    assert abs(est - 0.5) < 0.06, est                                   # ~ the detector's rms noise (0.5 mAU)
    clean_tr = _trace(viz.fig_chromatogram(sim, noise=False), "Total signal")
    assert np.std(np.diff(np.asarray(clean_tr.y)[(np.asarray(clean_tr.x) > 3) & (np.asarray(clean_tr.x) < 12)])) < 0.05   # clean trace is smooth
    # overlay: one filled component per visible analyte, highlight: dims the rest
    ov = viz.fig_chromatogram(make_sim(), overlay_components=True)
    assert sum(1 for tr in ov.data if tr.fill == "tozeroy") == 5
    hi = viz.fig_chromatogram(make_sim(), highlight="Bradykinin")
    assert sum(1 for tr in hi.data if tr.fill == "tozeroy") == 1
    assert any("<b>Bradykinin" in (an.text or "") for an in hi.layout.annotations)
    hi2 = viz.fig_chromatogram(make_sim(), highlight=[0, "Insulin", 99, "nope"])    # bad entries ignored
    assert sum(1 for tr in hi2.data if tr.fill == "tozeroy") == 2
    # zoom, no gradient, no void
    z = viz.fig_chromatogram(make_sim(), x_range=(16, 20), show_gradient=False, show_void=False)
    assert tuple(z.layout.xaxis.range) == (16.0, 20.0)
    assert not any(tr.yaxis == "y2" for tr in z.data) and not any("t0 =" in (tr.name or "") for tr in z.data)
    labels = [an.text for an in z.layout.annotations if an.showarrow]
    assert all("Caffeine" not in t for t in labels)                     # eluted at 14 min: outside the zoom
    nl = viz.fig_chromatogram(make_sim(), label_peaks=False)
    assert not any(an.showarrow for an in nl.layout.annotations)
    # default colours come from the colour-blind-safe palette
    fp = viz.fig_chromatogram(make_sim(colors=False))
    cols = [tr.marker.color for tr in fp.data if tr.mode == "markers" and tr.x[0] is not None and tr.yaxis != "y2"]
    assert cols == PALETTE[:5]


def test_label_offsets_do_not_overlap():
    rng = np.random.default_rng(3)
    for _ in range(20):
        n = 12
        xs = np.sort(rng.uniform(0, 400, n))
        ys = rng.uniform(0, 100, n)
        w = rng.uniform(50, 140, n)
        offs = viz._label_offsets(list(xs), list(ys), list(w), up=True)
        boxes = [(xs[k] - w[k] / 2, xs[k] + w[k] / 2, ys[k] + offs[k], ys[k] + offs[k] + 14) for k in range(n)]
        for a in range(n):
            for b in range(a + 1, n):
                assert not viz._boxes_hit(boxes[a], boxes[b], pad=0.0), (a, b)
    sim = make_sim(close=True)                                          # many close peaks: figure still builds with all labels
    fig = viz.fig_chromatogram(sim)
    ay = [an.ay for an in fig.layout.annotations if an.showarrow]
    assert len(ay) == 10 and len(set(round(v) for v in ay)) > 3         # staggered into several levels


# --------------------------------------------------------------------------- #
# gradient program / LSS / widths
# --------------------------------------------------------------------------- #
def test_gradient_program_delays_and_elution_points():
    sim = make_sim()
    fig = viz.fig_gradient_program(sim)
    names = [tr.name or "" for tr in fig.data]
    assert any(n.startswith("Pump") for n in names) and any(n.startswith("Column inlet") for n in names) and any(n.startswith("Column outlet") for n in names)
    outlet = next(tr for tr in fig.data if (tr.name or "").startswith("Column outlet"))
    el = next(tr for tr in fig.data if (tr.name or "").startswith("Elution"))
    for x, y in zip(el.x, el.y):                                        # an analyte elutes at the %B that has just reached the outlet
        assert abs(np.interp(x, outlet.x, outlet.y) - y) < 1e-6
    texts = _annotations_text(fig)
    assert f"t_D = {sim.t_dwell:.2f} min" in texts and f"t0 = {sim.t0:.2f} min" in texts
    # pump curve is exactly the programmed gradient, inlet is shifted by t_D
    pump = next(tr for tr in fig.data if (tr.name or "").startswith("Pump"))
    assert abs(float(np.interp(15.0, pump.x, pump.y)) - float(sim.method.gradient.pct_at(15.0))) < 1e-9
    inlet = next(tr for tr in fig.data if (tr.name or "").startswith("Column inlet"))
    assert abs(float(np.interp(15.0 + sim.t_dwell, inlet.x, inlet.y)) - float(sim.method.gradient.pct_at(15.0))) < 1e-9
    # isocratic run: no ramp -> still a figure, no arrows
    fi = viz.fig_gradient_program(make_sim(iso=True))
    assert isinstance(fi, go.Figure) and "t_D =" not in _annotations_text(fi)
    viz.fig_gradient_program(make_sim(unelutable=True))


def test_lss_lines_are_consistent_with_engine():
    sim = make_sim(unelutable=True)
    fig = viz.fig_lss_lines(sim)
    for i, a in enumerate(sim.analytes):
        tr = fig.data[i]
        pct = np.asarray(tr.x)
        phi = sim.method.phi_from_pct(pct)
        assert np.allclose(np.asarray(tr.y), a.log_kw - a.S * phi)
    el = next(tr for tr in fig.data if (tr.name or "").startswith("Elution point"))
    assert len(el.x) == 5                                               # not-eluted analyte has no marker
    for x, y, cd in zip(el.x, el.y, el.customdata):
        i = [a.name for a in sim.analytes].index(cd[0])
        a = sim.analytes[i]
        assert abs(y - (a.log_kw - a.S * float(sim.method.phi_from_pct(x)))) < 1e-9   # marker sits on its own line
    fk = viz.fig_lss_lines(sim, as_k=True)
    assert fk.layout.yaxis.type == "log" and "k" in fk.layout.yaxis.title.text
    assert any(s.fillcolor == theme.AMBER_TINT for s in fig.layout.shapes)         # gradient window


def test_peak_width_budget_adds_up():
    sim = make_sim(tailing=True, unelutable=True)
    fig = viz.fig_peak_width_budget(sim)
    bars = [tr for tr in fig.data if isinstance(tr, go.Bar)]
    assert len(bars) == 5
    tot = np.sum([np.asarray(b.y) for b in bars], axis=0)
    assert np.allclose(tot, 100.0)
    assert len(bars[0].x) == 5                                          # Sticky excluded
    labels = [t for t in next(tr for tr in fig.data if getattr(tr, "mode", None) == "text").text]
    order = [int(i) for i in sim.order if sim.eluted[i]]
    for lab, i in zip(labels, order):
        assert abs(float(re.search(r"([\d.]+) s", lab).group(1)) - sim.sigma_t[i] * 60) < 0.06
    col, tail = np.asarray(bars[0].y), np.asarray(bars[4].y)
    assert tail[0] > 1.0 and tail[-1] == 0.0 or tail.max() > 1.0        # tailing analyte shows a tail share
    assert "Not shown" in _annotations_text(fig)
    assert isinstance(viz.fig_peak_width_budget(make_sim(single=True)), go.Figure)


def test_compression_matches_engine_formulas():
    sim = make_sim()
    for i, a in enumerate(sim.analytes):                                # helper == engine's private plate height
        ph_, k = float(sim.phi_e[i]), float(sim.k_e[i])
        assert abs(viz._h_tilde(sim.method, a, ph_, k) - float(E._plate_height_tilde(sim.method, a, ph_, k))) < 1e-15
    rows = viz.compression_table(sim)
    assert len(rows) == 5 and all(0.3 < r["G"] <= 1.0 for r in rows)    # gradient narrows the band
    iso = make_sim(iso=True)                                            # isocratic: no compression, G = 1
    for r in viz.compression_table(iso):
        assert abs(r["G"] - 1.0) < 1e-6, r
    fig = viz.fig_compression(sim)
    assert "G = " in " ".join(next(tr for tr in fig.data if getattr(tr, "mode", None) == "text").text)
    assert "Isocratic equivalent" in fig.data[0].name
    empty = viz.fig_compression(E.simulate(sim.method, [E.Analyte("Sticky", 14.0, 15.0)]))   # nothing elutes
    assert "No analyte elutes" in _annotations_text(empty)


def test_van_deemter():
    sim = make_sim()
    fig = viz.fig_van_deemter(sim.method, sim.analytes)
    bold = [tr for tr in fig.data if tr.showlegend is not False and tr.name]
    assert len(bold) == 3 and {n.split(":")[0] for n in (t.name for t in bold)} == {"small molecule", "peptide", "protein"}
    assert all("optimum" in t.name for t in bold)
    assert fig.layout.xaxis.type == "log" and "mL/min" in fig.layout.xaxis.title.text and "\u00b5m" in fig.layout.yaxis.title.text
    # independent check of H at the current flow for the protein curve
    ke = {a.name: float(sim.k_e[i]) for i, a in enumerate(sim.analytes)}
    pe = {a.name: float(sim.phi_e[i]) for i, a in enumerate(sim.analytes)}
    ins = next(a for a in sim.analytes if a.name == "Insulin")
    D = float(ph.diffusion_cm2_s(ins.mw, ins.kind, pe["Insulin"], sim.method.temp_C, sim.method.organic))
    nu = sim.method.u0_cm_s * 5e-4 / D
    kd = float(ph.pore_diffusion_hindrance(ins.mw, sim.method.column.pore_A))      # restricted pore diffusion, as in the engine
    h_expected = float(ph.reduced_plate_height(nu, ke["Insulin"], "protein", kd)) * 5.0
    cur = [tr for tr in fig.data if tr.mode == "markers+text" and abs(tr.x[0] - 1.0) < 1e-12]
    ys = sorted(tr.y[0] for tr in cur)
    assert abs(ys[-1] - h_expected) < 1e-9 and ys[-1] > ys[0] * 1.5      # proteins: much higher H at normal flow
    opt = {t.name.split(":")[0]: float(re.search(r"optimum ([\d.e+-]+) mL/min", t.name).group(1)) for t in bold}
    assert opt["protein"] < opt["peptide"] < opt["small molecule"]       # large solutes: optimum at lower flow
    # explicit flow range, single class, empty list
    f2 = viz.fig_van_deemter(sim.method, sim.analytes[:1], flow_range=(0.2, 2.0))
    assert abs(10 ** f2.layout.xaxis.range[0] - 0.2) < 1e-9
    assert "No analytes" in _annotations_text(viz.fig_van_deemter(sim.method, []))


def test_pressure():
    sim = make_sim()
    t, dp = sim.pressure_trace(n=500)
    fig = viz.fig_pressure(sim)
    assert np.allclose(np.asarray(fig.data[0].y), dp)
    assert "Pressure limit (assumed generic limit): 400 bar" in _annotations_text(fig)   # off scale -> stated, curve not squashed
    f2 = viz.fig_pressure(sim, limit_bar=100.0)
    assert any(s.type == "line" and abs(s.y0 - 100.0) < 1e-9 for s in f2.layout.shapes)
    f3 = viz.fig_pressure(sim, limit_bar=float(dp.max()) * 0.9)
    assert "ABOVE the limit" in _annotations_text(f3)
    assert "viscosity" in _annotations_text(fig).lower() and "ACN" in _annotations_text(fig)


# --------------------------------------------------------------------------- #
# data-driven figures
# --------------------------------------------------------------------------- #
def test_heatmap():
    x = np.linspace(10, 60, 11)
    y = np.linspace(25, 60, 8)
    X, Yg = np.meshgrid(x, y)
    Z = 0.4 + 2.2 * np.exp(-((X - 40) / 18) ** 2 - ((Yg - 45) / 20) ** 2)
    fig = viz.fig_heatmap(X, Yg, Z, x_label="Gradient time (min)", y_label="Temperature (\u00b0C)", z_label="min Rs", marker=(30, 40))
    hm = fig.data[0]
    assert np.allclose(hm.x, x) and np.allclose(hm.y, y) and np.asarray(hm.z).shape == (8, 11)
    contours = [tr for tr in fig.data if isinstance(tr, go.Contour)]
    assert len(contours) == 2 and all(c.contours.start == 1.5 for c in contours)     # Rs = 1.5 highlighted (halo + line)
    assert any(isinstance(tr, go.Scatter) and tr.marker.symbol == "star" for tr in fig.data)
    # 1-D axes, transposed Z accepted, no contour for a non-Rs label, explicit levels, NaN cells
    f2 = viz.fig_heatmap(x, y, Z.T, x_label="a", y_label="b", z_label="Peak capacity", contour_levels=[1.0, 2.0])
    assert sum(isinstance(tr, go.Contour) for tr in f2.data) == 4
    Zn = Z.copy()
    Zn[0, 0] = np.nan
    f3 = viz.fig_heatmap(x, y, Zn, x_label="a", y_label="b", z_label="Rs", marker=dict(x=20, y=30, label="here"))
    assert np.isnan(np.asarray(f3.data[0].z, dtype=float)[0, 0])
    json.loads(f3.to_json())
    try:
        viz.fig_heatmap(x, y, Z[:3], x_label="a", y_label="b", z_label="c")
        raise AssertionError("should have raised")
    except ValueError:
        pass
    assert not any(isinstance(tr, go.Contour) for tr in viz.fig_heatmap(x, y, np.full((8, 11), 3.0), x_label="a", y_label="b", z_label="Rs").data)   # level outside range


def test_tR_vs_tG():
    runs = dict(gradient_times_min=[10, 30, 60], names=["a", "b", "c"], colors=["#0072B2", None, "#009E73"], t0=1.2,
                tR=[[8, 11, 14], [20, 30, 45.0], [30, 50, 1e6]], eluted=[[1, 1, 1], [1, 1, 0], [1, 1, 0]],
                phase=[["ramp", "ramp", "ramp"], ["ramp", "tail", "ramp"], ["initial", "ramp", "ramp"]])
    fig = viz.fig_tR_vs_tG(runs)
    traces = [tr for tr in fig.data if tr.mode == "lines+markers"]
    assert len(traces) == 3 and list(traces[2].x) == [10]               # c: only the eluted run is drawn
    assert "Not eluted" in _annotations_text(fig) or "Not eluted" in " ".join(a.text for a in fig.layout.annotations)
    assert "squares" in _annotations_text(fig) and traces[1].marker.symbol[1] == "square"
    assert "t0 = 1.20 min" in _annotations_text(fig)
    fig2 = viz.fig_tR_vs_tG(dict(t_gradient=[10, 30], tR=np.array([[8, 11], [20, 30.0]]).T))        # transposed matrix and alias keys
    assert len(fig2.data) == 2
    for bad in ({}, dict(tR=[[1]])):
        try:
            viz.fig_tR_vs_tG(bad)
            raise AssertionError("should have raised")
        except ValueError:
            pass


def test_residue_contributions_and_ph_scan():
    import pandas as pd
    df = pd.DataFrame({"position": range(1, 6), "residue": list("RPFKL"), "category": ["basic", "special", "aromatic", "basic", "aliphatic"],
                       "contribution": [-0.6, 2.0, 8.1, -0.6, 6.0], "contribution_pct_acn": [-0.6, 2.0, 8.1, -0.6, 6.0], "cumulative": [-0.6, 1.4, 9.5, 8.9, 14.9]})
    df.attrs.update({"nterm_min": 1.5, "cterm_min": 0.0})
    fig = viz.fig_residue_contributions(df)
    assert list(fig.layout.xaxis.categoryarray) == ["R1", "P2", "F3", "K4", "L5"]      # sequence order, not grouped by sign
    assert "% ACN" in fig.layout.yaxis.title.text and "N-terminus +1.50" in _annotations_text(fig)
    assert any(tr.yaxis == "y2" for tr in fig.data) and abs(np.asarray(fig.layout.yaxis.range)[1] - (8.1 + 0.18 * 8.7)) < 1e-9
    assert "N" not in fig.layout.yaxis2.title.text or "Cumulative" in fig.layout.yaxis2.title.text
    f_min = viz.fig_residue_contributions(pd.DataFrame({"aa": list("AB"), "value": [1.0, -1.0]}))     # lenient column detection
    assert len(f_min.data) == 2
    assert "No residues" in _annotations_text(viz.fig_residue_contributions(pd.DataFrame()))
    try:
        viz.fig_residue_contributions(pd.DataFrame({"residue": list("AB")}))
        raise AssertionError("should have raised")
    except ValueError:
        pass
    pH = np.linspace(2, 10, 17)
    scan = dict(pH=pH, logk=1.0 - 1.5 / (1 + 10 ** (4.4 - pH)), name="ibuprofen", pKa_acid=4.4, pKa_base=None, eluent_pH=2.0, logk_neutral=1.0, pct_b=50.0,
                note="Model scan: not benchmarked.")
    f = viz.fig_ph_scan(scan)
    assert len(f.data) == 1 and f.data[0].name == "ibuprofen" and "50 % B" in f.layout.title.text
    assert "pKa 4.4" in _annotations_text(f) and "eluent pH 2" in _annotations_text(f) and "not benchmarked" in _annotations_text(f)
    f2 = viz.fig_ph_scan([scan, dict(scan, name="propranolol", pKa_acid=None, pKa_base=9.5, logk=0.5 + 1.0 / (1 + 10 ** (pH - 9.5)))])
    assert len([t for t in f2.data if t.mode and t.mode.startswith("lines")]) == 2          # two curves ...
    assert sorted(t.x[0] for t in f2.data if (t.name or "").startswith("pKa: ")) == [4.4, 9.5]  # ... each with its OWN pKa marker (details: test_ph_scan_marks_every_compounds_own_pka)
    f3 = viz.fig_ph_scan(dict(pH=pH, logk=np.vstack([scan["logk"], scan["logk"] + 1]), names=["x", "y"]))      # 2-D form
    assert [tr.name for tr in f3.data] == ["x", "y"]


def test_all_figures_are_plain_serialisable_and_emoji_free():
    sim = make_sim(unelutable=True, tailing=True)
    figs = [viz.fig_chromatogram(sim), viz.fig_gradient_program(sim), viz.fig_lss_lines(sim), viz.fig_peak_width_budget(sim),
            viz.fig_compression(sim), viz.fig_van_deemter(sim.method, sim.analytes), viz.fig_pressure(sim)]
    for f in figs:
        txt = f.to_json()
        json.loads(txt)
        assert "NaN" not in txt and "Infinity" not in txt
        assert not re.search("[\U0001F000-\U0001FAFF\u2600-\u27BF]", txt)


# --------------------------------------------------------------------------- #
# SVG schematics
# --------------------------------------------------------------------------- #
def _all_svgs():
    sim = make_sim()
    return {"flow": viz.svg_system_flow(sim.method), "retention": viz.svg_retention_mechanism(), "ion": viz.svg_ion_pairing(),
            "focus": viz.svg_gradient_focusing(), "solvent": viz.svg_solvent_strength()}


def _text_extent_ok(root):
    """Conservative check that no <text> runs outside the viewBox (0.5 em per glyph lower bound)."""
    vb = [float(v) for v in root.attrib["viewBox"].split()]
    for el in root.iter(SVG_NS + "text"):
        if el.attrib.get("transform"):
            continue
        txt = "".join(el.itertext())
        size = float(el.attrib["font-size"])
        w = 0.5 * size * len(txt)
        x = float(el.attrib["x"])
        anchor = el.attrib.get("text-anchor", "start")
        lo, hi = (x, x + w) if anchor == "start" else ((x - w, x) if anchor == "end" else (x - w / 2, x + w / 2))
        assert lo >= -2 and hi <= vb[2] + 2, (txt[:50], lo, hi)
        assert float(el.attrib["y"]) <= vb[3] + 2


def test_svgs_are_valid_accessible_and_self_contained():
    for name, svg in _all_svgs().items():
        assert isinstance(svg, str) and svg.lstrip().startswith("<svg")
        root = ET.fromstring(svg)                                       # XML-valid
        assert root.tag == SVG_NS + "svg"
        vb = [float(v) for v in root.attrib["viewBox"].split()]
        assert vb[2] == 700 and vb[3] > 300
        assert root.attrib["role"] == "img" and root.find(SVG_NS + "title") is not None and root.find(SVG_NS + "desc") is not None
        sizes = [float(e.attrib["font-size"]) for e in root.iter(SVG_NS + "text")]
        assert min(sizes) >= 11, (name, min(sizes))                     # readable at 700 px
        assert svg.count("http") == 1 and 'xmlns="http://www.w3.org/2000/svg"' in svg     # only the namespace URI
        assert "<script" not in svg and "<image" not in svg and "href" not in svg
        ids = re.findall(r'\bid="([^"]+)"', svg)
        assert len(ids) == len(set(ids))
        refs = set(re.findall(r"url\(#([^)]+)\)", svg))
        assert refs <= set(ids), refs - set(ids)
        assert not re.search("[\U0001F000-\U0001FAFF\u2600-\u27BF]", svg)
        _text_extent_ok(root)
    ids_all = [i for s in _all_svgs().values() for i in re.findall(r'\bid="([^"]+)"', s)]
    assert len(ids_all) == len(set(ids_all))                            # safe to inline several on one page


def test_svg_content_is_chemically_sound():
    ion = _xml_text(viz.svg_ion_pairing())
    for key in ("CF", "TFA", "ion pair", "HFBA", "formic acid", "silanol", "debated", "COOH", "TFA anion (CF\u2083COO\u207b)"):
        assert key in ion, key
    assert "neutral" in ion and "pH about 2" in ion
    ret = _xml_text(viz.svg_retention_mechanism())
    for key in ("C18", "k = n", "hydrophobic", "mobile phase", "debated", "organic"):
        assert key in ret, key
    foc = _xml_text(viz.svg_gradient_focusing())
    for key in ("rear edge", "front edge", "Loading", "Elution", "Strong-solvent effect", "compressed"):
        assert key in foc, key
    sol = viz.svg_solvent_strength()
    st = _xml_text(sol)
    for key in ("small molecule: 50 % B", "peptide: 20 % B", "protein: 5 % B", "Illustrative"):   # 2/S for S = 4, 10, 40
        assert key in st, key
    lines = [e for e in ET.fromstring(sol).iter(SVG_NS + "line") if e.attrib.get("stroke-width") == "3.2"]
    assert len(lines) == 3
    slopes = []
    for e in lines:
        dx = float(e.attrib["x2"]) - float(e.attrib["x1"])
        dy = float(e.attrib["y1"]) - float(e.attrib["y2"])                # screen y is inverted
        slopes.append(-(dy / 56.0) / (dx / 5.9) * 100.0)                  # -d(log k)/d(%B) * 100 = S (plot: 56 px per log unit, 5.9 px per %B)
    assert all(abs(s_ / s0 - 1.0) < 0.005 for s_, s0 in zip(slopes, (4.0, 10.0, 40.0))), slopes     # the drawn lines really have S = 4, 10, 40


def _xml_text(svg):
    return " ".join("".join(e.itertext()) for e in ET.fromstring(svg).iter(SVG_NS + "text"))


def test_system_flow_uses_the_method():
    col = E.Column(length_mm=100, id_mm=2.1, dp_um=1.7, pore_A=130, eps_t=0.6, ligand="C18", name="uhplc")
    m = E.Method(column=col, flow_mL_min=0.5, dwell_mL=0.3, inj_uL=2.0, sigma_ec_uL=5.0, temp_C=40.0, organic="MeOH", detector=E.Detector(wavelength_nm=254, tau_s=0.05))
    txt = _xml_text(viz.svg_system_flow(m))
    assert f"t_D = V_D / F = {m.t_dwell_min:.2f} min" in txt and "0.60 min" in txt
    assert f"V0 = {col.v0_mL:.2f} mL" in txt and f"t0 = V0 / F = {m.t0_min:.2f} min" in txt
    assert "\u03c3_ec = 5 \u00b5L" in txt and "0.60 s at this flow" in txt          # 5 uL / 0.5 mL/min = 0.6 s  (not 600 s)
    assert "B: MeOH" in txt and "V_inj = 2 \u00b5L" in txt and "UV 254 nm" in txt and "100 \u00d7 2.1 mm" in txt and "40 \u00b0C" in txt
    sim = make_sim()
    assert "0.48 s at this flow" in _xml_text(viz.svg_system_flow(sim.method))
    # to-scale ruler: the t_D : t0 widths follow the method
    svg = viz.svg_system_flow(sim.method)
    rects = [e for e in ET.fromstring(svg).iter(SVG_NS + "rect") if e.attrib.get("stroke") in (theme.AMBER, theme.TEAL) and e.attrib.get("height") == "26.0"]
    assert len(rects) == 2
    w_d, w_0 = float(rects[0].attrib["width"]), float(rects[1].attrib["width"])
    assert abs(w_d / w_0 - sim.t_dwell / sim.t0) < 0.01
    # text is escaped, document still parses; zero dwell does not break the ruler
    evil = E.Method(column=E.Column(ligand="<b>&C18"), organic="A<B&C", dwell_mL=0.0)
    root = ET.fromstring(viz.svg_system_flow(evil))
    assert "A<B&C" in _xml_text(viz.svg_system_flow(evil)) and root.tag == SVG_NS + "svg"


# --------------------------------------------------------------------------- #
# studio
# --------------------------------------------------------------------------- #
def _data(htm):
    m = re.search(r'<script id="studio-data" type="application/json">(.*?)</script>', htm, re.S)
    assert m, "no data block"
    return json.loads(m.group(1))


def test_studio_html_is_self_contained_and_valid():
    sim = make_sim(unelutable=True, tailing=True)
    h = viz.column_studio_html(sim, height=640, initial_time_fraction=0.25)
    assert isinstance(h, str) and h.startswith("<!DOCTYPE html>") and len(h.encode()) < 2_000_000
    assert "http" not in h.lower()                                      # no URL of any kind (stronger than the brief)
    for banned in ("src=", "href=", "@import", "url(", "fetch(", "XMLHttpRequest", "WebSocket", "import(", "<link", "<img", "<iframe", "<object", "sendBeacon", "eval("):
        assert banned not in h, banned
    assert "height:min(100vh,640px)" in h
    d = _data(h)
    assert d["v"] == 1 and len(d["analytes"]) == 6 and abs(d["init"] - 0.25) < 1e-9
    assert abs(d["T"] - sim.run_time) < 1e-4 and abs(d["t0"] - sim.t0) < 1e-5 and abs(d["tD"] - sim.t_dwell) < 1e-5
    ch = d["chrom"]
    assert len(ch["t"]) == len(ch["y"]) <= 1500 and np.all(np.diff(ch["t"]) > 0)
    # chromatogram resolves the narrow peaks: >= 8 points within +-2 sigma of the apex of every eluted peak
    for i, a in enumerate(d["analytes"]):
        if a["eluted"]:
            t = np.asarray(ch["t"])
            assert np.sum(np.abs(t - sim.t_R[i]) < 2 * sim.sigma_g[i]) >= 8, a["name"]
    assert abs(max(ch["y"]) * 1.12 - d["ymax"]) / d["ymax"] < 1e-3
    tr = np.asarray(ch["t"])
    _, y_direct = sim.chromatogram(t=tr, noise=False)
    assert np.allclose(np.asarray(ch["y"]), y_direct, rtol=2e-4, atol=1e-6)
    names = [a["name"] for a in d["analytes"]]
    assert names == [a.name for a in sim.analytes]
    sticky = d["analytes"][5]
    assert sticky["eluted"] is False and sticky["tR"] is None or sticky["tR"] > 1e4
    assert d["order"][-1] == 5 and set(d["order"]) == set(range(6))     # not-eluted analytes are listed last
    assert [d["analytes"][i]["tR"] for i in d["order"][:5]] == sorted(d["analytes"][i]["tR"] for i in d["order"][:5])
    assert d["grad"] == [[0.0, 5.0], [30.0, 65.0]] and d["pct_lo"] <= 5 and d["pct_hi"] >= 65 and d["ramp_start"] == 0.0


def test_studio_band_paths_match_the_engine():
    sim = make_sim(unelutable=True)
    d = _data(viz.column_studio_html(sim))
    times = np.linspace(0.2, sim.run_time, 40)
    bp = sim.band_positions(times)
    for i, a in enumerate(d["analytes"]):
        pt, px = np.asarray(a["pt"]), np.asarray(a["px"])
        assert np.all(np.diff(pt) > 0) and np.all(np.diff(px) >= 0) and px[0] == 0.0 and 0.0 <= px.max() <= 1.0
        assert len(pt) <= 400
        if a["eluted"]:
            assert px[-1] == 1.0 and abs(pt[-1] - sim.t_R[i]) < 1e-4 * sim.t_R[i]     # path ends exactly at (tR, outlet)
            mine = np.interp(times, pt, px, left=0.0, right=1.0)
            assert np.max(np.abs(mine - bp[i])) < 4e-3, (a["name"], np.max(np.abs(mine - bp[i])))
        else:
            assert pt[-1] >= sim.run_time - 1e-6 and px[-1] < 0.01        # stays at the head for the whole run
        sx = np.asarray(a["sx"])
        prof = sim.band_profile(i, 100)["sigma_x"]
        assert len(sx) == 100 and np.allclose(sx, prof, rtol=1e-3) and np.all(sx > 0)


def test_studio_is_script_safe():
    names = ["</script><img src=x onerror=alert(1)>", "A & B <i>", 'quote"\'back\\slash', "line\u2028sep\u2029", "\u03b1-helix \u00b5"]
    sim = make_sim()
    for a, n in zip(sim.analytes, names):
        a.name = n
    h = viz.column_studio_html(sim)
    assert h.count("</script>") == 2                                    # data block + code block only
    assert "<img" not in h and "onerror=alert(1)>" not in h and "\u2028" not in h and "\u2029" not in h
    body = h.split('id="studio-data"', 1)[1].split("</script>", 1)[0]
    assert "<" not in body.split(">", 1)[1] and "&" not in body        # escaped inside the JSON block
    assert [a["name"] for a in _data(h)["analytes"]] == names            # round-trips exactly
    # the page builds names with textContent, never innerHTML / document.write / eval
    assert "innerHTML" not in h and "document.write" not in h and "insertAdjacentHTML" not in h
    assert viz._json_for_script({"a": "<>&\u2028"}) == '{"a":"\\u003c\\u003e\\u0026\\u2028"}'
    assert "NaN" not in viz._json_for_script({"v": viz._sig(float("nan"))}) and viz._sig(float("inf")) is None and viz._sig("x") is None


def test_studio_edge_cases():
    for kw in (dict(single=True), dict(iso=True), dict(tailing=True), dict(void=True), dict(unelutable=True, void=True)):
        h = viz.column_studio_html(make_sim(**kw), height=520, initial_time_fraction=7.0)    # fraction is clamped
        d = _data(h)
        assert d["init"] == 1.0 and "height:min(100vh,520px)" in h and len(h) < 2_000_000
        assert "NaN" not in h.split('id="studio-data"')[1].split("</script>")[0] and "Infinity" not in h
        for a in d["analytes"]:
            assert a["eluted"] in (True, False) and len(a["pt"]) == len(a["px"])
    dv = _data(viz.column_studio_html(make_sim(void=True)))
    assert dv["analytes"][-1]["void"] is True and dv["analytes"][-1]["eluted"] is True
    assert abs(dv["analytes"][-1]["tR"] - make_sim(void=True).t0) < 0.02       # k ~ 0: elutes at t0
    di = _data(viz.column_studio_html(make_sim(iso=True)))
    assert di["pct_hi"] - di["pct_lo"] >= 9.9                            # flat gradient still gets a colour range
    # many analytes: payload stays small and chromatogram stays <= 1500 points
    col = E.Column(length_mm=100, id_mm=2.1, dp_um=1.8, pore_A=100, eps_t=0.6, name="x")
    m = E.Method(column=col, gradient=E.Gradient.linear(5, 95, 10), flow_mL_min=0.4, dwell_mL=0.1)
    many = [E.Analyte(f"c{i}", 0.5 + 0.12 * i, 3.0 + 0.05 * i, mw=200 + 5 * i, kind="small", amount_nmol=1.0 + (i % 4)) for i in range(60)]
    hm = viz.column_studio_html(E.simulate(m, many))
    dm = _data(hm)
    assert len(dm["analytes"]) == 60 and len(dm["chrom"]["t"]) <= 1500 and len(hm.encode()) < 2_000_000
    assert viz.column_studio_html(make_sim()) == viz.column_studio_html(make_sim())         # deterministic


def test_module_dependency_rules():
    """viz is presentation only: no Streamlit, no verification-only chemistry libraries, no network libraries."""
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rplc")
    for fn in ("viz.py", "_studio_js.py"):
        src = open(os.path.join(root, fn), encoding="utf-8").read()
        for banned in ("import streamlit", "from streamlit", "pyteomics", "Bio.", "rdkit", "import requests", "urllib", "import socket", "http://", "https://"):
            if fn == "viz.py" and banned == "http://":
                continue                                                # the SVG namespace URI is the one allowed URL
            assert banned not in src, (fn, banned)
        assert not re.search("[\U0001F000-\U0001FAFF\u2600-\u27BF]", src), fn            # no emoji in source
    src = open(os.path.join(root, "viz.py"), encoding="utf-8").read()
    mods = set(re.findall(r"^from \. import ([\w, ]+)|^from \.(\w+) import", src, re.M))
    flat = {m.strip().split(" as ")[0] for a, b in mods for m in (a.split(",") if a else [b])}
    assert flat <= {"engine", "physics", "theme", "compounds"}, flat


def _chromium_path():
    """A Chromium executable for the headless-browser tests, or None (the tests then skip).
    Order: $RPLC_CHROMIUM, the container's /opt/pw-browsers, then Playwright's own browser
    (installed with `playwright install chromium`)."""
    env = os.environ.get("RPLC_CHROMIUM")
    if env and os.path.exists(env):
        return env
    for pat in ("/opt/pw-browsers/chromium-*/chrome-linux64/chrome", "/opt/pw-browsers/chromium-*/chrome-linux/chrome"):
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[-1]
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            path = p.chromium.executable_path
        if path and os.path.exists(path):
            return path
    except Exception:
        pass
    return None


def test_studio_loads_in_headless_chromium():
    exe = _chromium_path()
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        exe = None
    if exe is None:
        try:
            import pytest
            pytest.skip("playwright / chromium not available")
        except ImportError:
            print("SKIP  test_studio_loads_in_headless_chromium (no browser)")
            return
    sim = make_sim(unelutable=True)
    h = viz.column_studio_html(sim)
    shot_dir = os.environ.get("VIZ_SHOT_DIR")
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=exe, args=["--no-sandbox"])
        pg = b.new_page(viewport={"width": 1000, "height": 640})
        problems, requests = [], []
        pg.on("console", lambda m: problems.append(m.text) if m.type in ("error", "warning") else None)
        pg.on("pageerror", lambda e: problems.append(str(e)))
        pg.on("request", lambda r: requests.append(r.url))
        pg.set_content(h)
        pg.wait_for_timeout(300)
        assert pg.evaluate("() => document.querySelectorAll('canvas').length") == 2
        assert pg.evaluate("() => document.querySelectorAll('#list .arow').length") == 6
        shots = []
        for frac in (0.15, 0.55):
            pg.evaluate("v => { const s = document.getElementById('scrub'); s.value = String(Math.round(v * 1000)); s.dispatchEvent(new Event('input')); }", frac)
            pg.wait_for_timeout(120)
            shots.append(pg.screenshot(path=os.path.join(shot_dir, f"studio_{int(frac * 100):02d}.png") if shot_dir else None))
        assert shots[0] != shots[1]                                     # the picture changes with time
        assert abs(float(pg.inner_text("#tout").split()[0]) - 0.55 * sim.run_time) < 0.05
        # readout: outlet %B equals the engine's value at the same time
        t_now = 0.55 * sim.run_time
        assert f"{float(sim.method.pct_from_phi(sim.method.phi_outlet(t_now))):.1f} %B" in pg.inner_text("#readout")
        # select an analyte: aria-pressed + explanation names it; next-elution jumps to a tR
        pg.click(".arow:nth-child(2)")
        assert pg.get_attribute(".arow:nth-child(2)", "aria-pressed") == "true"
        assert sim.analytes[int(pg.get_attribute(".arow:nth-child(2)", "data-i"))].name in pg.inner_text("#why")
        pg.click("#b-reset")
        pg.click("#b-next")
        t_first = float(pg.inner_text("#tout").split()[0])
        assert abs(t_first - float(np.min(sim.t_R[sim.eluted]))) < 0.006
        # play / pause with the keyboard and the button; step buttons
        pg.click("#b-reset")
        pg.evaluate("() => { const s = document.getElementById('spd'); s.value = '4'; s.dispatchEvent(new Event('input')); }")
        pg.click("#b-play")
        pg.wait_for_timeout(500)
        assert pg.inner_text("#b-play") == "Pause" and float(pg.inner_text("#tout").split()[0]) > 0.5
        pg.click("#b-play")
        assert pg.inner_text("#b-play") in ("Play", "Replay")
        pg.check("#stretch")                                            # optional colour stretch must not break drawing
        pg.wait_for_timeout(60)
        pg.uncheck("#stretch")
        t1 = float(pg.inner_text("#tout").split()[0])
        pg.click("#b-fwd")
        assert float(pg.inner_text("#tout").split()[0]) > t1
        pg.set_viewport_size({"width": 560, "height": 900})            # responsive: no horizontal overflow
        pg.wait_for_timeout(200)
        assert pg.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth + 1")
        # the hostile-name page also loads cleanly
        sim2 = make_sim()
        sim2.analytes[0].name = "</script><b>x</b>"
        pg.set_content(viz.column_studio_html(sim2))
        pg.wait_for_timeout(200)
        assert pg.evaluate("() => document.querySelectorAll('#list b').length") == 0
        b.close()
    assert problems == [], problems
    assert all(u.startswith("about:") or u.startswith("data:") for u in requests), requests


# --------------------------------------------------------------------------- #
# repair round: reviewer findings (each test pins one defect)
# --------------------------------------------------------------------------- #
HYDROPHOBIC_NAMES = ["Melittin", "Amyloid beta (1-40)", "Amyloid beta (1-42)", "Exendin-4", "PTH (1-34)"]   # the app's own starter mix


def make_named_sim(names, *, method=None, logkw0=3.2, dlogkw=0.25, S0=9.5):
    """Peptide-like analytes with the given names (all elute inside the default 30 min gradient)."""
    col = E.Column(length_mm=150, id_mm=4.6, dp_um=5, pore_A=100, eps_t=0.65, flow_resistance=800, ligand="C18", name="test C18 4.6x150")
    m = method or E.Method(column=col, gradient=E.Gradient.linear(5, 65, 30), flow_mL_min=1.0, dwell_mL=0.6, inj_uL=10,
                           detector=E.Detector(wavelength_nm=214, tau_s=0.1, noise_mAU=0.0, drift_mAU_per_phi=20.0))
    A = [E.Analyte(n, logkw0 + dlogkw * i, S0 + 0.15 * i, mw=1500 + 40 * i, kind="peptide", amount_nmol=1.0, epsilon=15000) for i, n in enumerate(names)]
    return E.simulate(m, A)


def test_unique_labels_helpers():
    # same first 13 characters: plain truncation collides, head+tail keeps the distinguishing end
    pair = ["Amyloid beta (1-40)", "Amyloid beta (1-42)"]
    assert viz._short(pair[0], 14) == viz._short(pair[1], 14)             # the defect: identical truncations
    lab = viz._unique_short(pair, 14)
    assert len(set(lab)) == 2 and all(len(x) <= 14 for x in lab) and lab[0].endswith("-40)") and lab[1].endswith("-42)")
    assert viz._unique_short(["a", "b"], 14) == ["a", "b"]                # short, distinct names are left alone
    assert viz._unique_short(["Same", "Same", "Same"], 14) == ["Same", "Same (2)", "Same (3)"]   # identical names get a counter
    tricky = viz._unique_short(["x (2)", "x", "x"], 14)                   # the counter must not collide with an existing label
    assert len(set(tricky)) == 3, tricky
    many = viz._unique_short([f"Long peptide analogue number {i}" for i in range(12)], 14)
    assert len(set(many)) == 12
    assert viz._dedupe(["R1", "R1", "R1"]) == ["R1", "R1 (2)", "R1 (3)"]
    assert viz._unique_short(["Angiotensin (1-7)"], 14)[0].endswith("1-7)")      # a cut inside '( ... )' keeps the identifying tail
    assert viz._unique_short(["Insulin A chain", "Insulin B chain"], 14) == ["Insulin A cha\u2026", "Insulin B cha\u2026"]


def _bar_sums_by_category(fig):
    """What plotly would draw: bars/points sharing a category string are merged (summed)."""
    out = {}
    for tr in fig.data:
        if isinstance(tr, go.Bar):
            for x, y in zip(tr.x, tr.y):
                out[(tr.name, x)] = out.get((tr.name, x), 0.0) + float(y)
    return out


def test_shared_prefix_names_do_not_merge_bars():
    sim = make_named_sim(HYDROPHOBIC_NAMES)
    assert all(sim.eluted)
    rows = viz.compression_table(sim)
    fc = viz.fig_compression(sim)
    x = list(fc.data[0].x)
    assert len(x) == len(set(x)) == 5, x                                  # one category per analyte (was: 'Amyloid beta …' twice)
    assert list(fc.layout.xaxis.categoryarray) == x
    for tr, key in ((fc.data[0], "sigma_iso_s"), (fc.data[1], "sigma_col_s")):
        merged = _bar_sums_by_category(go.Figure(tr))
        for lab, r in zip(x, rows):                                       # every bar shows its OWN analyte's sigma, not a sum of two
            assert abs(merged[(tr.name, lab)] - r[key]) < 1e-9, (lab, merged[(tr.name, lab)], r[key])
    assert max(max(r["sigma_iso_s"], r["sigma_col_s"]) for r in rows) < fc.layout.yaxis.range[1]    # nothing runs past the y range
    fb = viz.fig_peak_width_budget(sim)
    xb = list(fb.data[0].x)
    assert len(set(xb)) == 5 and list(fb.layout.xaxis.categoryarray) == xb
    tot = np.sum([np.asarray(b.y) for b in fb.data if isinstance(b, go.Bar)], axis=0)
    assert np.allclose(tot, 100.0)                                        # each category is ONE analyte: shares add to 100 (not 200)
    # identical full names (two entries of the same compound)
    same = make_named_sim(["Insulin", "Insulin", "Insulin B-chain"])
    assert len(set(viz.fig_compression(same).data[0].x)) == 3 and len(set(viz.fig_peak_width_budget(same).data[0].x)) == 3
    # chromatogram direct labels (no tR appended when there are more than 6 peaks) are distinguishable as well
    big = make_named_sim([f"Amyloid beta fragment ({i}-{i + 20})" for i in range(8)], dlogkw=0.3)
    texts = [an.text.replace("<b>", "").replace("</b>", "") for an in viz.fig_chromatogram(big).layout.annotations if an.showarrow]
    assert len(texts) == 8 and len(set(texts)) == 8, texts
    for f in (viz.fig_gradient_program(big), viz.fig_lss_lines(big)):
        lab = [an.text for an in f.layout.annotations if an.showarrow and an.arrowwidth and an.arrowwidth < 1.0]
        assert len(lab) == len(set(lab)), lab


def test_bar_text_labels_only_when_they_fit():
    few = make_named_sim([f"peptide {i}" for i in range(10)], dlogkw=0.2)
    many = make_named_sim([f"peptide {i}" for i in range(14)], dlogkw=0.2)
    for fn in (viz.fig_peak_width_budget, viz.fig_compression):
        assert sum(1 for t in fn(few).data if getattr(t, "mode", None) == "text") == 1           # 10 analytes: per-bar text
        fm = fn(many)
        assert not any(getattr(t, "mode", None) == "text" for t in fm.data)                       # 14: no overprinting text ...
        assert len(set(fm.data[0].x)) == 14
    fb = viz.fig_peak_width_budget(many)                                                          # ... the numbers are in the hover instead
    assert all("total \u03c3 = %{customdata[1]" in t.hovertemplate for t in fb.data if isinstance(t, go.Bar))
    tot = np.sqrt(np.sum([np.asarray(t.customdata)[:, 0] ** 2 for t in fb.data if isinstance(t, go.Bar)], axis=0))
    assert np.allclose(tot, np.asarray(fb.data[0].customdata)[:, 1])                              # total sigma = quadrature sum of the parts
    assert "hover" in _annotations_text(viz.fig_compression(many)) and "hover" not in _annotations_text(viz.fig_compression(few))


def test_residue_labels_stay_unique():
    import pandas as pd
    df = pd.DataFrame({"position": [1, 1, 2], "residue": list("AAB"), "contribution": [1.0, 2.0, -1.0]})   # duplicated position (user table)
    f = viz.fig_residue_contributions(df)
    cats = list(f.layout.xaxis.categoryarray)
    assert len(cats) == len(set(cats)) == 3
    assert sum(len(tr.y) for tr in f.data) == 3


def test_chromatogram_void_and_dwell_lines_span_the_axis():
    sim = make_sim()
    fig = viz.fig_chromatogram(sim)
    lo, hi = fig.layout.yaxis.range
    lines = {tr.name.split(" =")[0]: tr for tr in fig.data if (tr.name or "").startswith(("t0 =", "t_D ="))}
    assert set(lines) == {"t0", "t_D"}
    for tr in lines.values():                                             # was y = [0, 1] on a -57..524 mAU axis: a 1 mAU stub
        assert abs(tr.y[0] - lo) < 1e-9 and abs(tr.y[1] - hi) < 1e-9, (tr.y, (lo, hi))
        assert tr.x[0] == tr.x[1]
    assert abs(lines["t0"].x[0] - sim.t0) < 1e-12 and abs(lines["t_D"].x[0] - sim.t_dwell) < 1e-12
    z = viz.fig_chromatogram(make_sim(), x_range=(0, 5))                  # zoom that still contains both lines
    assert tuple(z.layout.yaxis.range) == (z.data[[i for i, t in enumerate(z.data) if (t.name or "").startswith("t0 =")][0]].y[0],
                                            z.data[[i for i, t in enumerate(z.data) if (t.name or "").startswith("t0 =")][0]].y[1])
    for fx in (viz.fig_chromatogram(make_sim(iso=True)), viz.fig_chromatogram(make_sim(unelutable=True, void=True))):
        lo2, hi2 = fx.layout.yaxis.range
        for tr in fx.data:
            if (tr.name or "").startswith(("t0 =", "t_D =")):
                assert abs(tr.y[1] - hi2) < 1e-9 and abs(tr.y[0] - lo2) < 1e-9


def test_lss_k_view_annotations_use_log_coordinates():
    sim = make_sim()
    for as_k in (False, True):
        fig = viz.fig_lss_lines(sim, as_k=as_k)
        ann = [a for a in fig.layout.annotations if a.showarrow]
        assert len(ann) == 5
        for a, i in zip(ann, range(5)):
            name = a.text
            k = float(sim.k_e[[x.name[:14] for x in sim.analytes].index(name[:14])] if False else sim.k_e[[j for j, an in enumerate(sim.analytes) if an.name.startswith(name.rstrip("\u2026"))][0]])
            # plotly annotations on a log axis take log10 of the value; on the linear log-k axis the value is already log10 k
            assert abs(a.y - math.log10(k)) < 1e-9, (as_k, name, a.y, math.log10(k))
        marker = next(tr for tr in fig.data if (tr.name or "").startswith("Elution point"))
        if as_k:
            assert fig.layout.yaxis.type == "log" and np.allclose(marker.y, [float(k) for k in sim.k_e])        # data coordinates for traces
            assert np.allclose(fig.layout.yaxis.range, (-1.5, fig.layout.yaxis.range[1])) and fig.layout.yaxis.range[1] > 1.0     # range of a log axis is log10
        else:
            assert np.allclose(marker.y, np.log10(sim.k_e))


def test_ph_scan_marks_every_compounds_own_pka():
    pH = np.linspace(2, 11, 46)

    def scan(name, kind, pka, eluent=2.0, pct=50.0):
        sign = 1.0 if kind == "acid" else -1.0
        lk = 1.0 + sign * (-1.5) / (1 + 10 ** (sign * (pka - pH))) if kind == "acid" else 0.5 + 1.0 / (1 + 10 ** (pH - pka))
        return dict(pH=pH, logk=lk, name=name, pKa_acid=pka if kind == "acid" else None, pKa_base=pka if kind == "base" else None,
                    eluent_pH=eluent, logk_neutral=1.0, pct_b=pct, note="Model scan: not benchmarked.")
    scans = [scan("benzoic", "acid", 4.2), scan("ketoprofen", "acid", 4.45), scan("ibuprofen", "acid", 4.4), scan("lidocaine", "base", 7.9), scan("propranolol", "base", 9.5)]
    fig = viz.fig_ph_scan(scans)
    mk = {tr.name[len("pKa: "):]: tr for tr in fig.data if (tr.name or "").startswith("pKa: ")}
    assert set(mk) == {"benzoic", "ketoprofen", "ibuprofen", "lidocaine", "propranolol"}         # none dropped (was: last acid + last base only)
    want = {"benzoic": 4.2, "ketoprofen": 4.45, "ibuprofen": 4.4, "lidocaine": 7.9, "propranolol": 9.5}
    curves = {tr.name: tr for tr in fig.data if tr.mode and tr.mode.startswith("lines")}
    for name, v in want.items():
        tr = mk[name]
        assert list(tr.x) == [v]
        assert abs(tr.y[0] - float(np.interp(v, curves[name].x, curves[name].y))) < 1e-12        # on ITS OWN curve
        assert tr.marker.color == curves[name].line.color                                        # in the curve's colour
        assert tr.showlegend is False and name in tr.hovertemplate and f"{v:g}" in tr.hovertemplate
    assert not any(s.type == "line" and s.x0 in (4.2, 4.4, 4.45, 7.9, 9.5) for s in fig.layout.shapes)   # no shared, unlabeled pKa lines
    assert sum(1 for s in fig.layout.shapes if s.type == "line" and abs(s.x0 - 2.0) < 1e-12) == 1        # the eluent pH (common to all) is ONE shared line
    assert "own curve" in _annotations_text(fig) and "50 % B" in fig.layout.title.text
    lab = [t for tr in fig.data for t in (tr.text if tr.text is not None and tr.mode == "markers+text" else [])]
    assert lab == []                                                      # 5 compounds: values only on hover (no crowded labels)
    few = viz.fig_ph_scan(scans[:3])
    assert sorted(t for tr in few.data if (tr.name or "").startswith("pKa: ") for t in tr.text) == ["pKa 4.2", "pKa 4.4", "pKa 4.45"]
    # own pH grids and different %B per compound are respected
    s2 = scan("late", "acid", 5.0, pct=30.0)
    s2.update(pH=np.linspace(3, 7, 9), logk=np.linspace(1, -1, 9))
    f2 = viz.fig_ph_scan([scans[0], s2])
    ln = [tr for tr in f2.data if tr.mode and tr.mode.startswith("lines")]
    assert len(ln[1].x) == 9 and "at 30 % B" in ln[1].name and "different %B" in _annotations_text(f2) and "(at " not in f2.layout.title.text
    # one dict with several curves and a single scalar pKa cannot be attributed: nothing is drawn, and the figure says so
    f3 = viz.fig_ph_scan(dict(pH=pH, logk=np.vstack([scans[0]["logk"], scans[1]["logk"]]), names=["x", "y"], pKa_acid=4.4))
    assert not any((tr.name or "").startswith("pKa: ") for tr in f3.data) and "pKa markers omitted" in _annotations_text(f3)
    # ...but one pKa per curve can
    f4 = viz.fig_ph_scan(dict(pH=pH, logk=np.vstack([scans[0]["logk"], scans[1]["logk"]]), names=["x", "y"], pKa_acid=[4.2, 4.45]))
    assert sorted(tr.x[0] for tr in f4.data if (tr.name or "").startswith("pKa: ")) == [4.2, 4.45]


def test_viscosity_has_one_maximum():
    """Premise of the pressure caption: viscosity of organic/water mixtures is unimodal in phi."""
    phi = np.linspace(0.0, 1.0, 401)
    for org in ("ACN", "MeOH", "IPA"):
        for T in (20.0, 30.0, 40.0, 60.0):
            eta = np.asarray(ph.viscosity_cP(phi, T, org))
            j = int(np.argmax(eta))
            assert 0 < j < len(phi) - 1, (org, T)
            assert np.all(np.diff(eta[: j + 1]) >= -1e-12) and np.all(np.diff(eta[j:]) <= 1e-12), (org, T)


def _pressure_caption(sim, **kw):
    fig = viz.fig_pressure(sim, **kw)
    txt = " ".join(a.text.replace("<br>", " ") for a in fig.layout.annotations if "\u0394P" in (a.text or "") and "peak" not in a.text.split(" ")[0])
    return fig, txt


def test_pressure_caption_describes_the_trace():
    base = make_sim()
    m = base.method
    ana = base.analytes
    cases = {
        "rise_fall": m.replace(gradient=E.Gradient.linear(5, 65, 30)),
        "fall": m.replace(gradient=E.Gradient.linear(40, 90, 30)),
        "rise": m.replace(gradient=E.Gradient.linear(5, 15, 30)),
        "const": m.replace(gradient=E.Gradient.isocratic(50, 20)),
    }
    shape = {}
    for key, mm in cases.items():
        sim = E.simulate(mm, ana)
        _, dp = sim.pressure_trace(n=500)
        fig, cap = _pressure_caption(sim)
        shape[key] = (dp, cap)
    dp, cap = shape["rise_fall"]
    assert 0 < int(np.argmax(dp)) < len(dp) - 1 and "rises to a maximum" in cap and "then falls" in cap and "passes the viscosity maximum" in cap
    dp, cap = shape["fall"]                                               # starts beyond the viscosity maximum: monotonically falling
    assert int(np.argmax(dp)) == 0 and np.all(np.diff(dp) <= 1e-9) and "falls during this run" in cap and "rises" not in cap
    dp, cap = shape["rise"]                                               # stays below the maximum: monotonically rising
    assert np.all(np.diff(dp) >= -1e-9) and dp[-1] > dp[0] and "rises during this run" in cap and "then falls" not in cap and "towards" in cap
    dp, cap = shape["const"]                                              # isocratic: flat
    assert np.ptp(dp) < 1e-9 and "constant" in cap and "rises" not in cap and "falls" not in cap
    for key in shape:                                                     # the same sentence always states the model viscosity maximum
        assert "viscosity maximum" in shape[key][1] or "viscosity of ACN/water" in shape[key][1]


def test_tR_vs_tG_caption_matches_lss_physics():
    from scipy.optimize import brentq
    col = E.Column(length_mm=150, id_mm=4.6, dp_um=5, pore_A=100, eps_t=0.65, flow_resistance=800, ligand="C18", name="c")

    def method(tG):
        return E.Method(column=col, gradient=E.Gradient.linear(5, 95, tG), flow_mL_min=1.0, dwell_mL=0.6, inj_uL=10)

    def tune(S):                                                          # log_kw such that tR = 18 min at tG = 30 min
        f = lambda lkw: float(E.retention_times(method(30.0), np.array([lkw]), np.array([S]))[0]) - 18.0
        return brentq(f, 0.5, 35.0)
    res = {}
    for S in (5.0, 40.0):
        lkw = tune(S)
        tr = {tG: float(E.retention_times(method(tG), np.array([lkw]), np.array([S]))[0]) for tG in (15.0, 30.0, 60.0)}
        pct_e = {tG: float(method(tG).gradient.pct_at(tr[tG] - method(tG).t0_min - method(tG).t_dwell_min)) for tG in tr}   # %B at elution
        res[S] = dict(tR=tr, shift=pct_e[60.0] - pct_e[15.0], slope=(tr[60.0] - tr[15.0]) / 45.0)
    # the statement in the caption: larger S -> SMALLER shift of the elution composition and tR closer to proportional to t_G (steeper slope here)
    assert abs(res[40.0]["shift"]) < abs(res[5.0]["shift"]) / 3.0, res
    assert res[40.0]["slope"] > res[5.0]["slope"], res
    sim = make_sim()
    runs = dict(gradient_times_min=[15, 30, 60], names=["a", "b"], tR=[[res[5.0]["tR"][15.0], res[40.0]["tR"][15.0]], [18.0, 18.0], [res[5.0]["tR"][60.0], res[40.0]["tR"][60.0]]])
    cap = _annotations_text(viz.fig_tR_vs_tG(runs))
    assert "A steeper slope" not in cap and "larger S-dependent shift" not in cap                      # the reversed claim is gone
    assert "proportion" in cap and "large S" in cap and "small S" in cap and "LSS fit" in cap
    assert cap.index("large S") < cap.index("small S")


def test_caption_geometry_clears_rotated_ticks():
    # unrotated labels keep the validated standard margin; rotated labels need more, growing with length and angle
    assert viz._xtick_margin_px(["a", "b"], 0) == viz._B_BASE == 52
    lab = ["x" * 14]
    assert viz._xtick_margin_px(lab, -30) > viz._xtick_margin_px(["x" * 6], -30) > viz._B_BASE
    assert viz._xtick_margin_px(lab, -60) > viz._xtick_margin_px(lab, -30)
    assert viz._xtick_margin_px(lab, -30) == viz._xtick_margin_px(lab, 30)
    # layout arithmetic: caption TOP (px below the plot) lies below the band reserved for ticks + title
    names = ["Met-enkephalin", "Leu-enkephalin", "Bradykinin", "Angiotensin II", "Angiotensin I", "Substance P"]
    sim = make_named_sim(names)
    for fig, nlab in ((viz.fig_peak_width_budget(sim), 6), (viz.fig_compression(sim), 6)):
        cap = next(a for a in fig.layout.annotations if a.xref == "paper" and a.yanchor == "bottom" and a.y < 0)
        lines = cap.text.count("<br>") + 1
        plot_h = fig.layout.height - fig.layout.margin.t - fig.layout.margin.b
        cap_bottom_px = -cap.y * plot_h
        cap_top_px = cap_bottom_px - 13.2 * lines                         # 11 px font, line height about 1.2
        labels = list(fig.layout.xaxis.categoryarray)
        assert len(labels) == nlab and abs(fig.layout.xaxis.tickangle) == 30
        assert cap_top_px >= viz._xtick_margin_px(labels, fig.layout.xaxis.tickangle) - 1, (cap_top_px, viz._xtick_margin_px(labels, -30))
        ref = viz.fig_peak_width_budget(make_sim()) if fig.layout.title.text.startswith("Peak width") else viz.fig_compression(make_sim())
        ref_h = ref.layout.height - ref.layout.margin.t - ref.layout.margin.b
        assert abs(plot_h - ref_h) <= 1, (plot_h, ref_h)                  # the extra margin grew the figure instead of squeezing the plot (same plot height as the 5-analyte, un-rotated figure)
    import pandas as pd
    res = viz.fig_residue_contributions(pd.DataFrame({"residue": list("KRPPGFSPFRHEWLVTAK"), "position": range(1, 19), "contribution": np.linspace(-2, 3, 18)}))
    cap = next(a for a in res.layout.annotations if a.xref == "paper" and a.y < 0)
    plot_h = res.layout.height - res.layout.margin.t - res.layout.margin.b
    assert -cap.y * plot_h - 13.2 * (cap.text.count("<br>") + 1) >= viz._xtick_margin_px(list(res.layout.xaxis.categoryarray), -45) - 1
    five = viz.fig_peak_width_budget(make_sim())                          # <= 5 analytes: horizontal labels, standard margin, nominal height
    assert five.layout.xaxis.tickangle in (0, None)


def test_heatmap_categorical_axes_with_real_sweep_output():
    from rplc import method_dev
    base = make_sim()
    analytes = base.analytes

    def builder(method):                                                  # retention does not depend on the organic here: structure is what is tested
        return [E.Analyte(a.name, a.log_kw, a.S, mw=a.mw, kind=a.kind, amount_nmol=a.amount_nmol, epsilon=a.epsilon, color=a.color) for a in analytes]
    sw = method_dev.sweep_2d(builder, base.method, dict(name="organic", values=["ACN", "MeOH"]), dict(name="temp_C", values=[30, 40, 50]), metric="min_rs")
    assert sw["X"] == ["ACN", "MeOH"]                                     # strings: this used to raise ValueError (float('ACN'))
    z_note = sw["labels"]["z"]
    fig = viz.fig_heatmap(sw["X"], sw["Y"], sw["Z"], x_label=sw["labels"]["x"], y_label=sw["labels"]["y"], z_label=z_note, marker=dict(x="ACN", y=40, label="now"))
    hm = fig.data[0]
    assert list(hm.x) == ["ACN", "MeOH"] and list(hm.y) == [30, 40, 50] and np.asarray(hm.z).shape == (3, 2)
    assert fig.layout.xaxis.type == "category" and list(fig.layout.xaxis.categoryarray) == ["ACN", "MeOH"] and fig.layout.yaxis.type in (None, "linear")
    assert not any(isinstance(tr, go.Contour) for tr in fig.data)         # no contour interpolated between 'ACN' and 'MeOH'
    zz = np.asarray(sw["Z"], dtype=float)
    crosses = bool(np.isfinite(zz).any() and np.nanmin(zz) <= 1.5 <= np.nanmax(zz))
    assert ("No contour is drawn across a categorical axis" in _annotations_text(fig)) == crosses      # the note appears exactly when an Rs = 1.5 contour was suppressed
    fz = viz.fig_heatmap(["ACN", "MeOH"], [30, 40, 50], [[0.5, 1.0], [1.4, 1.6], [2.0, 3.0]], x_label="o", y_label="T", z_label="Minimum Rs")     # straddles 1.5 on purpose
    assert not any(isinstance(tr, go.Contour) for tr in fz.data) and "No contour is drawn across a categorical axis" in _annotations_text(fz)
    assert hm.texttemplate and "{x}" in hm.hovertemplate and ":.4g" not in hm.hovertemplate.split("<br>")[0]    # category names in the hover; values printed in the cells
    rect = [s for s in fig.layout.shapes if s.type == "rect" and s.line.color == "#111827"]
    assert len(rect) == 1 and (rect[0].x0, rect[0].x1) == (-0.5, 0.5) and rect[0].y0 < 40 < rect[0].y1       # current cell outlined (ACN column, 40 degC row)
    assert abs((rect[0].y0 + rect[0].y1) / 2 - 40) < 1e-9 and abs(rect[0].y1 - rect[0].y0 - 10) < 1e-9
    json.loads(fig.to_json())
    # marker as an index (method_dev.heatmap_axes convention), strings on y, 2-D meshgrid of strings, numeric axis untouched
    f2 = viz.fig_heatmap(["ACN", "MeOH"], ["a", "b", "c"], np.arange(6.0).reshape(3, 2), x_label="o", y_label="p", z_label="Peak capacity", marker=(1, 2))
    assert f2.layout.xaxis.type == "category" and f2.layout.yaxis.type == "category"
    assert [s for s in f2.layout.shapes if s.type == "rect" and s.line.color == "#111827"][0].y0 == 1.5
    Xg, Yg = np.meshgrid(np.array(["ACN", "MeOH"], dtype=object), np.array([30.0, 40.0, 50.0]))
    f3 = viz.fig_heatmap(Xg, Yg, np.ones((3, 2)), x_label="o", y_label="T", z_label="Rs")
    assert list(f3.data[0].x) == ["ACN", "MeOH"] and list(f3.data[0].y) == [30.0, 40.0, 50.0]
    f4 = viz.fig_heatmap(["ACN", "MeOH"], [1, 2], np.ones((2, 2)), x_label="o", y_label="T", z_label="Rs", marker=("nope", 1))         # unknown category: no marker, no crash
    assert not any(isinstance(tr, go.Scatter) for tr in f4.data)
    x = np.linspace(10, 60, 6)
    f5 = viz.fig_heatmap(x, [1.0, 2.0], np.outer([1.0, 2.0], x) / 40.0, x_label="a", y_label="b", z_label="Rs")                              # numeric axes: contour as before
    assert sum(isinstance(tr, go.Contour) for tr in f5.data) == 2 and f5.layout.xaxis.type in (None, "linear")
    for bad in (dict(X=["a", "b"], Y=[1, 2, 3], Z=np.ones((2, 2))),):          # Z does not match the axes
        try:
            viz.fig_heatmap(bad["X"], bad["Y"], bad["Z"], x_label="a", y_label="b", z_label="c")
            raise AssertionError("should have raised")
        except ValueError:
            pass
    # method_dev's own helper (numeric positions + tick texts) keeps working
    h = method_dev.heatmap_axes(sw)
    f6 = viz.fig_heatmap(h["X"], h["Y"], sw["Z"], x_label="o", y_label="T", z_label="Rs", marker=h["marker"])
    f6.update_layout(xaxis=h["xaxis"], yaxis=h["yaxis"])
    assert list(f6.data[0].x) == [0.0, 1.0]


def test_figures_render_correctly_in_headless_chromium():
    """Pixel-level checks (skipped without a browser): captions clear of tick labels and axis titles for 6+
    categories, leader lines of the k view end at their markers, current-cell outline matches the cell."""
    exe = _chromium_path()
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        exe = None
    if exe is None:
        try:
            import pytest
            pytest.skip("playwright / chromium not available")
        except ImportError:
            print("SKIP  test_figures_render_correctly_in_headless_chromium (no browser)")
            return
    import pandas as pd
    names6 = ["Met-enkephalin", "Leu-enkephalin", "Bradykinin", "Angiotensin II", "Angiotensin I", "Substance P"]
    sim6 = make_named_sim(names6)
    simh = make_named_sim(HYDROPHOBIC_NAMES)
    res = viz.fig_residue_contributions(pd.DataFrame({"residue": list("KRPPGFSPFRHEWLVTAK"), "position": range(1, 19), "contribution": np.linspace(-2, 3, 18)}))
    figs = {"budget6": viz.fig_peak_width_budget(sim6), "comp6": viz.fig_compression(sim6), "budgetH": viz.fig_peak_width_budget(simh),
            "compH": viz.fig_compression(simh), "residues18": res}
    cap_js = """() => {
      const gd = document.querySelector('.plotly-graph-div');
      const ticks = [...document.querySelectorAll('.xtick text')].map(t => t.getBoundingClientRect());
      const title = document.querySelector('.xtitle').getBoundingClientRect();
      const cap = [...document.querySelectorAll('.annotation-text')].map(t => t.getBoundingClientRect()).sort((a, b) => b.top - a.top)[0];
      const hit = (a, b) => !(a.right < b.left || b.right < a.left || a.bottom < b.top || b.bottom < a.top);
      return {tick_hits: ticks.filter(t => hit(t, cap)).length, title_hit: hit(title, cap), gap_title: cap.top - title.bottom,
              inside: cap.bottom <= gd.getBoundingClientRect().bottom + 0.5, n_ticks: ticks.length}; }"""
    k_js = """() => {
      const gd = document.querySelector('.plotly-graph-div'); const ya = gd._fullLayout.yaxis; const gb = gd.getBoundingClientRect();
      const tips = [...document.querySelectorAll('.annotation')].filter(a => a.querySelector('.annotation-arrow-g')).map(a => a.querySelector('.annotation-arrow-g path').getBoundingClientRect().bottom - gb.top);
      const mk = gd._fullData.find(t => (t.name || '').startsWith('Elution point'));
      const pts = mk.y.map(v => ya._offset + ya.l2p(Math.log10(v)));
      return {tips: tips.sort((a, b) => a - b), pts: pts.sort((a, b) => a - b)}; }"""
    heat_js = """() => {
      const gd = document.querySelector('.plotly-graph-div'); const fl = gd._fullLayout;
      const r = [...document.querySelectorAll('.shapelayer path')].map(p => p.getBoundingClientRect());
      const cell = r[r.length - 1]; const gb = gd.getBoundingClientRect();
      return {left: cell.left - gb.left, right: cell.right - gb.left, top: cell.top - gb.top, bottom: cell.bottom - gb.top, x0: fl._size.l, w: fl._size.w, y0: fl._size.t, h: fl._size.h}; }"""
    simk = make_sim()
    fig_k = viz.fig_lss_lines(simk, as_k=True)
    from rplc import method_dev
    swp = method_dev.sweep_2d(lambda m: simk.analytes, simk.method, dict(name="organic", values=["ACN", "MeOH"]), dict(name="temp_C", values=[30, 40, 50]), metric="min_rs")
    fig_h = viz.fig_heatmap(swp["X"], swp["Y"], swp["Z"], x_label="o", y_label="T", z_label="Min Rs", marker=dict(x="MeOH", y=40))
    from plotly.offline import get_plotlyjs
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=exe, args=["--no-sandbox"])
        pg = b.new_page(viewport={"width": 900, "height": 700})
        pg.set_content("<html><body></body></html>")
        pg.add_script_tag(content=get_plotlyjs())                          # plotly.js is evaluated ONCE; every figure is drawn into the same page

        def draw(fig):
            spec = json.loads(fig.to_json())
            pg.evaluate("""spec => { document.body.innerHTML = ''; const d = document.createElement('div'); d.className = 'plotly-graph-div';
                                      document.body.appendChild(d); return Plotly.newPlot(d, spec.data, spec.layout, {staticPlot: true}); }""", spec)
            pg.wait_for_timeout(60)
        for name, fig in figs.items():
            draw(fig)
            r = pg.evaluate(cap_js)
            assert r["tick_hits"] == 0 and r["title_hit"] is False and r["inside"], (name, r)
            assert r["gap_title"] >= 0, (name, r)                          # caption starts below the axis title
        draw(fig_k)
        r = pg.evaluate(k_js)
        assert len(r["tips"]) == len(r["pts"]) == 5
        assert max(abs(a - c) for a, c in zip(r["tips"], r["pts"])) < 10.0, r      # arrows end at their diamonds (was: hundreds of px away)
        draw(fig_h)
        r = pg.evaluate(heat_js)
        # current cell = MeOH column (right half of the plot), 40 degC row (middle of three rows)
        assert abs(r["left"] - (r["x0"] + r["w"] / 2)) < 6 and abs(r["right"] - (r["x0"] + r["w"])) < 6, r
        assert abs((r["top"] + r["bottom"]) / 2 - (r["y0"] + r["h"] / 2)) < 6, r
        b.close()


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\n{len(fns)} viz tests passed")
