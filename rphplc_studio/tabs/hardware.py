"""Tab 5 - Column & hardware: six lazily rendered sections (only the selected one is computed).

Sections
--------
1. Efficiency (van Deemter)   Knox-type plate height vs flow per solute class, what-if on flow/temperature, levers for proteins.
2. Particle size & pressure   N ~ L/dp and dP ~ 1/dp^2 verified by simulation at constant linear velocity.
3. Dwell & extra-column       gradient delay t_D = V_D/F, extra-column variance, 4.6 vs 2.1 mm columns on two system presets.
4. Pore size                  Renkin hindrance K_d(MW, pore) and the efficiency cost of narrow pores (retention loss NOT modelled).
5. Viscosity & pressure       viscosity of ACN/MeOH/IPA-water mixtures, the pressure trace of the current run, organic x temperature.
6. Peak width budget          variance budget of the current run and the effect of removing each broadening source.

Design rules followed here
--------------------------
* ``ctx`` is never mutated.  Every what-if builds a modified ``Method`` (``Method.replace`` / ``dataclasses.replace`` on the
  column or detector), re-derives the analytes with ``ctx.builder`` and calls ``engine.simulate``.
* Interactive blocks are ``@st.fragment`` functions, so moving a slider reruns only that block.  Widget keys carry a short hash
  of the sidebar quantities their defaults come from, so they reset when the sidebar baseline changes.
* Sweeps are cached with ``st.cache_data`` using explicit string keys built from ``repr(method)`` and the analyte parameters
  (engine objects are passed in ``_``-prefixed arguments, which Streamlit does not hash).
* All numbers are teaching-grade model output (Knox-type plate heights, Darcy pressure, first-order dispersion theory).
"""
from __future__ import annotations

import dataclasses
import hashlib
import html
import math
import traceback
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from rplc import engine, learn, phases, theme, viz
from rplc import physics as ph
from ui import callout, fmt_k, kpi_grid, pills, section_title

SECTIONS: List[Tuple[str, str]] = [
    ("Efficiency (van Deemter)", "sec_efficiency"),
    ("Particle size & pressure", "sec_particle"),
    ("Dwell & extra-column", "sec_dwell"),
    ("Pore size", "sec_pore"),
    ("Viscosity & pressure", "sec_viscosity"),
    ("Peak width budget", "sec_budget"),
]

DP_OPTIONS = (1.7, 2.0, 2.5, 2.7, 3.0, 3.5, 5.0, 7.0, 10.0)            # particle sizes (um)
L_OPTIONS = (30.0, 50.0, 75.0, 100.0, 150.0, 250.0, 300.0)             # column lengths (mm)
ID_OPTIONS = (1.0, 2.1, 3.0, 4.6, 10.0, 21.2)                          # inner diameters (mm)
PORE_OPTIONS = (100.0, 130.0, 300.0, 1000.0)                           # pore sizes (Angstrom)
KIND_NAME = {"small": "small molecule", "peptide": "peptide", "protein": "protein"}
ORG_COLORS = {"ACN": "#0072B2", "MeOH": "#D55E00", "IPA": "#009E73"}
C_NOW, C_NEW = "#7B8794", theme.TEAL


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _esc(x: Any) -> str:
    return html.escape(str(x))


def _fin(x: Any) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def _num(x: Any, nd: int = 2, suffix: str = "") -> str:
    return f"{float(x):.{nd}f}{suffix}" if _fin(x) else "n/a"


def _nearest(options: Sequence[float], v: float) -> float:
    return float(min(options, key=lambda o: abs(float(o) - float(v))))


def _wk(prefix: str, *parts: Any) -> str:
    """Widget key that changes when the sidebar quantities the widget defaults come from change."""
    h = hashlib.md5("|".join(map(str, parts)).encode(), usedforsecurity=False).hexdigest()[:6]
    return f"hardware_{prefix}_{h}"


def _say(kind: str, title: str, body: str) -> None:
    st.markdown(callout(kind, title, body), unsafe_allow_html=True)


def _intro(text: str) -> None:
    _say("info", "What to notice", text)


def _try(text: str) -> None:
    _say("tip", "Try this", text)


def _note(text: str) -> None:
    st.markdown(f'<div class="caption-note"><b>Model note.</b> {text}</div>', unsafe_allow_html=True)


def _title(text: str) -> None:
    st.markdown(section_title(text), unsafe_allow_html=True)


def _plot(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, key=f"hardware_{key}", config={"displaylogo": False}, width="stretch")


def _df(df: pd.DataFrame, fmt: Optional[Dict[str, str]] = None, height: Optional[int] = None) -> None:
    cfg = {c: st.column_config.NumberColumn(c, format=f) for c, f in (fmt or {}).items() if c in df.columns}
    kw: Dict[str, Any] = dict(hide_index=True, width="stretch", column_config=cfg)
    if height:
        kw["height"] = height
    st.dataframe(df, **kw)


def _style(fig: go.Figure, title: str, height: int = 430, x_title: str = "", y_title: str = "", legend: bool = True) -> go.Figure:
    fig.update_layout(**theme.plotly_layout("", height, legend))
    fig.update_layout(title=dict(text=title, x=0.0, xanchor="left", y=0.98, yanchor="top", font=dict(size=15, color=theme.INK_HEADING)),
                      margin=dict(l=65, r=30, t=88, b=55),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0.0, font=dict(size=12)))
    fig.update_xaxes(title_text=x_title, showline=True, ticks="outside")
    fig.update_yaxes(title_text=y_title, showline=True, ticks="outside")
    return fig


@st.cache_data(show_spinner=False, max_entries=96)
def _memo(key: str, _compute: Callable[[], Any]) -> Any:
    """Cache a pure computation under an explicit string key (``_compute`` is not hashed)."""
    return _compute()


def _akey(analytes: Sequence[engine.Analyte]) -> str:
    return ";".join(
        f"{a.name}|{a.log_kw:.6g}|{a.S:.5g}|{a.mw:.6g}|{a.kind}|{a.tailing_s:g}|{a.amount_nmol:.5g}|{a.epsilon:.5g}|"
        f"{int(bool(a.meta.get('void_marker')))}" for a in analytes)


def _ck(ctx, *parts: Any) -> str:
    """Explicit cache key: the current method, the analytes under it and any extra parameters."""
    return "|".join([repr(ctx.method), _akey(ctx.analytes), str(ctx.column_key), str(ctx.instrument_key), *[str(p) for p in parts]])


# --------------------------------------------------------------------------- #
# What-if machinery (never mutates ctx)
# --------------------------------------------------------------------------- #
def _scaled(g: engine.Gradient, f: float) -> engine.Gradient:
    return engine.Gradient([(t * f, b) for t, b in g.points])


def _variant(ctx, *, column: Optional[dict] = None, cv_scale: bool = False, no_tail: bool = False, **method_kw):
    """(method, analytes, simulation) of the current method with changes.

    ``column``: fields of ``engine.Column`` to replace; ``method_kw``: fields of ``engine.Method`` (flow_mL_min, temp_C,
    dwell_mL, sigma_ec_uL, detector, inj_uL, sample_phi, ...).  ``cv_scale`` stretches the gradient (and a run-time override)
    by t0_new / t0_old, i.e. keeps the gradient identical in column volumes.
    """
    m = ctx.method
    m2 = m
    if column:
        m2 = m2.replace(column=dataclasses.replace(m.column, **column))
    if method_kw:
        m2 = m2.replace(**method_kw)
    if cv_scale and m.t0_min > 0 and m2.t0_min > 0:
        f = m2.t0_min / m.t0_min
        if abs(f - 1.0) > 1e-9:
            m2 = m2.replace(gradient=_scaled(m.gradient, f),
                            run_time_min=None if m.run_time_min is None else m.run_time_min * f)
    an = ctx.builder(m2)
    if no_tail:
        an = [dataclasses.replace(a, tailing_s=0.0) for a in an]
    return m2, an, engine.simulate(m2, an)


def _retained(sim: engine.Simulation, an: Sequence[engine.Analyte]) -> List[int]:
    """Indices of eluted, finite, non-void analytes in order of elution (falls back to void markers if nothing else)."""
    ok = [i for i in range(len(an)) if bool(sim.eluted[i]) and _fin(sim.t_R[i]) and _fin(sim.sigma_t[i])]
    ret = [i for i in ok if not an[i].meta.get("void_marker")]
    return sorted(ret or ok, key=lambda i: float(sim.t_R[i]))


def _metrics(m: engine.Method, an: Sequence[engine.Analyte], sim: engine.Simulation) -> Dict[str, float]:
    """Scalar summary of one simulation (all peak widths are standard deviations sigma in seconds)."""
    nan = float("nan")
    ret = _retained(sim, an)
    out: Dict[str, float] = dict(n=len(ret), t0=float(m.t0_min), tD=float(m.t_dwell_min), run=float(sim.run_time), flow=float(m.flow_mL_min),
                                 pc=float(sim.peak_capacity), min_rs=float(sim.min_rs), pmax=float(np.max(sim.pressure_trace(n=240)[1])),
                                 first=-1, sig_first=nan, sig_mean=nan, sig_last=nan, h=nan, N=nan, t_first=nan, ec_share=nan)
    if ret:
        sig = np.asarray([sim.sigma_t[i] for i in ret]) * 60.0
        hbar = float(np.mean([sim.h_eff[i] for i in ret]))
        i0 = ret[0]
        out.update(first=i0, sig_first=float(sig[0]), sig_mean=float(sig.mean()), sig_last=float(sig[-1]), h=hbar,
                   N=m.column.length_mm * 1e3 / (hbar * m.column.dp_um), t_first=float(sim.t_R[i0]),
                   ec_share=float((sim.sigma_ec ** 2 + sim.sigma_det ** 2) / max(sim.sigma_t[i0] ** 2, 1e-30)))
    return out


def _pressure_limit(ctx) -> float:
    try:
        return float(phases.pressure_limit_bar(ctx.column_key, ctx.instrument_key))
    except Exception:  # noqa: BLE001 - unknown keys must not break the tab
        return 400.0


def _p_colour(p: float, lim: float) -> str:
    return "red" if p > lim else ("amber" if p > 0.8 * lim else "green")


def _none_eluted() -> None:
    _say("warn", "Nothing elutes in this run",
         "No analyte leaves the column within the run time, so there are no peak widths to compare. Raise the final %B, lengthen the "
         "gradient or the run time in the sidebar (<b>Gradient &amp; injection</b>).")


# =========================================================================== #
# 1. Efficiency (van Deemter)
# =========================================================================== #
def _knox_rows(ctx) -> List[dict]:
    """Representative analyte of every solute class (same choice as viz.fig_van_deemter) with Knox quantities now and at the optimum."""
    m, an, sim = ctx.method, ctx.analytes, ctx.sim
    col, F0 = m.column, float(m.flow_mL_min)
    ke = np.where(np.isfinite(sim.k_e), sim.k_e, 0.0)
    phie = np.where(np.isfinite(sim.phi_e), sim.phi_e, float(m.phi_inlet(0.0)))
    wide = np.geomspace(F0 * 1e-3, F0 * 30.0, 800)
    out = []
    for kind in ("small", "peptide", "protein"):
        mem = sorted((i for i, a in enumerate(an) if a.kind == kind), key=lambda i: ke[i])
        if not mem:
            continue
        i = mem[len(mem) // 2]
        a = an[i]
        D = float(ph.diffusion_cm2_s(a.mw, a.kind, phie[i], m.temp_C, m.organic))
        kd = float(ph.pore_diffusion_hindrance(a.mw, col.pore_A))

        def h_at(F, a=a, D=D, kd=kd, k=float(ke[i])):
            nu = m.u0_cm_s * np.asarray(F, dtype=float) / F0 * col.dp_um * 1e-4 / D
            return nu, np.asarray(ph.reduced_plate_height(nu, k, a.kind, kd))

        _, hw = h_at(wide)
        j = int(np.argmin(hw))
        nu0, h0 = h_at(F0)
        nuo, ho = h_at(wide[j])
        _, h2 = h_at(2.0 * F0)
        out.append(dict(kind=kind, name=a.name, mw=float(a.mw), D=D, kd=kd, k=float(ke[i]), F0=F0, nu0=float(nu0), h0=float(h0),
                        Fo=float(wide[j]), nuo=float(nuo), ho=float(ho), h2=float(h2), edge=j in (0, len(wide) - 1)))
    return out


def _knox_df(rows: List[dict], col: engine.Column) -> pd.DataFrame:
    recs = []
    for r in rows:
        for state, F, nu, h in (("current flow", r["F0"], r["nu0"], r["h0"]), ("at optimum", r["Fo"], r["nuo"], r["ho"])):
            H = h * col.dp_um
            recs.append({"Class": KIND_NAME.get(r["kind"], r["kind"]), "Analyte": r["name"], "State": state, "Flow (mL/min)": F, "ν": nu,
                         "h": h, "H (µm)": H, "N": col.length_mm * 1e3 / H, "D_m (10⁻⁶ cm²/s)": r["D"] * 1e6, "K_d (pores)": r["kd"],
                         "k at elution": fmt_k(r["k"])})
    return pd.DataFrame(recs)


def _flow_range(ctx) -> Tuple[float, float]:
    lo, hi = phases.COLUMNS.get(ctx.column_key, {}).get("flow_range", (0.05, 5.0))
    return float(lo), float(hi)


def _lever_rows(ctx) -> Optional[Tuple[str, List[dict]]]:
    m, an, sim = ctx.method, ctx.analytes, ctx.sim
    cand = [i for i in range(len(an)) if bool(sim.eluted[i]) and _fin(sim.t_R[i]) and not an[i].meta.get("void_marker")]
    if not cand:
        return None
    i = max(cand, key=lambda j: an[j].mw)
    tmax = float(phases.COLUMNS.get(ctx.column_key, {}).get("max_temp_C", 90.0))
    scen: List[Tuple[str, Optional[dict]]] = [("Current method", None),
                                             ("Flow ÷ 2 (same gradient in column volumes)", dict(flow_mL_min=m.flow_mL_min / 2.0, cv_scale=True))]
    t2 = min(m.temp_C + 20.0, tmax)
    if t2 > m.temp_C + 1.0:
        scen.append((f"Temperature {m.temp_C:g} → {t2:g} °C", dict(temp_C=t2)))
    if m.column.pore_A < 300.0:
        scen.append((f"Pore size {m.column.pore_A:g} → 300 Å", dict(column=dict(pore_A=300.0))))
    rows = []
    for label, kw in scen:
        m2, an2, s2 = (m, an, sim) if kw is None else _variant(ctx, **kw)
        h = float(s2.h_eff[i])
        rows.append({"Change": label, "h (reduced, mean along the band path)": h, "N": m2.column.length_mm * 1e3 / (h * m2.column.dp_um),
                     "σ (s)": float(s2.sigma_t[i] * 60.0), "Peak capacity (whole sample)": float(s2.peak_capacity), "Run time (min)": float(s2.run_time),
                     "Max ΔP (bar)": float(np.max(s2.pressure_trace(n=240)[1]))})
    return f"{an[i].name} ({an[i].mw:,.0f} Da)", rows


def _fig_widths(cur, new) -> go.Figure:
    fig = go.Figure()
    for (m, an, sim), name, color, sym, dash in ((cur, "Current method", C_NOW, "circle", "dot"), (new, "What-if", C_NEW, "diamond", "solid")):
        ret = _retained(sim, an)
        if not ret:
            continue
        fig.add_trace(go.Scatter(x=[sim.t_R[i] for i in ret], y=[sim.w4[i] * 60.0 for i in ret], mode="lines+markers", name=name,
                                 text=[an[i].name for i in ret], line=dict(color=color, width=2, dash=dash), marker=dict(color=color, size=9, symbol=sym),
                                 hovertemplate="<b>%{text}</b><br>t_R = %{x:.2f} min<br>4σ width = %{y:.1f} s<extra>" + name + "</extra>"))
    _style(fig, "Peak width (4σ, s) against retention time", 380, "Retention time (min)", "Peak width 4σ (s)")
    fig.update_yaxes(rangemode="tozero")
    return fig


@st.fragment
def _flow_lab(ctx) -> None:
    m = ctx.method
    F0, T0 = float(m.flow_mL_min), float(m.temp_C)
    lo, hi = _flow_range(ctx)
    lo, hi = min(lo, F0), max(hi, F0)
    if hi - lo < 1e-9:
        hi = lo * 1.5 + 0.01
    tmax = max(float(phases.COLUMNS.get(ctx.column_key, {}).get("max_temp_C", 90.0)), T0, 16.0)
    key = _wk("fl", ctx.column_key, F0, T0)
    _title("What-if: flow and temperature (re-simulated)")
    c1, c2, c3 = st.columns([2, 2, 3])
    step = float(10 ** (math.floor(math.log10(max(F0, 1e-3))) - 2))
    F = c1.slider("Flow (mL/min)", float(lo), float(hi), F0, step=step, format="%.3f", key=key + "_F")
    T = c2.slider("Column temperature (°C)", 15.0, float(tmax), T0, step=1.0, key=key + "_T")
    keep = c3.checkbox("Same gradient in column volumes (t_G scales with 1/flow)", True, key=key + "_cv",
                       help="Isolates efficiency: retention (%B at elution) stays the same and only the peak widths change.")
    cur = (m, ctx.analytes, ctx.sim)
    new = _variant(ctx, flow_mL_min=float(F), temp_C=float(T), cv_scale=bool(keep))
    mc, mn = _metrics(*cur), _metrics(*new)
    lim = _pressure_limit(ctx)
    rs_col = "slate" if not _fin(mn["min_rs"]) else ("green" if mn["min_rs"] >= 1.5 else ("amber" if mn["min_rs"] >= 1.0 else "red"))
    st.markdown(kpi_grid([
        ("Dead time t₀", f"{mn['t0']:.2f}", "min", f"current {mc['t0']:.2f}", "teal"),
        ("Max pressure", f"{mn['pmax']:.0f}", "bar", f"current {mc['pmax']:.0f} · limit {lim:g}", _p_colour(mn["pmax"], lim)),
        ("Run time", f"{mn['run']:.1f}", "min", f"current {mc['run']:.1f}", "indigo"),
        ("Mean peak σ", _num(mn["sig_mean"]), "s", f"current {_num(mc['sig_mean'])}", "teal"),
        ("Peak capacity", _num(mn["pc"], 0), "", f"current {_num(mc['pc'], 0)}", "indigo"),
        ("Critical Rs", _num(mn["min_rs"]), "", f"current {_num(mc['min_rs'])}", rs_col),
    ]), unsafe_allow_html=True)
    if not keep and abs(F - F0) > 1e-9:
        _say("info", "Gradient time left unchanged",
             "Flow changes t₀ but not t_G, so the gradient is now steeper or shallower <i>in column volumes</i> and retention shifts as well. "
             "Tick the box to look at efficiency alone.")
    if mn["n"] == 0:
        _none_eluted()
    else:
        _plot(_fig_widths(cur, new), "flow_widths")
    if abs(F - F0) > 1e-9 or abs(T - T0) > 1e-9:
        if st.button("Apply this flow and temperature to the sidebar", key=key + "_apply"):
            st.session_state["_pending"] = {"flow": float(F), "temp_C": float(T)}
            st.rerun()


def sec_efficiency(ctx) -> None:
    m, col = ctx.method, ctx.method.column
    _intro("Plate height H = L/N is the column length needed per theoretical plate, so <b>lower is better</b>. Each solute class has its own "
           "minimum (star); the larger the solute, the further left it sits, and the dashed line (your flow) shows how far from it you run.")
    _plot(_memo(_ck(ctx, "vdm"), lambda: viz.fig_van_deemter(ctx.method, ctx.analytes)), "vdm_fig")
    rows = _knox_rows(ctx)
    if rows:
        _title("Plate number, plate height and reduced velocity at your flow and at the optimum")
        _df(_knox_df(rows, col), {"Flow (mL/min)": "%.3f", "ν": "%.1f", "h": "%.2f", "H (µm)": "%.1f", "N": "%d",
                                  "D_m (10⁻⁶ cm²/s)": "%.2f", "K_d (pores)": "%.2f"})
        lo, hi = _flow_range(ctx)
        items = []
        for r in rows:
            extra = ""
            far = r["h0"] / r["ho"] >= 1.5
            if r["Fo"] < lo:
                extra = (f" That optimum is below the lowest flow of this column preset ({lo:g} mL/min)" +
                         (", so heat, wide pores and smaller particles are the practical levers." if far else ", but you are already close to the minimum."))
            elif r["Fo"] > hi:
                extra = f" That optimum is above the highest flow of this column preset ({hi:g} mL/min)."
            if r["edge"]:
                extra += " (The optimum lies at the edge of the searched range.)"
            items.append(f"<li><b>{KIND_NAME.get(r['kind'], r['kind'])}</b> ({_esc(r['name'])}, {r['mw']:,.0f} Da): at {r['F0']:g} mL/min "
                         f"ν = {r['nu0']:.0f} against ν ≈ {r['nuo']:.1f} at the optimum ({r['Fo']:.3g} mL/min). H is {r['h0'] / r['ho']:.1f}× its minimum, "
                         f"and doubling the flow would change H by {100 * (r['h2'] / r['h0'] - 1):+.0f} %.{extra}</li>")
        st.markdown(callout("info", "Reading the table", "<ul style='margin:2px 0 0 18px'>" + "".join(items) + "</ul>"), unsafe_allow_html=True)
        st.markdown(callout(
            "tip", "Why large solutes such as proteins sit high on the curve",
            "Three things add up in the model. <b>Diffusion:</b> for peptides and proteins D<sub>m</sub> ∝ T/(η·M<sup>1/3</sup>) (Young et al. 1980), so a large solute has a small D<sub>m</sub> and a large "
            "reduced velocity ν = u·d<sub>p</sub>/D<sub>m</sub> at ordinary flow (see the D<sub>m</sub> and ν columns). <b>Pores:</b> the intraparticle term grows as 1/K<sub>d</sub> "
            "when the solute is hindered in narrow pores (K<sub>d</sub> column; see <i>Pore size</i>). <b>Kinetics:</b> the protein class has a larger stationary-phase term "
            "c<sub>s</sub> in the Knox constants. The remedies follow: more heat (higher D<sub>m</sub>, lower viscosity), lower flow, wide pores, smaller or core-shell "
            "particles (shorter diffusion path)."), unsafe_allow_html=True)
    with st.expander("The equation and the model constants"):
        st.latex(r"h=\frac{H}{d_p}=A\,\nu^{1/3}+\frac{B}{\nu}+\Big(\frac{c_m}{K_d}+c_s\Big(\frac{k}{1+k}\Big)^2\Big)\nu,"
                 r"\qquad \nu=\frac{u\,d_p}{D_m},\qquad N=\frac{L}{H}=\frac{L}{h\,d_p}")
        knox = getattr(ph, "_KNOX", {})
        if knox:
            body = "".join(f"<tr><td>{KIND_NAME.get(k, k)}</td>" + "".join(f"<td>{v:g}</td>" for v in vals) + "</tr>" for k, vals in knox.items())
            st.markdown(f'<table class="simple"><tr><th>Class</th><th>A</th><th>B</th><th>c<sub>m</sub></th><th>c<sub>s</sub></th></tr>{body}</table>',
                        unsafe_allow_html=True)
        st.caption("Generic engineering constants per solute class (rplc/physics.py), not fitted to any particular column. "
                   "N here is the isocratic plate number at the elution k; gradient peaks are narrower than that suggests (band compression).")
    _flow_lab(ctx)
    lev = _memo(_ck(ctx, "levers"), lambda: _lever_rows(ctx))
    if lev:
        _title(f"Levers for the largest solute here: {lev[0]}")
        _df(pd.DataFrame(lev[1]), {"h (reduced, mean along the band path)": "%.2f", "N": "%d", "σ (s)": "%.2f", "Peak capacity (whole sample)": "%.0f",
                                    "Run time (min)": "%.1f", "Max ΔP (bar)": "%.0f"})
        st.caption("Full gradient simulations (not the isocratic table above). σ is in seconds, so it grows when the whole run is stretched; compare h, N and peak capacity instead. "
                   "Halving the flow costs run time; heating is free but limited by the column and analyte stability; a pore change affects efficiency only.")
    _try("In the sidebar raise <b>Temperature (°C)</b> by 20 °C (if your column and analyte allow): D<sub>m</sub> rises, ν falls, the curves move down and to the "
         "right and the optimum shifts to a higher flow. Or lower <b>Flow (mL/min)</b> and watch ν in the table fall toward 3.")
    _note("Plate heights come from a Knox-type equation with generic constants; real columns differ, and the model likely flatters absolute peak widths "
          "(see <i>Validation &amp; scope</i>).")


# =========================================================================== #
# 2. Particle size & pressure
# =========================================================================== #
def _dp_sweep(ctx, dps: Sequence[float], L: float, ID: float, F: float) -> pd.DataFrame:
    rows = []
    for d in dps:
        m2, an2, s2 = _variant(ctx, column=dict(dp_um=float(d), length_mm=float(L), id_mm=float(ID)), flow_mL_min=float(F), cv_scale=True)
        met = _metrics(m2, an2, s2)
        rows.append(dict(dp=float(d), N=met["N"], invh=met["N"] * d / (L * 1e3) if _fin(met["N"]) else float("nan"), P=met["pmax"],
                         Pdp2=met["pmax"] * d * d, Pc=met["pc"], run=met["run"], sig=met["sig_mean"]))
    return pd.DataFrame(rows)


def _nice_ticks(lo: float, hi: float) -> List[float]:
    """1-2-5 tick values covering [lo, hi] for a log axis."""
    out = []
    mult = (1, 2, 3, 5, 7) if hi / lo < 12 else (1, 2, 5)
    for e in range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 1):
        out += [m * 10.0 ** e for m in mult if lo * 0.85 <= m * 10.0 ** e <= hi * 1.15]
    return out


def _kfmt(v: float) -> str:
    return f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"


def _fig_dp(df: pd.DataFrame, dp_sel: float, lim: float) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.13,
                        subplot_titles=("Plate number N of the column", "Column back-pressure (maximum of the run)"))
    sel = df[np.isclose(df["dp"], dp_sel)]
    ok = df[df["N"].notna()]
    fig.add_trace(go.Scatter(x=ok["dp"], y=ok["N"], mode="lines+markers", name="Simulated N", line=dict(color=theme.TEAL, width=2.6),
                             marker=dict(size=8), hovertemplate="d<sub>p</sub> = %{x:g} µm<br>N = %{y:,.0f}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["dp"], y=df["P"], mode="lines+markers", name="Simulated ΔP",
                             line=dict(color=theme.PRESSURE_COLOR, width=2.6), marker=dict(size=8),
                             hovertemplate="d<sub>p</sub> = %{x:g} µm<br>ΔP = %{y:,.0f} bar<extra></extra>"), row=1, col=2)
    if len(sel) and _fin(sel["N"].iloc[0]):
        n0, p0 = float(sel["N"].iloc[0]), float(sel["P"].iloc[0])
        grid = np.geomspace(df["dp"].min(), df["dp"].max(), 40)
        fig.add_trace(go.Scatter(x=grid, y=n0 * dp_sel / grid, mode="lines", name="N ∝ 1/d<sub>p</sub> (constant h)",
                                 line=dict(color=C_NOW, dash="dot", width=1.8), hoverinfo="skip"), row=1, col=1)
        fig.add_trace(go.Scatter(x=grid, y=p0 * (dp_sel / grid) ** 2, mode="lines", name="ΔP ∝ 1/d<sub>p</sub>²",
                                 line=dict(color=C_NOW, dash="dash", width=1.8), hoverinfo="skip"), row=1, col=2)
        for c, yv in ((1, n0), (2, p0)):
            fig.add_trace(go.Scatter(x=[dp_sel], y=[yv], mode="markers", name="Selected", showlegend=(c == 1),
                                     marker=dict(size=15, symbol="star", color=theme.AMBER, line=dict(color="#FFFFFF", width=1.5)),
                                     hovertemplate="selected<extra></extra>"), row=1, col=c)
    fig.add_hline(y=lim, row=1, col=2, line=dict(color=theme.INK_STRONG, width=1.4, dash="dash"))
    fig.add_annotation(xref="x2 domain", yref="y2", x=0.98, y=math.log10(lim), xanchor="right", yanchor="bottom", showarrow=False,
                       text=f"instrument limit {lim:g} bar", font=dict(size=11, color=theme.INK_STRONG))
    xt = sorted({v for v in (1.7, 2.0, 3.0, 5.0, 7.0, 10.0) if df["dp"].min() * 0.99 <= v <= df["dp"].max() * 1.01} | {float(dp_sel), float(df["dp"].min()), float(df["dp"].max())})
    xt = [v for i, v in enumerate(xt) if i == 0 or v / xt[i - 1] > 1.18]
    for c, (col_vals, lab) in enumerate(((df["N"].dropna(), "N (plates)"), (pd.concat([df["P"], pd.Series([lim])]).dropna(), "ΔP (bar)")), start=1):
        fig.update_xaxes(type="log", tickmode="array", tickvals=xt, ticktext=[f"{v:g}" for v in xt], tickangle=0, title_text="Particle size d<sub>p</sub> (µm)",
                         showline=True, ticks="outside", row=1, col=c)
        yt = _nice_ticks(float(col_vals.min()), float(col_vals.max())) if len(col_vals) and float(col_vals.min()) > 0 else []
        fig.update_yaxes(type="log", title_text=lab, showline=True, ticks="outside", row=1, col=c,
                         **(dict(tickmode="array", tickvals=yt, ticktext=[_kfmt(v) for v in yt]) if yt else {}))
    fig.update_layout(**theme.plotly_layout("", 470, True))
    fig.update_layout(margin=dict(l=70, r=30, t=60, b=115), legend=dict(orientation="h", yanchor="top", y=-0.27, xanchor="left", x=0.0, font=dict(size=12)))
    for ann in fig.layout.annotations[:2]:
        ann.update(font=dict(size=13, color=theme.INK_HEADING))
    return fig


@st.fragment
def _particle_lab(ctx) -> None:
    m, col = ctx.method, ctx.method.column
    F0 = float(m.flow_mL_min)
    key = _wk("ps", ctx.column_key, col.length_mm, col.id_mm, col.dp_um, F0)
    dps = sorted(set(DP_OPTIONS) | {float(col.dp_um)})
    Ls = sorted(set(L_OPTIONS) | {float(col.length_mm)})
    IDs = sorted(set(ID_OPTIONS) | {float(col.id_mm)})
    fmt = lambda v: f"{v:g}"  # noqa: E731
    c1, c2, c3 = st.columns(3)
    dp = float(c1.select_slider("Particle size (µm)", options=dps, value=float(col.dp_um), format_func=fmt, key=key + "_dp"))
    L = float(c2.select_slider("Column length (mm)", options=Ls, value=float(col.length_mm), format_func=fmt, key=key + "_L"))
    ID = float(c3.select_slider("Inner diameter (mm)", options=IDs, value=float(col.id_mm), format_func=fmt, key=key + "_ID"))
    c4, c5 = st.columns([3, 2])
    const_u = c4.checkbox("Keep the linear velocity of the current method (flow scales with ID²)", True, key=key + "_cu")
    if const_u:
        F = F0 * (ID / col.id_mm) ** 2
        c5.markdown(f'<div class="caption-note" style="padding-top:6px">Flow = <b>{F:.3g} mL/min</b> (u₀ = {m.u0_cm_s * 10:.2f} mm/s)</div>', unsafe_allow_html=True)
    else:
        F = float(c5.number_input("Flow (mL/min)", 0.005, 200.0, F0, step=max(F0 / 20.0, 0.005), format="%.3f", key=key + "_F"))
    cur = _metrics(m, ctx.analytes, ctx.sim)
    m2, an2, s2 = _variant(ctx, column=dict(dp_um=dp, length_mm=L, id_mm=ID), flow_mL_min=float(F), cv_scale=True)
    new = _metrics(m2, an2, s2)
    try:
        lim = float(phases.pressure_limit_bar(None, ctx.instrument_key))
    except Exception:  # noqa: BLE001
        lim = 400.0
    ratio = lambda a, b: f"{a / b:.2f}× current" if _fin(a) and _fin(b) and b > 0 else "current n/a"  # noqa: E731
    st.markdown(kpi_grid([
        ("Dead time t₀", f"{new['t0']:.2f}", "min", f"current {cur['t0']:.2f}", "teal"),
        ("Back-pressure", f"{new['pmax']:.0f}", "bar", f"{ratio(new['pmax'], cur['pmax'])} · limit {lim:g} bar", _p_colour(new["pmax"], lim)),
        ("Plate number N", _num(new["N"], 0), "", f"{ratio(new['N'], cur['N'])} · from h_eff", "teal"),
        ("Peak capacity", _num(new["pc"], 0), "", f"current {_num(cur['pc'], 0)} · same gradient in column volumes", "indigo"),
        ("Run time", f"{new['run']:.1f}", "min", f"current {cur['run']:.1f}", "indigo"),
        ("Linear velocity u₀", f"{m2.u0_cm_s * 10:.2f}", "mm/s", f"current {m.u0_cm_s * 10:.2f}", "slate"),
    ]), unsafe_allow_html=True)
    if new["pmax"] > lim:
        _say("warn", f"Above the {lim:g} bar limit of the {ctx.instrument_key} preset",
             "This combination needs a UHPLC-class system, a lower flow, a shorter column or larger particles.")
    if _fin(new["ec_share"]) and new["ec_share"] > 0.25:
        _say("info", "Extra-column broadening is now significant",
             f"Dispersion of the system (injector, tubing, flow cell) makes up {100 * new['ec_share']:.0f} % of the variance of the first retained peak, so the "
             "plate number of the column is no longer what you observe. See <i>Dwell &amp; extra-column</i>.")
    if new["n"] == 0:
        _none_eluted()
    dps_all = sorted(set(DP_OPTIONS) | {dp, float(col.dp_um)})
    df = _memo(_ck(ctx, "dpsweep", L, ID, round(F, 6), tuple(dps_all)), lambda: _dp_sweep(ctx, dps_all, L, ID, F))
    _plot(_fig_dp(df, dp, lim), "dp_fig")
    show = df.rename(columns={"dp": "d_p (µm)", "N": "N (column)", "invh": "N·d_p/L = 1/h", "P": "Max ΔP (bar)", "Pdp2": "ΔP·d_p² (bar·µm²)",
                              "Pc": "Peak capacity", "run": "Run time (min)", "sig": "Mean σ (s)"})
    show.insert(0, "Selected", ["●" if abs(v - dp) < 1e-9 else "" for v in df["dp"]])
    _df(show, {"d_p (µm)": "%g", "N (column)": "%d", "N·d_p/L = 1/h": "%.3f", "Max ΔP (bar)": "%.0f", "ΔP·d_p² (bar·µm²)": "%.0f",
               "Peak capacity": "%.0f", "Run time (min)": "%.1f", "Mean σ (s)": "%.2f"})
    ok = df[df["N"].notna()]
    if len(ok) >= 2:
        spread = float((df["Pdp2"].max() - df["Pdp2"].min()) / df["Pdp2"].mean())
        lo_d, hi_d = ok.iloc[0], ok.iloc[-1]
        expo = math.log(lo_d["N"] / hi_d["N"]) / math.log(hi_d["dp"] / lo_d["dp"])
        st.markdown(callout(
            "ok", "Checking the scaling laws with the numbers above",
            f"<b>Pressure:</b> ΔP·d<sub>p</sub>² varies by {'less than 0.1' if spread < 1e-3 else f'only {100 * spread:.1f}'} % over the sweep, so ΔP ∝ L·u₀/d<sub>p</sub>² (Darcy / Kozeny-Carman; "
            f"u₀ and the eluent are the same). <b>Efficiency:</b> N = L/(h·d<sub>p</sub>) would scale exactly as 1/d<sub>p</sub> if h were constant; here N rises "
            f"{lo_d['N'] / hi_d['N']:.1f}× when d<sub>p</sub> falls {hi_d['dp'] / lo_d['dp']:.1f}× (fitted exponent {expo:.2f}), because at fixed linear velocity "
            "smaller particles also lower ν and so h itself: the further a solute sits to the right of its optimum (large solutes), the more it gains."),
            unsafe_allow_html=True)


def sec_particle(ctx) -> None:
    _intro("Efficiency and pressure pull in opposite directions: N ∝ L/d<sub>p</sub> grows as particles shrink, but the back-pressure grows as 1/d<sub>p</sub>². "
           "Everything below is computed at the <b>same linear velocity</b> and the <b>same gradient in column volumes</b> as your current method.")
    _particle_lab(ctx)
    st.markdown(
        '<div class="caption-note" style="margin-top:6px">System dispersion (extra-column σ, dwell volume) is kept at the current instrument values, so the '
        '<i>peak capacity</i> includes it while <i>N</i> is the column alone. Flow resistance Φ and porosity are those of the current column preset; real '
        'packings differ and pressure is good to about ±30 %.</div>', unsafe_allow_html=True)
    _try("Choose <b>1.7</b> µm with the same length and keep the box ticked: N rises, but so does ΔP by about (d<sub>p,now</sub>/1.7)². If the bar is red, untick the box and lower "
         "the flow, or shorten the column. To apply a geometry to the real run use the sidebar <b>Column</b> list (UHPLC presets) or <b>Advanced column geometry</b> "
         "(<b>Particle size (µm)</b>, <b>Length (mm)</b>).")
    _note("Plate numbers come from the engine's mean reduced plate height h along each band's path (N = L/(h·d<sub>p</sub>)); gradient peaks are narrower than an isocratic "
          "N would suggest. Absolute values are teaching-grade.")


# =========================================================================== #
# 3. Dwell & extra-column
# =========================================================================== #
def _fig_overlay(ideal, new) -> Optional[go.Figure]:
    (m0, an0, s0), (m2, an2, s2) = ideal, new
    ret = _retained(s2, an2)[:3]
    if not ret:
        return None
    smax = max(max(float(s0.sigma_t[i]), float(s2.sigma_t[i])) for i in ret)
    lo = max(0.0, min(float(s0.t_R[i]) for i in ret) - 8 * smax - 0.3)
    hi = max(float(s2.t_R[i]) for i in ret) + 8 * smax + 0.3
    t = np.linspace(lo, hi, 1400)
    first = ret[0]
    fig = go.Figure()
    for s, name, color, dash in ((s0, "Ideal system (no dwell, no extra-column)", C_NOW, "dot"), (s2, "What-if", C_NEW, "solid")):
        _, y = s.chromatogram(t, baseline=False)
        fig.add_trace(go.Scatter(x=t, y=y, mode="lines", name=f"{name}: σ of first peak = {s.sigma_t[first] * 60:.2f} s", line=dict(color=color, width=2.4, dash=dash),
                                 hovertemplate="t = %{x:.2f} min<br>%{y:.1f} mAU<extra></extra>"))
    _style(fig, "First retained peaks: ideal system against the what-if", 380, "Time (min)", "Signal (mAU)")
    fig.update_yaxes(rangemode="tozero")
    return fig


def _delay_table(ideal, new) -> pd.DataFrame:
    (m0, an0, s0), (m2, an2, s2) = ideal, new
    ok = sorted((i for i in range(len(an2)) if bool(s2.eluted[i]) and _fin(s2.t_R[i]) and _fin(s0.t_R[i])), key=lambda i: float(s2.t_R[i]))
    rows = []
    for i in ok:
        sg0, sg2 = float(s0.sigma_t[i] * 60), float(s2.sigma_t[i] * 60)
        rows.append({"Analyte": an2[i].name, "k at start": fmt_k(float(s2.k0[i])), "t_R ideal (min)": float(s0.t_R[i]), "t_R what-if (min)": float(s2.t_R[i]),
                     "Δ t_R (min)": float(s2.t_R[i] - s0.t_R[i]), "σ ideal (s)": sg0, "σ what-if (s)": sg2, "σ change (%)": 100.0 * (sg2 / sg0 - 1.0) if sg0 > 0 else float("nan")})
    return pd.DataFrame(rows)


@st.fragment
def _dwell_lab(ctx) -> None:
    m = ctx.method
    F, t0 = float(m.flow_mL_min), float(m.t0_min)
    hp, up = phases.INSTRUMENTS["HPLC"], phases.INSTRUMENTS["UHPLC"]
    presets = {"Current system": (float(m.dwell_mL), float(m.sigma_ec_uL)),
               "Conventional HPLC preset": (float(hp["dwell_mL"]), float(hp["sigma_ec_uL"])),
               "Low-dispersion UHPLC preset": (float(up["dwell_mL"]), float(up["sigma_ec_uL"]))}
    key0 = _wk("dw", ctx.column_key, ctx.instrument_key, m.dwell_mL, m.sigma_ec_uL, F)
    start = st.radio("Start the sliders from", list(presets), horizontal=True, key=key0 + "_start")
    d0, e0 = presets[start]
    key = key0 + f"_{list(presets).index(start)}"
    c1, c2 = st.columns(2)
    Vd = float(c1.slider("Dwell volume (mL)", 0.0, float(max(3.0, 2.0 * d0, 2.0 * m.dwell_mL)), d0, step=0.05, key=key + "_vd"))
    sec = float(c2.slider("Extra-column σ (µL)", 0.0, float(max(30.0, 1.5 * e0, 1.5 * m.sigma_ec_uL)), e0, step=0.5, key=key + "_sec",
                          help="Standard deviation of the injector + tubing + flow-cell volume. It comes from the Instrument preset in the sidebar."))
    ideal = _variant(ctx, dwell_mL=0.0, sigma_ec_uL=0.0)
    new = _variant(ctx, dwell_mL=Vd, sigma_ec_uL=sec)
    m2, an2, s2 = new
    met = _metrics(m2, an2, s2)
    tG = float(m.gradient.ramp_time())
    tD = Vd / F
    frac = tD / tG if tG > 0 else float("nan")
    info_f, warn_f = getattr(learn, "DWELL_INFO_FRAC", 0.10), getattr(learn, "DWELL_WARN_FRAC", 0.20)
    fcol = "slate" if not _fin(frac) else ("red" if frac > warn_f else ("amber" if frac > info_f else "green"))
    ec_col = "slate" if not _fin(met["ec_share"]) else ("red" if met["ec_share"] > 0.25 else ("amber" if met["ec_share"] > 0.10 else "green"))
    fname = _esc(an2[met["first"]].name) if met["first"] >= 0 else "no peak"
    st.markdown(kpi_grid([
        ("Gradient delay t_D", f"{tD:.2f}", "min", f"{Vd:g} mL ÷ {F:g} mL/min", "amber"),
        ("t_D / t₀", f"{tD / t0:.2f}", "", f"t₀ = {t0:.2f} min", "teal"),
        ("t_D / t_G", _num(100 * frac, 0, " %") if _fin(frac) else "n/a", "", f"t_G = {tG:g} min · advisor: info >{100 * info_f:.0f} %, warn >{100 * warn_f:.0f} %", fcol),
        ("Extra-column σ in time", f"{sec / 1000.0 / F * 60:.2f}", "s", f"{sec:g} µL ÷ {F:g} mL/min", "indigo"),
        ("Extra-column share", _num(100 * met["ec_share"], 0, " %") if _fin(met["ec_share"]) else "n/a", "", f"of the variance of the first peak ({fname})", ec_col),
    ]), unsafe_allow_html=True)
    if met["n"] == 0:
        _none_eluted()
    else:
        fig = _fig_overlay(ideal, new)
        if fig is not None:
            _plot(fig, "dwell_overlay")
        df = _delay_table(ideal, new)
        _df(df, {"t_R ideal (min)": "%.2f", "t_R what-if (min)": "%.2f", "Δ t_R (min)": "%+.2f", "σ ideal (s)": "%.2f", "σ what-if (s)": "%.2f", "σ change (%)": "%+.1f"}, height=260)
        late = df[df["Δ t_R (min)"].notna()]
        if len(late) >= 1 and tD > 0:
            st.caption(f"Reading the table: here Δ t_R runs from {late['Δ t_R (min)'].min():.2f} to {late['Δ t_R (min)'].max():.2f} min against t_D = {tD:.2f} min. In a gradient that only rises (the usual case) the shift is never "
                       "larger than t_D: solutes that leave while the column still sees the starting composition (the void marker, weakly retained peaks) shift less, strongly retained peaks "
                       "by about t_D, so the spacing of early peaks changes. 'Ideal' means V_D = 0 and σ_ec = 0 with everything else unchanged.")
    if abs(Vd - float(m.dwell_mL)) > 1e-9 and st.button("Apply this dwell volume to the sidebar", key=key + "_apply"):
        st.session_state["_pending"] = {"dwell_mL": Vd}
        st.rerun()
    _title("Where the delays come from")
    st.markdown(viz.svg_system_flow(m2), unsafe_allow_html=True)
    _title("Programmed gradient, column inlet and detector")
    _plot(_memo(_ck(ctx, "gradprog", round(Vd, 4), round(sec, 4)), lambda: viz.fig_gradient_program(s2)), "dwell_gradient")


def _narrow_bore(ctx) -> pd.DataFrame:
    m = ctx.method
    ID0, F0 = float(m.column.id_mm), float(m.flow_mL_min)
    rows = []
    for ID in (4.6, 2.1):
        for skey, sname in (("HPLC", "Conventional HPLC preset"), ("UHPLC", "Low-dispersion UHPLC preset")):
            inst = phases.INSTRUMENTS[skey]
            F = F0 * (ID / ID0) ** 2
            m2, an2, s2 = _variant(ctx, column=dict(id_mm=ID), flow_mL_min=F, inj_uL=float(m.inj_uL) * (ID / ID0) ** 2, dwell_mL=float(inst["dwell_mL"]),
                                   sigma_ec_uL=float(inst["sigma_ec_uL"]), detector=dataclasses.replace(m.detector, tau_s=float(inst["detector_tau_s"])), cv_scale=True)
            met = _metrics(m2, an2, s2)
            rows.append({"Column ID (mm)": ID, "System": sname, "Flow (mL/min)": F, "t₀ (min)": met["t0"], "t_D (min)": met["tD"], "σ_ec (s)": float(s2.sigma_ec * 60),
                         "σ first peak (s)": met["sig_first"], "Extra-column share (%)": 100 * met["ec_share"] if _fin(met["ec_share"]) else float("nan"),
                         "Peak capacity": met["pc"], "Critical Rs": met["min_rs"]})
    return pd.DataFrame(rows)


def sec_dwell(ctx) -> None:
    _intro("The programmed gradient reaches the column t<sub>D</sub> = V<sub>D</sub>/F late, and system dispersion adds σ<sub>ec</sub>² to every peak's variance. "
           "Both matter more as the column gets smaller, because flow (and therefore volume per second) falls with ID² while the system volumes stay the same.")
    _dwell_lab(ctx)
    _title("Why narrow-bore columns need low dwell and low extra-column volume (computed)")
    df = _memo(_ck(ctx, "narrow"), lambda: _narrow_bore(ctx))
    _df(df, {"Flow (mL/min)": "%.3f", "t₀ (min)": "%.2f", "t_D (min)": "%.2f", "σ_ec (s)": "%.2f", "σ first peak (s)": "%.2f",
             "Extra-column share (%)": "%.0f", "Peak capacity": "%.0f", "Critical Rs": "%.2f"})
    fig = go.Figure()
    for sysname, color in (("Conventional HPLC preset", C_NOW), ("Low-dispersion UHPLC preset", theme.TEAL)):
        d = df[df["System"] == sysname]
        fig.add_trace(go.Bar(x=[f"{v:g} mm column" for v in d["Column ID (mm)"]], y=d["Peak capacity"], name=sysname, marker=dict(color=color),
                             text=[f"{v:.0f}" for v in d["Peak capacity"]], textposition="outside", hovertemplate="%{x}<br>peak capacity %{y:.0f}<extra></extra>"))
    _style(fig, "Peak capacity of the same sample and gradient (column volumes) on two systems", 380, "", "Peak capacity")
    fig.update_layout(barmode="group", bargap=0.35)
    fig.update_yaxes(rangemode="tozero")
    c1, c2 = st.columns([3, 2])
    with c1:
        _plot(fig, "narrow_fig")
    with c2:
        try:
            a = df[(df["Column ID (mm)"] == 2.1) & (df["System"].str.startswith("Conv"))].iloc[0]
            b = df[(df["Column ID (mm)"] == 2.1) & (df["System"].str.startswith("Low"))].iloc[0]
            c = df[(df["Column ID (mm)"] == 4.6) & (df["System"].str.startswith("Conv"))].iloc[0]
            d = df[(df["Column ID (mm)"] == 4.6) & (df["System"].str.startswith("Low"))].iloc[0]
            st.markdown(callout(
                "info", "What the table shows",
                f"At the <b>same linear velocity</b> the 2.1 mm column runs at {a['Flow (mL/min)']:.2f} mL/min instead of {c['Flow (mL/min)']:.2f}: t<sub>0</sub> and the column's own peak width "
                f"(in time) are unchanged, but t<sub>D</sub> and σ<sub>ec</sub> grow by (4.6/2.1)² ≈ 4.8×. With the conventional preset the gradient reaches the 2.1 mm column "
                f"{a['t_D (min)']:.1f} min late (t<sub>0</sub> = {a['t₀ (min)']:.1f} min) and peak capacity is {a['Peak capacity']:.0f}, against {b['Peak capacity']:.0f} on the low-dispersion system "
                f"and {c['Peak capacity']:.0f} / {d['Peak capacity']:.0f} on the 4.6 mm column."), unsafe_allow_html=True)
        except (IndexError, KeyError):
            pass
        st.caption("Same particle size, length, pore size and sample; injection volume scaled with the column volume; dwell volume, σ_ec and detector τ taken from the generic "
                   "instrument presets of this app (not a specific instrument). 'Extra-column share' = (σ_ec² + σ_detector²) / σ² of the first retained peak.")
    _try("In the sidebar set <b>Instrument</b> to UHPLC and compare, or choose a 2.1 mm <b>Column</b> while the Instrument is still HPLC: the gradient arrives minutes late and early peaks "
         "broaden. The dwell volume can also be typed under <b>Injection, dwell volume, detector</b> (<b>Dwell volume (mL)</b>).")
    _note("σ<sub>ec</sub> and dwell are assumed typical values, not measured on your system. The dwell effect on retention is exact for the model; the broadening uses first-order dispersion theory.")


# =========================================================================== #
# 4. Pore size
# =========================================================================== #
def _fig_kd(ctx) -> go.Figure:
    col, an = ctx.method.column, ctx.analytes
    mw = np.geomspace(50.0, 3e6, 320)
    pores = sorted(set(PORE_OPTIONS) | {float(col.pore_A)})
    palette = {100.0: "#D55E00", 130.0: "#E69F00", 300.0: "#009E73", 1000.0: "#0072B2"}
    fig = go.Figure()
    for p in pores:
        cur = abs(p - col.pore_A) < 1e-9
        fig.add_trace(go.Scatter(x=mw, y=ph.pore_diffusion_hindrance(mw, p), mode="lines", name=f"{p:g} Å" + (" (current column)" if cur else ""),
                                 line=dict(color=palette.get(p, "#4D4D4D"), width=3.6 if cur else 1.9, dash="solid" if cur else "dash"),
                                 hovertemplate="M = %{x:,.0f} Da<br>K_d = %{y:.2f}<extra>" + f"{p:g} Å" + "</extra>"))
    fig.add_hline(y=0.5, line=dict(color="#B6C2CA", width=1, dash="dot"), annotation_text="K_d = 0.5: half the free diffusivity", annotation_position="bottom left",
                  annotation_font_size=11)
    good = [a for a in an if _fin(a.mw)]
    if good:
        kd = ph.pore_diffusion_hindrance([a.mw for a in good], col.pore_A)
        fig.add_trace(go.Scatter(x=[a.mw for a in good], y=kd, mode="markers", name=f"Your analytes on {col.pore_A:g} Å", text=[a.name for a in good],
                                 marker=dict(size=11, color=[a.color or theme.TEAL for a in good], line=dict(color="#111827", width=1.2)),
                                 hovertemplate="<b>%{text}</b><br>M = %{x:,.0f} Da<br>K_d = %{y:.2f}<extra></extra>"))
    _style(fig, "Hindrance of diffusion inside the pores (Renkin K_d) against molecular weight", 430, "Molecular weight (Da, log scale)", "K_d: pore diffusivity / free diffusivity")
    ticks = [100, 1e3, 1e4, 1e5, 1e6]
    fig.update_xaxes(type="log", range=[math.log10(50), math.log10(3e6)], tickmode="array", tickvals=ticks, ticktext=["100", "1 k", "10 k", "100 k", "1 M"])
    fig.update_yaxes(range=[0, 1.05])
    return fig


def _pore_compare(ctx, pores: Sequence[float]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    summ, per = [], {}
    for p in pores:
        m2, an2, s2 = _variant(ctx, column=dict(pore_A=float(p)))
        met = _metrics(m2, an2, s2)
        ret = _retained(s2, an2)
        kd = [float(ph.pore_diffusion_hindrance(an2[i].mw, p)) for i in ret]
        summ.append({"Pore (Å)": float(p), "Mean K_d": float(np.mean(kd)) if kd else float("nan"), "Mean h": met["h"], "N (column)": met["N"], "Mean σ (s)": met["sig_mean"],
                     "First peak σ (s)": met["sig_first"], "Peak capacity": met["pc"], "Critical Rs": met["min_rs"]})
        for i in ret:
            r = per.setdefault(an2[i].name, {"Analyte": an2[i].name, "MW (Da)": float(an2[i].mw)})
            r[f"K_d {p:g} Å"] = float(ph.pore_diffusion_hindrance(an2[i].mw, p))
            r[f"h {p:g} Å"] = float(s2.h_eff[i])
            r[f"σ {p:g} Å (s)"] = float(s2.sigma_t[i] * 60.0)
    return pd.DataFrame(summ), pd.DataFrame(list(per.values()))


@st.fragment
def _pore_lab(ctx) -> None:
    col = ctx.method.column
    st.markdown(section_title("What-if: the current sample on different pore sizes"), unsafe_allow_html=True)
    sel = st.multiselect("Compare pore sizes (Å)", PORE_OPTIONS, default=[100.0, 300.0], format_func=lambda v: f"{v:g} Å", key="hardware_pore_sel")
    pores = sorted(set(float(p) for p in sel) | {float(col.pore_A)})
    summ, per = _memo(_ck(ctx, "pores", tuple(pores)), lambda: _pore_compare(ctx, pores))
    if summ["Mean h"].isna().all():
        _none_eluted()
        return
    summ.insert(1, "Column", ["◄ current" if abs(p - col.pore_A) < 1e-9 else "" for p in summ["Pore (Å)"]])
    _df(summ, {"Pore (Å)": "%g", "Mean K_d": "%.2f", "Mean h": "%.2f", "N (column)": "%d", "Mean σ (s)": "%.2f", "First peak σ (s)": "%.2f",
               "Peak capacity": "%.0f", "Critical Rs": "%.2f"})
    if len(summ) >= 2:
        a, b = summ.iloc[0], summ.iloc[-1]
        if _fin(a["Mean h"]) and _fin(b["Mean h"]) and a["Pore (Å)"] != b["Pore (Å)"]:
            st.markdown(callout(
                "info", "Narrow against wide pores for this sample",
                f"Going from {a['Pore (Å)']:g} to {b['Pore (Å)']:g} Å lowers the mean reduced plate height from {a['Mean h']:.2f} to {b['Mean h']:.2f} "
                f"({100 * (b['Mean h'] / a['Mean h'] - 1):+.0f} %), the mean peak σ from {a['Mean σ (s)']:.2f} to {b['Mean σ (s)']:.2f} s and changes the peak capacity "
                f"from {a['Peak capacity']:.0f} to {b['Peak capacity']:.0f}. Retention is identical in all rows (see the model note)."), unsafe_allow_html=True)
    fig = go.Figure()
    palette = ["#D55E00", "#E69F00", "#009E73", "#0072B2", "#CC79A7"]
    for n, p in enumerate(pores):
        if f"h {p:g} Å" not in per.columns:
            continue
        d = per.sort_values("MW (Da)")
        cur = abs(p - col.pore_A) < 1e-9
        fig.add_trace(go.Scatter(x=d["MW (Da)"], y=d[f"h {p:g} Å"], mode="lines+markers", name=f"{p:g} Å" + (" (current)" if cur else ""), text=d["Analyte"],
                                 line=dict(color=palette[n % len(palette)], width=3 if cur else 1.8, dash="solid" if cur else "dash"), marker=dict(size=8),
                                 hovertemplate="<b>%{text}</b><br>M = %{x:,.0f} Da<br>h = %{y:.2f}<extra>" + f"{p:g} Å" + "</extra>"))
    _style(fig, "Reduced plate height h of each analyte (lower is better)", 400, "Molecular weight (Da, log scale)", "h (mean along the band path)")
    mws = [float(v) for v in per["MW (Da)"]] if len(per) else [100.0, 1e4]
    xt = _nice_ticks(min(mws) * 0.9, max(mws) * 1.1)
    fig.update_xaxes(type="log", tickmode="array", tickvals=xt, ticktext=[_kfmt(v) for v in xt])
    fig.update_yaxes(rangemode="tozero")
    c1, c2 = st.columns([3, 2])
    with c1:
        _plot(fig, "pore_h_fig")
    with c2:
        st.markdown(callout(
            "warn", "What is and is not modelled",
            "<b>Modelled:</b> restricted diffusion of the solute inside the pores (Renkin factor K<sub>d</sub> from the hydrodynamic radius, R<sub>h</sub> = 0.0878·M<sup>1/3</sup> nm), "
            "which raises the intraparticle mass-transfer term as 1/K<sub>d</sub> and so the plate height.<br><b>Not modelled:</b> loss of accessible surface, exclusion, lower retention, "
            "lower capacity and poorer recovery of proteins on 100 Å packings, and the lower surface area of wide pores (about one third at 300 Å for a fixed pore volume). "
            "The comparison therefore <i>favours</i> small pores."), unsafe_allow_html=True)
    if len(per):
        cols = ["Analyte", "MW (Da)"] + [c for c in per.columns if c not in ("Analyte", "MW (Da)")]
        with st.expander("Per-analyte table", expanded=False):
            _df(per[cols].sort_values("MW (Da)", ascending=False), {c: ("%.2f" if c.startswith(("K_d", "h ", "σ")) else "%.0f") for c in cols if c != "Analyte"}, height=300)


def sec_pore(ctx) -> None:
    _intro("A solute that is a sizeable fraction of the pore diameter diffuses slowly inside the particle, so the plate height rises. The curves show the hindrance factor "
           "K<sub>d</sub> (1 = free diffusion); your analytes sit on the curve of the <b>current column's</b> pore size.")
    _plot(_fig_kd(ctx), "kd_fig")
    _pore_lab(ctx)
    _try("Compare a protein sample (sidebar <b>Sample type</b>) on 100 Å and 300 Å packings (<b>Advanced column geometry ▸ Pore size (Å)</b>, or pick a wide-pore <b>Column</b> "
         "preset): the protein markers slide down the curve as the pores narrow, while small molecules and short peptides barely move.")
    _note("K<sub>d</sub> is a rigid-sphere/cylindrical-pore approximation clamped at 0.03; pore diameters are nominal and the hydrodynamic radius comes from the same diffusion law used elsewhere (accurate to "
          "roughly ±25 %).")


# =========================================================================== #
# 5. Viscosity & pressure
# =========================================================================== #
def _fig_viscosity(ctx) -> Tuple[go.Figure, Dict[str, Tuple[float, float, float, float]]]:
    m = ctx.method
    phis = np.linspace(0.0, 1.0, 201)
    fig = go.Figure()
    maxima: Dict[str, Tuple[float, float, float, float]] = {}
    pcts = [float(p[1]) for p in m.gradient.points]
    if max(pcts) - min(pcts) > 1e-9:
        x0, x1 = 100 * float(m.phi_from_pct(min(pcts))), 100 * float(m.phi_from_pct(max(pcts)))
        fig.add_vrect(x0=x0, x1=x1, fillcolor="#FDF8EF", opacity=0.9, line_width=0, layer="below")
        fig.add_annotation(x=0.5 * (x0 + x1), y=0.02, yref="paper", text="range covered by this gradient", showarrow=False,
                           yanchor="bottom", font=dict(size=11, color=theme.AMBER))
    for org, color in ORG_COLORS.items():
        eta = np.asarray(ph.viscosity_cP(phis, m.temp_C, org))
        j = int(np.argmax(eta))
        maxima[org] = (float(phis[j]), float(eta[j]), float(eta[0]), float(eta[-1]))
        cur = org == m.organic
        label = phases.ORGANICS.get(org, {}).get("label", org)
        fig.add_trace(go.Scatter(x=phis * 100, y=eta, mode="lines", name=label + (" (current)" if cur else ""), line=dict(color=color, width=3.6 if cur else 2.0, dash="solid" if cur else "dash"),
                                 hovertemplate="%{x:.0f} % organic<br>%{y:.2f} cP<extra>" + org + "</extra>"))
        fig.add_trace(go.Scatter(x=[phis[j] * 100], y=[eta[j]], mode="markers+text", showlegend=False, text=[f"{eta[j]:.2f} cP at {phis[j] * 100:.0f} %"], textposition="top center",
                                 textfont=dict(size=11, color=color), marker=dict(symbol="star", size=14, color=color, line=dict(color="#FFFFFF", width=1.3)),
                                 hovertemplate=f"{org} maximum<br>{eta[j]:.2f} cP at {phis[j] * 100:.0f} %<extra></extra>"))
    _style(fig, f"Viscosity of organic/water mixtures at {m.temp_C:g} °C", 430, "Organic solvent in the mixture (% v/v)", "Viscosity (cP)")
    ymax = max(v[1] for v in maxima.values())
    fig.update_yaxes(range=[0, ymax * 1.25])
    fig.update_xaxes(range=[0, 100])
    return fig, maxima


def _pressure_matrix(ctx, lim: float) -> str:
    m = ctx.method
    tmax = float(phases.COLUMNS.get(ctx.column_key, {}).get("max_temp_C", 90.0))
    temps = sorted({float(t) for t in (25, 40, 60, 80) if t <= tmax} | {float(m.temp_C)})
    head = "".join(f"<th>{t:g} °C</th>" for t in temps)
    body = []
    for org, spec in phases.ORGANICS.items():
        cells = []
        for t in temps:
            p = float(np.max(phases.pressure_profile_bar(m.replace(organic=org, temp_C=t), n=600)[1]))
            cur = org == m.organic and abs(t - m.temp_C) < 1e-9
            sty = ("background:#FEF3F2;color:#7A1B13;font-weight:700;" if p > lim else "") + ("outline:2px solid #0F4C5C;" if cur else "")
            cells.append(f'<td style="{sty}">{p:.0f}</td>')
        body.append(f"<tr><td><b>{_esc(spec.get('label', org))}</b></td>{''.join(cells)}</tr>")
    return f'<table class="simple"><tr><th>Maximum ΔP (bar)</th>{head}</tr>{"".join(body)}</table>'


def sec_viscosity(ctx) -> None:
    m = ctx.method
    _intro("Back-pressure follows the viscosity of the eluent in the column. Water/organic mixtures are <b>thicker than either pure solvent</b>, so pressure climbs as the gradient starts, "
           "peaks near the viscosity maximum and then falls. Methanol and isopropanol peak much higher than acetonitrile.")
    lim = _pressure_limit(ctx)
    t, p = ctx.sim.pressure_trace(n=400)
    j = int(np.argmax(p))
    st.markdown(kpi_grid([
        ("ΔP at start", f"{p[0]:.0f}", "bar", f"{m.column.length_mm:g} × {m.column.id_mm:g} mm, {m.column.dp_um:g} µm", "teal"),
        ("Peak ΔP", f"{p[j]:.0f}", "bar", f"at {t[j]:.1f} min · {100 * p[j] / lim:.0f} % of the {lim:g} bar limit", _p_colour(float(p[j]), lim)),
        ("ΔP at end", f"{p[-1]:.0f}", "bar", f"{m.organic} at {m.temp_C:g} °C, {m.flow_mL_min:g} mL/min", "indigo"),
    ]), unsafe_allow_html=True)
    fig, maxima = _fig_viscosity(ctx)
    c1, c2 = st.columns([3, 2])
    with c1:
        _plot(fig, "visc_fig")
    with c2:
        a, me, ip = maxima["ACN"], maxima["MeOH"], maxima["IPA"]
        cur = maxima.get(m.organic, a)
        st.markdown(callout(
            "info", "Why the pressure rises, then falls",
            f"At {m.temp_C:g} °C the model gives water {cur[2]:.2f} cP, a maximum of {cur[1]:.2f} cP at {100 * cur[0]:.0f} % {m.organic} and {cur[3]:.2f} cP for the pure organic. "
            "In a water-to-organic gradient the column eluent therefore first thickens (more pressure) and then thins (less pressure), smoothed and delayed by "
            "t<sub>D</sub> + t<sub>0</sub> because the column holds the average over its length."), unsafe_allow_html=True)
        st.markdown(callout(
            "warn", "The MeOH and IPA penalty",
            f"Maximum viscosity at {m.temp_C:g} °C: ACN {a[1]:.2f} cP, MeOH {me[1]:.2f} cP ({me[1] / a[1]:.1f}× ACN), IPA {ip[1]:.2f} cP ({ip[1] / a[1]:.1f}× ACN). "
            "Pure IPA is still thick at the end of the gradient, so its pressure stays high. Heat helps: IPA is typically run hot for proteins."), unsafe_allow_html=True)
    _title("Pressure trace of the current run")
    _plot(_memo(_ck(ctx, "press", lim), lambda: viz.fig_pressure(ctx.sim, limit_bar=lim)), "press_fig")
    _title("What-if: organic solvent × temperature (same %B program and flow)")
    st.markdown(_pressure_matrix(ctx, lim), unsafe_allow_html=True)
    st.caption(f"Maximum column ΔP over the run (bar); red = above the {lim:g} bar limit (lowest of the column and instrument ratings); outlined = your current setting. "
               "Retention would also change with the solvent (MeOH is a weaker eluent than ACN), so this isolates pressure only. Temperatures above the column's rating are not listed.")
    _try("In the sidebar change <b>Organic (B)</b> to MeOH or IPA, or raise <b>Temperature (°C)</b>, and watch the peak move and its pressure line approach or cross the limit.")
    _note("Viscosities are rounded literature-style values with an Arrhenius temperature term (about ±5-8 %); pressure uses a Kozeny-Carman form with the preset's flow resistance (about ±30 %) "
          "and excludes frits, tubing and the injector.")


# =========================================================================== #
# 6. Peak width budget
# =========================================================================== #
def _budget_rows(ctx) -> pd.DataFrame:
    m, an = ctx.method, ctx.analytes
    has_tail = any(a.tailing_s > 0 for a in an)
    det0 = dataclasses.replace(m.detector, tau_s=0.0)
    scen: List[Tuple[str, str, dict]] = [
        ("Current method", "Current", {}),
        ("Injection broadening removed (V_inj → 0, sample in starting solvent)", "No injection term", dict(inj_uL=0.0, sample_phi=None)),
        ("Extra-column broadening removed (σ_ec → 0)", "No extra-column", dict(sigma_ec_uL=0.0)),
        ("Detector time constant removed (τ → 0)", "No detector τ", dict(detector=det0)),
    ]
    if has_tail:
        scen.append(("Tailing removed", "No tailing", dict(no_tail=True)))
    scen.append(("All of the above (column dispersion only)", "Column only",
                 dict(inj_uL=0.0, sample_phi=None, sigma_ec_uL=0.0, detector=det0, no_tail=has_tail)))
    rows, base = [], None
    for label, short, kw in scen:
        m2, an2, s2 = _variant(ctx, **kw)
        met = _metrics(m2, an2, s2)
        base = met["sig_mean"] if base is None else base
        rows.append({"Scenario": label, "Short": short, "σ first peak (s)": met["sig_first"], "σ mean (s)": met["sig_mean"], "σ last peak (s)": met["sig_last"],
                     "Δ mean σ (%)": (round(100.0 * (met["sig_mean"] / base - 1.0), 3) + 0.0) if _fin(met["sig_mean"]) and _fin(base) and base > 0 else float("nan"),
                     "Critical Rs": met["min_rs"], "Peak capacity": met["pc"]})
    return pd.DataFrame(rows)


def sec_budget(ctx) -> None:
    sim, an = ctx.sim, ctx.analytes
    _intro("Peak variances add: σ² = σ²<sub>column</sub> + σ²<sub>injection</sub> + σ²<sub>extra-column</sub> + σ²<sub>detector</sub> (+ tail²). The biggest block is the one to fix first; "
           "if the column block already dominates, better plumbing will not help (use the other sections).")
    ret = _retained(sim, an)
    if not ret:
        _none_eluted()
        return
    _plot(_memo(_ck(ctx, "budget"), lambda: viz.fig_peak_width_budget(ctx.sim)), "budget_fig")
    i0 = ret[0]
    parts = [("column", sim.sigma_col[i0] ** 2, "teal"), ("injection", sim.sigma_inj[i0] ** 2, "amber"), ("extra-column", sim.sigma_ec ** 2, "indigo"),
             ("detector", sim.sigma_det ** 2, "green"), ("tail", sim.tau_tail[i0] ** 2, "red")]
    tot = float(sum(v for _, v, _ in parts))
    st.markdown("<b>Variance share of the first retained peak</b> (" + _esc(an[i0].name) + "): " + pills([(f"{n} {100 * v / tot:.0f} %", c) for n, v, c in parts if v / tot >= 0.005]),
                unsafe_allow_html=True)
    _title("What-if: remove each broadening source in turn")
    df = _memo(_ck(ctx, "budget_whatif"), lambda: _budget_rows(ctx))
    _df(df.drop(columns=["Short"]), {"σ first peak (s)": "%.2f", "σ mean (s)": "%.2f", "σ last peak (s)": "%.2f", "Δ mean σ (%)": "%+.1f", "Critical Rs": "%.2f", "Peak capacity": "%.0f"})
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df["Short"], y=df["σ first peak (s)"], name="First retained peak", marker=dict(color=theme.AMBER),
                         text=[_num(v) for v in df["σ first peak (s)"]], textposition="outside"))
    fig.add_trace(go.Bar(x=df["Short"], y=df["σ mean (s)"], name="Mean of retained peaks", marker=dict(color=theme.TEAL), text=[_num(v) for v in df["σ mean (s)"]], textposition="outside"))
    _style(fig, "Peak standard deviation σ (s) in each scenario", 380, "", "σ (s)")
    fig.update_layout(barmode="group", bargap=0.3)
    fig.update_yaxes(rangemode="tozero")
    single = df.iloc[1:-1] if len(df) > 2 else df.iloc[0:0]
    c1, c2 = st.columns([3, 2])
    with c1:
        _plot(fig, "budget_whatif_fig")
    with c2:
        if len(single) and single["Δ mean σ (%)"].notna().any():
            b = single.loc[single["Δ mean σ (%)"].idxmin()]
            allrow = df.iloc[-1]
            if b["Δ mean σ (%)"] > -0.5:
                msg = (f"No single source changes the mean σ by more than {abs(b['Δ mean σ (%)']):.1f} %: this run is <b>column-limited</b>. Even the column-only case "
                       f"({allrow['σ mean (s)']:.2f} s against {df.iloc[0]['σ mean (s)']:.2f} s) gains {abs(allrow['Δ mean σ (%)']):.1f} % at most.")
            else:
                msg = (f"The largest single gain comes from <b>{_esc(b['Scenario'].split(' (')[0].lower())}</b>: mean σ {b['Δ mean σ (%)']:+.1f} %. Removing everything leaves "
                       f"{allrow['σ mean (s)']:.2f} s (Δ {allrow['Δ mean σ (%)']:+.1f} %), which is what the column alone could deliver.")
            if sim.sigma_inj[i0] ** 2 / tot < 0.005:
                msg += (" The injection term is negligible here because gradient elution refocuses the injected band at the column head (k at injection much larger than k at "
                        "elution) while the sample solvent is weak.")
            st.markdown(callout("info", "What this means", msg), unsafe_allow_html=True)
        st.caption("Resolution Rs = Δt_R / (2(σ₁ + σ₂)) uses these σ values; retention times do not change in these what-ifs.")
    _try("In the sidebar open <b>Injection, dwell volume, detector</b>, raise <b>Injection volume (µL)</b> 10× or set a high <b>Organic in sample solvent (%)</b>, and watch the "
         "injection block grow. A weaker (more aqueous) sample solvent focuses early peaks.")
    _note("The injection term is a heuristic (volume focused by k at elution over k at injection, with a strong-solvent penalty), not a validated injection model; absolute widths "
          "are probably optimistic, especially for proteins.")


# =========================================================================== #
# Entry point
# =========================================================================== #
def render(ctx) -> None:
    labels = [s[0] for s in SECTIONS]
    st.caption("Each section is a small experiment on your current sample, column and method. All numbers are teaching-grade model output.")
    choice = st.radio("Section", labels, horizontal=True, key="hardware_section", label_visibility="collapsed")
    fn_name = SECTIONS[labels.index(choice)][1]
    try:
        globals()[fn_name](ctx)
    except Exception as exc:  # noqa: BLE001 - one broken section must not take the app down
        st.error(f"This section hit an unexpected error: {exc}")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())
