"""Method development, part B: focused gradient (prep), scale-up and calibration to your own column.

Three section functions ``fn(ctx)`` are called by ``tabs/develop.py`` (radio key ``develop_section``):

* :func:`focused`   - "Focused gradient (prep)": scout -> target elution %B -> fast ramp, shallow window, wash and
  re-equilibration (``method_dev.focused_gradient_plan``), before/after chromatograms, resolution table, fraction cut.
* :func:`scale_up`  - "Scale-up": analytical -> preparative column (``method_dev.scale_up``), side-by-side table and
  chromatograms, scaling rules and what is NOT modelled (mass overload above all).
* :func:`calibrate` - "Calibrate to my column": affine correction (alpha, beta) of the peptide/protein retention
  model from >= 2 standards of known retention (``peptides.calibrate``); stored in ``st.session_state["cal"]`` and
  picked up by ``ui/build.py`` on the next run.

Every number here is teaching-grade model output (exact LSS gradient physics fed by approximate retention
parameters); the sections say so where it matters.  Nothing in ``ctx`` is mutated: what-ifs are built with
``Method.replace`` / ``dataclasses.replace`` and re-simulated.  Interactive blocks are ``st.fragment``s so that moving
a slider re-runs only that block; sidebar changes go through ``st.session_state["_pending"]``.
"""
from __future__ import annotations

import dataclasses
import hashlib
import html
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from rplc import compounds as cmp
from rplc import engine, method_dev as md, peptides, phases, theme, viz
from ui.style import callout, card, fmt_k, kpi_grid, pills, section_title

_SQRT2 = math.sqrt(2.0)


# =========================================================================== #
# Small shared helpers
# =========================================================================== #
def _md(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def _esc(x: Any) -> str:
    return html.escape(str(x))


def _is_void(a: engine.Analyte) -> bool:
    return bool(a.meta.get("void_marker"))


def _fin(x: Any) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def _f(x: Any, nd: int = 2, unit: str = "") -> str:
    """Number -> text; NaN / None -> 'n/a'."""
    return f"{float(x):.{nd}f}{unit}" if _fin(x) else "n/a"


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """House-style ``table.simple`` with every cell HTML-escaped (names are user-derived)."""
    th = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{_esc(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="simple"><tr>{th}</tr>{body}</table>'


def _rs_colour(rs: float) -> str:
    if not _fin(rs):
        return "slate"
    return "green" if rs >= 1.5 else ("amber" if rs >= 1.0 else "red")


def _sig(ctx) -> str:
    """Explicit cache key of the current run: the method plus the per-analyte retention parameters."""
    an = ";".join(f"{a.name}|{a.log_kw:.5f}|{a.S:.4f}|{a.mw:.1f}|{a.kind}|{a.amount_nmol:.4g}" for a in ctx.analytes)
    return repr(ctx.method) + "##" + an


def _neighbours(sim: engine.Simulation, ti: int) -> List[Tuple[str, str, float]]:
    """(position, name, Rs) of the eluted, non-void peaks immediately before / after analyte ``ti``."""
    order = [int(i) for i in sim.order if not _is_void(sim.analytes[int(i)]) and bool(sim.eluted[int(i)])]
    if ti not in order:
        return []
    pos = order.index(ti)
    out = []
    for tag, k in (("previous", pos - 1), ("next", pos + 1)):
        if 0 <= k < len(order):
            j = order[k]
            out.append((tag, sim.analytes[j].name, float(sim.resolution(ti, j))))
    return out


def _nearest_rs(nb: Sequence[Tuple[str, str, float]]) -> Tuple[float, str]:
    if not nb:
        return float("nan"), ""
    tag, name, rs = min(nb, key=lambda x: x[2])
    return rs, name


def _cut_purity(sim: engine.Simulation, ti: int, lo: float, hi: float) -> float:
    """UV-area fraction of the collected window [lo, hi] (min) that belongs to analyte ``ti``.

    Every eluted peak is treated as a Gaussian with the engine's total sigma and its simulated UV area (not mass:
    detector response differs between compounds).  A model estimate of cut purity, nothing more."""
    num = den = 0.0
    for j, a in enumerate(sim.analytes):
        if _is_void(a) or not bool(sim.eluted[j]):
            continue
        s = max(float(sim.sigma_t[j]), 1e-9)
        frac = 0.5 * (math.erf((hi - float(sim.t_R[j])) / (s * _SQRT2)) - math.erf((lo - float(sim.t_R[j])) / (s * _SQRT2)))
        w = float(sim.area_mAU_min[j]) * frac
        den += w
        if j == ti:
            num = w
    return num / den if den > 0 else float("nan")


def _elution_xmax(*sims: engine.Simulation) -> float:
    """Right edge (min) of a common x range that shows every eluted peak of the given simulations."""
    hi = 0.0
    for s in sims:
        for i, a in enumerate(s.analytes):
            if not _is_void(a) and bool(s.eluted[i]) and _fin(s.t_R[i]):
                hi = max(hi, float(s.t_R[i] + 5.0 * s.sigma_t[i]))
    if hi <= 0:
        hi = max(float(s.run_time) for s in sims)
    return hi * 1.05 + 0.4


def _chrom(sim: engine.Simulation, title: str, *, highlight=None, x_max: Optional[float] = None, key: str) -> None:
    fig = viz.fig_chromatogram(sim, highlight=highlight, x_range=(0.0, x_max) if x_max else None)
    fig.update_layout(title_text=title)
    st.plotly_chart(fig, key=key, config={"displaylogo": False}, width="stretch")


# =========================================================================== #
# 1. Focused gradient (prep)
# =========================================================================== #
@st.cache_data(show_spinner=False, max_entries=64)
def _focus_plan_cached(sig: str, _sim, target_index: int, window_pct: float, steepness: float, wash_to: float,
                       fast_factor: float, wash_cv: float, equil_cv: float) -> Dict[str, Any]:
    """Cached ``focused_gradient_plan``; ``sig`` (method + analytes) is the explicit key, ``_sim`` is not hashed."""
    return md.focused_gradient_plan(_sim, target_index, window_pct=window_pct, steepness_factor=steepness,
                                    wash_to=wash_to, fast_factor=fast_factor, wash_hold_cv=wash_cv, equil_cv=equil_cv)


_SEG_STYLE = {   # segment name -> (legend name, colour, width)
    "initial hold": ("Fast ramp / hold", theme.TEAL, 2.4),
    "fast ramp to window": ("Fast ramp / hold", theme.TEAL, 2.4),
    "shallow window": ("Shallow window", theme.GRADIENT_COLOR, 4.2),
    "fast ramp to wash": ("Fast ramp / hold", theme.TEAL, 2.4),
    "wash hold": ("Wash", theme.INDIGO, 2.6),
    "return to start": ("Return + re-equilibration", "#64748B", 2.4),
    "re-equilibration": ("Return + re-equilibration", "#64748B", 2.4),
}


def _fig_program(method: engine.Method, plan: Dict[str, Any], target_name: str) -> go.Figure:
    """Current pump program (dashed) against the focused one, segment by segment."""
    fig = go.Figure()
    prev = np.asarray(method.gradient.points, dtype=float)
    fig.add_trace(go.Scatter(x=prev[:, 0], y=prev[:, 1], mode="lines", name="Current program (sidebar)",
                             line=dict(color="#94A3B8", width=2.0, dash="dash"),
                             hovertemplate="current: %{y:.1f} %B at %{x:.1f} min<extra></extra>"))
    seen = set()
    for seg in plan["segments"]:
        legend, colour, width = _SEG_STYLE.get(seg["name"], (seg["name"], theme.TEAL, 2.4))
        fig.add_trace(go.Scatter(
            x=[seg["t_start"], seg["t_end"]], y=[seg["pct_start"], seg["pct_end"]], mode="lines", name=legend,
            legendgroup=legend, showlegend=legend not in seen, line=dict(color=colour, width=width),
            hovertemplate=f"{_esc(seg['name'])}: " + "%{y:.1f} %B at %{x:.1f} min"
                          f"<br>slope {seg['slope_pct_per_min']:.2f} %B/min<extra></extra>"))
        seen.add(legend)
    pr = plan["predicted"]
    lo, hi = pr["window_pct_b"]
    fig.add_hrect(y0=lo, y1=hi, fillcolor="rgba(154,91,19,0.10)", line_width=0, layer="below")
    fig.add_hline(y=pr["pct_b_e"], line_dash="dot", line_color=theme.SIGNAL_COLOR, line_width=1.3,
                  annotation_text=f"{_esc(target_name)} elutes at {pr['pct_b_e']:.1f} %B", annotation_position="top right",
                  annotation_font=dict(size=11, color=theme.SIGNAL_COLOR))
    t_end = max(float(plan["gradient"].t_end), float(prev[-1, 0]))
    fig.update_layout(**theme.plotly_layout("", 330))
    fig.update_layout(margin=dict(l=60, r=20, t=44, b=48))
    fig.update_xaxes(title_text="Pump time (min)", range=[0, t_end * 1.02])
    fig.update_yaxes(title_text="%B (pump)", range=[0, 100])
    return fig


def _friendly_focus_error(msg: str, pct_e: Optional[float]) -> Tuple[str, str]:
    """(title, hint) for a ValueError raised by ``focused_gradient_plan``."""
    low = msg.lower()
    if "wash_to" in low:
        hint = "Raise <b>Wash %B</b>: it has to lie above the target's elution %B"
        if pct_e is not None and _fin(pct_e):
            hint += f" ({pct_e:.1f} %B here)"
        return "Wash %B is too low", hint + "."
    if "no gradient ramp" in low:
        return "The current method has no gradient ramp", (
            "Set <b>Program</b> to <i>Linear</i> in the sidebar with <b>Start %B</b> below <b>End %B</b> (a scouting "
            "gradient), then come back.")
    if "window is empty" in low:
        return "The focus window is empty", "Increase <b>Window half-width</b> or lower <b>Wash %B</b> settings."
    return "No focused gradient for these settings", _esc(msg)


def _restore_dict(grad: engine.Gradient, mode: Optional[str]) -> Dict[str, Any]:
    """_pending dict that puts ``grad`` back into the sidebar (Linear if it is a simple ramp, else a table)."""
    spec = md.parse_linear_gradient(grad)
    if spec is not None and mode == "Linear":
        return {"grad_mode": "Linear", "b0": float(spec.b_start), "b1": float(spec.b_end), "tg": float(spec.t_gradient),
                "hold0": float(spec.initial_hold), "hold1": float(spec.final_hold)}
    return {"grad_mode": "Multi-step table", "grad_table": _points_table(grad.points)}


def _points_table(points: Sequence[Tuple[float, float]]) -> pd.DataFrame:
    return pd.DataFrame({"time_min": [round(float(t), 3) for t, _ in points], "pct_B": [round(float(b), 3) for _, b in points]})


def focused(ctx) -> None:
    """Section 'Focused gradient (prep)'."""
    _md(section_title("Focused gradient for preparative purification"))
    _md(callout(
        "tip", "What to notice",
        "A scouting gradient is steep so that it finds everything; a <b>focused</b> gradient spends its time only where "
        "your target elutes. Compare the <b>slope at the target</b>, <b>k at elution</b> and the <b>Rs to the nearest "
        "neighbour</b> before and after, and see what the shallow segment costs in cycle time."))
    _md(card("The workflow", (
        "<ol style='margin:0 0 0 18px;padding:0'>"
        "<li><b>Scout</b> with the (steep) gradient in the sidebar and read the target's elution %B.</li>"
        "<li><b>Fast ramp</b> (default 3 × the scouting slope) to just below the target's elution window.</li>"
        "<li><b>Shallow segment</b> across the target (a fraction of the scouting slope, &plusmn; a few %B): k at elution "
        "rises as the slope falls (about as 1/slope when k at the start is large), which buys resolution you can spend on loading.</li>"
        "<li><b>Wash</b> at high %B, return to the start and <b>re-equilibrate</b> (about 10 column volumes).</li></ol>")))
    _focused_fragment(ctx)


@st.fragment
def _focused_fragment(ctx) -> None:
    ss = st.session_state
    sim, method = ctx.sim, ctx.method
    real = [i for i, a in enumerate(ctx.analytes) if not _is_void(a)]
    cands = [i for i in real if bool(sim.eluted[i]) and _fin(sim.t_R[i])]
    if not cands:
        _md(callout("info", "Nothing to focus on yet",
                    "No analyte elutes within the current run. Extend the gradient in the sidebar (<b>Gradient time</b>, "
                    "<b>End %B</b>) so that your target elutes inside the ramp, then come back."))
        return
    ramp = method.gradient.main_ramp()
    if ramp is None or ramp[3] <= ramp[2]:
        _md(callout("info", "The current method needs an increasing gradient",
                    "Focusing starts from a scouting gradient. In the sidebar set <b>Program</b> to <i>Linear</i> with "
                    "<b>Start %B</b> below <b>End %B</b> (an isocratic, step or falling program has no ramp to focus)."))
        return
    if len(cands) < len(real):
        st.caption(f"{len(real) - len(cands)} analyte(s) do not elute within the current run and are not offered as targets.")

    names = [ctx.analytes[i].name for i in cands]
    if ss.get("focus_target") not in names:
        ss.pop("focus_target", None)
    biggest = max(range(len(cands)), key=lambda k: float(sim.area_mAU_min[cands[k]]))
    c1, c2, c3, c4 = st.columns([1.5, 1, 1, 1])
    target_name = c1.selectbox("Target analyte", names, index=biggest, key="focus_target",
                               help="Default: the peak with the largest UV area (assumed to be the product).")
    window = c2.slider("Window half-width (± %B)", 0.5, 10.0, 3.0, 0.5, key="focus_window",
                       help="The shallow segment spans the target's elution %B ± this value.")
    steep = c3.slider("Slope factor (× scouting slope)", 0.05, 1.0, 0.25, 0.05, key="focus_steep",
                      help="0.25 = four times shallower than the scouting gradient.")
    wash = c4.slider("Wash %B", 50, 100, 95, 5, key="focus_wash")
    with st.expander("Advanced program settings"):
        a1, a2, a3 = st.columns(3)
        fast = a1.number_input("Fast-ramp factor (× scouting slope)", 1.0, 10.0, 3.0, 0.5, key="focus_fast")
        wash_cv = a2.number_input("Wash hold (column volumes)", 0.5, 20.0, 3.0, 0.5, key="focus_wash_cv")
        equil_cv = a3.number_input("Re-equilibration (column volumes)", 3.0, 30.0, float(md.EQUIL_COLUMN_VOLUMES), 1.0,
                                   key="focus_equil_cv", help="About 10 is the usual rule of thumb; ion-pairing "
                                                                "additives and buffers often need more.")
    ti = cands[names.index(target_name)]
    try:
        plan = _focus_plan_cached(_sig(ctx), sim, ti, float(window), float(steep), float(wash), float(fast),
                                  float(wash_cv), float(equil_cv))
    except ValueError as exc:
        title, hint = _friendly_focus_error(str(exc), float(sim.pct_b_e[ti]))
        _md(callout("warn", title, hint))
        return

    grad = plan["gradient"]
    pr = plan["predicted"]
    m_f = method.replace(gradient=grad, run_time_min=None)
    sim_f = engine.simulate(m_f, ctx.analytes)
    tgt = ctx.analytes[ti]
    flow = float(method.flow_mL_min)

    nb_b, nb_f = _neighbours(sim, ti), _neighbours(sim_f, ti)
    rs_b, nm_b = _nearest_rs(nb_b)
    rs_f, nm_f = _nearest_rs(nb_f)
    cut_b = (float(sim.t_R[ti] - 2 * sim.sigma_t[ti]), float(sim.t_R[ti] + 2 * sim.sigma_t[ti]))
    cut_f = (float(sim_f.t_R[ti] - 2 * sim_f.sigma_t[ti]), float(sim_f.t_R[ti] + 2 * sim_f.sigma_t[ti]))
    pur_b, pur_f = _cut_purity(sim, ti, *cut_b), _cut_purity(sim_f, ti, *cut_f)
    cyc_b = float(sim.run_time + md.EQUIL_COLUMN_VOLUMES * sim.t0)
    cyc_f = float(sim_f.run_time)
    m_s, m_fs = pr["scouting_slope_pct_per_min"], pr["focused_slope_pct_per_min"]

    _md(kpi_grid([
        ("Target retention time", _f(sim_f.t_R[ti]), "min", f"{pr['pct_b_e']:.1f} %B at elution · was {_f(sim.t_R[ti])} min", "teal"),
        ("Rs to nearest neighbour", _f(rs_f), "",
         (f"was {_f(rs_b)}" + (f" ({_esc(nm_b)})" if nm_b else "")) if nb_b else "single peak", _rs_colour(rs_f)),
        ("Slope at the target", _f(m_fs), "%B/min", f"scouting {_f(m_s)} %B/min", "amber"),
        ("Collect (tR ± 2σ)", f"{cut_f[0]:.2f}–{cut_f[1]:.2f}", "min",
         f"model UV-area purity of the cut {_f(100 * pur_f, 0)} % (was {_f(100 * pur_b, 0)} %)", "indigo"),
        ("Cycle time", _f(cyc_f, 0), "min", f"was {_f(cyc_b, 0)} min incl. {md.EQUIL_COLUMN_VOLUMES:g} CV re-equilibration", "slate"),
    ]))

    st.plotly_chart(_fig_program(method, plan, tgt.name), key="focus_fig_program", config={"displaylogo": False}, width="stretch")
    st.caption("Dashed grey: the program in the sidebar. Shaded band: the focus window; dotted line: where the target "
               "is predicted to elute in the focused run. Times are pump time; the detector sees each composition later "
               "by the dwell time plus t0.")

    x_max = _elution_xmax(sim, sim_f)
    _chrom(sim, "Before: current method", highlight=ti, x_max=x_max, key="focus_fig_before")
    _chrom(sim_f, "After: focused gradient", highlight=ti, x_max=x_max, key="focus_fig_after")
    st.caption(f"Both chromatograms use the same time axis ({x_max:.0f} min shown; the focused program continues with the wash "
               f"and re-equilibration). Highlighted: {tgt.name}.")

    left, right = st.columns([1.55, 1])
    with left:
        def _nbtxt(nb, tag):
            hit = [x for x in nb if x[0] == tag]
            return f"{hit[0][2]:.2f} ({hit[0][1]})" if hit else "n/a"
        rows = [
            ("Target retention time tR (min)", _f(sim.t_R[ti]), _f(sim_f.t_R[ti])),
            ("%B at elution (pump)", _f(sim.pct_b_e[ti], 1), _f(sim_f.pct_b_e[ti], 1)),
            ("Gradient slope at the target (%B/min)", _f(m_s), _f(m_fs)),
            ("k at elution (k_e)", fmt_k(float(sim.k_e[ti])), fmt_k(float(sim_f.k_e[ti]))),
            ("k at the start of the window", "-", fmt_k(float(pr["k_at_window_start"]))),
            ("Peak width 4σ (s)", _f(60 * sim.w4[ti], 1), _f(60 * sim_f.w4[ti], 1)),
            ("Rs to previous peak", _nbtxt(nb_b, "previous"), _nbtxt(nb_f, "previous")),
            ("Rs to next peak", _nbtxt(nb_b, "next"), _nbtxt(nb_f, "next")),
            ("Rs to nearest neighbour", _f(rs_b), _f(rs_f)),
            ("Collection window tR ± 2σ (min)", f"{cut_b[0]:.2f}–{cut_b[1]:.2f}", f"{cut_f[0]:.2f}–{cut_f[1]:.2f}"),
            ("Volume to collect (mL)", _f((cut_b[1] - cut_b[0]) * flow, 2), _f((cut_f[1] - cut_f[0]) * flow, 2)),
            ("UV-area purity of the cut (model)", f"{_f(100 * pur_b, 1)} %", f"{_f(100 * pur_f, 1)} %"),
            ("Run time as programmed (min)", _f(sim.run_time, 1), _f(sim_f.run_time, 1) + " (incl. wash + re-equil.)"),
            ("Cycle time incl. re-equilibration (min)", _f(cyc_b, 1), _f(cyc_f, 1)),
        ]
        _md(_table(["Quantity", "Current method", "Focused gradient"], rows))
        st.caption("Model note: Rs, widths and purities come from the Linear-Solvent-Strength engine with teaching-grade "
                   "retention parameters (Gaussian cut, equal UV response per area, no mass overload). Confirm with a real "
                   "injection and analyse the fractions.")
    with right:
        w_lo, w_hi = pr["window_pct_b"]
        inside = w_lo - 1e-9 <= pr["pct_b_e"] <= w_hi + 1e-9
        for w in plan["warnings"]:
            if w.lower().startswith("window re-centring") and inside:
                _md(callout("info", "Window position",
                            f"{_esc(w)} The target is predicted to elute at {pr['pct_b_e']:.1f} %B, inside the window "
                            f"[{w_lo:.1f}, {w_hi:.1f}] %B, so the placement is good enough."))
            else:
                _md(callout("warn", "Plan warning", _esc(w)))
        worse = _fin(rs_f) and _fin(rs_b) and rs_f < rs_b - 0.05
        before_pos = {int(j): float(sim.t_R[j]) - float(sim.t_R[ti]) for j in real if bool(sim.eluted[j]) and j != ti}
        flipped = [ctx.analytes[j].name for j, d in before_pos.items()
                   if bool(sim_f.eluted[j]) and d * (float(sim_f.t_R[j]) - float(sim_f.t_R[ti])) < 0]
        if worse or flipped:
            nbr = next((i for i, a in enumerate(ctx.analytes) if a.name == nm_f), None)
            s_txt = (f" (S = {tgt.S:.1f} for the target, {ctx.analytes[nbr].S:.1f} for {_esc(nm_f)})" if nbr is not None else "")
            _md(callout(
                "warn", "Focusing did not help every pair",
                f"Rs to the nearest neighbour went from {_f(rs_b)} to {_f(rs_f)}"
                + (f" and the order changed for {_esc(', '.join(flipped[:3]))}" if flipped else "")
                + f". Analytes with a different S{s_txt} respond differently to the slope, because their log k versus &phi; "
                  "lines cross: a shallower gradient can pull a neighbour closer or even swap the order. Try another "
                  "<b>Slope factor</b> (e.g. 0.1 or 0.5), or move selectivity with temperature, additive or organic in the sidebar."))
        elif _fin(rs_f) and rs_f < 1.5:
            _md(callout("warn", "Not baseline resolved",
                        f"Rs {rs_f:.2f} to {_esc(nm_f)} is below 1.5. Lower the <b>Slope factor</b> or accept a mixed "
                        "fraction at the edge of the cut."))
        _md(callout(
            "tip", "Fraction collection",
            f"Collect <b>{cut_f[0]:.2f}&ndash;{cut_f[1]:.2f} min</b> ({60 * (cut_f[1] - cut_f[0]):.0f} s, "
            f"{(cut_f[1] - cut_f[0]) * flow:.2f} mL at {flow:g} mL/min): "
            "the target peak &plusmn; 2&sigma; holds about 95 % of a Gaussian band. Add the delay between detector and "
            "fraction collector (V<sub>delay</sub>/F), which this model does not include."))
        _md(f'<div class="caption-note"><b>Try this:</b> in the sidebar change <i>Gradient time (min)</i> from 30 to 15 and '
            f'watch the scouting slope double; here drag <i>Slope factor</i> to 0.1 and watch k at elution rise and the '
            f'cycle time grow.</div>')

    st.markdown(section_title("Send it to the sidebar"), unsafe_allow_html=True)
    inc = st.checkbox("Include the return to start and re-equilibration", value=True, key="focus_include_equil",
                      help="Off: the sidebar program stops after the wash hold, which gives a shorter chromatogram axis.")
    seg_names = [s["name"] for s in plan["segments"]]
    pts = list(grad.points)
    if not inc and "wash hold" in seg_names:
        pts = pts[: seg_names.index("wash hold") + 2]
    b1, b2 = st.columns([1, 1])
    if b1.button("Apply focused gradient to sidebar", key="focus_apply", type="primary"):
        ss["focus_prev"] = _restore_dict(method.gradient, ss.get("grad_mode"))
        ss["_pending"] = {"grad_mode": "Multi-step table", "grad_table": _points_table(pts)}
        st.rerun()
    if ss.get("focus_prev") and b2.button("Restore the previous gradient", key="focus_restore"):
        ss["_pending"] = dict(ss.pop("focus_prev"))
        st.rerun()
    st.caption("Applying switches the sidebar Program to a multi-step table; this section then treats that program as the "
               "'current method'. Use 'Restore the previous gradient' to get the scouting gradient back.")


# =========================================================================== #
# 2. Scale-up
# =========================================================================== #
def _prep_presets() -> List[str]:
    return [k for k, v in phases.COLUMNS.items() if v.get("instrument") == "SEMIPREP"]


def _default_prep(col: engine.Column) -> str:
    cands = [k for k in _prep_presets() if phases.COLUMNS[k]["column"]["id_mm"] > col.id_mm + 1e-9]
    if not cands:
        return "custom"

    def score(k: str):
        c = phases.COLUMNS[k]["column"]
        return ((c["ligand"] == col.ligand) * 4 + (abs(c["pore_A"] - col.pore_A) < 1.0) * 2, -c["id_mm"])

    return max(cands, key=score)


def _ramp_text(m: engine.Method) -> str:
    r = m.gradient.main_ramp()
    return f"{r[2]:g} → {r[3]:g} %B in {r[1] - r[0]:.1f} min" if r else "isocratic"


def _gcv(m: engine.Method, given: float) -> float:
    if _fin(given):
        return float(given)
    r = m.gradient.main_ramp()
    return float((r[1] - r[0]) * m.flow_mL_min / m.column.v0_mL) if r else float("nan")


@st.fragment
def _scale_fragment(ctx) -> None:
    ss = st.session_state
    method = ctx.method
    col = method.column
    presets = _prep_presets()
    options = presets + ["custom"]
    if ss.get("scale_col") not in options:
        ss.pop("scale_col", None)
    default = _default_prep(col)
    c1, c2, c3 = st.columns([1.7, 1, 1.3])
    choice = c1.selectbox(
        "Preparative column", options, index=options.index(default), key="scale_col",
        format_func=lambda k: "Custom geometry ..." if k == "custom" else phases.COLUMNS[k]["label"])
    lf = c2.slider("Loading factor (× geometric)", 0.5, 10.0, 1.0, 0.5, key="scale_load",
                   help="1 = same relative load as the analytical injection (mass and volume follow the column volume); "
                        "> 1 = deliberate overload, which the model cannot describe.")
    sys_opts = {"preset": "Semi-prep system preset", "same": "Same dwell / dispersion as analytical", "custom": "Custom"}
    sys_choice = c3.selectbox("Prep system (dwell, dispersion)", list(sys_opts), format_func=lambda k: sys_opts[k], key="scale_sys")

    if choice == "custom":
        d1, d2, d3 = st.columns(3)
        pid = d1.number_input("Prep inner diameter (mm)", 1.0, 100.0, max(21.2, float(col.id_mm) * 2), 0.1, key="scale_id")
        plen = d2.number_input("Prep length (mm)", 20.0, 500.0, float(max(col.length_mm, 100.0)), 10.0, key="scale_len")
        pdp = d3.number_input("Prep particle size (µm)", 2.0, 30.0, 10.0, 0.5, key="scale_dp")
        prep_label = f"Custom {pid:g} × {plen:g} mm, {pdp:g} µm"
        spec = None
        limit = phases.pressure_limit_bar(None, "SEMIPREP")
    else:
        spec = phases.COLUMNS[choice]
        pc = spec["column"]
        pid, plen, pdp = float(pc["id_mm"]), float(pc["length_mm"]), float(pc["dp_um"])
        prep_label = spec["label"]
        limit = phases.pressure_limit_bar(choice, "SEMIPREP")
        st.caption(f"Preset geometry: {pid:g} × {plen:g} mm, {pdp:g} µm, {pc['pore_A']:g} Å, {pc['ligand']}. Only the geometry "
                   "is used; scale_up assumes the packing chemistry of your analytical column.")
    dwell = ec = None
    inst = phases.INSTRUMENTS["SEMIPREP"]
    if sys_choice == "preset":
        dwell, ec = float(inst["dwell_mL"]), float(inst["sigma_ec_uL"])
    elif sys_choice == "custom":
        e1, e2 = st.columns(2)
        dwell = e1.number_input("Prep dwell volume (mL)", 0.0, 100.0, float(inst["dwell_mL"]), 0.5, key="scale_dwell")
        ec = e2.number_input("Prep extra-column σ (µL)", 0.0, 1000.0, float(inst["sigma_ec_uL"]), 5.0, key="scale_ec")

    try:
        res = md.scale_up(method, prep_id_mm=pid, prep_length_mm=plen, prep_dp_um=pdp, loading_factor=float(lf),
                          prep_dwell_mL=dwell, prep_sigma_ec_uL=ec, max_pressure_bar=float(limit))
    except ValueError as exc:
        _md(callout("warn", "Cannot scale this method", f"{_esc(exc)} Check the geometry and loading factor above."))
        return

    m_p = res["method"]
    an_p = [dataclasses.replace(a, amount_nmol=a.amount_nmol * res["mass_scale"]) for a in ctx.builder(m_p)]
    sim_p = engine.simulate(m_p, an_p)
    sim_a = ctx.sim
    p_a, p_p = float(res["pressure_max_bar_analytical"]), float(res["pressure_max_bar_prep"])
    lim_a = phases.pressure_limit_bar(ctx.column_key, ctx.instrument_key)

    own: List[Tuple[str, str]] = []
    if pid <= col.id_mm + 1e-9:
        own.append(("Not a scale-up", f"The target inner diameter ({pid:g} mm) is not larger than the analytical one ({col.id_mm:g} mm)."))
    if spec is not None:
        pc = spec["column"]
        if pc["ligand"] != col.ligand:
            own.append(("Different bonded phase", f"The preset is {pc['ligand']} but your analytical column is {col.ligand}. "
                        f"scale_up assumes identical chemistry, so the simulation keeps {col.ligand} retention; on a real "
                        "prep column of another ligand selectivity changes."))
        if abs(pc["pore_A"] - col.pore_A) > 1.0:
            own.append(("Different pore size", f"The preset has {pc['pore_A']:g} Å pores, your analytical column {col.pore_A:g} Å: "
                        "use the same packing chemistry and pore size for a predictable transfer."))
        lo_f, hi_f = spec["flow_range"]
        if not (lo_f <= res["flow_mL_min"] <= hi_f):
            own.append(("Flow outside the column's range", f"Scaled flow {res['flow_mL_min']:.1f} mL/min is outside the preset's "
                        f"{lo_f:g}-{hi_f:g} mL/min range; use a different column size or run slower and lengthen the gradient time."))
    lo_i, hi_i = inst["flow_range"]
    if not (lo_i <= res["flow_mL_min"] <= hi_i):
        own.append(("Flow outside the semi-prep pump range", f"{res['flow_mL_min']:.1f} mL/min is outside the generic semi-prep "
                    f"system range of {lo_i:g}-{hi_i:g} mL/min."))
    if p_p > limit:
        own.append(("Pressure above the limit", f"Estimated {p_p:.0f} bar exceeds the {limit:g} bar limit of this column/system class."))
    if abs(pdp - col.dp_um) > 1e-9 and res.get("flow_mL_min_equal_reduced_velocity"):
        own.append(("Particle size changed", f"At equal reduced velocity the flow would be {res['flow_mL_min_equal_reduced_velocity']:.1f} "
                    f"mL/min instead of {res['flow_mL_min']:.1f}; the app (like the scale_up rule) keeps the linear velocity."))

    _md(kpi_grid([
        ("Preparative flow", _f(res["flow_mL_min"], 1), "mL/min", f"× {res['flow_ratio']:.1f} (d² ratio) · u₀ {res['u0_cm_s_prep'] * 10:.1f} mm/s", "teal"),
        ("Injection volume", _f(res["inj_uL"], 0), "µL", f"was {method.inj_uL:g} µL · mass × {res['mass_scale']:.1f}", "indigo"),
        ("Gradient length", _f(_gcv(m_p, res["gradient_column_volumes_prep"]), 1), "col. vol.",
         f"analytical {_f(_gcv(method, res['gradient_column_volumes_analytical']), 1)} (kept constant)", "amber"),
        ("Max pressure", _f(p_p, 0), "bar", f"limit {limit:g} bar · analytical {p_a:.0f} bar", "red" if p_p > limit else ("amber" if p_p > 0.8 * limit else "green")),
        ("Critical Rs (linear model)", _f(sim_p.min_rs), "", f"analytical {_f(sim_a.min_rs)}", _rs_colour(sim_p.min_rs)),
    ]))

    left, right = st.columns([1.5, 1])
    with left:
        ca, cp = method.column, m_p.column
        rows = [
            ("Column", ca.name or ctx.column_key, prep_label),
            ("Inner diameter (mm)", f"{ca.id_mm:g}", f"{cp.id_mm:g}"),
            ("Length (mm)", f"{ca.length_mm:g}", f"{cp.length_mm:g}"),
            ("Particle size (µm)", f"{ca.dp_um:g}", f"{cp.dp_um:g}"),
            ("Column volume V0 (mL)", _f(res["v0_analytical_mL"], 2), _f(res["v0_mL"], 2)),
            ("Flow (mL/min)", _f(method.flow_mL_min, 2), _f(res["flow_mL_min"], 2)),
            ("Linear velocity u0 (mm/s)", _f(method.u0_cm_s * 10, 2), _f(m_p.u0_cm_s * 10, 2)),
            ("Injection volume (µL)", _f(method.inj_uL, 1), _f(res["inj_uL"], 1)),
            ("Injected mass (relative)", "1.0", _f(res["mass_scale"], 2)),
            ("Gradient", _ramp_text(method), _ramp_text(m_p)),
            ("Gradient time (min)", _f(method.gradient.ramp_time(), 2), _f(m_p.gradient.ramp_time(), 2)),
            ("Gradient length (column volumes)", _f(_gcv(method, res["gradient_column_volumes_analytical"]), 2),
             _f(_gcv(m_p, res["gradient_column_volumes_prep"]), 2)),
            ("Dead time t0 (min)", _f(res["t0_analytical_min"], 2), _f(res["t0_min"], 2)),
            ("Dwell volume (mL)", _f(method.dwell_mL, 2), _f(m_p.dwell_mL, 2)),
            ("Dwell time (min)", _f(method.t_dwell_min, 2), _f(m_p.t_dwell_min, 2)),
            ("Dwell in column volumes", _f(res["dwell_cv_analytical"], 3), _f(res["dwell_cv_prep"], 3)),
            ("Extra-column σ (µL)", _f(method.sigma_ec_uL, 1), _f(m_p.sigma_ec_uL, 1)),
            ("Run time (min)", _f(sim_a.run_time, 1), _f(sim_p.run_time, 1)),
            ("Max pressure, model (bar)", _f(p_a, 0), _f(p_p, 0)),
            ("Pressure limit of the class (bar)", f"{lim_a:g}", f"{limit:g}"),
            ("Critical Rs (model, linear isotherm)", _f(sim_a.min_rs), _f(sim_p.min_rs)),
        ]
        _md(_table(["Parameter", "Analytical (sidebar)", "Preparative (scaled)"], rows))
        for n in res["notes"]:
            st.caption(n)
        st.caption("Model note: pressures are engine estimates for generic column classes (roughly ±30 %); the prep system's "
                   "dwell volume and extra-column dispersion are presets, not measurements of your instrument.")
    with right:
        for title, body in own:
            _md(callout("warn", title, _esc(body)))
        for w in res["warnings"]:
            _md(callout("warn" if ("NOT" in w or "exceeds" in w or "optimistic" in w) else "info", "", _esc(w)))
        if res["suggested_initial_hold_min"] > 0 and dwell is not None:
            _md(callout("tip", "Dwell compensation",
                        f"Add an initial hold of about {res['suggested_initial_hold_min']:.2f} min to reproduce the analytical gradient delay."))
        _md(f'<div class="caption-note"><b>Try this:</b> pick the 21.2 mm column, then raise <i>Loading factor</i> to 4 and watch '
            f'the injection volume and warnings; or change the sidebar <i>Flow (mL/min)</i> and see the preparative flow follow d².</div>')

    x_max = _elution_xmax(sim_a, sim_p)
    _chrom(sim_a, "Analytical (sidebar method)", x_max=x_max, key="scale_fig_an")
    _chrom(sim_p, "Preparative (scaled, linear isotherm)", x_max=x_max, key="scale_fig_prep")
    st.caption(f"Both panels share one time axis ({x_max:.0f} min shown). Lower chromatogram: injected mass scaled × {res['mass_scale']:.1f} with the column volume, same detector settings as the "
               "analytical run (a real prep flow cell is shorter-path). Heights are therefore comparable, but the model has "
               "no overload: a real prep injection would look worse.")


def scale_up(ctx) -> None:
    """Section 'Scale-up'."""
    _md(section_title("Scale up to a preparative column"))
    _md(callout(
        "tip", "What to notice",
        "Scaling keeps the <b>chemistry</b> and the <b>gradient in column volumes</b> constant, so retention times and "
        "selectivity should carry over; what changes is flow, injection volume, pressure and how well the system disperses bands."))
    _md(callout(
        "warn", "Loading is the real limit and it is not modelled",
        "The preparative chromatogram assumes a <b>linear isotherm</b>: it shows the same <i>relative</i> load on a bigger column. "
        "Real preparative runs overload the column deliberately, so peaks turn triangular, shift earlier and merge with their "
        "neighbours. Do a loading study (raise the mass in steps) before committing your sample."))
    _scale_fragment(ctx)
    st.markdown(section_title("Scaling rules used"), unsafe_allow_html=True)
    r1, r2 = st.columns([1, 1])
    with r1:
        st.latex(r"F_{prep} = F_{an}\left(\frac{d_{prep}}{d_{an}}\right)^{2}\quad(\text{same linear velocity }u_0)")
        st.latex(r"t_{G,prep} = t_{G,an}\,\frac{t_{0,prep}}{t_{0,an}}\quad\Rightarrow\quad \frac{t_G F}{V_0}\ \text{constant}")
        st.latex(r"V_{inj,prep} = V_{inj,an}\,\frac{V_{0,prep}}{V_{0,an}}\times\text{loading factor}")
        st.caption("Same packing chemistry, porosity and flow resistance are assumed on both columns. With equal length and "
                   "velocity the gradient times do not change.")
    with r2:
        _md(card("What is NOT modelled", (
            "<ul style='margin:0 0 0 18px;padding:0'>"
            "<li><b>Mass overload</b>: peak shape and retention shift under load (linear isotherm only)</li>"
            "<li><b>Solubility</b> of the sample in the starting eluent and precipitation at the column head</li>"
            "<li><b>Fraction purity</b>, cut points and pooling</li>"
            "<li><b>Heat</b>: frictional heating and radial temperature gradients on wide columns</li>"
            "<li>Packing quality, real prep-system mixing and gradient delay, detector saturation</li></ul>")))


# =========================================================================== #
# 3. Calibrate to my column
# =========================================================================== #
def _tR_for_cal(ctx, comps: Sequence[Any], cal: Tuple[float, float]) -> np.ndarray:
    """Retention times (min) of ``comps`` under the sidebar method with the affine calibration ``cal``."""
    cond = dataclasses.replace(ctx.cond, cal=(float(cal[0]), float(cal[1])), temp_C=ctx.method.temp_C, organic=ctx.method.organic)
    an = [cmp.to_analyte(c, cond, ctx.detect_nm) for c in comps]
    return engine.retention_times(ctx.method, [a.log_kw for a in an], [a.S for a in an])


def _fig_parity(obs: Sequence[float], names: Sequence[str], t_un: Sequence[float], t_cal: Sequence[float]) -> go.Figure:
    lo = float(min(list(obs) + list(t_un) + list(t_cal)))
    hi = float(max(list(obs) + list(t_un) + list(t_cal)))
    pad = 0.05 * (hi - lo) + 0.3
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo - pad, hi + pad], y=[lo - pad, hi + pad], mode="lines", name="Perfect agreement",
                             line=dict(color="#94A3B8", width=1.5, dash="dash"), hoverinfo="skip"))
    nm = [_esc(n) for n in names]
    fig.add_trace(go.Scatter(x=list(obs), y=list(t_un), mode="markers", name="Uncalibrated model", text=nm,
                             marker=dict(symbol="circle-open", size=11, color=theme.AMBER, line=dict(width=2)),
                             hovertemplate="<b>%{text}</b><br>observed %{x:.2f} min<br>uncalibrated %{y:.2f} min<extra></extra>"))
    fig.add_trace(go.Scatter(x=list(obs), y=list(t_cal), mode="markers", name="Calibrated model", text=nm,
                             marker=dict(symbol="circle", size=9, color=theme.SIGNAL_COLOR),
                             hovertemplate="<b>%{text}</b><br>observed %{x:.2f} min<br>calibrated %{y:.2f} min<extra></extra>"))
    fig.update_layout(**theme.plotly_layout("", 400))
    fig.update_layout(margin=dict(l=60, r=20, t=24, b=50),
                      legend=dict(orientation="v", x=0.99, y=0.02, xanchor="right", yanchor="bottom",
                                  bgcolor="rgba(255,255,255,0.85)", bordercolor=theme.BORDER_SOFT, borderwidth=1,
                                  font=dict(size=11)))
    fig.update_xaxes(title_text="Observed tR (min)", range=[lo - pad, hi + pad])
    fig.update_yaxes(title_text="Model tR (min)", range=[lo - pad, hi + pad], scaleanchor="x", scaleratio=1)
    return fig


def _standards(ctx) -> List[Tuple[int, Any]]:
    """(index, Compound) of the run's peptides / proteins (void markers and small molecules cannot be calibrated)."""
    return [(i, c) for i, c in enumerate(ctx.compounds)
            if c.kind in ("peptide", "protein") and not c.meta.get("void_marker")]


def _cal_state_pills(cal: Tuple[float, float]) -> str:
    if abs(cal[0] - 1.0) < 1e-12 and abs(cal[1]) < 1e-12:
        return pills([("Applied calibration: none (alpha = 1, beta = 0)", "")])
    return pills([(f"Applied calibration: alpha = {cal[0]:.3f}, beta = {cal[1]:+.3f}", "green")])


@st.fragment
def _calibrate_fragment(ctx) -> None:
    ss = st.session_state
    stds = _standards(ctx)
    comps = [c for _, c in stds]
    names = [c.name for c in comps]
    cal_now = tuple(ss.get("cal", (1.0, 0.0)))
    _md(_cal_state_pills(cal_now))
    if not comps:
        _md(callout("info", "No peptide or protein standards in the run",
                    "Add peptides or proteins to the sample in the sidebar; calibration needs at least two of them with a measured retention time."))
        return

    m = ctx.method
    r = m.gradient.main_ramp()
    st.caption(f"Enter times measured with exactly this method: {m.column.length_mm:g} × {m.column.id_mm:g} mm column, "
               f"{_ramp_text(m)}, {m.flow_mL_min:g} mL/min, {m.temp_C:g} °C, {phases.ADDITIVES[ctx.cond.additive]['label']}. "
               "Set the dwell volume in the sidebar if you know it, otherwise an error there is absorbed into beta.")
    model_now = ctx.sim.t_R[[i for i, _ in stds]]
    sig = hashlib.md5(("|".join(names) + "#" + ",".join(f"{x:.2f}" for x in model_now)).encode()).hexdigest()[:10]
    obs_mem: Dict[str, float] = ss.setdefault("calib_obs", {})
    seed_key = f"calib_seed_{sig}"
    for k in [k for k in ss.keys() if k.startswith("calib_seed_") and k != seed_key]:
        del ss[k]                                     # seeds of earlier methods / compound lists
    if seed_key not in ss:
        ss[seed_key] = pd.DataFrame({
            "Compound": names, "Kind": [c.kind for c in comps],
            "Model tR now (min)": [round(float(x), 2) for x in model_now],
            "Observed tR (min)": [obs_mem.get(n, None) for n in names]})
    edited = st.data_editor(
        ss[seed_key], key=f"calib_editor_{sig}", hide_index=True, width="stretch", num_rows="fixed",
        disabled=["Compound", "Kind", "Model tR now (min)"],
        column_config={"Observed tR (min)": st.column_config.NumberColumn(
            "Observed tR (min)", min_value=0.0, max_value=2000.0, step=0.01, format="%.2f",
            help="Leave blank for compounds you did not measure; at least two are needed."),
            "Model tR now (min)": st.column_config.NumberColumn("Model tR now (min)", format="%.2f",
                                                                help="Prediction with the calibration currently applied.")})
    standards: List[Tuple[Any, float]] = []
    for c, v in zip(comps, edited["Observed tR (min)"].tolist()):
        if v is not None and _fin(v):
            obs_mem[c.name] = float(v)
            standards.append((c, float(v)))
        else:
            obs_mem.pop(c.name, None)
    st.caption(f"{len(standards)} of {len(comps)} compounds have an observed retention time (at least 2 needed).")

    in_sig = hashlib.md5((repr(ctx.method) + "|" + "|".join(f"{c.name}:{v:.4f}" for c, v in standards)).encode()).hexdigest()
    b1, b2, b3 = st.columns([1, 1, 1])
    if b1.button("Fit calibration", key="calib_fit_btn", type="primary"):
        try:
            fit = peptides.calibrate(standards, ctx.method, ctx.cond, ctx.detect_nm)
            ss["calib_fit"] = {"sig": in_sig, "fit": fit}
        except ValueError as exc:
            ss["calib_fit"] = {"sig": in_sig, "error": str(exc)}
        except Exception as exc:  # noqa: BLE001 - a failed fit must never take the tab down
            ss["calib_fit"] = {"sig": in_sig, "error": f"Unexpected problem while fitting: {exc}"}
    stored = ss.get("calib_fit")
    fit = None
    if stored and stored.get("sig") == in_sig:
        if "error" in stored:
            _md(callout("warn", "Could not fit a calibration", _esc(stored["error"])))
        else:
            fit = stored["fit"]
    elif stored:
        st.caption("The standards, observed times or method changed since the last fit: press Fit calibration again.")

    if fit is not None:
        _show_fit(ctx, comps, fit, cal_now, b2)
    if b3.button("Reset to uncalibrated", key="calib_reset_btn"):
        ss["cal"] = (1.0, 0.0)
        st.rerun()


def _show_fit(ctx, comps: Sequence[Any], fit: "peptides.Calibration", cal_now: Tuple[float, float], apply_col) -> None:
    ss = st.session_state
    by_name = {c.name: c for c in comps}
    std_comps = [by_name[n] for n in fit.names if n in by_name]
    cal = (float(fit.alpha), float(fit.beta))
    applied = abs(cal_now[0] - cal[0]) < 1e-9 and abs(cal_now[1] - cal[1]) < 1e-9
    if apply_col.button("Apply calibration", key="calib_apply_btn", type="primary", disabled=applied,
                        help="Stores (alpha, beta) for every peptide and protein in the app and re-runs everything."):
        ss["cal"] = cal
        st.rerun()
    t_un = _tR_for_cal(ctx, std_comps, (1.0, 0.0))
    t_cal = _tR_for_cal(ctx, std_comps, cal)
    obs = np.asarray(fit.observed_min, dtype=float)

    _md(kpi_grid([
        ("alpha (scale)", f"{fit.alpha:.3f}", "", "multiplies the model's elution composition", "teal"),
        ("beta (offset)", f"{fit.beta:+.3f}", "", f"shifts elution by {100 * fit.beta:+.1f} % organic", "teal"),
        ("RMSE", f"{fit.rmse_min:.2f}", "min", ("exact fit, no information on model quality" if fit.n == 2 else f"over {fit.n} standards"),
         "amber" if fit.n == 2 else ("green" if fit.rmse_min <= 0.3 else "amber")),
        ("Standards", f"{fit.n}", "", "peptides / proteins used", "indigo"),
    ]))
    if applied:
        st.caption("This fit is the one currently applied.")
    left, right = st.columns([1, 1.25])
    with left:
        _md('<div class="caption-note"><b>Predicted vs observed retention time</b> (on the line = perfect)</div>')
        st.plotly_chart(_fig_parity(obs, fit.names, t_un, t_cal), key="calib_fig_parity", config={"displaylogo": False}, width="stretch")
    with right:
        rows = [(n, f"{o:.2f}", f"{u:.2f}", f"{u - o:+.2f}", f"{c:.2f}", f"{c - o:+.2f}")
                for n, o, u, c in zip(fit.names, obs, t_un, t_cal)]
        _md(_table(["Standard", "Observed (min)", "Uncalibrated (min)", "Error", "Calibrated (min)", "Error"], rows))
        rmse_un = float(np.sqrt(np.mean((t_un - obs) ** 2)))
        st.caption(f"RMSE: {rmse_un:.2f} min uncalibrated -> {fit.rmse_min:.2f} min calibrated. "
                   f"Example: a peptide the model places at 30 % organic in the reference gradient moves to "
                   f"{100 * min(max(fit.alpha * 0.30 + fit.beta, 0.01), 0.99):.1f} %.")
    for w in fit.warnings:
        if not w.startswith("2 standards"):           # covered by the clearer two-standards note below
            _md(callout("warn", "Fit warning", _esc(w)))
    if fit.n == 2:
        _md(callout("warn", "Two standards: no check on the fit",
                    "Two points determine alpha and beta exactly, so the fit cannot reveal a bad model or a mis-assigned peak. "
                    "Use three or more standards spread over the elution range if you can."))

    phi_all = np.array([peptides.predicted_elution(c, ctx.cond.additive) for c in comps])
    lo, hi = float(min(fit.phi_model)), float(max(fit.phi_model))
    outside = [(c.name, p) for c, p in zip(comps, phi_all) if p < lo - 1e-9 or p > hi + 1e-9]
    if outside:
        _md(callout("warn", "Extrapolation outside your standards",
                    f"{len(outside)} compound(s) in the run are predicted to elute outside the range your standards span "
                    f"({100 * lo:.0f}-{100 * hi:.0f} % organic in the reference gradient): "
                    f"{_esc(', '.join(n for n, _ in outside[:5]))}{' ...' if len(outside) > 5 else ''}. "
                    "The straight-line correction is only checked inside that range."))
    with st.expander("Effect on every peptide / protein in the run"):
        t_all_un = _tR_for_cal(ctx, comps, (1.0, 0.0))
        t_all_cal = _tR_for_cal(ctx, comps, cal)
        in_std = set(fit.names)
        rows = [(c.name, f"{u:.2f}", f"{k:.2f}", f"{k - u:+.2f}",
                 "standard" if c.name in in_std else ("extrapolated" if (p < lo - 1e-9 or p > hi + 1e-9) else "inside range"))
                for c, u, k, p in zip(comps, t_all_un, t_all_cal, phi_all)]
        _md(_table(["Compound", "Uncalibrated tR (min)", "Calibrated tR (min)", "Shift", "Status"], rows))


def calibrate(ctx) -> None:
    """Section 'Calibrate to my column'."""
    _md(section_title("Calibrate the retention model to your column"))
    if ctx.sample_kind == "small" or not _standards(ctx):
        _md(callout(
            "info", "Calibration is not offered for small molecules",
            "Their retention in this app comes from <b>logP and pKa</b> (log k<sub>w</sub> from the neutral-form logP and the "
            "ionisation at the eluent pH), not from a sequence-based elution composition, so the affine correction used for "
            "peptides and proteins has nothing to act on. Instead, run two gradients of different length and fit each "
            "compound's own log k<sub>w</sub> and S in <b>Scouting &amp; LSS fit</b> (this tab, first section)."))
        cal = tuple(st.session_state.get("cal", (1.0, 0.0)))
        if cal != (1.0, 0.0):
            st.caption("A peptide/protein calibration is stored in this session but does not affect small-molecule retention.")
        return
    _md(callout(
        "tip", "What to notice",
        "The additive model predicts, for each peptide or protein, the organic % at which it elutes on a <b>reference system</b> "
        "(C18, acetonitrile/water, about 25 °C, a slow 1 %B/min gradient; 0.1 % TFA is the best-supported additive). "
        "Your column, dead volume and additive differ. "
        "Two or more standards of known retention fix an <b>offset</b> and a <b>scale</b>; the fit is applied to every peptide and protein."))
    st.latex(r"\varphi_{e,\mathrm{cal}} = \alpha\,\varphi_{e,\mathrm{model}} + \beta")
    _calibrate_fragment(ctx)
    _md(callout("warn", "How far to trust it",
                f"{_esc(peptides.ACCURACY_STATEMENT)} Calibration corrects a systematic offset and scale, not the model's "
                "sequence-specific errors; predictions outside the range of your standards are extrapolations, and two "
                "standards fit exactly (no overfitting check)."))
    _md(f'<div class="caption-note"><b>Try this:</b> type observed times 1-2 min later than the model for two or more standards, '
        f'press <i>Fit calibration</i>, then <i>Apply calibration</i> and open the Chromatogram tab: every peptide and protein moves.</div>')
