"""How RP-HPLC works, sections 1-4: retention mechanism, solvent strength (LSS), gradient vs isocratic, gradient steepness.

Each public function takes the shared :class:`ui.context.Ctx` and renders one section of the "How RP-HPLC works" tab
(``tabs/principles.py`` calls them by name):

* :func:`mechanism`              what retention is (k, t0, tR) + an interactive isocratic retention calculator;
* :func:`solvent_strength`       the LSS line log k = log kw - S*phi, why large S means a narrow useful %B window,
                                 a table for the current analytes and a two-analyte "LSS explorer";
* :func:`gradient_vs_isocratic`  the general elution problem on the current sample (isocratic %B slider vs the
                                 sidebar gradient) with numbers computed from the simulation;
* :func:`gradient_steepness`     gradient time / flow what-ifs, b = S*dphi*t0/tG, k at elution, tR / k_e / Rs /
                                 peak capacity versus gradient time, and band compression.

Everything shown is output of the teaching-grade model in ``rplc`` (exact LSS gradient integration, additive
retention estimates for the analytes); nothing here is a measurement.  Statements that read like rules (k = 1-10
window, k_e = 1-5 band, S-dependence of the elution %B) are either quoted from ``rplc.learn`` / ``rplc.method_dev`` or
recomputed from the engine for the current sample.  Interactive blocks are ``st.fragment`` functions so that
moving a slider reruns only that block.  Widget keys are prefixed ``pa_`` (principles A).
"""
from __future__ import annotations

import html
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from rplc import engine, method_dev, phases, theme, viz
from ui import callout, fmt_k, kpi_grid, section_title

_CFG = {"displaylogo": False}
_MOBILE = "#BBD7E8"                 # mobile-phase colour (matches viz.svg_retention_mechanism)
_STATIONARY = theme.TEAL
_BLUE, _GREEN = "#0072B2", "#009E73"
_BAND_FILL = "rgba(15,76,92,0.08)"
_LEVEL_COLOUR = {"ok": "green", "warn": "amber", "error": "red", "info": "indigo"}
_PHASE_SYMBOL = {"ramp": "circle", "tail": "square", "initial": "triangle-down"}


# =========================================================================== #
# Small shared helpers
# =========================================================================== #
def _md(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def _note(markup: str) -> None:
    _md(f'<div class="caption-note" style="margin:0 0 .7rem">{markup}</div>')


def _body(markup: str) -> None:
    """Explanatory paragraph at the same size as the callouts (Streamlit's default markdown is larger)."""
    _md(f'<div style="font-size:14.5px;line-height:1.55;color:var(--ink-b);margin:0 0 .55rem">{markup}</div>')


def _bullets(items: Sequence[str]) -> None:
    lis = "".join(f"<li>{x}</li>" for x in items)
    _md(f'<ul style="font-size:14.5px;line-height:1.55;color:var(--ink-b);margin:0 0 .55rem;padding-left:1.2rem">{lis}</ul>')


def _plot(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, key=key, config=_CFG, width="stretch")


def _esc(x) -> str:
    return html.escape(str(x))


def _is_void(a: engine.Analyte) -> bool:
    return bool(a.meta.get("void_marker")) if a.meta else False


def _real_idx(analytes: Sequence[engine.Analyte]) -> List[int]:
    """Indices of the analytes that are real sample components (the void marker is not one).  Falls back to all."""
    idx = [i for i, a in enumerate(analytes) if not _is_void(a)]
    return idx or list(range(len(analytes)))


def _dphi_per_pct(m: engine.Method) -> float:
    """Organic volume fraction gained per +1 %B (0.01 for pure-water A and pure-organic B)."""
    return (float(m.phi_B) - float(m.phi_A)) / 100.0


def _k_at(log_kw: float, S: float, phi: float) -> float:
    """k = 10^(log kw - S phi), capped at 1e300 so that protein extrapolations never overflow."""
    return float(10.0 ** min(log_kw - S * phi, 300.0))


def _pct_at_k(m: engine.Method, log_kw: float, S: float, k: float) -> float:
    """%B at which an LSS analyte has retention factor k (can lie outside 0-100)."""
    return float(m.pct_from_phi((log_kw - math.log10(k)) / max(S, 1e-9)))


def _window(m: engine.Method, log_kw: float, S: float) -> Tuple[float, float]:
    """(%B at k = 10, %B at k = 1): the isocratic window 1 < k < 10 (k falls as %B rises)."""
    return _pct_at_k(m, log_kw, S, 10.0), _pct_at_k(m, log_kw, S, 1.0)


def _window_note(p10: float, p1: float) -> str:
    if p1 < 0:
        return "k < 1 even in 0 %B"
    if p10 > 100:
        return "k > 10 even at 100 %B"
    if p10 < 0:
        return "k < 10 even at 0 %B"
    if p1 > 100:
        return "k > 1 even at 100 %B"
    return ""


def _fmt_min(t: float) -> str:
    """Minutes for display; astronomically long isocratic retention times become a bound."""
    if not math.isfinite(t):
        return "n/a"
    if t >= 1e5:
        return "> 10⁵"
    if t >= 1000:
        return f"{t:,.0f}"
    if t >= 100:
        return f"{t:.0f}"
    return f"{t:.2f}"


def _k_eq(k: float) -> str:
    """'k = 3.2' or, for protein-size extrapolations, 'k > 10⁶'."""
    return "k > 10⁶" if k >= 1e6 else f"k = {fmt_k(k)}"


def _tr_eq(t: float) -> str:
    """'tR ≈ 66.14 min' or 'tR > 10⁵ min'."""
    txt = _fmt_min(t)
    return f"t<sub>R</sub> {txt} min" if txt.startswith(">") else f"t<sub>R</sub> ≈ {txt} min"


def _k_class(k: float) -> Tuple[str, str, str]:
    """(level, short label, sentence) for an isocratic retention factor (rule-of-thumb thresholds from rplc.learn)."""
    if not math.isfinite(k):
        return "info", "n/a", "No retention factor could be computed."
    if k < 0.2:
        return "warn", "Runs in the void", ("k < 0.2: the analyte hardly interacts with the phase and leaves with the unretained solvent "
                                           "front, so it cannot be separated from other unretained material.")
    if k < 1.0:
        return "warn", "Weakly retained", ("0.2 < k < 1: elutes close to the void time; resolution from early or unretained "
                                           "components is poor.")
    if k <= 10.0:
        return "ok", "Good window", ("1 < k < 10: the usual working window for isocratic runs (rule of thumb; 2-10 is the "
                                     "most comfortable part). The peak is retained, still sharp, and elutes in a sensible time.")
    if k <= 30.0:
        return "warn", "Strongly retained", ("10 < k < 30: long retention and a broad, low peak, because peak width grows with "
                                             "(1 + k).")
    return "error", "Very long retention", ("k > 30: in an isocratic run this analyte takes very long to elute and is "
                                            "extremely broad, or in practice stays on the column.")


def _short_names(names: Sequence[str], n: int = 24) -> List[str]:
    """Truncated, mutually distinct labels (plotly merges equal category names)."""
    out, seen = [], {}
    for s in names:
        t = s if len(s) <= n else s[: n - 1] + "…"
        seen[t] = seen.get(t, 0) + 1
        out.append(t if seen[t] == 1 else f"{t} ({seen[t]})")
    return out


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return f"rgba(15,76,92,{alpha})"
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _color(a: engine.Analyte, i: int) -> str:
    return a.color or ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#8C510A", "#5E4FA2"][i % 8]


def _layout(fig: go.Figure, title: str, height: int, legend: bool = True, width: float = 1000.0) -> None:
    """Base layout; the top margin grows with the number of legend rows expected at ``width`` px so that the title and the
    (wrapping) legend never overlap."""
    rows = 1
    if legend:
        x = 0.0
        for tr in fig.data:
            if not getattr(tr, "name", None) or getattr(tr, "showlegend", True) is False:
                continue
            w = 52.0 + 6.8 * len(str(tr.name))
            if x > 0 and x + w > width - 60:
                rows += 1
                x = 0.0
            x += w
    extra = 22 * (rows - 1) if legend else 0
    fig.update_layout(**theme.plotly_layout(title, height + extra, legend=legend))
    fig.update_layout(margin=dict(l=65, r=30, t=(58 + 22 * rows) if legend else 56, b=55),
                      title=dict(y=0.975, yref="container", yanchor="top"),          # title at the very top, legend just above the plot
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0.0))


def _log_ticks(lo: float, hi: float) -> Tuple[List[float], List[str]]:
    """Tick values / labels for a log axis spanning lo..hi (plotly's own log ticks show bare '2' and '5')."""
    base = [m * 10.0 ** e for e in range(-3, 4) for m in (1, 2, 5)]
    vals = [v for v in base if lo * 0.999 <= v <= hi * 1.001]
    if len(vals) < 3:
        vals = [v for v in base if lo / 3 <= v <= hi * 3]
    return vals, [f"{v:g}" for v in vals]


def _try_this(text: str) -> None:
    _md(callout("tip", "Try this", text))


def _intro(text: str) -> None:
    _md(callout("info", "What to notice", text))


# =========================================================================== #
# 1. Retention mechanism
# =========================================================================== #
def mechanism(ctx) -> None:
    """Schematic + explanation of RP retention and an isocratic retention calculator for the current analytes."""
    _md(section_title("Why analytes stick to a reversed-phase column"))
    _intro("Hydrophobic parts of the analyte are pushed out of the water-rich mobile phase onto the bonded alkyl chains. "
           "The retention factor k simply counts how many times longer the analyte spends on the chains than in the "
           "flowing solvent, and the organic solvent is the knob that turns k down.")
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        _md(viz.svg_retention_mechanism())
    with right:
        _body("<b>Water is the weak solvent, the organic modifier the strong one.</b> The mobile phase is polar (water plus acetonitrile, "
              "methanol or isopropanol) and the bonded layer (C18, C8, C4 ...) is non-polar. Non-polar groups of an analyte are "
              "energetically unfavourable in water, so they associate with the chains: the hydrophobic (solvophobic) effect. "
              "Organic solvent solvates those groups, the pull towards the chains weakens, and the analyte elutes.")
        _body("<b>What retains more.</b> More and larger non-polar groups (for peptides, Leu, Ile, Phe, Trp, Val and Met side chains) "
              "mean stronger retention; charged and hydrogen-bonding groups weaken it. Whether retention is better called "
              "partitioning into, or adsorption onto, the layer is still discussed; both pictures predict the same trends.")
        _body("<b>Retention factor.</b> The time on the stationary phase divided by the time in the mobile phase:")
        st.latex(r"k = \frac{t_R - t_0}{t_0} = \frac{t_{\mathrm{stationary}}}{t_{\mathrm{mobile}}}\qquad t_R = t_0\,(1 + k)")
        st.latex(r"\text{fraction of the time spent on the stationary phase} = \frac{k}{1+k}")
        _note("To first order k does not depend on the flow rate: halve the flow and t<sub>0</sub> and t<sub>R</sub> double, but k and the "
              "spacing of the peaks stay the same.")
    _md(section_title("Retention calculator: one analyte at one constant %B"))
    _retention_calculator(ctx)
    _try_this("In the sidebar change <b>Column</b> from a C18 to a C4 or C8 phase, or <b>Organic (B)</b> from ACN to MeOH, and watch k "
              "at the same %B. In this model C8 and C4 retain less than C18, and methanol is the weaker solvent (k is higher at the "
              "same %B).")


def _set_pct_to_elution(pct_key: str, sel_key: str, pct_map: Dict[str, float]) -> None:
    """Button callback: put the slider at the %B where the selected analyte elutes in the sidebar gradient."""
    name = st.session_state.get(sel_key)
    if name in pct_map:
        st.session_state[pct_key] = float(min(100.0, max(0.0, round(pct_map[name], 1))))


def _time_bar(k: float, t0: float) -> str:
    """Horizontal bar: time in the mobile phase (t0) versus time on the stationary phase (k t0)."""
    frac_s = k / (1.0 + k)
    ps, pm = 100.0 * frac_s, 100.0 * (1.0 - frac_s)
    pm_w, ps_w = max(pm, 0.7), max(ps, 0.7)
    lab_m = f"mobile phase {pm:.1f} %" if pm_w >= 22 else ""
    lab_s = (f"on the C18 / C4 layer {ps:.1f} %" if ps < 99.99 else "on the layer > 99.99 %") if ps_w >= 30 else ""
    seg = ("display:flex;align-items:center;padding:0 8px;font-size:12px;font-weight:600;white-space:nowrap;overflow:hidden;")
    sw = "display:inline-block;width:11px;height:11px;border-radius:2px;vertical-align:-1px;margin-right:5px;"
    t_stat = k * t0
    return (
        '<div style="display:flex;height:32px;border:1px solid var(--border-strong);border-radius:5px;overflow:hidden;margin:4px 0 6px">'
        f'<div style="width:{pm_w:.2f}%;background:{_MOBILE};color:#16222E;{seg}">{lab_m}</div>'
        f'<div style="width:{ps_w:.2f}%;background:{_STATIONARY};color:#FFFFFF;{seg}">{lab_s}</div></div>'
        '<div class="caption-note">'
        f'<span style="{sw}background:{_MOBILE};border:1px solid #8EB8D2"></span>time in the mobile phase = t<sub>0</sub> = {t0:.2f} min'
        f' &nbsp;&nbsp; <span style="{sw}background:{_STATIONARY}"></span>time on the stationary phase = k·t<sub>0</sub> = {_fmt_min(t_stat)} min'
        f' &nbsp;&nbsp; total t<sub>R</sub> = t<sub>0</sub>(1 + k) = {_fmt_min(t0 + t_stat)} min</div>')


@st.fragment
def _retention_calculator(ctx) -> None:
    m, an, sim = ctx.method, ctx.analytes, ctx.sim
    idx = _real_idx(an)
    names = [an[i].name for i in idx]
    sel_key, pct_key = "pa_mech_analyte", f"pa_mech_pct_{ctx.sample_kind}"
    if st.session_state.get(sel_key) not in names:
        st.session_state.pop(sel_key, None)
    order = [int(i) for i in sim.order if int(i) in set(idx)]
    default_name = an[order[len(order) // 2]].name if order else names[0]
    pe = [float(sim.pct_b_e[i]) for i in idx if math.isfinite(float(sim.pct_b_e[i]))]
    default_pct = float(min(100.0, max(0.0, round(float(np.median(pe)))))) if pe else 30.0

    c1, c2 = st.columns([1, 2], gap="large")
    name = c1.selectbox("Analyte (effective LSS parameters under your current method)", names, index=names.index(default_name), key=sel_key)
    pct = c2.slider("%B in the mobile phase (held constant)", 0.0, 100.0, default_pct, 0.1, key=pct_key, format="%.1f")
    i = idx[names.index(name)]
    a = an[i]
    pct_map = {an[j].name: float(sim.pct_b_e[j]) for j in idx if sim.eluted[j] and math.isfinite(float(sim.pct_b_e[j]))}
    c2.button("Set to the %B where it elutes in my sidebar gradient", key="pa_mech_setpct", on_click=_set_pct_to_elution,
              args=(pct_key, sel_key, pct_map), disabled=name not in pct_map)

    k = _k_at(a.log_kw, a.S, float(m.phi_from_pct(pct)))
    t0 = float(m.t0_min)
    frac = k / (1.0 + k)
    level, short, sentence = _k_class(k)
    frac_txt = "> 99.99 %" if frac >= 0.9999 else (f"{100 * frac:.2f} %" if frac < 0.01 else f"{100 * frac:.1f} %")
    _md(kpi_grid([
        ("Retention factor k", fmt_k(k), "", f"k = 10^(log kw − S·φ) at {pct:g} %B", _LEVEL_COLOUR[level]),
        ("Time on the stationary phase", frac_txt, "", "k / (1 + k); the rest is spent in the mobile phase", "teal"),
        ("Isocratic retention time", _fmt_min(t0 * (1.0 + k)), "min", f"tR = t0 (1 + k), t0 = {t0:.2f} min", "indigo"),
        ("Verdict", short, "", "rule of thumb: 1 &lt; k &lt; 10", _LEVEL_COLOUR[level]),
    ]))
    _md(_time_bar(k, t0))
    _md(callout(level, short, _esc(sentence)))
    p10, p1 = _window(m, a.log_kw, a.S)
    wnote = _window_note(p10, p1)
    win = (f"For <b>{_esc(a.name)}</b> the window 1 &lt; k &lt; 10 lies between {p10:.1f} and {p1:.1f} %B"
           + (f" ({wnote})" if wnote else "") + ". ")
    gr = ""
    if name in pct_map:
        ke = float(sim.k_e[i])
        gr = (f"In your sidebar gradient it elutes when %B has risen to {pct_map[name]:.1f} %B, where its k has already fallen to "
              f"{fmt_k(ke)}: it migrated most of the way at a lower %B, where k was larger. ")
    _note(win + gr + f"Model note: log kw = {a.log_kw:.2f} and S = {a.S:.1f} are teaching-grade estimates for the current column, "
          "additive and temperature, not measurements; k comes from the LSS equation of the next section.")


# =========================================================================== #
# 2. Solvent strength: k versus %B
# =========================================================================== #
def solvent_strength(ctx) -> None:
    """LSS lines for the current analytes, the S-and-window explanation, a per-analyte table and a two-analyte explorer."""
    m = ctx.method
    _md(section_title("Retention versus %B: the linear-solvent-strength line"))
    _intro("Every line is one analyte: log k falls in a straight line as %B rises. The steeper the line (the larger S), the narrower "
           "the range of %B over which k is neither stuck nor in the void, so peptides and especially proteins elute in a "
           "far narrower %B window than small molecules.")
    _plot(viz.fig_lss_lines(ctx.sim), "pa_ss_lines")

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        _body("<b>The LSS equation.</b> φ is the organic volume fraction (%B / 100 for pure-water A and pure-organic B), "
              "k<sub>w</sub> is k extrapolated to pure water and S is the slope:")
        st.latex(r"\log_{10} k = \log_{10} k_w - S\,\varphi")
        ex = {s_: 10.0 ** (s_ * 0.01) for s_ in (4, 10, 40)}
        w = {s_: 100.0 / s_ for s_ in (4, 10, 40)}
        _body("<b>Why large molecules elute in a narrow %B window.</b> Raising %B by one point divides k by 10<sup>S·0.01</sup>:"
              f" ×{ex[4]:.2f} for S = 4 (a small molecule), ×{ex[10]:.2f} for S = 10 (a peptide) and ×{ex[40]:.1f} for S = 40 (a protein). "
              "The %B range over which k drops from 10 to 1 is therefore only 100/S points wide:")
        st.latex(r"\Delta\%B_{\,k=10\to1} = \frac{100}{S\,(\varphi_B-\varphi_A)}")
        _body(f"That is {w[4]:g} %B for S = 4, {w[10]:g} %B for S = 10 and {w[40]:g} %B for S = 40 (pure-water A, pure-organic B).")
        _bullets([
            "A protein is stuck (k in the hundreds or more) until %B comes within a few points of its elution composition and is gone a few "
            "points later: isocratic elution is impractical, and gradients must be shallow around the target.",
            "Lines of different S <b>cross</b>, so the elution order can change with gradient time, temperature, organic solvent or additive.",
            "In this model S grows with molecular size: roughly 3-5 for small molecules, 7-15 for peptides of 0.5-2 kDa and tens for proteins.",
        ])
    with right:
        _md(viz.svg_solvent_strength())

    _md(section_title("Your analytes under the current method"))
    df, summary = _strength_table(ctx)
    st.dataframe(df, hide_index=True, width="stretch", height=min(35 * (len(df) + 1) + 3, 420), column_config={
        "S": st.column_config.NumberColumn("S", format="%.1f", help="LSS slope: log10 k lost per unit organic fraction"),
        "k falls by ×": st.column_config.NumberColumn("k falls by × per +1 %B", format="%.2f",
                                                     help="10^(S · Δφ per %B): the factor by which k is divided when %B rises by one point"),
        "k = 10 at (%B)": st.column_config.NumberColumn(format="%.1f"),
        "k = 1 at (%B)": st.column_config.NumberColumn(format="%.1f"),
        "Window width (%B)": st.column_config.NumberColumn("1 < k < 10 window width (%B)", format="%.1f"),
    })
    if summary:
        _note(summary + " Values outside 0-100 %B are extrapolations of the straight line; the void marker is not listed. "
              "Model note: S and log kw are teaching-grade estimates for your column, additive and temperature.")
    _md(section_title("LSS explorer: two hypothetical analytes"))
    _lss_explorer(m)
    _try_this("Choose <b>Proteins</b> in the sidebar (Sample type) and compare the S column and the window widths above with those of "
              "the peptides. Then, in the explorer, drag S of analyte A up to 40 and watch its window collapse to the width of analyte B's.")


def _strength_table(ctx) -> Tuple[pd.DataFrame, str]:
    m = ctx.method
    d = _dphi_per_pct(m)
    rows = []
    for i in _real_idx(ctx.analytes):
        a = ctx.analytes[i]
        p10, p1 = _window(m, a.log_kw, a.S)
        note = _window_note(p10, p1)
        inside = not (p1 < 0 or p10 > 100)
        rows.append({
            "Analyte": a.name, "Type": a.kind, "S": a.S, "k falls by ×": 10.0 ** (a.S * d),
            "k = 10 at (%B)": p10 if inside else float("nan"), "k = 1 at (%B)": p1 if inside else float("nan"),
            "Window width (%B)": (p1 - p10), "Note": note if note else "",
        })
    df = pd.DataFrame(rows)
    summary = ""
    if len(df) >= 2:
        lo = df.loc[df["Window width (%B)"].idxmin()]
        hi = df.loc[df["Window width (%B)"].idxmax()]
        if hi["Window width (%B)"] > 0 and lo["Window width (%B)"] > 0:
            summary = (f"Narrowest window: <b>{_esc(lo['Analyte'])}</b> (S = {lo['S']:.1f}), {lo['Window width (%B)']:.1f} %B wide; "
                       f"widest: <b>{_esc(hi['Analyte'])}</b> (S = {hi['S']:.1f}), {hi['Window width (%B)']:.1f} %B wide "
                       f"({hi['Window width (%B)'] / lo['Window width (%B)']:.1f}× wider).")
    return df, summary


_EXPLORER_DEFAULTS = {"pa_ss_lkw_a": 2.4, "pa_ss_s_a": 4.0, "pa_ss_lkw_b": 16.4, "pa_ss_s_b": 40.0}


def _reset_explorer() -> None:
    for k, v in _EXPLORER_DEFAULTS.items():
        st.session_state[k] = v


@st.fragment
def _lss_explorer(m: engine.Method) -> None:
    st.caption("Set log kw and S for two made-up analytes. Defaults: a small molecule (S = 4) and a protein (S = 40), each "
               "with k = 1 near 40-60 %B. The teal band is k = 1-10; the coloured bands are each analyte's own window.")
    ca, cb = st.columns(2, gap="large")
    with ca:
        st.markdown("**Analyte A** (small-molecule-like)")
        lk_a = st.slider("log kw of A", 0.0, 60.0, _EXPLORER_DEFAULTS["pa_ss_lkw_a"], 0.1, key="pa_ss_lkw_a")
        s_a = st.slider("S of A", 1.0, 100.0, _EXPLORER_DEFAULTS["pa_ss_s_a"], 0.5, key="pa_ss_s_a")
    with cb:
        st.markdown("**Analyte B** (protein-like)")
        lk_b = st.slider("log kw of B", 0.0, 60.0, _EXPLORER_DEFAULTS["pa_ss_lkw_b"], 0.1, key="pa_ss_lkw_b")
        s_b = st.slider("S of B", 1.0, 100.0, _EXPLORER_DEFAULTS["pa_ss_s_b"], 0.5, key="pa_ss_s_b")
    st.button("Reset to S = 4 versus S = 40", key="pa_ss_reset", on_click=_reset_explorer)

    d = _dphi_per_pct(m)
    xs = np.linspace(0.0, 100.0, 201)
    phi = np.asarray(m.phi_from_pct(xs), dtype=float)
    fig = go.Figure()
    fig.add_hrect(y0=0.0, y1=1.0, fillcolor=_BAND_FILL, line_width=0, layer="below")
    info = []
    for label, lk, s, col, ytxt in (("A", lk_a, s_a, _BLUE, 3.75), ("B", lk_b, s_b, _GREEN, 3.35)):
        y = lk - s * phi
        fig.add_trace(go.Scatter(
            x=xs, y=y, mode="lines", name=f"{label}: log kw = {lk:.1f}, S = {s:g}", line=dict(color=col, width=3.2),
            customdata=np.column_stack([10.0 ** np.clip(y, -300, 300)]),
            hovertemplate=f"<b>{label}</b><br>%B = %{{x:.1f}}<br>log k = %{{y:.2f}}<br>k = %{{customdata[0]:.3g}}<extra></extra>"))
        p10, p1 = _window(m, lk, s)
        info.append((label, lk, s, p10, p1, 10.0 ** (s * d)))
        x0, x1 = max(p10, 0.0), min(p1, 100.0)
        if x1 > x0:
            fig.add_vrect(x0=x0, x1=x1, fillcolor=_rgba(col, 0.16), line_width=0, layer="below")
            fig.add_annotation(x=(x0 + x1) / 2.0, y=ytxt, xref="x", yref="y", text=f"<b>{label}: window {p1 - p10:.1f} %B wide</b>",
                               showarrow=False, font=dict(size=12, color=col), bgcolor="rgba(255,255,255,0.8)")
    _layout(fig, "Two hypothetical LSS lines: where is k between 1 and 10?", 450)
    fig.update_xaxes(title="%B in the mobile phase", range=[0, 100], showline=True, ticks="outside")
    tv = [-1, 0, 1, 2, 3, 4]
    fig.update_yaxes(title="log₁₀ k", range=[-1.2, 4.3], tickmode="array", tickvals=tv,
                     ticktext=[f"{v}  (k = {10.0 ** v:g})" for v in tv], showline=True, ticks="outside")
    _plot(fig, "pa_ss_explorer")

    cols = st.columns(2, gap="large")
    for col, (label, lk, s, p10, p1, fac) in zip(cols, info):
        wnote = _window_note(p10, p1)
        win = f"{p10:.1f}-{p1:.1f}" if not (p1 < 0 or p10 > 100) else "outside 0-100"
        with col:
            _md(kpi_grid([
                (f"{label}: k falls by", f"×{fac:.2f}", "per +1 %B", f"10^(S·Δφ) with S = {s:g}", "teal"),
                (f"{label}: window 1 < k < 10", win, "%B", (f"{p1 - p10:.1f} %B wide" + (f" ({wnote})" if wnote else "")), "indigo"),
                (f"{label}: k = 100 → 0.1", f"{300.0 / max(s * (_dphi_per_pct(m) * 100.0), 1e-9):.1f}", "%B", "three decades of k", "amber"),
            ]))
    (_, _, sA, a10, a1, _), (_, _, sB, b10, b1, _) = info
    wA, wB = a1 - a10, b1 - b10
    if wA > 0 and wB > 0:
        _note(f"B's useful window is {wA / wB:.1f}× {'narrower' if wB < wA else 'wider'} than A's (ratio of S: {sA / sB:.2f}; the window width "
              "scales as 1/S). A mixture of one analyte of each kind has no common isocratic %B at which both lie in 1 &lt; k &lt; 10 "
              "unless their windows overlap above.")


# =========================================================================== #
# 3. Gradient versus isocratic
# =========================================================================== #
def gradient_vs_isocratic(ctx) -> None:
    """The general elution problem on the current sample: isocratic slider versus the sidebar gradient."""
    _md(section_title("The general elution problem"))
    _intro("At one constant %B some analytes are still in the void while others have not left the column, and the late ones are "
           "broad. The gradient sweeps every analyte through its own good window, so peaks typically come out at a comparable width.")
    _gvi_lab(ctx)
    _try_this("Drag the isocratic %B up and down and read the verdict column; no setting puts every analyte in 1 &lt; k &lt; 10 unless their windows overlap. "
              "Then change <b>Gradient time</b> or <b>Start/End %B</b> in the sidebar (Program ▸ Linear) and watch the upper chromatogram.")


def _program_text(g: engine.Gradient) -> str:
    r = g.main_ramp()
    if r is None:
        return f"isocratic {g.b_initial:g} %B"
    return f"{r[2]:g} → {r[3]:g} %B in {r[1] - r[0]:g} min" if r[1] > r[0] else f"step {r[2]:g} → {r[3]:g} %B"


def _gep_numbers(ctx, idx: List[int], pct: float) -> dict:
    """Numbers for the general-elution-problem message, all from the LSS lines of the current analytes."""
    m, an = ctx.method, ctx.analytes
    lk = np.array([an[i].log_kw for i in idx])
    S = np.array([an[i].S for i in idx])
    pcts = np.arange(0.0, 100.01, 0.5)
    phi = np.asarray(m.phi_from_pct(pcts), dtype=float)
    K = 10.0 ** np.clip(lk[None, :] - S[None, :] * phi[:, None], -300, 300)
    count = ((K >= 1.0) & (K <= 10.0)).sum(axis=1)
    best = int(count.max())
    where = pcts[count == best]
    k_now = 10.0 ** np.clip(lk - S * float(m.phi_from_pct(pct)), -300, 300)
    p10 = np.array([_pct_at_k(m, l, s, 10.0) for l, s in zip(lk, S)])
    p1 = np.array([_pct_at_k(m, l, s, 1.0) for l, s in zip(lk, S)])
    j_hyd, j_pol = int(np.argmax(p10)), int(np.argmin(p1))                    # most / least retained analyte
    pA = float(np.clip(p10[j_hyd], 0.0, 100.0))                               # %B giving the most retained analyte k = 10
    pB = float(np.clip(p1[j_pol], 0.0, 100.0))                                # %B giving the least retained analyte k = 1
    return {
        "k_now": k_now, "n_good": int(((k_now >= 1) & (k_now <= 10)).sum()), "n_void": int((k_now < 1).sum()),
        "n_late": int((k_now > 10).sum()), "best": best, "best_lo": float(where.min()), "best_hi": float(where.max()),
        "hyd": idx[j_hyd], "pol": idx[j_pol], "pA": pA, "pB": pB, "pA_raw": float(p10[j_hyd]), "pB_raw": float(p1[j_pol]),
        "k_pol_at_A": _k_at(an[idx[j_pol]].log_kw, an[idx[j_pol]].S, float(m.phi_from_pct(pA))),
        "k_hyd_at_B": _k_at(an[idx[j_hyd]].log_kw, an[idx[j_hyd]].S, float(m.phi_from_pct(pB))),
        "p10": p10, "p1": p1,
    }


def _fig_windows(ctx, idx: List[int], g: dict, pct: float) -> go.Figure:
    """Each analyte's isocratic window 1 < k < 10 as a bar; the amber line is the chosen isocratic %B."""
    m, an = ctx.method, ctx.analytes
    order = sorted(range(len(idx)), key=lambda j: g["p10"][j])
    labels = [_esc(x) for x in _short_names([an[idx[j]].name for j in order], 24)]
    fig = go.Figure()
    b = np.asarray([p[1] for p in m.gradient.points], dtype=float)
    if b.max() - b.min() > 0.5:
        fig.add_vrect(x0=float(b.min()), x1=float(b.max()), fillcolor=theme.AMBER_TINT, line_width=0, layer="below")
    for lab, j in zip(labels, order):
        a = an[idx[j]]
        p10, p1 = float(g["p10"][j]), float(g["p1"][j])
        x0, x1 = max(p10, 0.0), min(p1, 100.0)
        if x1 <= x0:
            fig.add_trace(go.Scatter(x=[None], y=[lab], mode="markers", showlegend=False, hoverinfo="skip"))
            continue
        fig.add_trace(go.Bar(
            y=[lab], x=[x1 - x0], base=[x0], orientation="h", marker=dict(color=_color(a, idx[j]), line=dict(color="#FFFFFF", width=1)),
            showlegend=False, hovertemplate=f"<b>{_esc(a.name)}</b><br>1 &lt; k &lt; 10 between {p10:.1f} and {p1:.1f} %B<extra></extra>"))
    fig.add_vline(x=pct, line=dict(color=theme.AMBER, width=2.6))
    fig.add_annotation(x=pct, y=1.0, yref="paper", xref="x", text=f"isocratic {pct:g} %B", showarrow=False, yanchor="bottom",
                       font=dict(size=12, color=theme.AMBER))
    height = int(min(720, 120 + 24 * len(idx)))
    fig.update_layout(**theme.plotly_layout("Where is each analyte in 1 < k < 10?", height, legend=False))
    fig.update_layout(margin=dict(l=150, r=20, t=56, b=50), bargap=0.3, title=dict(y=0.97, yref="container", yanchor="top"))
    fig.update_xaxes(title="%B (shaded amber: range swept by your gradient)", range=[0, 100], showline=True, ticks="outside")
    fig.update_yaxes(autorange="reversed", categoryorder="array", categoryarray=labels, type="category")
    return fig


@st.fragment
def _gvi_lab(ctx) -> None:
    m, sim, an = ctx.method, ctx.sim, ctx.analytes
    idx = _real_idx(an)
    pe = [float(sim.pct_b_e[i]) for i in idx if math.isfinite(float(sim.pct_b_e[i]))]
    default = float(min(99.0, max(1.0, round(float(np.median(pe)))))) if pe else 30.0
    cap = float(np.clip(3.0 * sim.run_time, 60.0, 300.0))
    c1, c2 = st.columns([2, 1], gap="large")
    pct = c1.slider("Isocratic %B for the comparison run", 0.0, 100.0, default, 0.5, key=f"pa_gvi_pct_{ctx.sample_kind}", format="%.1f",
                    help="Starts at the median elution %B of your analytes in the sidebar gradient.")
    same_axis = c2.checkbox("Same time axis for both chromatograms", value=True, key="pa_gvi_same_axis")
    c2.caption(f"Isocratic run shown up to {cap:.0f} min at most.")

    # --- isocratic run: long enough for everything that elutes within the cap -----------------------------
    lk = [a.log_kw for a in an]
    S = [a.S for a in an]
    probe = m.replace(gradient=engine.Gradient.isocratic(pct, 10.0), run_time_min=None)
    tr = engine.retention_times(probe, lk, S)
    within = [float(t) for t in tr if t <= cap]
    t_iso = cap if not within else min(cap, max(1.15 * max(within), 6.0 * m.t0_min, 5.0))
    m_iso = m.replace(gradient=engine.Gradient.isocratic(pct, t_iso), run_time_min=t_iso)
    sim_iso = engine.simulate(m_iso, an)
    t_common = max(t_iso, sim.run_time) if same_axis else None

    g = _gep_numbers(ctx, idx, pct)
    n = len(idx)
    gone = [i for i in idx if not sim_iso.eluted[i]]
    # stacked full-width (viz.fig_chromatogram lays out its labels and legend for a wide panel) on one shared time axis
    xr = (0.0, t_common) if t_common else None
    f_g = viz.fig_chromatogram(sim, label_peaks=True, x_range=xr)
    f_g.update_layout(title_text=f"Your sidebar method: {_program_text(m.gradient)}")
    _plot(f_g, "pa_gvi_grad")
    f_i = viz.fig_chromatogram(sim_iso, label_peaks=True, x_range=xr)
    f_i.update_layout(title_text=f"Isocratic comparison run at {pct:g} %B")
    _plot(f_i, "pa_gvi_iso")

    # --- numbers: the general elution problem ---------------------------------------------------------------
    el = [int(i) for i in sim_iso.order if int(i) in set(idx) and sim_iso.eluted[int(i)]]
    el_g = [int(i) for i in sim.order if int(i) in set(idx) and sim.eluted[int(i)]]
    msgs = []
    if n >= 2:
        msgs.append(f"At <b>{pct:g} %B</b>, {g['n_good']} of {n} analytes have 1 &lt; k &lt; 10; {g['n_void']} are weakly retained or in the void (k &lt; 1) "
                    f"and {g['n_late']} are strongly retained (k &gt; 10)"
                    + (f", of which {len(gone)} do not elute within {cap:.0f} min" if gone else "") + ".")
        msgs.append(f"The <b>best single %B</b> keeps only {g['best']} of {n} analytes in 1 &lt; k &lt; 10 (at {g['best_lo']:.1f}"
                    + (f"-{g['best_hi']:.1f}" if g['best_hi'] > g['best_lo'] else "") + " %B).")
        a_h, a_p = an[g["hyd"]], an[g["pol"]]
        tr_h = _tr_eq(m.t0_min * (1.0 + g["k_hyd_at_B"]))
        if g["pA_raw"] <= 100.0:
            s_a = (f"To bring the most retained analyte (<b>{_esc(a_h.name)}</b>) to k = 10 you need {g['pA']:.1f} %B; there the least retained "
                   f"(<b>{_esc(a_p.name)}</b>) has {_k_eq(g['k_pol_at_A'])} ({_k_class(g['k_pol_at_A'])[1].lower()}).")
        else:
            s_a = (f"The most retained analyte (<b>{_esc(a_h.name)}</b>) does not reach k = 10 even at 100 %B; the least retained "
                   f"(<b>{_esc(a_p.name)}</b>) has {_k_eq(g['k_pol_at_A'])} there ({_k_class(g['k_pol_at_A'])[1].lower()}).")
        if g["pB_raw"] >= 0.0:
            s_b = (f" Choosing instead the %B where {_esc(a_p.name)} reaches k = 1 ({g['pB']:.1f} %B) gives {_esc(a_h.name)} "
                   f"{_k_eq(g['k_hyd_at_B'])} ({_k_class(g['k_hyd_at_B'])[1].lower()}; isocratic {tr_h}).")
        else:
            s_b = (f" {_esc(a_p.name)} has k &lt; 1 even at 0 %B, where {_esc(a_h.name)} has {_k_eq(g['k_hyd_at_B'])} "
                   f"({_k_class(g['k_hyd_at_B'])[1].lower()}; isocratic {tr_h}).")
        msgs.append(s_a + s_b)
    if len(el) >= 2 and len(el_g) >= 2:
        w_i = [float(sim_iso.w4[i]) * 60 for i in el]
        w_g = [float(sim.w4[i]) * 60 for i in el_g]
        r_i, r_g = w_i[-1] / max(w_i[0], 1e-9), w_g[-1] / max(w_g[0], 1e-9)
        tail = (" Late isocratic peaks are broad because peak width grows with (1 + k)." if r_i > 1.3 else
                " At this %B the eluted peaks happen to have similar k, so similar widths; move the slider to see late peaks broaden.")
        msgs.append(f"Peak width (4σ): isocratic {w_i[0]:.0f} s for the first eluting peak against {w_i[-1]:.0f} s for the last (×{r_i:.1f}); "
                    f"in your sidebar method {w_g[0]:.0f} s against {w_g[-1]:.0f} s (×{r_g:.1f})." + tail)
    wl, wr = st.columns([1, 1], gap="medium")
    with wl:
        _plot(_fig_windows(ctx, idx, g, pct), "pa_gvi_windows")
    with wr:
        if n < 2:
            _md(callout("info", "One analyte only", "The general elution problem needs at least two analytes of different hydrophobicity: add compounds in the sidebar."))
        else:
            _md(callout("warn" if g["n_good"] < n else "ok", "The general elution problem, with your numbers",
                        "<ul>" + "".join(f"<li>{x}</li>" for x in msgs) + "</ul>"))
        if gone:
            names = ", ".join(_esc(an[i].name) for i in gone[:6]) + (f" +{len(gone) - 6} more" if len(gone) > 6 else "")
            _md(callout("error", "Not eluted isocratically", f"{names}: predicted retention beyond the {cap:.0f} min cap at {pct:g} %B."))
    df = _gvi_table(ctx, idx, sim_iso, g, cap)
    st.dataframe(df, hide_index=True, width="stretch", height=min(35 * (len(df) + 1) + 3, 520))
    _note("k (gradient) is the instantaneous k at elution; k (isocratic) is constant. σ is the peak standard deviation in seconds. "
          "'Not eluted' means t<sub>R</sub> beyond the cap shown. The void marker is omitted. Model note: all values are simulated.")


def _gvi_table(ctx, idx: List[int], sim_iso: engine.Simulation, g: dict, cap: float) -> pd.DataFrame:
    sim, an = ctx.sim, ctx.analytes
    rows = []
    for j, i in enumerate(idx):
        k_iso = float(g["k_now"][j])
        elu = bool(sim_iso.eluted[i])
        _, short, _ = _k_class(k_iso)
        rows.append({
            "Analyte": an[i].name,
            "tR gradient (min)": f"{sim.t_R[i]:.2f}" if sim.eluted[i] else "not eluted",
            "k gradient": fmt_k(float(sim.k_e[i])),
            "σ gradient (s)": f"{sim.sigma_t[i] * 60:.1f}" if sim.eluted[i] else "-",
            "tR isocratic (min)": f"{sim_iso.t_R[i]:.2f}" if elu else f"not eluted (> {cap:.0f})",
            "k isocratic": fmt_k(k_iso),
            "σ isocratic (s)": f"{sim_iso.sigma_t[i] * 60:.1f}" if elu else "-",
            "Isocratic verdict": short,
        })
    return pd.DataFrame(rows)


# =========================================================================== #
# 4. Gradient steepness
# =========================================================================== #
def gradient_steepness(ctx) -> None:
    """Gradient time / flow what-ifs and how tR, %B and k at elution, widths, Rs and peak capacity respond."""
    _md(section_title("Gradient steepness: the one number behind every gradient"))
    _intro("A steeper gradient (shorter gradient time, higher flow, wider %B range) pushes analytes out earlier and sharper but leaves less "
           "room to separate them; a shallower one does the opposite. The larger an analyte's S, the less its elution %B depends on the gradient (proteins barely move).")
    st.latex(r"b = \frac{S\,\Delta\varphi\,t_0}{t_G}\qquad k_e \approx \frac{1}{2.303\,b}\;\;(k_0\gg 1)\qquad k^{*} = \frac{1}{1.15\,b} = 2\,k_e")
    _note("b = decades of log k lost per column volume of eluent (Δφ = change in organic fraction over the ramp, t<sub>0</sub> = column dead time, "
          "t<sub>G</sub> = gradient time); k<sub>e</sub> is the instantaneous k at elution and k* is Snyder's median k (see the Learn tab). S is each "
          "analyte's own, so every analyte has its own b. Doubling t<sub>G</sub> (or halving the flow) halves b.")
    ramp = _ramp_info(ctx)
    if isinstance(ramp, str):
        st.info(ramp)
        return
    if not ramp["simple"]:
        _md(callout("info", "Your program is not a single ramp",
                    f"The sidebar program has several segments, so this section uses its main ramp {ramp['b0']:g} → {ramp['b1']:g} %B over "
                    f"{ramp['tG']:g} min (after {ramp['hold0']:g} min initial hold) as one linear ramp with a {ramp['final']:g} min final hold."))
    _steepness_lab(ctx, ramp)
    _try_this("Use the sliders here for what-ifs, or press <b>Use these settings in the sidebar</b>. In the sidebar the same lever is "
              "<b>Gradient time (min)</b> under Program ▸ Linear; <b>Flow (mL/min)</b> under Column &amp; instrument changes b the same way, because b "
              "depends on tG·F relative to the column volume.")


def _ramp_info(ctx):
    """dict(b0, b1, tG, hold0, final, simple) of the main ramp, or a message string when there is no usable ramp."""
    g = ctx.method.gradient
    spec = method_dev.parse_linear_gradient(g)
    if spec is not None:
        b0, b1, tg, hold0, final, simple = spec.b_start, spec.b_end, spec.t_gradient, spec.initial_hold, spec.final_hold, True
    else:
        r = g.main_ramp()
        if r is None:
            return ("The sidebar program is isocratic, so there is no gradient time to vary. Set Program to Linear in the sidebar "
                    "(or open the previous section to compare isocratic and gradient runs).")
        t_start, t_end, b0, b1 = r
        tg, hold0, final, simple = t_end - t_start, t_start, 3.0, False
        if tg <= 1e-9:
            return "The sidebar program is a pure %B step with no ramp, so gradient steepness is undefined. Set Program to Linear in the sidebar."
    if not (b1 > b0 and tg > 0):
        return ("The what-if tools need an increasing gradient (start %B below end %B). Set Program to Linear with Start %B < End %B "
                "in the sidebar.")
    return {"b0": float(b0), "b1": float(b1), "tG": float(tg), "hold0": float(hold0), "final": float(final), "simple": simple}


def _tg_options(tg: float) -> List[float]:
    base = [1, 2, 3, 4, 5, 7.5, 10, 15, 20, 30, 40, 45, 60, 75, 90, 120, 150, 180, 240, 300, 360]
    return sorted({float(v) for v in base} | {round(float(tg), 3)})


def _tg_grid(tg: float) -> Tuple[float, ...]:
    g = {float(f"{v:.2g}") for v in np.geomspace(3.0, 300.0, 12)}
    return tuple(sorted(g | {round(float(tg), 3)}))


def _summary(sim: engine.Simulation, real: List[bool]) -> dict:
    """Separation metrics over the real (non-void) analytes: apex-eluted, adjacent pairs in elution order."""
    order = [int(i) for i in sim.order if real[int(i)] and sim.eluted[int(i)]]
    rs = [(float(sim.t_R[j] - sim.t_R[i]) / (2.0 * float(sim.sigma_t[i] + sim.sigma_t[j])), i, j) for i, j in zip(order[:-1], order[1:])]
    crit = min(rs) if rs else None
    sig = float(np.mean([sim.sigma_t[i] for i in order])) if order else float("nan")
    tg = sim.method.gradient.ramp_time()
    pc = 1.0 + (tg / (4.0 * sig) if tg > 0 else (sim.run_time - sim.t0) / (4.0 * sig)) if order else float("nan")
    return {"min_rs": crit[0] if crit else float("nan"), "pair": (crit[1], crit[2]) if crit else None, "peak_capacity": pc,
            "mean_w4_s": 4.0 * sig * 60.0 if order else float("nan"), "last_tR": float(max((sim.t_R[i] for i in order), default=float("nan"))),
            "run_time": float(sim.run_time), "n_eluted": len(order), "n_real": int(sum(real)),
            "pressure": float(np.max(sim.pressure_trace(n=120)[1]))}


@st.cache_data(show_spinner=False, max_entries=40)
def _scout_cached(key: str, _method: engine.Method, _analytes: list, tgs: Tuple[float, ...], b0: float, b1: float,
                  hold0: float, final: float) -> dict:
    """Scouting runs over a log-spaced set of gradient times; only plain lists/arrays are returned.  ``key`` (a string built by
    the caller from the method and the analytes' LSS parameters) is the cache key; the underscore arguments are not hashed."""
    runs = method_dev.scouting_runs(_method, _analytes, tgs, b0, b1, initial_hold_min=hold0, final_hold_min=final)
    real = [i for i, a in enumerate(_analytes) if not _is_void(a)] or list(range(len(_analytes)))
    tr = np.asarray(runs["tR"], dtype=float)[:, real]
    el = np.asarray(runs["eluted"], dtype=bool)[:, real]
    pct = np.asarray(runs["pct_b_e"], dtype=float)[:, real]
    sig = np.asarray(runs["sigma_t_min"], dtype=float)[:, real]
    phase = np.asarray(runs["phase"], dtype=object)[:, real]
    lk = np.array([_analytes[i].log_kw for i in real])
    S = np.array([_analytes[i].S for i in real])
    phi = np.asarray(_method.phi_from_pct(pct), dtype=float)
    ke = 10.0 ** np.clip(lk[None, :] - S[None, :] * phi, -300, 300)
    pc = []
    for r, tg in enumerate(tgs):
        s = sig[r][el[r]]
        pc.append(1.0 + tg / (4.0 * float(np.mean(s))) if s.size else float("nan"))
    names = [_analytes[i].name for i in real]
    colors = [_analytes[i].color for i in real]
    return {
        "tg": list(tgs), "names": names, "colors": colors, "S": S.tolist(), "tR": tr.tolist(), "eluted": el.tolist(), "pct": pct.tolist(),
        "sigma_min": sig.tolist(), "phase": phase.tolist(), "k_e": ke.tolist(), "min_rs": list(runs["min_rs"]), "peak_capacity": pc,
        "t0": float(runs["t0"]), "view": {"gradient_times_min": list(tgs), "tR": tr.tolist(), "eluted": el.tolist(), "names": names,
                                          "colors": colors, "t0": float(runs["t0"]), "phase": phase.tolist()},
    }


def _scout(ctx, m_base: engine.Method, ramp: dict) -> dict:
    an = ctx.analytes
    flat = m_base.replace(gradient=engine.Gradient.isocratic(ramp["b0"], 1.0), run_time_min=None)
    key = (f"{flat!r}|{ramp['b0']:.4f}|{ramp['b1']:.4f}|{ramp['hold0']:.3f}|{ramp['final']:.3f}|"
           + repr(tuple((a.name, round(a.log_kw, 6), round(a.S, 6), round(a.mw, 1), a.kind) for a in an)))
    return _scout_cached(key, flat, an, _tg_grid(ramp["tG"]), ramp["b0"], ramp["b1"], ramp["hold0"], ramp["final"])


def _band_label(ke: float) -> str:
    kb = method_dev.KE_BANDS
    lo, hi = kb["recommended"]
    if not math.isfinite(ke):
        return "n/a"
    if ke < kb["steep_below"]:
        return f"steep (k_e < {kb['steep_below']:g})"
    if ke < lo:
        return f"moderate ({kb['steep_below']:g}-{lo:g})"
    if ke <= hi:
        return f"in the {lo:g}-{hi:g} band"
    return f"shallow (> {hi:g})"


def _steep_table(ctx, sim2: engine.Simulation, an2: list, m2: engine.Method, ramp: dict, tg2: float, real: List[bool]) -> pd.DataFrame:
    snyder = method_dev.snyder_steepness(m2, an2)["rows"]
    comp = {r["index"]: r["G"] for r in viz.compression_table(sim2)}
    t_de = m2.t_dwell_min + ramp["hold0"]
    rows = []
    for i in (int(j) for j in sim2.order):
        if not real[i]:
            continue
        a, r = an2[i], snyder[i]
        s_e = float(sim2.s_e[i])
        if not sim2.eluted[i]:
            where = "not eluted"
        elif s_e <= t_de + 1e-9:
            where = "before ramp"
        elif s_e <= t_de + tg2 + 1e-9:
            where = "ramp"
        else:
            where = "final hold"
        ke = float(sim2.k_e[i])
        rows.append({
            "Analyte": a.name, "S": float(a.S), "b": r["b"],
            "tR (min)": float(sim2.t_R[i]) if sim2.eluted[i] else float("nan"),
            "%B at elution": float(sim2.pct_b_e[i]), "k at elution (k_e)": ke, "k_e band": _band_label(ke) if where == "ramp" else "outside ramp",
            "σ (s)": float(sim2.sigma_t[i]) * 60.0, "G": comp.get(i, float("nan")),
            "Rs to next": float(sim2.rs_next[i]) if sim2.eluted[i] else float("nan"), "Elutes in": where,
            "tG for k_e = 1 (min)": r["tG_for_ke1_min"],
        })
    return pd.DataFrame(rows)


def _fig_ke(d: dict, tg_now: float) -> go.Figure:
    tg = np.asarray(d["tg"], dtype=float)
    ke, el, phase = np.asarray(d["k_e"]), np.asarray(d["eluted"], dtype=bool), np.asarray(d["phase"], dtype=object)
    lo, hi = method_dev.KE_BANDS["recommended"]
    fig = go.Figure()
    fig.add_hrect(y0=lo, y1=hi, fillcolor=_BAND_FILL, line_width=0, layer="below")
    fig.add_annotation(xref="paper", yref="y", x=0.01, y=math.log10(hi), xanchor="left", yanchor="top", showarrow=False,   # log axis: annotation y is log10
                       text=f"k<sub>e</sub> {lo:g}-{hi:g} (k* {2 * lo:g}-{2 * hi:g}): returns diminish above", font=dict(size=11, color=theme.TEAL),
                       bgcolor="rgba(255,255,255,0.8)")
    vals = []
    for j, nm in enumerate(d["names"]):
        ok = el[:, j] & np.isfinite(ke[:, j]) & (ke[:, j] > 0)
        if not ok.any():
            continue
        vals += list(ke[ok, j])
        col = d["colors"][j] or "#0072B2"
        fig.add_trace(go.Scatter(
            x=tg[ok], y=ke[ok, j], mode="lines+markers", name=_esc(nm), line=dict(color=col, width=2),
            marker=dict(size=7, color=col, symbol=[_PHASE_SYMBOL.get(str(p), "circle") for p in phase[ok, j]]),
            hovertemplate=f"<b>{_esc(nm)}</b><br>tG = %{{x:g}} min<br>k at elution = %{{y:.3g}}<extra></extra>"))
    fig.add_vline(x=tg_now, line=dict(color=theme.AMBER, dash="dash", width=2))
    ylo = min(min(vals, default=0.1), 0.5) / 1.6
    yhi = max(max(vals, default=10.0), 8.0) * 1.6
    _layout(fig, "k at elution versus gradient time", 420, legend=len(d["names"]) <= 10, width=470.0)
    xv, xt = _log_ticks(min(tg), max(tg))
    yv, yt = _log_ticks(ylo, yhi)
    fig.update_xaxes(type="log", title="Gradient time tG (min)", range=[math.log10(min(tg) / 1.15), math.log10(max(tg) * 1.15)], showline=True,
                     ticks="outside", tickmode="array", tickvals=xv, ticktext=xt)
    fig.update_yaxes(type="log", title="Instantaneous k at elution", range=[math.log10(ylo), math.log10(yhi)], showline=True, ticks="outside",
                     tickmode="array", tickvals=yv, ticktext=yt)
    return fig


def _fig_rs_pc(d: dict, tg_now: float) -> go.Figure:
    tg = np.asarray(d["tg"], dtype=float)
    rs = np.asarray(d["min_rs"], dtype=float)
    pc = np.asarray(d["peak_capacity"], dtype=float)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tg, y=np.where(np.isfinite(rs), rs, None), mode="lines+markers", name="Minimum Rs (left)",
                             line=dict(color=theme.TEAL, width=2.4), marker=dict(size=7),
                             hovertemplate="tG = %{x:g} min<br>min Rs = %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=tg, y=np.where(np.isfinite(pc), pc, None), mode="lines+markers", name="Peak capacity (right)", yaxis="y2",
                             line=dict(color=theme.AMBER, width=2.0, dash="dot"), marker=dict(size=6, symbol="diamond"),
                             hovertemplate="tG = %{x:g} min<br>peak capacity = %{y:.0f}<extra></extra>"))
    fig.add_hline(y=1.5, line=dict(color="#6B7785", dash="dot", width=1.2))
    fig.add_annotation(xref="paper", yref="y", x=0.0, y=1.5, xanchor="left", yanchor="bottom", showarrow=False, text="Rs = 1.5",
                       font=dict(size=10, color=theme.INK_CAPTION))
    fig.add_vline(x=tg_now, line=dict(color=theme.AMBER, dash="dash", width=2))
    _layout(fig, "Resolution and peak capacity versus gradient time", 420, width=470.0)
    fig.update_layout(yaxis2=dict(title=dict(text="Peak capacity", font=dict(color=theme.AMBER)), overlaying="y", side="right", showgrid=False,
                                  tickfont=dict(color=theme.AMBER), rangemode="tozero"))
    xv, xt = _log_ticks(min(tg), max(tg))
    fig.update_xaxes(type="log", title="Gradient time tG (min)", range=[math.log10(min(tg) / 1.15), math.log10(max(tg) * 1.15)], showline=True,
                     ticks="outside", tickmode="array", tickvals=xv, ticktext=xt)
    fig.update_layout(yaxis=dict(title=dict(text="Minimum Rs between adjacent peaks"), rangemode="tozero", showline=True, ticks="outside"))
    return fig


def _pct_change(new: float, old: float, up: str = "higher", down: str = "lower") -> str:
    if not (math.isfinite(new) and math.isfinite(old)) or old == 0:
        return ""
    return f"{abs(new / old - 1.0) * 100:.0f} % {up if new > old else down}"


def _compare_html(s2: dict, s0: dict, tg2: float, tg0: float, f2: float, f0: float, g2: float, g0: float) -> str:
    if abs(tg2 - tg0) < 1e-9 and abs(f2 - f0) < 1e-9:
        return ("This is your sidebar gradient. Move the gradient-time or flow slider to see what a steeper or shallower gradient does to "
                "retention, widths, resolution and peak capacity.")
    steeper = (tg2 * f2) < (tg0 * f0)
    lead = ("<b>Steeper</b> than your sidebar gradient (less eluent volume per %B)" if steeper else
            "<b>Shallower</b> than your sidebar gradient (more eluent volume per %B)")
    items = []
    if all(math.isfinite(x) for x in (s2["last_tR"], s0["last_tR"])):
        items.append(f"last peak at {s2['last_tR']:.1f} min (sidebar {s0['last_tR']:.1f} min), run time {s2['run_time']:.1f} min (sidebar {s0['run_time']:.1f})")
    if all(math.isfinite(x) for x in (s2["mean_w4_s"], s0["mean_w4_s"])):
        items.append(f"mean peak width 4σ = {s2['mean_w4_s']:.0f} s (sidebar {s0['mean_w4_s']:.0f} s): peaks are {_pct_change(s2['mean_w4_s'], s0['mean_w4_s'], 'broader', 'narrower')}")
    if all(math.isfinite(x) for x in (s2["min_rs"], s0["min_rs"])):
        items.append(f"minimum Rs = {s2['min_rs']:.2f} (sidebar {s0['min_rs']:.2f})")
    if all(math.isfinite(x) for x in (s2["peak_capacity"], s0["peak_capacity"])):
        items.append(f"peak capacity = {s2['peak_capacity']:.0f} (sidebar {s0['peak_capacity']:.0f})")
    if all(math.isfinite(x) for x in (g2, g0)):
        items.append(f"mean band-compression factor G = {g2:.2f} (sidebar {g0:.2f}); G &lt; 1 means the gradient narrows the bands, more so when it is steeper")
    return lead + ":<ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul>"


def _s_effect_text(d: dict, m: engine.Method) -> Tuple[str, str]:
    """(title, text) on how far the elution %B moves per 10-fold change of gradient time for the smallest and largest S
    in the sample (least-squares slope of %B at elution against log10 tG over the points that eluted inside the ramp).
    The 'larger S, smaller shift' claim is only made when these numbers support it."""
    pct, S = np.asarray(d["pct"], dtype=float), np.asarray(d["S"], dtype=float)
    phase, el, tg = np.asarray(d["phase"], dtype=object), np.asarray(d["eluted"], dtype=bool), np.asarray(d["tg"], dtype=float)
    rows = []
    for j in range(S.size):
        ok = el[:, j] & (phase[:, j] == "ramp")
        if ok.sum() >= 4:
            rows.append((float(S[j]), -float(np.polyfit(np.log10(tg[ok]), pct[ok, j], 1)[0]), d["names"][j]))
    if len(rows) < 2:
        return "", ""
    lo, hi = min(rows), max(rows)                                    # by S
    if hi[0] < 1.15 * lo[0]:
        return "", ""
    span = max(float(m.phi_B) - float(m.phi_A), 1e-9)
    exp_lo, exp_hi = 100.0 / (lo[0] * span), 100.0 / (hi[0] * span)
    supported = hi[1] < 0.85 * lo[1]
    text = (f"Per 10-fold longer gradient the elution %B falls by {lo[1]:.1f} %B for <b>{_esc(lo[2])}</b> (S = {lo[0]:.1f}) and by "
            f"{hi[1]:.1f} %B for <b>{_esc(hi[2])}</b> (S = {hi[0]:.1f}).")
    if supported:
        text += " The larger S, the less the elution %B depends on the gradient time."
        if hi[0] >= 20.0:
            text += " Proteins (S of tens) therefore elute at almost the same %B whatever the gradient time."
    if all(abs(o / e - 1.0) <= 0.25 for o, e in ((lo[1], exp_lo), (hi[1], exp_hi))):
        text += (f" This is close to the model rule 100/(S·(φ<sub>B</sub> − φ<sub>A</sub>)) points per decade of t<sub>G</sub> "
                 f"({exp_lo:.1f} and {exp_hi:.1f} %B), which holds while the analyte elutes well inside the ramp.")
    return ("Larger S, smaller shift of the elution %B" if supported else "Elution %B versus gradient time"), text


def _request_sidebar(tg: float, flow: float, ramp: dict) -> None:
    """Ask the sidebar to adopt this ramp (``ui.sidebar.apply_pending`` applies it before the widgets exist) and rerun the app."""
    st.session_state["_pending"] = {"grad_mode": "Linear", "b0": ramp["b0"], "b1": ramp["b1"], "tg": float(tg),
                                    "hold0": ramp["hold0"], "hold1": ramp["final"], "flow": float(flow)}
    st.rerun()


@st.fragment
def _steepness_lab(ctx, ramp: dict) -> None:
    m = ctx.method
    an = ctx.analytes
    real = [not _is_void(a) for a in an]
    if not any(real):
        real = [True] * len(an)
    tg0, f0 = ramp["tG"], float(m.flow_mL_min)
    spec_cols = phases.COLUMNS.get(ctx.column_key, {})
    lo, hi = spec_cols.get("flow_range", (0.25 * f0, 2.0 * f0))
    lo, hi = max(float(lo), 0.25 * f0), min(float(hi), 2.0 * f0)
    if not hi > lo + 1e-9:
        lo, hi = 0.5 * f0, 1.5 * f0
    step = float(max(round((hi - lo) / 50.0, 3), 0.001))

    tag = f"{tg0:g}_{ramp['b0']:g}_{ramp['b1']:g}_{ramp['hold0']:g}_{f0:g}_{ctx.column_key}"
    c1, c2 = st.columns([3, 2], gap="large")
    tg2 = float(c1.select_slider("Gradient time tG (min)", options=_tg_options(tg0), value=round(tg0, 3), key=f"pa_gs_tg_{tag}",
                                 format_func=lambda v: f"{v:g}"))
    f2 = float(c2.slider("Flow (mL/min)", float(lo), float(hi), float(min(max(f0, lo), hi)), step, key=f"pa_gs_flow_{tag}", format="%.3f"))
    if c2.button("Use these settings in the sidebar", key="pa_gs_apply",
                 help="Sets Program ▸ Linear with this ramp, gradient time and flow (replaces a multi-step table)."):
        _request_sidebar(tg2, f2, ramp)

    def build(tg: float, f: float):
        g = engine.Gradient.linear(ramp["b0"], ramp["b1"], tg, ramp["hold0"], ramp["final"])
        mm = m.replace(gradient=g, flow_mL_min=f, run_time_min=None)
        aa = ctx.builder(mm)
        return mm, aa, engine.simulate(mm, aa)

    m2, an2, sim2 = build(tg2, f2)
    m0, an0, sim0 = build(tg0, f0)
    s2, s0 = _summary(sim2, real), _summary(sim0, real)
    t0_2 = float(m2.t0_min)
    d_phi = abs(float(m2.phi_from_pct(ramp["b1"])) - float(m2.phi_from_pct(ramp["b0"])))
    S_med = float(np.median([a.S for a, r in zip(an2, real) if r]))
    b_med = S_med * d_phi * t0_2 / tg2
    lim = spec_cols.get("max_pressure_bar")
    p_col = "red" if (lim and s2["pressure"] > lim) else ("amber" if (lim and s2["pressure"] > 0.8 * lim) else "green")
    rs_val = f"{s2['min_rs']:.2f}" if math.isfinite(s2["min_rs"]) else "n/a"
    rs_col = "slate" if not math.isfinite(s2["min_rs"]) else ("green" if s2["min_rs"] >= 1.5 else ("amber" if s2["min_rs"] >= 1.0 else "red"))
    pair = ""
    if s2["pair"]:
        pair = f"{_esc(an2[s2['pair'][0]].name)} / {_esc(an2[s2['pair'][1]].name)}"
    _md(kpi_grid([
        ("Gradient time", f"{tg2:g}", "min", f"tG/t0 = {tg2 / t0_2:.1f} column volumes; sidebar {tg0:g} min", "teal"),
        ("Steepness b (median S)", f"{b_med:.2f}", "", f"S = {S_med:.1f}, Δφ = {d_phi:.2f}, t0 = {t0_2:.2f} min", "amber"),
        ("Last peak elutes", f"{s2['last_tR']:.1f}" if math.isfinite(s2["last_tR"]) else "n/a", "min", f"run time {s2['run_time']:.1f} min", "indigo"),
        ("Minimum Rs", rs_val, "", pair or "need ≥ 2 eluted peaks", rs_col),
        ("Peak capacity", f"{s2['peak_capacity']:.0f}" if math.isfinite(s2["peak_capacity"]) else "n/a", "", "1 + tG/(4 σ̄), gradient estimate", "teal"),
        ("Max pressure", f"{s2['pressure']:.0f}", "bar", f"limit {lim:g} bar" if lim else "model estimate ±30 %", p_col),
    ]))
    if s2["n_eluted"] < s2["n_real"]:
        gone = [an2[i].name for i in range(len(an2)) if real[i] and not sim2.eluted[i]]
        _md(callout("warn", "Not everything elutes", f"{_esc(', '.join(gone[:6]))}{' ...' if len(gone) > 6 else ''}: not eluted by the end of this run "
                                                       "(final %B too low or run too short). Metrics use the peaks that did elute."))

    g_rows = viz.compression_table(sim2)
    g_rows0 = viz.compression_table(sim0)
    gm = lambda rr: float(np.nanmean([r["G"] for r in rr if real[r["index"]]])) if any(real[r["index"]] for r in rr) else float("nan")
    _md(callout("info", "Compared with your sidebar gradient", _compare_html(s2, s0, tg2, tg0, f2, f0, gm(g_rows), gm(g_rows0))))

    fig = viz.fig_chromatogram(sim2, label_peaks=True)
    fig.update_layout(title_text=f"What-if: {ramp['b0']:g} → {ramp['b1']:g} %B in {tg2:g} min at {f2:g} mL/min")
    _plot(fig, "pa_gs_chrom")

    df = _steep_table(ctx, sim2, an2, m2, ramp, tg2, real)
    st.dataframe(df, hide_index=True, width="stretch", height=min(35 * (len(df) + 1) + 3, 420), column_config={
        "S": st.column_config.NumberColumn(format="%.1f"), "b": st.column_config.NumberColumn(format="%.3f", help="S·Δφ·t0/tG for this analyte"),
        "tR (min)": st.column_config.NumberColumn(format="%.2f"), "%B at elution": st.column_config.NumberColumn(format="%.1f"),
        "k at elution (k_e)": st.column_config.NumberColumn(format="%.3g"), "σ (s)": st.column_config.NumberColumn(format="%.2f"),
        "G": st.column_config.NumberColumn(format="%.2f", help="Gradient compression factor: σ(gradient) / σ(isocratic at the same k)"),
        "Rs to next": st.column_config.NumberColumn(format="%.2f"),
        "tG for k_e = 1 (min)": st.column_config.NumberColumn(format="%.0f", help="Gradient time that would give k_e = 1 for this analyte on this column and flow (k0 ≫ 1 rule)"),
    })
    kb = method_dev.KE_BANDS["recommended"]
    ks = [r for r in df["tG for k_e = 1 (min)"].tolist() if math.isfinite(r)]
    if ks:
        _note(f"To reach k<sub>e</sub> = 1 on this column and flow, t<sub>G</sub> would have to be about {min(ks):.0f}-{max(ks):.0f} min across your analytes "
              f"(the larger the S, the longer). Analytes below the {kb[0]:g}-{kb[1]:g} band are eluted 'steeply': a focused (shallow) segment "
              "around the target usually pays off more than lengthening the whole gradient (Method development ▸ Focused gradient). "
              "Model note: values are simulated, k<sub>e</sub> is exact in the model, the 1/(2.303 b) rule only for k<sub>0</sub> ≫ 1.")

    # --- trends over gradient time (scouting runs, cached) ---------------------------------------------------
    _md(section_title("Trend over gradient time (log-spaced scouting runs at this flow)"))
    try:
        d = _scout(ctx, m.replace(flow_mL_min=f2), ramp)
    except ValueError as exc:
        st.info(f"Scouting runs are not possible for this method: {exc}")
        return
    _note("<b>Question 1.</b> How much later do peaks elute in a longer gradient, and which ones move most?")
    figr = viz.fig_tR_vs_tG(d["view"])
    figr.add_vline(x=tg2, line=dict(color=theme.AMBER, dash="dash", width=2))
    _plot(figr, "pa_gs_trg")
    _note("<b>Question 2 (left).</b> How steep is the gradient for each analyte (k at elution), and where does a longer gradient stop paying off? "
          "<b>Question 3 (right).</b> What do I get in resolution and peak capacity for the extra time?")
    ca, cb = st.columns(2, gap="medium")
    with ca:
        _plot(_fig_ke(d, tg2), "pa_gs_ke")
    with cb:
        _plot(_fig_rs_pc(d, tg2), "pa_gs_rs")
    _note("<b>Question 4.</b> How much narrower than an isocratic peak at the same k does the gradient make each band (at the gradient time chosen above)?")
    keep = [i for i, r in enumerate(real) if r]
    sim_real = sim2 if len(keep) == len(an2) else engine.simulate(m2, [an2[i] for i in keep])
    _plot(viz.fig_compression(sim_real), "pa_gs_comp")
    title, msg = _s_effect_text(d, m)
    if msg:
        _md(callout("tip", title, msg))
    _note("Reading the plots: tR grows with tG; k at elution grows roughly in proportion to tG (log-log slope near 1) for analytes that start with k<sub>0</sub> ≫ 1, because k<sub>e</sub> ≈ tG/(2.303·S·Δφ·t0); "
          "the minimum Rs and the peak capacity usually rise with tG with diminishing returns, but the minimum Rs can dip where two analytes with different S "
          "swap places (their LSS lines cross, so they co-elute at that gradient time). The teal band is the 'recommended' window k<sub>e</sub> = 1-5 (k* = 2-10) used in Method development; the often-quoted target k* of about 2-5 is its lower half. Circles: eluted in the ramp; squares: eluted in the final hold; triangles: eluted before the gradient reached them. "
          "Model note: widths, Rs and peak capacity come from the teaching-grade width model (see Validation &amp; scope); real peak capacities may be lower.")
