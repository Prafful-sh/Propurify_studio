"""
Figures, SVG schematics and the interactive "inside the column" studio for RP-HPLC Studio.

Everything here is *presentation*: no chromatographic model lives in this module.  Numbers
come from :class:`engine.Simulation` (exact LSS migration, band widths with gradient
compression) and :mod:`physics` (Knox plate height, diffusion).  Where a figure compares two
quantities that the engine does not expose directly (isocratic-equivalent width, Van Deemter
curves) the calculation re-uses the *same* physics functions and the same formulas as
``engine`` so the numbers are consistent (a test checks this).

Conventions
-----------
* Plotly builders return ``go.Figure`` and never touch Streamlit.
* Units on every axis: time in min, signal in mAU, flow in mL/min, plate height in um,
  pressure in bar, widths in s.
* Colours: analytes use ``Analyte.color`` or ``compounds.PALETTE`` (Okabe-Ito based, colour-blind
  safe); amber = gradient / %B, teal = total signal, red = pressure, as in :mod:`theme`.
  Information is never carried by colour alone (direct labels, dash styles, patterns).
* Not-eluted analytes (``sim.eluted`` False) never get a peak; they are named in a legend entry
  and an annotation instead.

SVG schematics (``svg_*``) are teaching cartoons.  They are *not to scale* and their numeric
labels are illustrative unless taken from the Method (``svg_system_flow``).
"""

from __future__ import annotations

import html as _html
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape as _xml_escape

import numpy as np
import plotly.graph_objects as go

from . import engine, physics as ph, theme
from .compounds import PALETTE

__all__ = [
    "fig_chromatogram", "fig_gradient_program", "fig_lss_lines", "fig_peak_width_budget",
    "fig_compression", "fig_van_deemter", "fig_pressure", "fig_heatmap", "fig_tR_vs_tG",
    "fig_residue_contributions", "fig_ph_scan", "column_studio_html",
    "svg_system_flow", "svg_retention_mechanism", "svg_ion_pairing", "svg_gradient_focusing",
    "svg_solvent_strength",
]

# --------------------------------------------------------------------------- #
# Small shared helpers
# --------------------------------------------------------------------------- #
_GRID = "#EEF1F3"
_KIND_STYLE = {            # colour, dash, label  (colour-blind-safe Okabe-Ito hues + dash style)
    "small": ("#0072B2", "solid", "small molecule"),
    "peptide": ("#D55E00", "dash", "peptide"),
    "protein": ("#009E73", "dot", "protein"),
}
# variance components of the peak-width budget: key, label, colour, hatch pattern
_VAR_PARTS = (
    ("col", "Column (dispersion + gradient compression)", "#0072B2", ""),
    ("inj", "Injection volume / solvent strength", "#E69F00", "/"),
    ("ec", "Extra-column (tubing, injector, flow cell)", "#D55E00", "x"),
    ("det", "Detector time constant", "#009E73", "."),
    ("tail", "Tailing (exponential)", "#CC79A7", "+"),
)


def _color(analytes: Sequence[engine.Analyte], i: int) -> str:
    c = getattr(analytes[i], "color", None)
    return c if c else PALETTE[i % len(PALETTE)]


def _is_void(a: engine.Analyte) -> bool:
    return bool((a.meta or {}).get("void_marker", False))


def _fin(x) -> bool:
    try:
        return bool(np.isfinite(x))
    except TypeError:
        return False


def _fmt_t(t: float, nd: int = 2) -> str:
    """Retention time for text: huge values (analyte effectively never elutes) are shown as '>10000'."""
    if not _fin(t):
        return "n/a"
    return f"{t:.{nd}f}" if t < 1.0e4 else ">10000"


def _esc(s: Any) -> str:
    return _html.escape(str(s), quote=False)


def _short(s: str, n: int = 18) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "\u2026"


def _short_mid(s: str, n: int) -> str:
    """Shorten to ``n`` characters keeping the head AND the tail ('Amyloid b\u2026-42)'): names that differ only
    at the end (peptide fragments, isoforms, 'ligand 1' ... 'ligand 12') stay distinguishable."""
    s = str(s)
    if len(s) <= n:
        return s
    tail = max(3, n // 3)
    return s[: max(n - tail - 1, 1)] + "\u2026" + s[-tail:]


def _dedupe(labels: Sequence[str]) -> List[str]:
    """Make labels pairwise different by appending ' (2)', ' (3)', ... to later repeats.  Plotly merges
    bars / points that share a category string, so category labels MUST be unique."""
    out: List[str] = []
    used = set(str(x) for x in labels)
    seen: Dict[str, int] = {}
    taken: set = set()
    for lab in (str(x) for x in labels):
        if lab not in taken:
            taken.add(lab)
            out.append(lab)
            seen.setdefault(lab, 1)
            continue
        k = seen.get(lab, 1)
        while True:
            k += 1
            cand = f"{lab} ({k})"
            if cand not in taken and cand not in used:
                break
        seen[lab] = k
        taken.add(cand)
        out.append(cand)
    return out


def _unique_short(names: Sequence[str], n: int = 18) -> List[str]:
    """Short display labels (<= ~``n`` characters) that are pairwise different.

    Plain truncation (``_short``) first; names whose truncations collide are shortened head+tail instead
    (so '... (1-40)' and '... (1-42)' stay apart); anything still identical (e.g. two analytes with exactly
    the same name) gets a ' (2)' suffix.  Use for every categorical axis and every set of direct labels."""
    names = [str(x) for x in names]
    out = [_short(s, n) for s in names]
    count: Dict[str, int] = {}
    for lab in out:
        count[lab] = count.get(lab, 0) + 1
    # head+tail when truncations collide, or when the cut leaves an unclosed '(' (it would hide the '(1-7)' / '(1-42)' part)
    out = [(_short_mid(s, n) if len(s) > n and (count[lab] > 1 or lab.count("(") > lab.count(")")) else lab) for s, lab in zip(names, out)]
    return _dedupe(out)


_TICK_FONT_PX = 13.0       # theme.plotly_layout font size (tick labels use it)
_MAX_BAR_TEXT = 10         # bar charts print a text label per bar only up to this many analytes (more would overprint)
_B_BASE = 52               # bottom margin (px) that holds UN-rotated tick labels + the axis title (validated layout)


def _xtick_margin_px(labels: Sequence[str], angle_deg: float, *, font_px: float = _TICK_FONT_PX) -> int:
    """Bottom margin (px) that holds the x tick labels (rotated by ``angle_deg``) AND the axis title.

    A label of w x h px rotated by theta spans w sin(theta) + h cos(theta) vertically.  Calibrated by measuring
    tick-label and axis-title bounding boxes in headless Chromium (2-19 characters, 0 to 90 degrees; see
    tests): glyph width 0.68 em on average with the wide fallback font, line height 1.3 em, labels start 8 px
    below the axis, and the axis title ends 29.7 px below the labels' lowest edge.  The estimate uses 0.72 em
    per glyph (a margin for font differences), a 28 px title block (its bounding box ends about 2 px below the
    visible glyphs) and 6 px of air.  Un-rotated labels keep the standard margin ``_B_BASE``."""
    if abs(float(angle_deg)) < 1e-9:
        return _B_BASE
    th = math.radians(abs(float(angle_deg)))
    w = 0.72 * font_px * max((len(str(s)) for s in labels), default=1)
    h = 1.3 * font_px
    return int(math.ceil(8.0 + w * math.sin(th) + h * math.cos(th) + 28.0 + 6.0))


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    try:
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    except ValueError:
        return f"rgba(100,100,100,{alpha})"
    return f"rgba({r},{g},{b},{alpha})"


def _nice_step(span: float, n: int = 5) -> float:
    """1-2-5 tick step giving about ``n`` ticks over ``span``."""
    if not _fin(span) or span <= 0:
        return 1.0
    raw = span / n
    mag = 10.0 ** math.floor(math.log10(raw))
    for m in (1.0, 2.0, 5.0, 10.0):
        if raw <= m * mag * 1.0001:
            return m * mag
    return 10.0 * mag


def _empty_fig(msg: str, title: str = "", height: int = 380) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(**theme.plotly_layout(title, height, legend=False))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.add_annotation(text=_esc(msg), xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
                       font=dict(size=14, color=theme.INK_CAPTION))
    return fig


def _resolve_highlight(sim: engine.Simulation, highlight) -> set:
    """Indices selected by ``highlight`` (int index, analyte name, or an iterable of those)."""
    if highlight is None:
        return set()
    items = [highlight] if isinstance(highlight, (int, np.integer, str)) else list(highlight)
    names = [a.name for a in sim.analytes]
    out = set()
    for it in items:
        if isinstance(it, (int, np.integer)) and 0 <= int(it) < len(names):
            out.add(int(it))
        elif isinstance(it, str) and it in names:
            out.add(names.index(it))
    return out


def _x_range(sim: engine.Simulation, x_range) -> Tuple[float, float]:
    if x_range is not None:
        x0, x1 = float(x_range[0]), float(x_range[1])
        if x1 > x0:
            return x0, x1
    return 0.0, float(sim.run_time)


def _time_grid(sim: engine.Simulation, x0: float, x1: float, noise: bool) -> np.ndarray:
    """Uniform grid, refined around every eluted peak so narrow peaks are not under-sampled."""
    if noise:
        n = int(min(9000, max(3000, (x1 - x0) * 150.0)))
        return np.linspace(x0, x1, n)
    pieces = [np.linspace(x0, x1, 3000)]
    for i in range(len(sim.analytes)):
        if not (sim.eluted[i] and _fin(sim.t_R[i])):
            continue
        sg, tau = float(sim.sigma_g[i]), float(sim.tau_tail[i])
        lo, hi = sim.t_R[i] - 6.0 * sg, sim.t_R[i] + 6.0 * sg + 7.0 * tau
        if hi < x0 or lo > x1:
            continue
        pieces.append(np.linspace(max(lo, x0), min(hi, x1), 90))
    return np.unique(np.concatenate(pieces))


def _ticks_from_zero(ymax: float, n: int = 5):
    step = _nice_step(ymax, n)
    vals = np.arange(0.0, ymax + 0.5 * step, step)
    return [float(v) for v in vals]


def _apply_axes(fig: go.Figure, x_title: str, y_title: str) -> None:
    fig.update_xaxes(title=dict(text=x_title), showline=True, ticks="outside", mirror=False)
    fig.update_yaxes(title=dict(text=y_title), showline=True, ticks="outside")


def _gradient_polyline(points: Sequence[Tuple[float, float]], shift: float, t_end: float):
    """(t, %B) breakpoints delayed by ``shift`` min, starting at (0, %B0) and held to ``t_end``."""
    pts = [(float(t) + shift, float(b)) for t, b in points]
    if shift > 1e-12:
        pts.insert(0, (0.0, pts[0][1]))
    if pts[-1][0] < t_end:
        pts.append((t_end, pts[-1][1]))
    return [p[0] for p in pts], [p[1] for p in pts]


def _legend_rows(texts: Sequence[str], width_px: float = 640.0, char_px: float = 6.2, swatch_px: float = 46.0) -> int:
    """Estimated number of legend rows (conservative width so a narrow container never overlaps the plot)."""
    rows, used = 1, 0.0
    for s_ in texts:
        w = char_px * len(str(s_)) + swatch_px
        if used > 0 and used + w > width_px:
            rows, used = rows + 1, w
        else:
            used += w
    return rows


def _wrap(text: str, width: int = 108) -> str:
    import textwrap
    return "<br>".join(textwrap.wrap(text, width=width))


_LEGEND_ROW_PX = 29      # measured height of one wrapped legend row (font size 11)



def _finish_layout(fig: go.Figure, title: str, height: int, *, l: int = 65, r: int = 30, b: int = _B_BASE,
                   caption: Optional[str] = None, extra_top: int = 0, hovermode: str = "closest",
                   x_labels: Optional[Sequence[str]] = None, x_tickangle: float = 0.0) -> Tuple[int, int]:
    """Apply the theme and place title (top), wrapped legend (just above the plot) and caption (below).

    ``height`` is the nominal figure height for a one-row legend and a one-line caption; the figure grows
    by one legend row / caption line / extra tick-label row at a time so the plot area keeps its size.
    ``b`` is the bottom margin that must hold the x tick labels and the axis title; the caption is placed
    *below* that band, never inside it.  For categorical x axes pass the (final) tick labels and their
    rotation as ``x_labels`` / ``x_tickangle``: ``b`` is then raised to the height the rotated labels and the
    title need (``_xtick_margin_px``).  Returns (plot_width_estimate_px, plot_height_px)."""
    if caption:
        caption = _wrap(caption)
    if x_labels is not None:
        b = max(b, _xtick_margin_px(x_labels, x_tickangle))
    texts = [tr.name for tr in fig.data if getattr(tr, "showlegend", None) is not False and getattr(tr, "name", None)]
    rows = _legend_rows(texts) if texts else 0
    cap_lines = (caption.count("<br>") + 1) if caption else 0
    t = 44 + _LEGEND_ROW_PX * rows + extra_top
    nb = b + (15 * cap_lines + 12 if caption else 0)
    total = int(height + _LEGEND_ROW_PX * max(rows - 1, 0) + 15 * max(cap_lines - 1, 0) + max(b - _B_BASE, 0))
    plot_h = max(total - t - nb, 120)
    fig.update_layout(**theme.plotly_layout(title, total, legend=bool(texts)))
    fig.update_layout(
        title=dict(text=title, x=0.0, xanchor="left", y=1.0 - 12.0 / total, yanchor="top", font=dict(size=15, color=theme.INK_HEADING)),
        margin=dict(l=l, r=r, t=t, b=nb), hovermode=hovermode,
        legend=dict(orientation="h", yanchor="bottom", y=1.0 + 6.0 / plot_h, xanchor="left", x=0.0, font=dict(size=11)))
    if caption:
        fig.add_annotation(xref="paper", yref="paper", x=0.0, y=-(nb - 6.0) / plot_h, xanchor="left", yanchor="bottom", showarrow=False,
                           align="left", text=caption, font=dict(size=11, color=theme.INK_CAPTION))
    return 700, plot_h


def _boxes_hit(a, b, pad: float = 2.0) -> bool:
    return not (a[1] + pad < b[0] or b[1] + pad < a[0] or a[3] + pad < b[2] or b[3] + pad < a[2])


def _label_offsets(xs: Sequence[float], ys: Sequence[float], widths: Sequence[float], *, up: bool = True, h: float = 14.0,
                   base: float = 16.0, step: float = 7.0, obstacles: Sequence[tuple] = (), limit: float = 220.0) -> List[float]:
    """Dodge-placement of text labels, all in pixel units (x right, y up).  Label i sits ``o_i`` px
    above (``up``) or below its anchor (xs[i], ys[i]); the smallest o_i (>= base) whose box is
    free of previously placed boxes, leader lines and ``obstacles`` (x0, x1, y0, y1) is chosen.
    Labels are placed in order of increasing x."""
    placed: List[tuple] = list(obstacles)
    out = [base] * len(xs)
    for i in sorted(range(len(xs)), key=lambda k: xs[k]):
        x, y, w = xs[i], ys[i], widths[i]
        o = base
        while o < limit:
            box = (x - w / 2.0, x + w / 2.0, y + o, y + o + h) if up else (x - w / 2.0, x + w / 2.0, y - o - h, y - o)
            if not any(_boxes_hit(box, p) for p in placed):
                break
            o += step
        out[i] = o
        placed.append(box)
        placed.append((x - 1.0, x + 1.0, y, y + o) if up else (x - 1.0, x + 1.0, y - o, y))
    return out


def _spread(vals: Sequence[float], gap: float, lo: float, hi: float) -> List[float]:
    """Spread 1-D positions (px) so neighbours are >= ``gap`` apart inside [lo, hi] (keeps order)."""
    order = sorted(range(len(vals)), key=lambda k: vals[k])
    pos = [float(vals[k]) for k in order]
    for k in range(1, len(pos)):
        pos[k] = max(pos[k], pos[k - 1] + gap)
    if pos and pos[-1] > hi:
        pos[-1] = hi
        for k in range(len(pos) - 2, -1, -1):
            pos[k] = min(pos[k], pos[k + 1] - gap)
    out = [0.0] * len(vals)
    for k, v in zip(order, pos):
        out[k] = max(v, lo)
    return out


_SUP = str.maketrans("0123456789-", "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207b")


def _k_text(v: int) -> str:
    """k = 10**v as a short tick text."""
    return f"{10.0 ** v:g}" if -1 <= v <= 3 else "10" + str(v).translate(_SUP)


def _log_ticks(lo: float, hi: float):
    """1-2-5 tick values for a log axis between lo and hi."""
    vals = []
    for e in range(int(math.floor(math.log10(lo))) - 1, int(math.ceil(math.log10(hi))) + 1):
        for m in (1, 2, 5):
            v = m * 10.0 ** e
            if lo * 0.999 <= v <= hi * 1.001:
                vals.append(v)
    return vals


# --------------------------------------------------------------------------- #
# 1. Chromatogram
# --------------------------------------------------------------------------- #
def fig_chromatogram(sim: engine.Simulation, *, show_gradient: bool = True, label_peaks: bool = True,
                     noise: bool = False, highlight=None, x_range=None, show_void: bool = True,
                     overlay_components: bool = False) -> go.Figure:
    """Simulated chromatogram: signal (mAU) vs time (min).

    * gradient (pump %B programmed + composition at the column outlet) on a secondary amber axis;
    * apex markers carry hover text with tR, %B at elution, k at start/elution, sigma, Rs;
    * peak labels are placed so that they do not overlap each other or neighbouring peaks; the
      critical pair gets a Rs bracket under the baseline;
    * ``highlight``: analyte index / name / iterable of them (others are dimmed);
    * ``overlay_components``: coloured area under each analyte's own peak;
    * ``x_range``: (t_min, t_max) zoom.  Analytes that do not elute within the run are named in
      the legend and in a note (they have no peak).
    """
    m = sim.method
    ans = sim.analytes
    A = len(ans)
    x0, x1 = _x_range(sim, x_range)
    hi = _resolve_highlight(sim, highlight)
    t = _time_grid(sim, x0, x1, noise)
    t, y_clean, peaks = sim.chromatogram(t=t, noise=False, per_peak=True)
    y = sim.chromatogram(t=t, noise=True)[1] if noise else y_clean
    base = y_clean - np.sum(peaks, axis=0)

    vis = [i for i in range(A) if sim.eluted[i] and _fin(sim.t_R[i]) and x0 <= sim.t_R[i] <= x1]
    apex: Dict[int, Tuple[float, float]] = {}
    for i in vis:
        j = int(np.argmax(peaks[i]))
        apex[i] = (float(t[j]), float(y_clean[j]))

    fig = go.Figure()
    shade = set(vis) if overlay_components else (hi & set(vis))
    for i in sorted(shade):                                          # coloured components
        col = _color(ans, i)
        fig.add_trace(go.Scatter(
            x=t, y=base + peaks[i], mode="lines", name=_esc(ans[i].name) + " (component)", line=dict(color=col, width=1.0),
            fill="tozeroy", fillcolor=_rgba(col, 0.42 if i in hi else 0.28), hoverinfo="skip", showlegend=False, legendgroup=f"a{i}"))
    pct_out = np.asarray(m.pct_from_phi(m.phi_outlet(t)), dtype=float)
    fig.add_trace(go.Scatter(                                         # total signal
        x=t, y=y, mode="lines", name="Total signal", line=dict(color=theme.SIGNAL_COLOR, width=1.8), customdata=pct_out,
        hovertemplate="t = %{x:.2f} min<br>%{y:.1f} mAU<br>%B at column outlet = %{customdata:.1f}<extra></extra>"))
    for i in vis:                                                     # apex markers
        a = ans[i]
        rs = sim.rs_next[i]
        tip = (f"<b>{_esc(a.name)}</b><br>tR = {sim.t_R[i]:.2f} min<br>%B at elution = {sim.pct_b_e[i]:.1f}"
               f"<br>k at start = {sim.k0[i]:.3g}, k at elution = {sim.k_e[i]:.2f}"
               f"<br>\u03c3 = {sim.sigma_t[i] * 60:.1f} s (4\u03c3 = {sim.w4[i] * 60:.1f} s)<br>height = {sim.height_mAU[i]:.1f} mAU"
               + (f"<br>Rs to next peak = {rs:.2f}" if _fin(rs) else ""))
        dim = bool(hi) and i not in hi
        nm = _esc(a.name) + (" (void marker)" if _is_void(a) else f" (tR {sim.t_R[i]:.2f})")
        fig.add_trace(go.Scatter(
            x=[apex[i][0]], y=[apex[i][1]], mode="markers", name=nm, legendgroup=f"a{i}", text=[tip], hovertemplate="%{text}<extra></extra>",
            marker=dict(color=_color(ans, i), size=11 if i in hi else 9, symbol="circle", line=dict(color="#FFFFFF", width=1.5),
                        opacity=0.35 if dim else 1.0)))
    gone = [i for i in range(A) if not sim.eluted[i] or not _fin(sim.t_R[i])]
    for i in gone:                                                    # never eluting
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers", hoverinfo="skip",
            name=f"{_esc(ans[i].name)}: not eluted (pred. tR {_fmt_t(sim.t_R[i], 1)} min)",
            marker=dict(color="#6B7785", symbol="circle-open", size=10, line=dict(width=2))))
    void_idx: List[int] = []                                          # positions in fig.data of the t0 / t_D marker lines
    if show_void:
        t0, tdw = float(sim.t0), float(sim.t_dwell)
        for xv, nm, line in ((t0, f"t0 = {t0:.2f} min (unretained solute)", dict(color="#6B7785", width=1.3, dash="dot")),
                             (tdw, f"t_D = {tdw:.2f} min (gradient reaches column)", dict(color=theme.AMBER, width=1.3, dash="dashdot"))):
            if x0 <= xv <= x1 and xv > 1e-9:
                void_idx.append(len(fig.data))
                fig.add_trace(go.Scatter(x=[xv, xv], y=[0.0, 1.0], mode="lines", name=nm, line=line, hoverinfo="skip"))
    if show_gradient:
        tp, bp = _gradient_polyline(m.gradient.points, 0.0, max(x1, sim.run_time))
        fig.add_trace(go.Scatter(x=tp, y=bp, yaxis="y2", mode="lines", name="Pump %B (programmed)", line=dict(color=theme.GRADIENT_COLOR, width=2.2),
                                 hovertemplate="pump: %{y:.1f} %B at %{x:.2f} min<extra></extra>"))
        fig.add_trace(go.Scatter(x=t, y=pct_out, yaxis="y2", mode="lines", name="%B at column outlet (delayed by t_D + t0)",
                                 line=dict(color=theme.GRADIENT_COLOR, width=1.5, dash="dot"), hoverinfo="skip"))

    note = None
    if gone:
        names = ", ".join(f"{_short(ans[i].name, 16)} ({_fmt_t(sim.t_R[i], 1)})" for i in gone[:6]) + (f" +{len(gone) - 6} more" if len(gone) > 6 else "")
        note = f"Not eluted within the {sim.run_time:.0f} min run (predicted tR, min): {names}."
    height = 470
    _, plot_h = _finish_layout(fig, "Simulated chromatogram", height, l=65, r=65 if show_gradient else 30, b=52, caption=note)
    plot_h = float(plot_h)
    plot_w = 700.0

    # ---- y range: room for non-overlapping labels above, Rs bracket below ----------------- #
    ymax_d = float(max(np.max(y), max((v[1] for v in apex.values()), default=0.0), 1e-9))
    ymin_d = float(min(np.min(y), 0.0))
    span = max(ymax_d - ymin_d, 1e-9)
    cp = sim.critical_pair()
    cp_vis = cp is not None and cp[0] in apex and cp[1] in apex
    ybot = ymin_d - (0.13 * span if cp_vis else 0.02 * span)
    px_min = plot_w / max(x1 - x0, 1e-9)
    lab_idx = [i for i in vis if not _is_void(ans[i])] if label_peaks else []
    many = len(lab_idx) > 6
    short_nm = dict(zip(lab_idx, _unique_short([ans[i].name for i in lab_idx], 18)))
    texts = {i: (short_nm[i] if many else f"{short_nm[i]} {sim.t_R[i]:.2f}") for i in lab_idx}
    rng = (ymax_d - ybot) * 1.18
    offs: Dict[int, float] = {}
    for _ in range(6):
        sc = plot_h / rng
        wid = [6.1 * len(texts[i]) + 10 for i in lab_idx]
        xs = [min(max((apex[i][0] - x0) * px_min, wid[k] / 2.0 + 2.0), plot_w - wid[k] / 2.0 - 2.0) for k, i in enumerate(lab_idx)]   # keep boxes inside the plot
        ys = [(apex[i][1] - ybot) * sc for i in lab_idx]
        obst = [((apex[i][0] - x0) * px_min - 4, (apex[i][0] - x0) * px_min + 4, 0.0, (apex[i][1] - ybot) * sc) for i in vis]
        o = _label_offsets(xs, ys, wid, up=True, obstacles=obst)
        offs = dict(zip(lab_idx, o))
        top = max([ys[k] + o[k] + 16 for k in range(len(lab_idx))] + [(ymax_d - ybot) * sc + 8])
        if top <= plot_h:
            break
        rng *= top / plot_h * 1.03
    ytop = ybot + rng
    ticks = [v for v in _ticks_from_zero(ymax_d) if v <= ytop]
    for k in void_idx:                       # add_trace stored a COPY: edit the figure's own trace so the line spans the whole y range
        fig.data[k].y = (ybot, ytop)

    for k, i in enumerate(lab_idx):
        ax, ay = apex[i]
        dim = bool(hi) and i not in hi
        txt = f"<b>{_esc(texts[i])}</b>" if i in hi else _esc(texts[i])
        fig.add_annotation(
            x=ax, y=ay, xref="x", yref="y", text=txt, showarrow=True, arrowhead=0, arrowwidth=0.9, standoff=3, ax=xs[k] - (ax - x0) * px_min, ay=-offs[i], yanchor="bottom",
            arrowcolor=_rgba(_color(ans, i), 0.35 if dim else 0.85), font=dict(size=11, color=theme.INK_CAPTION if dim else theme.INK_STRONG))
    if cp_vis:                                                        # critical-pair resolution bracket
        i, j = cp
        rs = float(sim.rs_next[i])
        cp_names = _unique_short([ans[i].name, ans[j].name], 14)
        cls = "baseline" if rs >= 1.5 else ("partial" if rs >= 1.0 else "poor")
        col = theme.GREEN if rs >= 1.5 else (theme.AMBER if rs >= 1.0 else theme.RED)
        yb = ymin_d - 0.055 * span
        xa, xb = sorted((apex[i][0], apex[j][0]))
        tk = 0.018 * span
        for (xx0, yy0, xx1, yy1) in ((xa, yb, xb, yb), (xa, yb - tk, xa, yb + tk), (xb, yb - tk, xb, yb + tk)):
            fig.add_shape(type="line", x0=xx0, y0=yy0, x1=xx1, y1=yy1, xref="x", yref="y", line=dict(color=col, width=2))
        mid_px = ((xa + xb) / 2.0 - x0) * px_min
        fig.add_annotation(
            x=(xa + xb) / 2.0, y=yb, xref="x", yref="y", yanchor="top", yshift=-4, showarrow=False,
            xanchor="left" if mid_px < 150 else ("right" if mid_px > plot_w - 150 else "center"),
            text=f"<b>Rs = {rs:.2f}</b> ({cls}): critical pair {_esc(cp_names[0])} / {_esc(cp_names[1])}",
            font=dict(size=11, color=col), bgcolor="rgba(255,255,255,0.85)")
    _apply_axes(fig, "Time (min)", f"Absorbance at {m.detector.wavelength_nm:g} nm (mAU)")
    fig.update_xaxes(range=[x0, x1])
    fig.update_yaxes(range=[ybot, ytop], tickmode="array", tickvals=ticks, ticktext=[f"{v:g}" for v in ticks])
    if show_gradient:
        fig.update_layout(
            yaxis2=dict(title=dict(text="%B (eluent B)", font=dict(color=theme.AMBER)), range=[0, 100], side="right", showgrid=False,
                        tickmode="array", tickvals=[0, 20, 40, 60, 80, 100], tickfont=dict(color=theme.AMBER), linecolor=theme.AMBER_BORDER, ticks="outside"),
            yaxis=dict(overlaying="y2", side="left"))                 # signal drawn on top of the gradient
    return fig


# --------------------------------------------------------------------------- #
# 2. Gradient program with delays
# --------------------------------------------------------------------------- #
def fig_gradient_program(sim: engine.Simulation) -> go.Figure:
    """Pump %B vs time with the column-inlet (delayed by t_D) and column-outlet/detector
    (delayed by t_D + t0) compositions.  Elution points sit on the outlet curve (a peak elutes at the
    composition that has just reached the column outlet).  A zoom of the first minutes (lower
    panel) shows the two delays with arrows."""
    from plotly.subplots import make_subplots
    m = sim.method
    t_end = float(sim.run_time)
    tD, t0 = float(sim.t_dwell), float(sim.t0)
    pts = np.asarray(m.gradient.points, dtype=float)
    dB = np.abs(np.diff(pts[:, 1]))
    has_ramp = bool(dB.size and dB.max() > 1e-9)
    ramp = np.nonzero(dB > 1e-9)[0] if has_ramp else np.array([], dtype=int)
    ramp_start = float(pts[ramp[0], 0]) if has_ramp else 0.0
    seg_len = float(pts[ramp[0] + 1, 0] - pts[ramp[0], 0]) if has_ramp else 0.0
    delay = tD + t0
    z0 = max(0.0, ramp_start - 0.7 * delay - 0.2)
    z1 = min(t_end, ramp_start + min(3.4 * delay + 0.5, max(seg_len, 0.0) + 0.8 * delay + 0.3))
    zoom = has_ramp and z1 - z0 > 0.3

    if zoom:
        fig = make_subplots(rows=2, cols=1, row_heights=[0.64, 0.36], vertical_spacing=0.22)
    else:
        fig = go.Figure()
    curves = ((0.0, "Pump (programmed)", theme.GRADIENT_COLOR, "solid", 3.0),
              (tD, f"Column inlet (t_D = {tD:.2f} min later)", theme.GRADIENT_COLOR, "dash", 2.0),
              (tD + t0, f"Column outlet / detector (t_D + t0 = {tD + t0:.2f} min later)", theme.INDIGO, "dot", 2.6))
    for shift, name, color, dash, width in curves:
        tx, by = _gradient_polyline(m.gradient.points, shift, t_end)
        kw = dict(x=tx, y=by, mode="lines", name=name, line=dict(color=color, dash=dash, width=width),
                  hovertemplate=f"{_esc(name)}<br>%{{y:.1f}} %B at %{{x:.2f}} min<extra></extra>")
        fig.add_trace(go.Scatter(**kw), row=1, col=1) if zoom else fig.add_trace(go.Scatter(**kw))
        if zoom:
            kw.update(showlegend=False)
            fig.add_trace(go.Scatter(**kw), row=2, col=1)

    ans = sim.analytes
    idx = [i for i in range(len(ans)) if sim.eluted[i] and _fin(sim.t_R[i]) and _fin(sim.pct_b_e[i])]
    if idx:
        kw = dict(x=[sim.t_R[i] for i in idx], y=[sim.pct_b_e[i] for i in idx], mode="markers", name="Elution (tR, %B at elution)",
                  marker=dict(size=11, color=[_color(ans, i) for i in idx], line=dict(color="#FFFFFF", width=1.5), symbol="diamond"),
                  customdata=[[ans[i].name, sim.k_e[i]] for i in idx],
                  hovertemplate="<b>%{customdata[0]}</b><br>tR = %{x:.2f} min<br>%B at elution = %{y:.1f}<br>k at elution = %{customdata[1]:.2f}<extra></extra>")
        fig.add_trace(go.Scatter(**kw), row=1, col=1) if zoom else fig.add_trace(go.Scatter(**kw))
    gone = [i for i in range(len(ans)) if i not in idx]
    note = None
    if gone:
        note = "Not eluted in this run: " + ", ".join(_short(ans[i].name, 16) for i in gone[:6]) + "."
    height = 560 if zoom else 420
    _, plot_h = _finish_layout(fig, "Gradient program and its delays", height, b=52, caption=note)

    # annotations that need the pixel size of the main panel
    ph_main = (plot_h * 0.64) if zoom else float(plot_h)
    plot_w = 700.0
    if idx:
        xs = [sim.t_R[i] / max(t_end, 1e-9) * plot_w for i in idx]
        ys = [sim.pct_b_e[i] / 104.0 * ph_main for i in idx]
        txt = _unique_short([ans[i].name for i in idx], 14)
        o = _label_offsets(xs, ys, [6.1 * len(s) + 8 for s in txt], up=False, base=14.0,
                           obstacles=[(x - 5, x + 5, y - 6, y + 6) for x, y in zip(xs, ys)])
        for k, i in enumerate(idx):
            fig.add_annotation(x=sim.t_R[i], y=sim.pct_b_e[i], xref="x", yref="y", text=_esc(txt[k]), showarrow=True, arrowhead=0, arrowwidth=0.8,
                               arrowcolor=_rgba(_color(ans, i), 0.8), ax=0, ay=o[k], yanchor="top", standoff=4, font=dict(size=11, color=theme.INK_STRONG))
    if zoom:
        t_a = ramp_start + min(1.2 * delay, 0.5 * seg_len)
        b_a = float(m.gradient.pct_at(t_a))
        sfx = "2"
        for a0, a1, txt, col in ((t_a, t_a + tD, f"t_D = {tD:.2f} min (dwell volume / flow)", theme.AMBER),
                                 (t_a + tD, t_a + tD + t0, f"t0 = {t0:.2f} min (column void volume / flow)", theme.INDIGO)):
            if a1 - a0 < 1e-3:
                continue
            fig.add_annotation(x=a1, y=b_a, ax=a0, ay=b_a, xref="x" + sfx, yref="y" + sfx, axref="x" + sfx, ayref="y" + sfx, showarrow=True,
                               arrowhead=2, arrowside="end+start", arrowwidth=1.8, arrowcolor=col, text="")
            fig.add_annotation(x=0.5 * (a0 + a1), y=b_a, xref="x" + sfx, yref="y" + sfx, text=txt, showarrow=False, xanchor="left" if a1 - a0 < 0.3 * (z1 - z0) else "center",
                               yshift=-20 if col == theme.INDIGO else 22, font=dict(size=11, color=col), bgcolor="rgba(255,255,255,0.85)")
        lo_b, hi_b = float(m.gradient.pct_at(z0)), float(m.gradient.pct_at(z1))
        fig.add_annotation(xref="x2 domain", yref="y2 domain", x=0.01, y=0.98, xanchor="left", yanchor="top", showarrow=False,
                           text="Zoom on the start: the programmed ramp reaches the column t_D later and the detector t_D + t0 later",
                           font=dict(size=11, color=theme.INK_CAPTION))
        fig.update_xaxes(range=[z0, z1], row=2, col=1, title=dict(text="Time (min), zoom"), showline=True, ticks="outside")
        fig.update_yaxes(range=[lo_b - 6, hi_b + 8], row=2, col=1, title=dict(text="%B"), showline=True, ticks="outside")
    fig.update_xaxes(range=[0, t_end], row=1, col=1, title=dict(text="Time (min)"), showline=True, ticks="outside") if zoom else \
        fig.update_xaxes(range=[0, t_end], title=dict(text="Time (min)"), showline=True, ticks="outside")
    fig.update_yaxes(range=[0, 104], title=dict(text="%B (eluent B)"), showline=True, ticks="outside", **(dict(row=1, col=1) if zoom else {}))
    if zoom:
        for ax_name in ("xaxis2", "yaxis2"):
            fig.layout[ax_name].update(gridcolor=_GRID, zeroline=False, linecolor=theme.BORDER_STRONG)
    return fig


# --------------------------------------------------------------------------- #
# 3. LSS lines
# --------------------------------------------------------------------------- #
def fig_lss_lines(sim: engine.Simulation, *, as_k: bool = False) -> go.Figure:
    """Retention factor vs %B for every analyte: log10 k = log_kw - S*phi (straight lines).

    The window of compositions swept by the gradient is shaded; a diamond marks where each analyte
    elutes (instantaneous k at elution).  ``as_k=True`` plots k on a logarithmic axis instead of
    log10 k.  Steeper lines (large S: peptides, proteins) switch from retained to unretained over a
    much narrower %B range than small molecules."""
    m = sim.method
    ans = sim.analytes
    xs = np.linspace(0.0, 100.0, 201)
    phi = np.asarray(m.phi_from_pct(xs), dtype=float)
    fig = go.Figure()
    top = -1.0
    for i, a in enumerate(ans):
        lk = a.log_kw - a.S * phi
        top = max(top, float(lk[0]))
        fig.add_trace(go.Scatter(
            x=xs, y=10.0 ** lk if as_k else lk, mode="lines", name=f"{_esc(a.name)} (S = {a.S:.1f})", legendgroup=f"a{i}",
            line=dict(color=_color(ans, i), width=2.2, dash=_KIND_STYLE.get(a.kind, _KIND_STYLE["small"])[1]),
            customdata=np.column_stack([lk, 10.0 ** lk]),
            hovertemplate=f"<b>{_esc(a.name)}</b><br>%B = %{{x:.1f}}<br>log k = %{{customdata[0]:.2f}}<br>k = %{{customdata[1]:.3g}}<extra></extra>"))
    ok = [i for i in range(len(ans)) if sim.eluted[i] and _fin(sim.pct_b_e[i]) and _fin(sim.k_e[i]) and sim.k_e[i] > 0 and 0.0 <= sim.pct_b_e[i] <= 100.0]
    ytop = min(max(top, 1.0), 6.0) + 0.3
    ybot = -1.5
    if ok:
        ke = np.asarray([sim.k_e[i] for i in ok])
        fig.add_trace(go.Scatter(
            x=[sim.pct_b_e[i] for i in ok], y=ke if as_k else np.log10(ke), mode="markers", name="Elution point in this gradient",
            marker=dict(symbol="diamond", size=12, color=[_color(ans, i) for i in ok], line=dict(color=theme.INK_STRONG, width=1.2)),
            customdata=[[ans[i].name, sim.t_R[i], sim.k_e[i]] for i in ok],
            hovertemplate="<b>%{customdata[0]}</b> elutes at tR = %{customdata[1]:.2f} min<br>%B = %{x:.1f}<br>k at elution = %{customdata[2]:.2f}<extra></extra>"))
    b = np.asarray([p[1] for p in m.gradient.points], dtype=float)
    lo, hi = float(b.min()), float(b.max())
    if hi - lo > 0.5:
        fig.add_vrect(x0=lo, x1=hi, fillcolor=theme.AMBER_TINT, line_width=0, layer="below")
        fig.add_annotation(xref="x", yref="paper", x=(lo + hi) / 2.0, y=0.02, yanchor="bottom", showarrow=False,
                           text=f"gradient window ({lo:g}\u2013{hi:g} %B)", font=dict(size=11, color=theme.AMBER))
    else:
        fig.add_vline(x=lo, line=dict(color=theme.AMBER, dash="dash"))
        fig.add_annotation(xref="x", yref="paper", x=lo, y=0.02, yanchor="bottom", xanchor="left", showarrow=False, text=f"isocratic {lo:g} %B", font=dict(size=11, color=theme.AMBER))
    caption = "Shaded teal band: k = 1\u201310, the usual working window for isocratic runs (rule of thumb). Lines are the LSS model log k = log kw \u2212 S\u00b7\u03c6; S is larger for larger solutes."
    _, plot_h = _finish_layout(fig, "Linear-solvent-strength lines: retention vs %B", 470, l=75, caption=caption, extra_top=14)
    if ok and len(ok) <= 10:                                         # staggered, leader-line labels
        rngy = ytop - ybot
        plot_w = 700.0
        xs_px = [sim.pct_b_e[i] / 100.0 * plot_w for i in ok]
        yv = [math.log10(float(sim.k_e[i])) for i in ok]       # log10 k: also the annotation coordinate on the log-k axis (plotly annotations use log10 values on a log axis)
        ys_px = [(v - ybot) / rngy * plot_h for v in yv]
        txt = _unique_short([ans[i].name for i in ok], 14)
        o = _label_offsets(xs_px, ys_px, [6.1 * len(s) + 8 for s in txt], up=True, base=18.0,
                           obstacles=[(x - 8, x + 8, y - 8, y + 8) for x, y in zip(xs_px, ys_px)])
        for k, i in enumerate(ok):
            fig.add_annotation(x=sim.pct_b_e[i], y=yv[k], xref="x", yref="y", text=_esc(txt[k]), showarrow=True, arrowhead=0, arrowwidth=0.8,
                               arrowcolor=_rgba(_color(ans, i), 0.85), ax=0, ay=-o[k], yanchor="bottom", standoff=6, font=dict(size=11, color=theme.INK_STRONG))
    if as_k:
        fig.add_hrect(y0=1.0, y1=10.0, fillcolor="rgba(15,76,92,0.07)", line_width=0, layer="below")
        tv = [10.0 ** v for v in range(-1, int(math.ceil(ytop)) + 1)]
        fig.update_yaxes(type="log", range=[ybot, ytop], tickvals=tv, ticktext=[f"{v:g}" for v in tv])
        ytitle = "Retention factor k (log scale)"
    else:
        fig.add_hrect(y0=0.0, y1=1.0, fillcolor="rgba(15,76,92,0.07)", line_width=0, layer="below")
        tv = list(range(-1, int(math.ceil(ytop))))
        fig.update_yaxes(range=[ybot, ytop], tickmode="array", tickvals=tv, ticktext=[f"{v}  (k = {_k_text(v)})" for v in tv])
        ytitle = "log\u2081\u2080 k"
    _apply_axes(fig, "%B in the mobile phase (eluent B)", ytitle)
    fig.update_xaxes(range=[0, 100])
    return fig


# --------------------------------------------------------------------------- #
# 4. Peak width budget
# --------------------------------------------------------------------------- #
def fig_peak_width_budget(sim: engine.Simulation) -> go.Figure:
    """Stacked variance fractions per analyte (they add: sigma_t^2 = sigma_col^2 + sigma_inj^2 +
    sigma_ec^2 + sigma_det^2 + tau^2).  Reading it: the biggest block is what to fix first."""
    ans = sim.analytes
    idx = [int(i) for i in sim.order if sim.eluted[i] and _fin(sim.t_R[i])]
    if not idx:
        return _empty_fig("No analyte elutes within the run time - nothing to budget.", "Peak width budget")
    parts = {
        "col": np.asarray([sim.sigma_col[i] ** 2 for i in idx]),
        "inj": np.asarray([sim.sigma_inj[i] ** 2 for i in idx]),
        "ec": np.full(len(idx), float(sim.sigma_ec) ** 2),
        "det": np.full(len(idx), float(sim.sigma_det) ** 2),
        "tail": np.asarray([sim.tau_tail[i] ** 2 for i in idx]),
    }
    tot = sum(parts.values())
    tot_safe = np.where(tot > 0, tot, 1.0)
    labels = _unique_short([ans[i].name for i in idx], 14)             # category names must be unique (plotly merges equal ones)
    fig = go.Figure()
    for key, label, color, pat in _VAR_PARTS:
        v = parts[key]
        fig.add_trace(go.Bar(
            x=labels, y=100.0 * v / tot_safe, name=label, marker=dict(color=color, pattern=dict(shape=pat, fgcolor="#FFFFFF", size=6, solidity=0.35),
                                                                        line=dict(color="#FFFFFF", width=0.8)),
            customdata=np.column_stack([np.sqrt(v) * 60.0, np.sqrt(tot) * 60.0]),
            hovertemplate="<b>%{x}</b><br>" + _esc(label) + "<br>%{y:.1f} % of variance<br>equivalent \u03c3 = %{customdata[0]:.2f} s<br>total \u03c3 = %{customdata[1]:.2f} s<extra></extra>"))
    if len(idx) <= _MAX_BAR_TEXT:                                      # per-bar text only while it fits; otherwise it is in the hover
        fig.add_trace(go.Scatter(x=labels, y=[103.0] * len(idx), mode="text", text=[f"\u03c3 = {np.sqrt(v) * 60:.1f} s" for v in tot],
                                 textposition="top center", textfont=dict(size=11, color=theme.INK_STRONG), showlegend=False, hoverinfo="skip"))
    gone = [i for i in range(len(ans)) if i not in idx]
    cap = "Variances add: \u03c3\u00b2(total) = \u03c3\u00b2(column) + \u03c3\u00b2(injection) + \u03c3\u00b2(extra-column) + \u03c3\u00b2(detector) + \u03c4\u00b2(tail). The largest block is the first thing to fix."
    if gone:
        cap += " Not shown (not eluted): " + ", ".join(_short(ans[i].name, 16) for i in gone[:6]) + "."
    angle = -30 if len(idx) > 5 else 0
    _finish_layout(fig, "Peak width budget: where does the variance come from?", 470, caption=cap, extra_top=8, x_labels=labels, x_tickangle=angle)
    fig.update_layout(barmode="stack", bargap=0.35, legend=dict(traceorder="normal"))
    _apply_axes(fig, "Analyte (in order of elution)", "Share of peak variance (%)")
    fig.update_yaxes(range=[0, 118], tickvals=[0, 25, 50, 75, 100])
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=labels, tickangle=angle)
    return fig


# --------------------------------------------------------------------------- #
# 5. Gradient band compression
# --------------------------------------------------------------------------- #
def _h_tilde(method: engine.Method, a: engine.Analyte, phi: float, k: float) -> float:
    """H/L (dimensionless) at composition phi and retention k.  Same formula as
    ``engine._plate_height_tilde`` (verified in tests) but built from the public physics API."""
    col = method.column
    dp_cm = col.dp_um * 1e-4
    d = float(ph.diffusion_cm2_s(a.mw, a.kind, phi, method.temp_C, method.organic))
    nu = method.u0_cm_s * dp_cm / d
    h = float(ph.reduced_plate_height(nu, k, a.kind))
    return h * (col.dp_um * 1e-3) / col.length_mm


def compression_table(sim: engine.Simulation) -> List[dict]:
    """Per eluted analyte: isocratic-equivalent column sigma at (phi_e, k_e), actual gradient sigma_col
    and G = sigma_col / sigma_iso (all sigmas in seconds).  Used by :func:`fig_compression`."""
    rows = []
    for i in (int(j) for j in sim.order):
        if not (sim.eluted[i] and _fin(sim.t_R[i]) and _fin(sim.k_e[i])):
            continue
        ht = _h_tilde(sim.method, sim.analytes[i], float(sim.phi_e[i]), float(sim.k_e[i]))
        s_iso = sim.t0 * (1.0 + sim.k_e[i]) * math.sqrt(ht)
        rows.append(dict(index=i, name=sim.analytes[i].name, sigma_iso_s=s_iso * 60.0, sigma_col_s=float(sim.sigma_col[i]) * 60.0,
                         sigma_total_s=float(sim.sigma_t[i]) * 60.0, G=float(sim.sigma_col[i]) / s_iso if s_iso > 0 else float("nan"),
                         k_e=float(sim.k_e[i])))
    return rows


def fig_compression(sim: engine.Simulation) -> go.Figure:
    """Isocratic-equivalent column width t0 (1 + k_e) sqrt(h~) at the elution composition versus
    the actual gradient column width sigma_col; G = sigma_col / sigma_iso (Snyder's compression
    factor, < 1 when the gradient narrows the band: the rear of a band sees a stronger solvent)."""
    rows = compression_table(sim)
    if not rows:
        return _empty_fig("No analyte elutes within the run time.", "Gradient band compression")
    labels = _unique_short([r["name"] for r in rows], 14)              # unique, or plotly stacks the bars of equal categories
    G = [r["G"] for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=[r["sigma_iso_s"] for r in rows], name="Isocratic equivalent at k_e (same column, same k)",
                         marker=dict(color="#9FB3BE", pattern=dict(shape="/", fgcolor="#FFFFFF", size=6, solidity=0.3)),
                         hovertemplate="<b>%{x}</b><br>isocratic-equivalent \u03c3 = %{y:.2f} s<extra></extra>"))
    fig.add_trace(go.Bar(x=labels, y=[r["sigma_col_s"] for r in rows], name="Gradient: actual column \u03c3", marker=dict(color=theme.TEAL),
                         customdata=np.column_stack([G, [r["k_e"] for r in rows]]),
                         hovertemplate="<b>%{x}</b><br>gradient \u03c3(col) = %{y:.2f} s<br>G = %{customdata[0]:.2f}<br>k at elution = %{customdata[1]:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=labels, y=[r["sigma_total_s"] for r in rows], mode="markers", name="Total observed \u03c3 (adds injection, extra-column, detector)",
                             marker=dict(symbol="diamond", size=10, color=theme.AMBER, line=dict(color="#FFFFFF", width=1)),
                             hovertemplate="<b>%{x}</b><br>total \u03c3 = %{y:.2f} s<extra></extra>"))
    ymax = max(max(r["sigma_iso_s"], r["sigma_col_s"], r["sigma_total_s"]) for r in rows)
    if len(rows) <= _MAX_BAR_TEXT:                                      # per-bar text only while it fits; otherwise it is in the hover
        fig.add_trace(go.Scatter(x=labels, y=[ymax * 1.10] * len(rows), mode="text", text=[f"G = {g:.2f}" for g in G],
                                 textfont=dict(size=12, color=theme.INK_STRONG), showlegend=False, hoverinfo="skip"))
    gm = float(np.nanmedian(G))
    cap = (f"G = \u03c3(gradient) / \u03c3(isocratic at the same k): median G = {gm:.2f}. G < 1 means the gradient narrows the band "
           "(its rear edge sees stronger solvent and catches up). Model values, not measurements."
           + ("" if len(rows) <= _MAX_BAR_TEXT else " G of each analyte: hover over its bars."))
    angle = -30 if len(rows) > 5 else 0
    _finish_layout(fig, "Gradient band compression", 450, caption=cap, extra_top=8, x_labels=labels, x_tickangle=angle)
    fig.update_layout(barmode="group")
    _apply_axes(fig, "Analyte (in order of elution)", "Peak standard deviation \u03c3 (s)")
    fig.update_yaxes(range=[0, ymax * 1.25])
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=labels, tickangle=angle)
    return fig


# --------------------------------------------------------------------------- #
# 6. Van Deemter
# --------------------------------------------------------------------------- #
def fig_van_deemter(method: engine.Method, analytes: Sequence[engine.Analyte], *, flow_range=None) -> go.Figure:
    """Plate height H (um) vs flow (mL/min, log axis) from the Knox-type model used by the engine.

    One bold curve per solute class present (small / peptide / protein), evaluated for the analyte
    of that class with the median retention factor at elution; thin curves are the other analytes
    (their different k_e and elution composition shift the curve slightly).  The current flow is
    marked, as is each class optimum (legend text).  Large solutes have small diffusion
    coefficients, so their optimum sits at far lower flow and at normal flow they are on the steep
    mass-transfer branch (high H, low efficiency): hence heat, shorter columns and shallower
    gradients for proteins."""
    analytes = list(analytes)
    if not analytes:
        return _empty_fig("No analytes.", "Van Deemter curves")
    sim = engine.simulate(method, analytes)
    col = method.column
    F0 = float(method.flow_mL_min)
    ke = np.where(np.isfinite(sim.k_e), sim.k_e, 0.0)
    phie = np.where(np.isfinite(sim.phi_e), sim.phi_e, float(method.phi_inlet(0.0)))

    def curve(a, phi, k, flows):
        u = method.u0_cm_s * flows / F0
        d = float(ph.diffusion_cm2_s(a.mw, a.kind, phi, method.temp_C, method.organic))
        nu = u * (col.dp_um * 1e-4) / d
        return np.asarray(ph.reduced_plate_height(nu, k, a.kind)) * col.dp_um, nu

    wide = np.geomspace(F0 * 1e-3, F0 * 30.0, 800)
    kinds = [kd for kd in ("small", "peptide", "protein") if any(a.kind == kd for a in analytes)]
    kinds += sorted({a.kind for a in analytes} - set(kinds))
    rep: Dict[str, int] = {}
    opt: Dict[str, Tuple[float, float]] = {}
    for kd in kinds:
        members = sorted((i for i, a in enumerate(analytes) if a.kind == kd), key=lambda i: ke[i])
        rep[kd] = members[len(members) // 2]
        h, _ = curve(analytes[rep[kd]], phie[rep[kd]], ke[rep[kd]], wide)
        j = int(np.argmin(h))
        opt[kd] = (float(wide[j]), float(h[j]))
    if flow_range is not None and float(flow_range[1]) > float(flow_range[0]) > 0:
        lo, hi = float(flow_range[0]), float(flow_range[1])
    else:
        lo = max(min(F0 / 40.0, min(o[0] for o in opt.values()) / 2.5), F0 * 1e-3)
        hi = F0 * 3.0
    flows = np.geomspace(lo, hi, 240)

    fig = go.Figure()
    ymax = 0.0
    for kd in kinds:
        color, dash, label = _KIND_STYLE.get(kd, ("#4D4D4D", "solid", kd))
        for i, a in enumerate(analytes):
            if a.kind != kd or i == rep[kd]:
                continue
            h, _ = curve(a, phie[i], ke[i], flows)
            fig.add_trace(go.Scatter(x=flows, y=h, mode="lines", line=dict(color=color, dash=dash, width=1.0), opacity=0.45, showlegend=False, name=_esc(a.name),
                                     hovertemplate=f"<b>{_esc(a.name)}</b> (k at elution {ke[i]:.2f})<br>flow = %{{x:.3g}} mL/min<br>H = %{{y:.1f}} \u00b5m<extra></extra>"))
        i = rep[kd]
        h, nu = curve(analytes[i], phie[i], ke[i], flows)
        h_cur = float(curve(analytes[i], phie[i], ke[i], np.asarray([F0]))[0][0])
        ymax = max(ymax, h_cur)
        fo, ho = opt[kd]
        fig.add_trace(go.Scatter(
            x=flows, y=h, mode="lines", line=dict(color=color, dash=dash, width=3.0),
            name=f"{label}: {_esc(_short(analytes[i].name, 18))} (k = {ke[i]:.1f}); optimum {fo:.3g} mL/min" if lo <= fo <= hi else f"{label}: {_esc(_short(analytes[i].name, 18))} (k = {ke[i]:.1f})",
            customdata=np.column_stack([nu, 1e3 * col.length_mm / np.maximum(h, 1e-9)]),
            hovertemplate="flow = %{x:.3g} mL/min<br>H = %{y:.1f} \u00b5m<br>reduced velocity \u03bd = %{customdata[0]:.1f}<br>N for this column \u2248 %{customdata[1]:.0f}<extra></extra>"))
        if lo <= fo <= hi:
            fig.add_trace(go.Scatter(x=[fo], y=[ho], mode="markers", showlegend=False,
                                     marker=dict(symbol="star", size=14, color=color, line=dict(color="#FFFFFF", width=1.5)),
                                     hovertemplate=f"{label} optimum<br>flow = {fo:.3g} mL/min<br>H = {ho:.1f} \u00b5m<extra></extra>"))
        fig.add_trace(go.Scatter(x=[F0], y=[h_cur], mode="markers+text", showlegend=False, text=[f"{h_cur:.0f} \u00b5m"], textposition="middle right",
                                 textfont=dict(size=10, color=color), marker=dict(symbol="circle", size=10, color=color, line=dict(color="#FFFFFF", width=1.5)),
                                 hovertemplate=f"{label} at the current flow<br>H = {h_cur:.1f} \u00b5m<extra></extra>"))
    h2 = 2.0 * col.dp_um
    cap = (f"Stars: optimum flow of each class (minimum H). Dashed vertical line: current flow {F0:g} mL/min; dotted horizontal line: h = 2 "
           f"(H = {h2:g} \u00b5m), typical for a well-packed small-molecule column. Model curves (Knox form), not measured data.")
    _finish_layout(fig, "Van Deemter curves (Knox-type model)", 480, l=70, caption=cap, extra_top=6)
    fig.add_vline(x=F0, line=dict(color=theme.INK_CAPTION, width=1.4, dash="dash"))
    fig.add_hline(y=h2, line=dict(color="#B6C2CA", width=1, dash="dot"))
    _apply_axes(fig, "Flow rate (mL/min, log scale)", "Plate height H (\u00b5m)")
    tv = _log_ticks(lo, hi)
    fig.update_xaxes(type="log", range=[math.log10(lo), math.log10(hi)], tickmode="array", tickvals=tv, ticktext=[f"{v:g}" for v in tv])
    fig.update_yaxes(range=[0, max(ymax * 1.45, 2.6 * h2)])
    return fig


# --------------------------------------------------------------------------- #
# 7. Pressure
# --------------------------------------------------------------------------- #
def _pressure_limit(method: engine.Method, limit_bar: Optional[float]) -> Tuple[float, str]:
    """(limit, source): explicit value, else the matching column preset, else a labelled generic guess."""
    if limit_bar is not None and _fin(limit_bar) and limit_bar > 0:
        return float(limit_bar), "limit"
    try:                                           # optional: phases presets, matched by column name
        from . import phases
        for entry in getattr(phases, "COLUMNS", {}).values():
            if (entry.get("column") or {}).get("name") == method.column.name and entry.get("max_pressure_bar"):
                return float(entry["max_pressure_bar"]), "column rating"
    except Exception:
        pass
    return (400.0 if method.column.dp_um >= 2.5 else 600.0), "assumed generic limit"


def _pressure_trend_text(m: engine.Method, t: np.ndarray, dp: np.ndarray, phi_vmax: float) -> str:
    """One sentence describing what the pressure trace *actually does* in this run (constant, rising,
    falling, or rising then falling) and why.

    The trace is the column-mean viscosity at constant flow (engine.pressure_trace) and the viscosity of an
    organic/water mixture has a single maximum (checked in the tests), so the wording follows the trace
    and does not assume the direction of the gradient: a monotonic rise means the composition in the column
    moves *towards* the maximum without passing it, a monotonic fall means it moves *away* from it, and
    "rises then falls" is said only when the maximum of the trace lies strictly inside the run."""
    dmax = float(np.max(dp))
    eps = 0.005 * max(dmax, 1e-12)                                    # 0.5 % of the maximum: smaller changes are not visible
    where = f"about {100 * phi_vmax:.0f} % {m.organic} at {m.temp_C:g} \u00b0C, model"
    if float(np.ptp(dp)) < eps:
        return (f"\u0394P is constant: the composition in the column does not change (isocratic run). "
                f"The viscosity of {m.organic}/water would be highest at {where}.")
    j = int(np.argmax(dp))
    if (dmax - max(float(dp[0]), float(dp[-1]))) > eps:
        return (f"\u0394P rises to a maximum at {t[j]:.1f} min and then falls: the composition in the column passes the viscosity maximum "
                f"of the mixture ({where}), after which the mixture gets thinner.")
    if float(dp[-1]) > float(dp[0]):
        return (f"\u0394P rises during this run: the composition in the column moves towards the viscosity maximum of the mixture "
                f"({where}) without passing it.")
    return (f"\u0394P falls during this run: the composition in the column moves away from the viscosity maximum of the mixture "
            f"({where}), so the pressure is highest at the start.")


def fig_pressure(sim: engine.Simulation, *, limit_bar: Optional[float] = None) -> go.Figure:
    """Column pressure drop vs time (bar).  The hump during a water->ACN gradient is the
    viscosity maximum of the mixture.  ``limit_bar`` draws the system/column limit (otherwise the
    matching column preset, or a labelled generic value, is used; if the limit is far above the
    run it is stated in the note instead of squashing the curve)."""
    m = sim.method
    t, dp = sim.pressure_trace(n=500)
    lim, src = _pressure_limit(m, limit_bar)
    j = int(np.argmax(dp))
    dmax = float(dp[j])
    phis = np.linspace(0.0, 1.0, 201)
    phi_vmax = float(phis[int(np.argmax(ph.viscosity_cP(phis, m.temp_C, m.organic)))])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=dp, mode="lines", name="Column pressure drop", line=dict(color=theme.PRESSURE_COLOR, width=2.4),
                             hovertemplate="t = %{x:.2f} min<br>\u0394P = %{y:.0f} bar<extra></extra>"))
    fig.add_trace(go.Scatter(x=t, y=np.asarray(m.pct_from_phi(m.phi_inlet(t)), dtype=float), yaxis="y2", mode="lines", name="Column-inlet %B",
                             line=dict(color=theme.GRADIENT_COLOR, width=1.4, dash="dash"), hoverinfo="skip"))
    on_scale = lim <= 4.0 * dmax
    ymax = max(dmax * 1.3, lim * 1.1) if on_scale else dmax * 1.35
    cap = _pressure_trend_text(m, t, dp, phi_vmax) + " "
    if on_scale:
        fig.add_hline(y=lim, line=dict(color=theme.INK_STRONG, width=1.5, dash="dash"))
        fig.add_annotation(xref="paper", yref="y", x=0.0, y=lim, xanchor="left", yanchor="bottom", showarrow=False,
                           text=f"{src}: {lim:g} bar" + (" (generic guess; pass limit_bar)" if src.startswith("assumed") else ""),
                           font=dict(size=11, color=theme.INK_STRONG))
    else:
        cap += f"Pressure limit ({src}): {lim:g} bar, off scale (this run peaks at {100 * dmax / lim:.0f} % of it)."
    over = dmax > lim
    fig.add_annotation(x=float(t[j]), y=dmax, text=f"peak {dmax:.0f} bar at {t[j]:.1f} min" + (": ABOVE the limit" if over else ""),
                       showarrow=True, arrowhead=2, ax=50, ay=-34, font=dict(size=11, color=theme.RED if over else theme.PRESSURE_COLOR),
                       bgcolor="rgba(255,255,255,0.85)")
    _finish_layout(fig, "Column pressure during the run", 420, r=65, caption=cap, hovermode="x unified")
    _apply_axes(fig, "Time (min)", "Column pressure drop (bar)")
    fig.update_yaxes(range=[0, ymax])
    fig.update_layout(yaxis2=dict(title=dict(text="%B at column inlet", font=dict(color=theme.AMBER)), range=[0, 100], overlaying="y", side="right",
                                  showgrid=False, tickmode="array", tickvals=[0, 20, 40, 60, 80, 100], tickfont=dict(color=theme.AMBER)))
    return fig


# --------------------------------------------------------------------------- #
# 8. Heat map
# --------------------------------------------------------------------------- #
def _axis_vector(A, which: str) -> Tuple[np.ndarray, Optional[List[str]]]:
    """Axis values of a heat map from a 1-D vector or a 2-D meshgrid.

    Returns ``(values, labels)``.  Numeric axes: ``values`` is a float vector and ``labels`` is None.  Any axis
    that contains a string (e.g. method_dev.sweep_2d with ``organic`` = ['ACN', 'MeOH']) is *categorical*:
    ``values`` is the object vector of the names as given and ``labels`` their text; such an axis is never
    converted to float."""
    arr = np.asarray(A, dtype=object) if _has_str(A) else np.asarray(A)
    if arr.ndim == 2:
        def varies(v):
            return len(set(v.tolist())) > 1
        r0, c0 = arr[0, :], arr[:, 0]
        if which == "x":
            arr = r0 if varies(r0) or not varies(c0) else c0
        else:
            arr = c0 if varies(c0) or not varies(r0) else r0
    arr = arr.ravel()
    if _has_str(arr):
        return arr.astype(object), [str(v) for v in arr.tolist()]
    return np.asarray(arr, dtype=float), None


def _has_str(A) -> bool:
    try:
        flat = np.asarray(A, dtype=object).ravel().tolist()
    except Exception:
        return False
    return any(isinstance(v, (str, bytes)) for v in flat)


def _axis_pos(v, vec: np.ndarray, labels: Optional[List[str]]):
    """A coordinate (marker position) on a heat-map axis: numbers pass through for numeric axes; on a
    categorical axis a category name is used as given and a number is read as the category index (the
    convention of method_dev.heatmap_axes: 0, 1, 2, ...)."""
    if labels is None:
        return float(v)
    if isinstance(v, str):
        return v if v in labels else None
    try:
        k = int(round(float(v)))
    except (TypeError, ValueError):
        return None
    return labels[k] if 0 <= k < len(labels) else None


def _cell_edges(vec: np.ndarray, labels: Optional[List[str]], pos) -> Tuple[float, float]:
    """(low, high) edges of the heat-map cell containing ``pos``, in axis coordinates.  Category axes: the
    serial number of the category +-0.5 (plotly's convention for shapes on category axes); numeric axes: the cell
    of the nearest grid value, bounded by the mid-points to its neighbours."""
    if labels is not None:
        i = labels.index(pos) if pos in labels else 0
        return i - 0.5, i + 0.5
    v = np.sort(np.asarray(vec, dtype=float))
    j = int(np.argmin(np.abs(v - float(pos))))
    if v.size == 1:
        return v[0] - 0.5, v[0] + 0.5
    lo = 0.5 * (v[j - 1] + v[j]) if j > 0 else v[j] - 0.5 * (v[1] - v[0])
    hi = 0.5 * (v[j] + v[j + 1]) if j < v.size - 1 else v[j] + 0.5 * (v[j] - v[j - 1])
    return float(lo), float(hi)


def fig_heatmap(X, Y, Z, *, x_label: str, y_label: str, z_label: str, contour_levels=None, marker=None,
                colorscale=None) -> go.Figure:
    """Colour map of Z(Y, X) (e.g. minimum resolution over a 2-D parameter sweep).

    ``X``/``Y``: 1-D axis values or 2-D meshgrids; ``Z`` shape (len(Y), len(X)).  ``contour_levels``
    draws labelled contours (default for an "Rs" z-label: 1.5 = baseline resolution, drawn with a halo);
    ``marker`` = (x, y) or dict(x=, y=, label=) marks the current method.

    **Categorical axes** (values that are strings, e.g. the organic modifier ['ACN', 'MeOH'] from
    method_dev.sweep_2d): the axis is drawn as a category axis with the names as tick labels, the cell
    values are printed in the cells, and **no contour is drawn** - interpolating a contour between
    'ACN' and 'MeOH' would imply intermediate solvents that do not exist.  ``marker`` may then give the
    category name (or its index)."""
    x, xlab = _axis_vector(X, "x")
    y, ylab = _axis_vector(Y, "y")
    Z = np.asarray(Z, dtype=float)
    if Z.shape == (x.size, y.size) and Z.shape != (y.size, x.size):
        Z = Z.T
    if Z.shape != (y.size, x.size):
        raise ValueError(f"Z has shape {Z.shape}, expected (len(Y), len(X)) = {(y.size, x.size)}")
    xl, yl, zl = _esc(x_label), _esc(y_label), _esc(z_label)
    cat = xlab is not None or ylab is not None
    is_rs = "rs" in str(z_label).lower().replace("resolution", "rs")
    fx = "%{x}" if xlab is not None else "%{x:.4g}"
    fy = "%{y}" if ylab is not None else "%{y:.4g}"
    fig = go.Figure()
    hm = dict(x=x, y=y, z=Z, colorscale=colorscale or "Viridis", colorbar=dict(title=dict(text=z_label, side="right"), thickness=14), zsmooth=False,
              hovertemplate=f"{xl}: {fx}<br>{yl}: {fy}<br>{zl}: %{{z:.3g}}<extra></extra>")
    if cat and Z.size <= 200:                                          # discrete grid: print the values (auto-contrast text colour)
        hm.update(texttemplate="%{z:.2f}", textfont=dict(size=12))
    fig.add_trace(go.Heatmap(**hm))
    if contour_levels is None:
        contour_levels = [1.5] if is_rs else []
    finite = Z[np.isfinite(Z)]
    skipped = False
    for lvl in contour_levels:
        if finite.size == 0 or not (finite.min() <= lvl <= finite.max()):
            continue
        if cat:                                                        # no interpolation across a categorical axis
            skipped = True
            continue
        key = is_rs and abs(float(lvl) - 1.5) < 1e-9
        for color, width, labels in (("#FFFFFF", 6.0 if key else 4.0, False), ("#111827", 2.5 if key else 1.5, True)):
            fig.add_trace(go.Contour(
                x=x, y=y, z=Z, showscale=False, hoverinfo="skip", ncontours=1, colorscale=[[0, color], [1, color]],
                contours=dict(coloring="lines", start=float(lvl), end=float(lvl), size=1.0, showlabels=labels, labelfont=dict(size=12, color="#111827"), labelformat=".2g"),
                line=dict(width=width, color=color)))
    fig.update_layout(**theme.plotly_layout("", 440, legend=False))
    fig.update_layout(margin=dict(l=70, r=30, t=44 if skipped else 30, b=55))
    if skipped:
        fig.add_annotation(xref="paper", yref="paper", x=0.0, y=1.0, xanchor="left", yanchor="bottom", showarrow=False,
                           text="No contour is drawn across a categorical axis (no intermediate solvents); read the cell values.",
                           font=dict(size=11, color=theme.INK_CAPTION))
    if marker is not None:
        mx, my, ml = (marker["x"], marker["y"], marker.get("label", "current method")) if isinstance(marker, dict) else (marker[0], marker[1], "current method")
        mx, my = _axis_pos(mx, x, xlab), _axis_pos(my, y, ylab)
        if mx is not None and my is not None:
            hov = f"{_esc(ml)}<br>{xl}: {fx}<br>{yl}: {fy}<extra></extra>"
            if cat and Z.size <= 200:
                # discrete grid with printed values: outline the current cell (a star would hide its value); the
                # marker stays as an invisible hover target at the cell centre
                fig.add_trace(go.Scatter(x=[mx], y=[my], mode="markers", showlegend=False, hovertemplate=hov, marker=dict(symbol="square", size=26, opacity=0.0)))
                (cx0, cx1), (cy0, cy1) = _cell_edges(x, xlab, mx), _cell_edges(y, ylab, my)
                for color, width in (("#FFFFFF", 6.0), ("#111827", 2.4)):
                    fig.add_shape(type="rect", xref="x", yref="y", x0=cx0, x1=cx1, y0=cy0, y1=cy1, line=dict(color=color, width=width), fillcolor="rgba(0,0,0,0)", layer="above")
            else:
                fig.add_trace(go.Scatter(x=[mx], y=[my], mode="markers", showlegend=False, hovertemplate=hov,
                                         marker=dict(symbol="star", size=17, color="#FFFFFF", line=dict(color="#111827", width=1.6))))
            fig.add_annotation(x=mx, y=my, xref="x", yref="y", text=_esc(ml), showarrow=False, yshift=28 if cat else 20, font=dict(size=11, color="#111827"),
                               bgcolor="rgba(255,255,255,0.85)")
    _apply_axes(fig, x_label, y_label)
    for ax_name, lab in (("xaxis", xlab), ("yaxis", ylab)):           # category axes: names in the given order
        if lab is not None:
            fig.layout[ax_name].update(type="category", categoryorder="array", categoryarray=lab)
    return fig


# --------------------------------------------------------------------------- #
# 9. Scouting runs: tR vs gradient time
# --------------------------------------------------------------------------- #
def _first(d: dict, keys: Sequence[str]):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def fig_tR_vs_tG(runs: dict) -> go.Figure:
    """Retention time vs gradient time for scouting runs (what the LSS fit is made from).

    Expected dict (method_dev.scouting_runs): gradient times 'gradient_times_min' (also accepted:
    't_gradient', 'tG'), retention matrix 'tR' (n_runs x n_analytes; also 't_R'), optional 'names',
    'eluted' (bool, same shape; False = not eluted: no point is drawn, it is noted instead),
    'colors', 't0'."""
    if not isinstance(runs, dict):
        raise TypeError("fig_tR_vs_tG expects the dict returned by method_dev.scouting_runs")
    tg = _first(runs, ("gradient_times_min", "t_gradient", "tG", "t_g", "gradient_times", "tg_min"))
    tr = _first(runs, ("tR", "t_R", "tR_min", "tR_matrix", "tr"))
    if tg is None or tr is None:
        raise ValueError("fig_tR_vs_tG: 'runs' needs gradient times ('gradient_times_min') and retention times ('tR')")
    tg = np.asarray(tg, dtype=float).ravel()
    tr = np.asarray(tr, dtype=float)
    if tr.ndim == 1:
        tr = tr.reshape(-1, 1) if tr.size == tg.size else tr.reshape(1, -1)
    if tr.shape[0] != tg.size and tr.shape[1] == tg.size:
        tr = tr.T
    if tr.shape[0] != tg.size:
        raise ValueError("fig_tR_vs_tG: tR must have one row per gradient time")
    n = tr.shape[1]
    names = _first(runs, ("names", "analyte_names", "analytes", "labels"))
    names = [getattr(a, "name", a) for a in names] if names is not None else [f"analyte {i + 1}" for i in range(n)]
    names = [str(x) for x in (list(names) + [f"analyte {i + 1}" for i in range(len(names), n)])[:n]]
    el = _first(runs, ("eluted", "eluted_mask"))
    el = np.asarray(el, dtype=bool) if el is not None else np.ones_like(tr, dtype=bool)
    if el.shape != tr.shape and el.T.shape == tr.shape:
        el = el.T
    if el.shape != tr.shape:
        el = np.ones_like(tr, dtype=bool)
    cols = _first(runs, ("colors", "color"))
    phase = _first(runs, ("phase",))
    phase = np.asarray(phase, dtype=object) if phase is not None else None
    if phase is not None and phase.shape != tr.shape and phase.T.shape == tr.shape:
        phase = phase.T
    if phase is not None and phase.shape != tr.shape:
        phase = None
    sym_of = {"ramp": "circle", "tail": "square", "initial": "triangle-down"}
    fig = go.Figure()
    missing = []
    names_short = _unique_short(names, 18)                              # direct labels at the line ends must be distinguishable
    ends: List[Tuple[int, float, float, str]] = []
    for j in range(n):
        col = (cols[j] if cols is not None and j < len(cols) and cols[j] else PALETTE[j % len(PALETTE)])
        ok = el[:, j] & np.isfinite(tr[:, j]) & (tr[:, j] < 1.0e4)
        if (~ok).any():
            missing.append(f"{names_short[j]} ({int((~ok).sum())} run(s))")
        if not ok.any():
            continue
        last = int(np.nonzero(ok)[0][-1])
        ends.append((j, float(tg[last]), float(tr[last, j]), col))
        fig.add_trace(go.Scatter(
            x=tg[ok], y=tr[ok, j], mode="lines+markers", name=_esc(names[j]), line=dict(color=col, width=2),
            marker=dict(size=9, color=col, line=dict(color="#FFFFFF", width=1.2),
                        symbol=[sym_of.get(str(phase[k, j]), "circle") for k in np.nonzero(ok)[0]] if phase is not None else "circle"),
            hovertemplate=f"<b>{_esc(names[j])}</b><br>t_G = %{{x:g}} min<br>tR = %{{y:.2f}} min<extra></extra>"))
    t0 = runs.get("t0")
    if t0 is not None and _fin(t0):
        fig.add_hline(y=float(t0), line=dict(color="#6B7785", dash="dot", width=1.2))
        fig.add_annotation(xref="paper", yref="y", x=1.0, y=float(t0), xanchor="right", yanchor="bottom", showarrow=False, text=f"t0 = {float(t0):.2f} min",
                           font=dict(size=10, color=theme.INK_CAPTION))
    cap = ("tR grows roughly in proportion to t_G (the elution %B stays similar). Analytes with a large S elute at nearly the same %B whatever the "
           "gradient time, so their tR is close to proportional to t_G; analytes with a small S elute at a lower %B in a longer gradient, so their tR "
           "grows less than proportionally. This departure from proportionality is what an LSS fit uses to estimate S and log kw.")
    if phase is not None and any(str(v) in ("tail", "initial") for v in phase.ravel()):
        cap += " Circles: eluted during the ramp; squares: eluted in the final isocratic hold; triangles: eluted before the gradient reached them (not usable for S)."
    if missing:
        cap += " Not eluted: " + ", ".join(missing) + "."
    _, plot_h = _finish_layout(fig, "Scouting runs: retention time vs gradient time", 420, r=150 if 0 < len(ends) <= 14 else 40, caption=cap)
    _apply_axes(fig, "Gradient time t_G (min)", "Retention time tR (min)")
    if 0 < len(ends) <= 14:                                           # direct labels at the right end, spread vertically
        ys = [e[2] for e in ends]
        lo_y, hi_y = min(0.0, min(ys)), max(ys)
        yp = [(v - lo_y) / max(hi_y - lo_y, 1e-9) * (plot_h - 20) for v in ys]
        sp = _spread(yp, 13.0, 0.0, plot_h - 20.0)
        for (j, xe, ye, col), y0_, y1_ in zip(ends, yp, sp):
            fig.add_annotation(x=xe, y=ye, xref="x", yref="y", text=_esc(names_short[j]), showarrow=True, arrowhead=0, arrowwidth=0.8,
                               arrowcolor=_rgba(col, 0.8), ax=26, ay=-(y1_ - y0_), xanchor="left", font=dict(size=10.5, color=theme.INK_STRONG), standoff=4)
    fig.update_xaxes(range=[float(np.nanmin(tg)) - 0.04 * float(np.ptp(tg) or 1.0), float(np.nanmax(tg)) + 0.04 * float(np.ptp(tg) or 1.0)])
    return fig


# --------------------------------------------------------------------------- #
# 10. Residue contributions (peptides.residue_contributions)
# --------------------------------------------------------------------------- #
def fig_residue_contributions(df) -> go.Figure:
    """Bar chart of per-residue contributions in sequence order.  Column names are detected
    leniently (residue label: 'residue'/'aa'/...; position: 'position'/'pos'/...; value:
    'contribution'/'coefficient'/...; optional 'category').  Positive bars = longer retention."""
    import pandas as pd
    d = df if isinstance(df, pd.DataFrame) else pd.DataFrame(df)
    if d.empty:
        return _empty_fig("No residues to show.", "Residue contributions")
    low = {str(c).lower(): c for c in d.columns}

    def pick(cands):
        for c in cands:
            if c in low:
                return low[c]
        return None
    c_lab = pick(("residue", "aa", "amino_acid", "res", "residue_label", "label", "name", "letter"))
    c_pos = pick(("position", "pos", "index", "i", "n", "number"))
    c_val = pick(("contribution", "contribution_pct_b", "contrib", "delta", "coefficient", "rc", "retention_coefficient", "value", "effect", "score"))
    num_cols = [c for c in d.columns if pd.api.types.is_numeric_dtype(d[c]) and c != c_pos]
    if c_val is None:
        if not num_cols:
            raise ValueError("fig_residue_contributions: no numeric contribution column found")
        c_val = num_cols[-1]
    c_cat = pick(("category", "group", "type", "class"))
    vals = d[c_val].astype(float).to_numpy()
    n = len(d)
    res = d[c_lab].astype(str).tolist() if c_lab is not None else [str(v) for v in d.index.tolist()]
    pos = d[c_pos].tolist() if c_pos is not None else list(range(1, n + 1))
    labels = _dedupe([f"{r}{p}" for r, p in zip(res, pos)] if c_lab is not None else [f"{p}" for p in pos])   # unique category keys
    cat = d[c_cat].astype(str).tolist() if c_cat is not None else [""] * n
    pct_units = "contribution_pct_acn" in low or "contribution_pct_b" in low
    cum_col = pick(("cumulative_pct_acn", "cumulative"))
    attrs = getattr(d, "attrs", {}) or {}
    fig = go.Figure()
    for sign, name, color in ((1, "increases retention", "#0072B2"), (-1, "decreases retention", "#D55E00")):
        sel = [k for k in range(n) if (vals[k] >= 0) == (sign > 0)]
        if not sel:
            continue
        fig.add_trace(go.Bar(
            x=[labels[k] for k in sel], y=[vals[k] for k in sel], name=name,
            marker=dict(color=color, pattern=dict(shape="" if sign > 0 else "/", fgcolor="#FFFFFF", size=6, solidity=0.3)),
            text=[f"{vals[k]:+.2f}" for k in sel], textposition="outside", textfont=dict(size=10), customdata=[[res[k], pos[k], cat[k]] for k in sel],
            hovertemplate="residue %{customdata[0]} at position %{customdata[1]}<br>contribution = %{y:+.3f}<br>%{customdata[2]}<extra></extra>"))
    pad = 0.18 * max(float(np.ptp(vals)) if n > 1 else abs(float(vals[0])), 1e-9)
    cap = "Bars are in sequence order (N \u2192 C); positive values lengthen retention."
    if pct_units:
        cap += " Units: % ACN at elution in the 1 %B/min reference gradient (additive model, approximate)."
    else:
        cap += " Units are those of the retention model."
    terms = [f"{lab} {attrs[key]:+.2f}" for key, lab in (("nterm_min", "N-terminus"), ("cterm_min", "C-terminus"), ("disulfide_min", "disulfide")) if _fin(attrs.get(key)) and abs(attrs.get(key)) > 1e-9]
    if terms:
        cap += " Not shown as bars: " + ", ".join(terms) + "."
    if cum_col is not None:
        cum = d[cum_col].astype(float).to_numpy()
        fig.add_trace(go.Scatter(x=labels, y=cum, yaxis="y2", mode="lines+markers", name="cumulative sum", line=dict(color=theme.GRADIENT_COLOR, width=2, dash="dot"),
                                 marker=dict(size=6, color=theme.GRADIENT_COLOR), hovertemplate="cumulative up to this residue = %{y:.2f}<extra></extra>"))
    angle = -45 if n > 14 else 0
    _finish_layout(fig, "Per-residue contribution to retention", 420, r=65 if cum_col is not None else 30, caption=cap,
                   x_labels=labels, x_tickangle=angle)
    fig.update_layout(barmode="relative", bargap=0.25)
    _apply_axes(fig, "Residue and position", "Contribution (% ACN at elution)" if pct_units else "Contribution (model units)")
    fig.update_yaxes(range=[min(0.0, float(vals.min())) - pad, max(0.0, float(vals.max())) + pad], zeroline=True, zerolinecolor=theme.BORDER_STRONG)
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=labels, tickangle=angle)
    if cum_col is not None:
        cpad = 0.1 * max(float(np.ptp(cum)), 1e-9)
        fig.update_layout(yaxis2=dict(title=dict(text="Cumulative sum", font=dict(color=theme.AMBER)), overlaying="y", side="right", showgrid=False,
                                      tickfont=dict(color=theme.AMBER), range=[min(0.0, float(cum.min())) - cpad, max(0.0, float(cum.max())) + cpad]))
    return fig


# --------------------------------------------------------------------------- #
# 11. pH scan (smallmol.ph_scan)
# --------------------------------------------------------------------------- #
def _finite_or_none(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _per_curve(v, n: int) -> Optional[List[Any]]:
    """Attribute of a scan dict that holds ``n`` curves: a sequence of length ``n`` is one value per curve; a
    scalar belongs to the curve only when there is exactly one.  Returns None if it cannot be attributed
    (a scalar for several curves, or a sequence of the wrong length)."""
    if v is None:
        return [None] * n
    if isinstance(v, (list, tuple, np.ndarray)):
        vals = list(np.asarray(v, dtype=object).ravel()) if isinstance(v, np.ndarray) else list(v)
        if len(vals) == n:
            return vals
        return [v] if n == 1 else None
    return [v] if n == 1 else None


def _parse_scan(scan) -> Tuple[List[dict], dict]:
    """Normalise ``smallmol.ph_scan`` output (one dict, a dict with several curves, or a list of dicts).

    Returns ``(curves, shared)``.  Every curve carries its OWN data: ``name``, ``pH`` (own grid), ``y`` (log k),
    ``pKa`` (list of (kind, value), kind in 'acid' / 'base' / ''), ``logk_neutral``, ``pct_b``.  ``shared``
    holds what is common to the plot: ``eluent_pH`` (sorted distinct values), ``notes`` (distinct, in order) and
    ``pka_unassigned`` (True if pKa values were given for several curves in a form that cannot be attributed to
    individual curves; they are then NOT drawn rather than attached to the wrong curve)."""
    if isinstance(scan, (list, tuple)):                      # list of single-compound scans
        curves: List[dict] = []
        shared: dict = {"eluent_pH": [], "notes": [], "pka_unassigned": False}
        for k, s in enumerate(scan):
            cv, sh = _parse_scan(s)
            for c in cv:
                if not c["name"]:
                    c["name"] = f"compound {len(curves) + 1}"
                curves.append(c)
            shared["eluent_pH"] += sh["eluent_pH"]
            shared["notes"] += [n for n in sh["notes"] if n not in shared["notes"]]
            shared["pka_unassigned"] = shared["pka_unassigned"] or sh["pka_unassigned"]
        shared["eluent_pH"] = sorted(set(round(v, 6) for v in shared["eluent_pH"]))
        return curves, shared
    if not isinstance(scan, dict):
        raise TypeError("fig_ph_scan expects the dict returned by smallmol.ph_scan")
    pH = _first(scan, ("pH", "ph", "pH_values"))
    lk = _first(scan, ("logk", "log_k", "logK"))
    if pH is None or lk is None:
        raise ValueError("fig_ph_scan: scan needs 'pH' and 'logk'")
    pH = np.asarray(pH, dtype=float).ravel()
    names = scan.get("names") or scan.get("name")
    if isinstance(lk, dict):
        series = [(str(k), np.asarray(v, dtype=float).ravel()) for k, v in lk.items()]
    else:
        arr = np.asarray(lk, dtype=float)
        if arr.ndim == 1:
            series = [(str(names) if isinstance(names, str) else (str(names[0]) if names else ""), arr)]
        else:
            if arr.shape[1] != pH.size and arr.shape[0] == pH.size:
                arr = arr.T
            nm = list(names) if names and not isinstance(names, str) else [f"compound {i + 1}" for i in range(arr.shape[0])]
            series = [(str(nm[i]) if i < len(nm) else f"compound {i + 1}", arr[i]) for i in range(arr.shape[0])]
    n = len(series)
    unassigned = False
    per: Dict[str, Optional[List[Any]]] = {}
    for key in ("pKa", "pKa_acid", "pKa_base", "logk_neutral", "pct_b"):
        v = scan.get(key)
        per[key] = _per_curve(v, n)
        if per[key] is None and key in ("pKa", "pKa_acid", "pKa_base") and v is not None:
            unassigned = True
        if per[key] is None:
            per[key] = [None] * n
    curves = []
    for i, (nm, y) in enumerate(series):
        pk: List[Tuple[str, float]] = []
        for key, kind in (("pKa", ""), ("pKa_acid", "acid"), ("pKa_base", "base")):
            v = per[key][i]
            for x in np.atleast_1d(np.asarray(v if v is not None else [], dtype=float)):
                if _fin(x):
                    pk.append((kind, float(x)))
        curves.append(dict(name=nm, pH=pH, y=y, pKa=pk, logk_neutral=_finite_or_none(per["logk_neutral"][i]), pct_b=_finite_or_none(per["pct_b"][i])))
    ep = scan.get("eluent_pH")
    shared = {"eluent_pH": [float(ep)] if ep is not None and _fin(ep) else [],
              "notes": [str(scan["note"])] if scan.get("note") else [], "pka_unassigned": unassigned}
    return curves, shared


def fig_ph_scan(scan) -> go.Figure:
    """log k vs mobile-phase pH: acids lose retention above their pKa, bases below theirs (as
    ionisation increases); the pH window of a typical silica C18 is shaded.  Apparent pH shifts in
    organic mixtures are not modelled (see smallmol).

    Several compounds (a list of scans): every compound's own pKa is marked ON ITS OWN CURVE (open diamond
    in the curve colour; hover for the value; the value is also printed for up to 4 compounds), never as a
    shared line.  Only the eluent pH (same for all curves) is a shared vertical line.  With a single compound
    the pKa is drawn as a grey vertical line with its value."""
    curves, shared = _parse_scan(scan)
    if not curves:
        return _empty_fig("Empty pH scan.", "Retention vs pH")
    n = len(curves)
    fig = go.Figure()
    fig.add_vrect(x0=2.0, x1=8.0, fillcolor=theme.TEAL_TINT, line_width=0, layer="below")
    fig.add_annotation(xref="x", yref="paper", x=5.0, y=0.02, yanchor="bottom", showarrow=False, text="typical silica-C18 pH range (about 2\u20138; check your column)",
                       font=dict(size=10, color=theme.TEAL))
    pcts = sorted(set(c["pct_b"] for c in curves if c["pct_b"] is not None))
    for j, c in enumerate(curves):
        col = PALETTE[j % len(PALETTE)]
        c["color"] = col
        nm = c["name"] or f"compound {j + 1}"
        leg = _esc(nm) + (f" (at {c['pct_b']:g} % B)" if len(pcts) > 1 and c["pct_b"] is not None else "")
        fig.add_trace(go.Scatter(x=c["pH"], y=c["y"], mode="lines+text" if n <= 8 else "lines", name=leg,
                                 line=dict(color=col, width=2.6), text=[""] * (len(c["pH"]) - 1) + [_short(nm, 14)], textposition="middle right",
                                 textfont=dict(size=11, color=theme.INK_STRONG), hovertemplate=f"<b>{_esc(nm)}</b><br>pH %{{x:.2f}}<br>log k = %{{y:.2f}}<extra></extra>"))
    for j, c in enumerate(curves if n > 1 else []):                   # several compounds: each one's own pKa, on its own curve
        xs = np.asarray(c["pH"], dtype=float)
        ys = np.asarray(c["y"], dtype=float)
        order = np.argsort(xs)
        for kind, v in c["pKa"]:
            if not (xs.min() <= v <= xs.max()):
                continue
            yv = float(np.interp(v, xs[order], ys[order]))
            lab = {"acid": "acid ", "base": "base "}.get(kind, "")
            fig.add_trace(go.Scatter(
                x=[v], y=[yv], mode="markers+text" if 2 <= n <= 4 else "markers", name=f"pKa: {_esc(c['name'])}", showlegend=False,
                text=[f"pKa {v:g}"], textposition="top center" if j % 2 == 0 else "bottom center", textfont=dict(size=10, color=c["color"]),
                marker=dict(symbol="diamond-open", size=12, color=c["color"], line=dict(color=c["color"], width=2.2)),
                hovertemplate=f"<b>{_esc(c['name'])}</b><br>{lab}pKa = {v:g}<br>log k at the pKa = %{{y:.2f}}<extra></extra>"))
    for e_k, ep in enumerate(shared["eluent_pH"]):
        fig.add_vline(x=float(ep), line=dict(color=theme.AMBER, width=1.6, dash="dash"))
        fig.add_annotation(xref="x", yref="paper", x=float(ep), y=0.80 - 0.08 * e_k, yanchor="top", xanchor="left", showarrow=False, text=f"eluent pH {float(ep):g}",
                           font=dict(size=10, color=theme.AMBER), bgcolor="rgba(255,255,255,0.8)")
    if n == 1:
        c = curves[0]
        ln = c["logk_neutral"]
        if ln is not None:
            fig.add_hline(y=float(ln), line=dict(color="#8C96A0", width=1, dash="dot"))
            fig.add_annotation(xref="paper", yref="y", x=1.0, y=float(ln), xanchor="right", yanchor="bottom", showarrow=False, text="fully neutral form",
                               font=dict(size=10, color=theme.INK_CAPTION))
        for v in sorted(set(round(p_, 2) for _, p_ in c["pKa"]))[:8]:
            fig.add_vline(x=v, line=dict(color="#8C96A0", width=1, dash="dot"))
            fig.add_annotation(xref="x", yref="paper", x=v, y=0.12, yanchor="bottom", xanchor="left", showarrow=False, text=f"pKa {v:g}", font=dict(size=10, color=theme.INK_CAPTION))
    cap = " ".join(shared["notes"]) or "Ionised forms are far less retained than the neutral form. Apparent pH shifts in acetonitrile/water mixtures are ignored in the model."
    if n > 1:
        cap += " Open diamonds: the pKa of each compound, on its own curve (hover for the value)."
    if shared["pka_unassigned"]:
        cap += " pKa markers omitted: pKa values were not given per compound."
    if len(pcts) > 1:
        cap += " Curves were computed at different %B (see legend)."
    title = "Retention vs mobile-phase pH" + (f" (at {pcts[0]:g} % B)" if len(pcts) == 1 else "")
    _finish_layout(fig, title, 430, extra_top=10, caption=cap)
    _apply_axes(fig, "Mobile-phase pH (aqueous)", "log\u2081\u2080 k")
    allpH = np.concatenate([np.asarray(c["pH"], dtype=float) for c in curves])
    fig.update_xaxes(range=[float(np.nanmin(allpH)) - 0.1, float(np.nanmax(allpH)) + (1.4 if n <= 8 else 0.1)])
    return fig


# --------------------------------------------------------------------------- #
# 12. "Inside the column" studio (self-contained HTML + canvas)
# --------------------------------------------------------------------------- #
def _sig(v: Any, nd: int = 5) -> Optional[float]:
    """Round to ``nd`` significant digits; non-finite -> None (JSON has no NaN)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return float(f"{v:.{nd}g}")


def _dec(v: Any, nd: int = 5) -> Optional[float]:
    """Round to ``nd`` decimals (time axes: keeps ordering after rounding); non-finite -> None."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def _json_for_script(obj: Any) -> str:
    """JSON that is safe inside <script type="application/json">: no '<', '>', '&', U+2028/9
    (an analyte name such as '</script><img onerror=...>' cannot break out of the element)."""
    txt = json.dumps(obj, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return (txt.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def _band_paths(sim: engine.Simulation, n: int = 340) -> List[Tuple[np.ndarray, np.ndarray]]:
    """(t, x) migration path of every band up to the end of the run (x = fraction of column length).

    Uses the engine's exact forward map (the same function ``Simulation.trajectory`` uses), but over
    [0, min(s_e, run_time)] so analytes that never elute are still resolved over the visible run.
    Falls back to ``sim.trajectory`` if the private migration object is unavailable."""
    A = len(sim.analytes)
    T, t0 = float(sim.run_time), float(sim.t0)
    mig = getattr(sim, "_mig", None)
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    u = np.linspace(0.0, 1.0, n)
    grid = 1.0 - (1.0 - u) ** 2                       # denser towards the end of the path (fast migration)
    ends = [float(sim.s_e[i]) if (_fin(sim.s_e[i]) and sim.s_e[i] <= T) else T for i in range(A)]
    if mig is not None and hasattr(mig, "forward"):
        try:
            s2 = np.array([e * grid for e in ends])
            F, _ = mig.forward(s2)
            for i in range(A):
                x = np.clip(np.asarray(F[i], dtype=float), 0.0, 1.0)
                x = np.maximum.accumulate(x)
                if sim.eluted[i] and _fin(sim.s_e[i]) and sim.s_e[i] <= T:
                    x[-1] = 1.0
                out.append((s2[i] + t0 * x, x))
            return out
        except Exception:
            out = []
    for i in range(A):
        out.append(sim.trajectory(i, n))
    return out


def _studio_time_grid(sim: engine.Simulation, budget: int = 1500) -> np.ndarray:
    """<= ``budget`` points: coarse uniform grid + dense windows around each eluted peak."""
    T = float(sim.run_time)
    idx = [i for i in range(len(sim.analytes)) if sim.eluted[i] and _fin(sim.t_R[i])]
    per = int(np.clip(900 // max(len(idx), 1), 14, 80))
    n_base = int(np.clip(budget - per * len(idx), 200, 600))
    pieces = [np.linspace(0.0, T, n_base)]
    for i in idx:
        sg, tau = float(sim.sigma_g[i]), float(sim.tau_tail[i])
        lo, hi = sim.t_R[i] - 5.0 * sg, sim.t_R[i] + 5.0 * sg + 6.0 * tau
        pieces.append(np.linspace(max(lo, 0.0), min(hi, T), per))
    g = np.unique(np.round(np.concatenate(pieces), 4))          # rounded first: points closer than 0.1 ms are merged
    if g.size > budget:                                   # very many peaks: thin uniformly
        g = g[np.unique(np.linspace(0, g.size - 1, budget).astype(int))]
    return g


def _studio_payload(sim: engine.Simulation, initial_time_fraction: float = 0.0) -> dict:
    m = sim.method
    ans = sim.analytes
    A = len(ans)
    T = float(sim.run_time)
    tg = _studio_time_grid(sim)
    _, ytr = sim.chromatogram(t=tg, noise=False)
    ymax = float(max(np.max(ytr), 1e-9)) * 1.12
    paths = _band_paths(sim)
    pts = np.asarray(m.gradient.points, dtype=float)
    dB = np.abs(np.diff(pts[:, 1]))
    ramp_start = float(pts[int(np.nonzero(dB > 1e-9)[0][0]), 0]) if (dB > 1e-9).any() else 0.0
    b_all = pts[:, 1]
    lo, hi = float(b_all.min()), float(b_all.max())
    if hi - lo < 1.0:
        lo, hi = max(0.0, lo - 5.0), min(100.0, hi + 5.0)
    an_list = []
    for i, a in enumerate(ans):
        prof = sim.band_profile(i, 100)
        pt, px = paths[i]
        pt = np.round(np.asarray(pt, dtype=float), 5)
        keep = np.concatenate([[True], np.diff(pt) > 0])                       # strictly increasing after rounding
        pt, px = pt[keep], np.asarray(px, dtype=float)[keep]
        eluted = bool(sim.eluted[i] and _fin(sim.t_R[i]) and sim.t_R[i] <= T)
        an_list.append(dict(
            name=str(a.name), color=_color(ans, i), kind=str(a.kind), mw=_sig(a.mw), amount=_sig(a.amount_nmol),
            void=_is_void(a), eluted=eluted, tR=_dec(sim.t_R[i], 5) if _fin(sim.t_R[i]) and sim.t_R[i] < 1e6 else None,
            pct_e=_sig(sim.pct_b_e[i]) if eluted else None, k0=_sig(sim.k0[i], 4), ke=_sig(sim.k_e[i], 4) if eluted else None,
            logkw=_sig(a.log_kw, 6), S=_sig(a.S, 6), sig_t=_sig(sim.sigma_t[i], 4), sig_g=_sig(sim.sigma_g[i], 4), tau=_sig(sim.tau_tail[i], 4),
            pt=[_dec(v, 5) for v in pt], px=[_sig(v, 5) for v in px], sx=[_sig(v, 4) for v in np.asarray(prof["sigma_x"])]))
    order = sorted(range(A), key=lambda i: (not an_list[i]["eluted"], float(sim.t_R[i]) if _fin(sim.t_R[i]) else 1e18))
    col = m.column
    return dict(
        v=1, T=_sig(T, 6), t0=_sig(sim.t0, 6), tD=_sig(sim.t_dwell, 6), flow=_sig(m.flow_mL_min, 4), phiA=_sig(m.phi_A, 4), phiB=_sig(m.phi_B, 4),
        organic=str(m.organic), detect_nm=_sig(m.detector.wavelength_nm, 4), ramp_start=_sig(ramp_start, 5), pct_lo=_sig(lo, 4), pct_hi=_sig(hi, 4),
        grad=[[_sig(t, 6), _sig(b, 5)] for t, b in pts.tolist()],
        col=dict(L_mm=_sig(col.length_mm, 4), id_mm=_sig(col.id_mm, 4), dp_um=_sig(col.dp_um, 4), pore_A=_sig(col.pore_A, 4), ligand=str(col.ligand), name=str(col.name)),
        chrom=dict(t=[_dec(v, 4) for v in tg], y=[_sig(v, 5) for v in ytr]), ymax=_sig(ymax, 5),
        analytes=an_list, order=order, init=_sig(min(max(float(initial_time_fraction), 0.0), 1.0), 4))


def column_studio_html(sim: engine.Simulation, *, height: int = 640, initial_time_fraction: float = 0.0) -> str:
    """Self-contained interactive "inside the column" page (inline CSS + JS, canvas 2D, no external
    requests) for ``streamlit.components.v1.html(html, height=height)``.

    Shows, left to right from inlet to outlet: the mobile-phase composition map phi_inlet(t - t0 x) that
    sweeps through the column with the gradient, a faint C18 particle/bristle texture (schematic),
    and every analyte as a coloured Gaussian band at its exact LSS position x_i(t) with the model's
    spatial width (``band_profile``), height reflecting the injected amount.  Below: play/pause,
    speed (0.5x-8x), scrub bar, step and jump-to-elution buttons, a live readout of pump / inlet /
    outlet %B, the chromatogram building up under a moving cursor, and a clickable analyte list with
    live k and %B at the band plus a one-line explanation of why the selected band moves.

    All numbers are embedded as one JSON block (<= 1500 chromatogram points, ~340 path points per
    band).  Analytes that never elute stay in the column.  Names are inserted with ``textContent`` and
    the JSON is escaped, so they cannot inject markup."""
    from . import _studio_js
    return _studio_js.render(_json_for_script(_studio_payload(sim, initial_time_fraction)), int(height))


# --------------------------------------------------------------------------- #
# 13. SVG schematics (teaching cartoons; XML-valid; viewBox 700 wide)
# --------------------------------------------------------------------------- #
_SVG_FONT = theme.FONT_FAMILY
_ORANGE, _BLUE, _VERM, _GREEN, _GREY = "#E69F00", "#0072B2", "#D55E00", "#009E73", "#6B7785"
_WATER_BG = "#EAF3F8"


def _chars(size: float, width: float = 672.0) -> int:
    """Characters per line that fit ``width`` px at font ``size`` (conservative: 0.57 em per glyph)."""
    return max(10, int(width / (0.57 * size)))


class _Svg:
    """Tiny SVG string builder: escapes all text, unique marker ids per figure, wrapped paragraphs."""

    def __init__(self, uid: str, h: int, title: str, desc: str, w: int = 700):
        self.uid, self.w, self.h, self.title, self.desc = uid, w, h, title, desc
        self.p: List[str] = []
        self.defs: List[str] = []

    def add(self, s: str) -> None:
        self.p.append(s)

    def rect(self, x, y, w, h, fill="none", stroke="none", sw=1.0, rx=0, dash=None, opacity=None):
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"'
                 + (f' stroke-dasharray="{dash}"' if dash else "") + (f' opacity="{opacity}"' if opacity is not None else "") + "/>")

    def line(self, x1, y1, x2, y2, stroke=_GREY, sw=1.5, dash=None, marker=None):
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round"'
                 + (f' stroke-dasharray="{dash}"' if dash else "") + (f' marker-end="url(#{self.uid}-{marker})"' if marker else "") + "/>")

    def path(self, d, fill="none", stroke=_GREY, sw=1.5, dash=None, marker=None, opacity=None):
        self.add(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"'
                 + (f' stroke-dasharray="{dash}"' if dash else "") + (f' marker-end="url(#{self.uid}-{marker})"' if marker else "")
                 + (f' opacity="{opacity}"' if opacity is not None else "") + "/>")

    def circle(self, x, y, r, fill="none", stroke="none", sw=1.0, dash=None):
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")

    def ellipse(self, x, y, rx, ry, fill="none", stroke="none", sw=1.0, dash=None):
        self.add(f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{rx}" ry="{ry}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")

    def text(self, x, y, s, size=13, fill=theme.INK_BODY, anchor="start", weight=None):
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"'
                 + (f' font-weight="{weight}"' if weight else "") + f">{_xml_escape(str(s))}</text>")

    def rich(self, x, y, parts: Sequence[Tuple[str, str]], size=13, fill=theme.INK_BODY, anchor="start", weight=None):
        """parts = [(text, 'sub'|'sup'|'')...] in one text element (sub/superscripts via tspans)."""
        sp = ""
        for t, mode in parts:
            if mode == "sub":
                sp += f'<tspan dy="{size * 0.28:.1f}" font-size="{size * 0.78:.1f}">{_xml_escape(t)}</tspan><tspan dy="{-size * 0.28:.1f}"></tspan>'
            elif mode == "sup":
                sp += f'<tspan dy="{-size * 0.38:.1f}" font-size="{size * 0.78:.1f}">{_xml_escape(t)}</tspan><tspan dy="{size * 0.38:.1f}"></tspan>'
            else:
                sp += _xml_escape(t)
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"' + (f' font-weight="{weight}"' if weight else "") + f">{sp}</text>")

    def para(self, x, y, s, width, size=12.5, fill=theme.INK_BODY, lh=None, anchor="start", weight=None) -> float:
        """Wrapped paragraph fitting ``width`` px; returns the y just below the last line."""
        import textwrap
        lh = lh or size * 1.3
        lines = textwrap.wrap(s, width=_chars(size, width)) or [""]
        for k, ln in enumerate(lines):
            self.text(x, y + k * lh, ln, size, fill, anchor, weight)
        return y + len(lines) * lh

    def zig(self, x, y0, length, seg=9.0, amp=3.2, stroke=theme.TEAL, sw=1.7):
        """Zig-zag hydrocarbon-like chain standing up from (x, y0)."""
        pts = [f"M{x:.1f},{y0:.1f}"] + [f"L{x + (amp if k % 2 else -amp):.1f},{y0 - k * seg:.1f}" for k in range(1, int(length // seg) + 1)]
        self.path(" ".join(pts), stroke=stroke, sw=sw)

    def key_dot(self, x, y, color, label, stroke="none"):
        self.circle(x, y, 7, fill=color, stroke=stroke)
        self.text(x + 13, y + 4.5, label, 12.5)

    def render(self) -> str:
        marks = "".join(
            f'<marker id="{self.uid}-{name}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M1,1 L9,5 L1,9 z" fill="{col}"/></marker>'
            for name, col in (("ak", theme.INK_BODY), ("ab", _BLUE), ("ao", theme.AMBER), ("at", theme.TEAL), ("ar", theme.RED)))
        font = _xml_escape(_SVG_FONT, {'"': "&quot;"})
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="100%" style="max-width:{self.w + 60}px;height:auto" role="img" '
                f'aria-labelledby="{self.uid}-t {self.uid}-d" font-family="{font}">'
                f'<title id="{self.uid}-t">{_xml_escape(self.title)}</title><desc id="{self.uid}-d">{_xml_escape(self.desc)}</desc>'
                f'<defs>{marks}{"".join(self.defs)}</defs><rect x="0" y="0" width="{self.w}" height="{self.h}" fill="#FFFFFF"/>' + "".join(self.p) + "</svg>")


def _molecule(s: _Svg, cx: float, cy: float) -> None:
    """Amphiphilic analyte cartoon: blue polar/charged groups on top, orange hydrophobic groups below."""
    s.ellipse(cx, cy, 50, 29, fill="#FFFFFF", stroke=theme.INK_BODY, sw=1.6)
    for dx in (-30, 0, 30):
        s.circle(cx + dx, cy + 19, 9, fill=_ORANGE, stroke="#FFFFFF", sw=1.2)
    for dx, plus in ((-30, True), (0, False), (30, True)):
        s.circle(cx + dx, cy - 17, 9, fill=_BLUE, stroke="#FFFFFF", sw=1.2)
        if plus:
            s.text(cx + dx, cy - 12.5, "+", 14, "#FFFFFF", "middle", "700")


def svg_retention_mechanism() -> str:
    """Reversed-phase retention: an amphiphilic analyte in the polar mobile phase versus the same
    analyte with its hydrophobic groups in contact with the C18 bonded layer (schematic, not to
    scale).  States that partition and adsorption pictures are both used (mechanism debated)."""
    s = _Svg("rm", 492, "Reversed-phase retention mechanism",
             "An analyte with hydrophobic and polar groups moves between the polar mobile phase above and the nonpolar C18 bonded layer on a silica surface. "
             "Its hydrophobic groups contact the C18 chains. The retention factor k is the ratio of analyte in the stationary phase to analyte in the mobile phase.")
    s.text(14, 24, "Reversed-phase retention (schematic, not to scale)", 15, theme.INK_HEADING, weight="600")
    s.rect(14, 38, 672, 222, fill=_WATER_BG, stroke=theme.TEAL_BORDER, rx=8)                  # mobile phase
    s.rect(14, 260, 672, 112, fill="rgba(15,76,92,0.10)", stroke=theme.TEAL_BORDER)           # bonded layer
    s.rect(14, 372, 672, 26, fill="#D9D2C5", stroke="#B8AE9B")                                # silica
    s.text(24, 390, "Silica particle surface (chains attached through Si\u2013O\u2013Si bonds)", 12.5, "#5B5446")
    for k in range(25):
        s.zig(36 + k * 26.5, 372, 99, seg=9.0, amp=3.2)
    s.text(24, 58, "Mobile phase (polar): water + organic modifier", 13, theme.INK_HEADING, weight="600")
    for (x, y) in ((60, 112), (96, 206), (250, 92), (382, 92), (436, 150), (600, 176), (650, 222)):  # solvent molecules
        s.circle(x, y, 6, fill="#BBD7E8", stroke="#8EB8D2")
    s.text(262, 108, "solvent", 11.5, "#4C7391")
    _molecule(s, 140, 135)
    for dx in (-30, 30):                                                                       # hydration of polar groups
        s.circle(140 + dx, 135 - 17, 15, stroke="#6C9BBA", dash="3 3", sw=1.2)
    s.text(140, 188, "analyte in the mobile phase", 12.5, theme.INK_BODY, "middle")
    s.para(24, 226, "Polar groups stay hydrated; hydrophobic groups prefer the C18 layer.", 300, 12.5)
    _molecule(s, 470, 250)
    s.ellipse(470, 272, 64, 17, stroke=theme.RED, dash="5 4", sw=1.6)
    s.text(470, 204, "analyte held by the C18 layer", 12.5, theme.INK_BODY, "middle")
    s.rect(548, 284, 136, 34, fill="#FFFFFF", opacity=0.88)
    s.line(534, 272, 556, 290, stroke=theme.RED, sw=1.2)
    s.text(556, 298, "contact area", 12.5, theme.RED, weight="700")
    s.text(556, 313, "(hydrophobic footprint)", 11.5, theme.RED)
    s.path("M 196,150 C 270,165 340,186 414,222", stroke=theme.INK_BODY, sw=2, marker="ak")
    s.path("M 412,240 C 340,216 270,196 198,170", stroke=theme.INK_BODY, sw=2, marker="ak", dash="6 4")
    s.rich(300, 150, [("k = n", ""), ("stationary", "sub"), (" / n", ""), ("mobile", "sub")], 14, theme.INK_HEADING, "middle", "700")
    s.rect(24, 334, 190, 22, fill="#FFFFFF", opacity=0.9)
    s.text(30, 350, "C18 bonded layer (nonpolar)", 13, theme.TEAL, weight="700")
    s.key_dot(480, 62, _ORANGE, "hydrophobic group")
    s.key_dot(480, 82, _BLUE, "polar / charged group")
    s.path("M 473,106 L 479,98 L 485,106 L 491,98", stroke=theme.TEAL, sw=1.7)
    s.text(499, 106, "C18 chain", 12.5)
    y = s.para(14, 422, "More organic solvent solvates the hydrophobic groups better, so the pull towards the C18 layer weakens and k falls.", 672, 13, theme.INK_HEADING, weight="600")
    s.para(14, y + 6, "Whether retention is best called partitioning into, or adsorption onto, the bonded layer is debated; both pictures give the same trend.", 672, 11.5, theme.INK_CAPTION)
    return s.render()


def svg_ion_pairing() -> str:
    """Ion pairing: a TFA anion pairs with each protonated amine/guanidinium group of a peptide,
    neutralising the charge and adding a nonpolar CF3 face that contacts the C18 layer (simplified)."""
    s = _Svg("ip", 560, "Ion pairing with trifluoroacetate",
             "Left: with a weakly pairing acid the positively charged groups of a peptide stay hydrated and the peptide behaves as more polar. "
             "Right: trifluoroacetate anions pair with the positive groups; the CF3 end is nonpolar and contacts the C18 chains, so the ion pair is retained more strongly.")
    s.text(14, 24, "Why 0.1 % TFA lengthens retention of basic peptides (schematic)", 15, theme.INK_HEADING, weight="600")
    Y_BASE = 229

    def peptide(x0: int, paired: bool) -> None:
        xs = [x0 + 30 + k * 46 for k in range(6)]
        ys = [Y_BASE + (8 if k % 2 else -8) for k in range(6)]
        s.path("M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys)), stroke=theme.INK_BODY, sw=2.4)
        for k, (lab, kind) in enumerate((("N", "+"), ("K", "+"), ("L", "h"), ("R", "+"), ("F", "h"), ("", "c"))):
            x, y = xs[k], ys[k]
            s.circle(x, y, 10, fill="#FFFFFF" if kind == "c" else (_BLUE if kind == "+" else _ORANGE), stroke="#FFFFFF" if kind != "c" else theme.INK_BODY, sw=1.4)
            if lab:
                s.text(x, y - 11.5 + 15.8, lab, 11.5, "#FFFFFF", "middle", "700")
            if kind == "+":                                       # protonated group hanging below the backbone
                s.line(x, y + 10, x, y + 17, stroke=theme.INK_BODY, sw=1.6)
                s.circle(x, y + 25, 8, fill="#FFFFFF", stroke=_BLUE, sw=1.8)
                s.text(x, y + 29.5, "+", 13, _BLUE, "middle", "700")
                if paired:
                    s.circle(x, y + 42, 7, fill="#FFFFFF", stroke=_VERM, sw=1.8)
                    s.text(x, y + 46, "\u2212", 13, _VERM, "middle", "700")
                    s.rect(x - 15, y + 52, 30, 17, fill="#FFF3E6", stroke=_VERM, sw=1.4, rx=4)
                    s.rich(x, y + 64, [("CF", ""), ("3", "sub")], 11, _VERM, "middle", "700")
                else:
                    s.circle(x, y + 25, 15, stroke="#6C9BBA", dash="3 3", sw=1.2)
        s.text(xs[-1] + 14, ys[-1] + 4, "COOH", 11.5, theme.INK_CAPTION)

    panels = ((14, "Weak pairing (e.g. 0.1 % formic acid)", "charged groups stay hydrated, peptide is more polar"),
              (356, "TFA (0.1 %, pH about 2)", "anion pairs with each + group, ion pair is less polar"))
    for px, title, sub in panels:
        s.rect(px, 40, 330, 312, fill="#FFFFFF", stroke=theme.BORDER_SOFT, rx=8)
        s.text(px + 10, 60, title, 13.5, theme.INK_HEADING, weight="700")
        s.text(px + 10, 77, sub, 11.5, theme.INK_CAPTION)
        s.rect(px + 1, 290, 328, 61, fill="rgba(15,76,92,0.10)")
        for k in range(12):
            s.zig(px + 16 + k * 27, 351, 62, seg=8.0, amp=3.0)
        s.rect(px + 250, 330, 76, 20, fill="#FFFFFF", opacity=0.9)
        s.text(px + 322, 345, "C18 layer", 12, theme.TEAL, "end", "700")
    peptide(14, paired=False)
    peptide(356, paired=True)
    s.text(110, 118, "water", 11.5, "#4C7391"); s.circle(150, 114, 6, fill="#BBD7E8", stroke="#8EB8D2"); s.circle(205, 140, 6, fill="#BBD7E8", stroke="#8EB8D2")
    s.text(380, 118, "ion pair = cation + anion, no net charge", 12, _VERM, weight="600")
    s.key_dot(24, 376, _ORANGE, "hydrophobic residue")
    s.key_dot(210, 376, _BLUE, "protonated group (+)")
    s.circle(382, 376, 7, fill="#FFFFFF", stroke=_VERM, sw=1.8); s.text(382, 380.5, "\u2212", 13, _VERM, "middle", "700")
    s.text(395, 380.5, "TFA anion (CF\u2083COO\u207b), CF\u2083 end is nonpolar", 12.5)
    s.para(24, 408, "Cationic groups are solvated by water, so the peptide behaves as more polar and elutes earlier. Free silanols (Si\u2013O\u207b) can also bind the cations and cause tailing.", 306, 12.5)
    s.para(366, 408, "The anion pairs with the positive group. The pair carries no net charge and exposes a nonpolar CF\u2083 face to the C18 chains: longer retention, usually sharper peaks.", 306, 12.5)
    y = s.para(14, 488, "Typical trend (approximate): pairing, and so retention of basic peptides, increases in the order formic acid < TFA < HFBA. At about pH 2 acidic side chains and the C-terminus are largely neutral (COOH).", 672, 12, theme.INK_CAPTION)
    s.para(14, y + 4, "Simplified cartoon: whether the pair forms in solution or the anion first adsorbs on the C18 layer is debated; the net effect on retention is similar.", 672, 12, theme.INK_CAPTION)
    return s.render()


def svg_gradient_focusing() -> str:
    """Gradient focusing and band compression in three frames (loading, mid-run, elution)."""
    s = _Svg("gf", 556, "Gradient focusing and band compression",
             "Three frames of one column. Loading at low percent B concentrates the sample in a narrow band at the column head. "
             "During the gradient the rear of the band sees a stronger solvent than the front, moves faster and catches up, so the band narrows. The band leaves as a sharp peak.")
    s.text(14, 24, "Gradient focusing and band compression (schematic)", 15, theme.INK_HEADING, weight="600")
    X0, X1 = 150, 540
    light, mid, deep = "#CFE4EA", "#6FA9B8", "#0F4C5C"

    def column(y, stops):
        gid = f"gf-g{int(y)}"
        s.defs.append(f'<linearGradient id="{gid}" x1="0" x2="1" y1="0" y2="0">' + "".join(f'<stop offset="{o}" stop-color="{c}"/>' for o, c in stops) + "</linearGradient>")
        s.rect(X0, y, X1 - X0, 54, fill=f"url(#{gid})", stroke="#8795A1", sw=1.4, rx=6)

    def band(cx, sigma, h, y, ref_sigma=None):
        def poly(sg, hh):
            return " L ".join(f"{cx + d * sg:.1f},{y + 52 - hh * math.exp(-0.5 * d * d):.1f}" for d in np.linspace(-3.2, 3.2, 33))
        if ref_sigma:                                                # width expected without compression (isocratic-like)
            s.path("M " + poly(ref_sigma, h * sigma / ref_sigma), stroke="#FFFFFF", sw=2.2, dash="5 3")
            s.path("M " + poly(ref_sigma, h * sigma / ref_sigma), stroke=theme.INK_BODY, sw=1.1, dash="5 3")
        s.path(f"M {cx - 3.2 * sigma:.1f},{y + 52} L " + poly(sigma, h) + f" L {cx + 3.2 * sigma:.1f},{y + 52} Z", fill=_ORANGE, stroke="#FFFFFF", sw=1.4, opacity=0.96)

    def head(y, n, t1, t2):
        s.text(14, y + 22, f"{n}. {t1}", 13.5, theme.INK_HEADING, weight="700")
        s.text(14, y + 39, t2, 12, theme.INK_CAPTION)

    y1, y2, y3 = 56, 202, 348
    head(y1, 1, "Loading", "start %B everywhere")
    column(y1, [(0, light), (1, light)]); band(X0 + 12, 5.0, 44, y1)
    s.text(X0, y1 + 70, "inlet", 11.5, theme.INK_CAPTION); s.text(X1, y1 + 70, "outlet", 11.5, theme.INK_CAPTION, "end")
    s.para(14, y1 + 88, "k is large at the start %B, so even a large injected volume is held in a narrow zone at the column head (the sample solvent must not be stronger than the starting mobile phase).", 672, 12)
    head(y2, 2, "Gradient arrives", "%B rises with time")
    column(y2, [(0, deep), (0.5, mid), (1, light)]); cx = X0 + 190; band(cx, 10.0, 42, y2, ref_sigma=18.0)
    s.text(cx - 42, y2 - 24, "rear edge: faster", 12, theme.RED, "end", "700")
    s.line(cx - 40, y2 - 12, cx + 14, y2 - 12, stroke=theme.RED, sw=2.2, marker="ar")
    s.text(cx + 44, y2 - 24, "front edge: slower", 12, theme.RED, "start", "700")
    s.line(cx + 40, y2 - 12, cx + 66, y2 - 12, stroke=theme.RED, sw=2.2, marker="ar")
    s.text(X0, y2 + 70, "inlet: higher %B (newer)", 11.5, theme.TEAL)
    s.text(X1, y2 + 70, "outlet: lower %B (older)", 11.5, theme.TEAL, "end")
    s.para(14, y2 + 88, "The rear of the band sits in a stronger solvent than its front, so it has a lower k, moves faster and catches up: the band is compressed (solid) compared with the width expected without compression (dashed).", 672, 12)
    head(y3, 3, "Elution", "band reaches the outlet")
    column(y3, [(0, deep), (0.5, mid), (1, light)]); band(X1 - 64, 12.0, 42, y3, ref_sigma=18.0)
    s.path(f"M {X1 + 70},{y3 + 52} C {X1 + 80},{y3 + 52} {X1 + 84},{y3 + 8} {X1 + 94},{y3 + 8} C {X1 + 104},{y3 + 8} {X1 + 108},{y3 + 52} {X1 + 118},{y3 + 52}", stroke=theme.TEAL, sw=2.4)
    s.line(X1 + 48, y3 + 52, X1 + 140, y3 + 52, stroke=theme.INK_CAPTION, sw=1)
    s.text(X1 + 94, y3 + 70, "detector signal", 11.5, theme.INK_CAPTION, "middle")
    s.text(X0, y3 + 70, "inlet", 11.5, theme.INK_CAPTION); s.text(X1, y3 + 70, "outlet", 11.5, theme.INK_CAPTION, "end")
    s.para(14, y3 + 88, "The detector sees a peak whose width depends on column efficiency and on k at elution, not on how wide the sample zone was at injection; the gradient makes it narrower than an isocratic peak of the same k.", 672, 12)
    s.para(14, 506, "Strong-solvent effect: a sample dissolved in a solvent stronger than the starting mobile phase (high %B, pure organic) is not focused; it spreads down the column before the gradient arrives and gives broad or split peaks.", 672, 12.5, theme.INK_HEADING, weight="600")
    return s.render()


def svg_solvent_strength() -> str:
    """log k versus %B for three illustrative solute classes (small molecule, peptide, protein).
    The slope S is the solvent-strength parameter of the LSS model: for the same change in %B,
    larger solutes change k much more, hence narrow elution windows.  S values are illustrative."""
    s = _Svg("ss", 494, "Solvent strength: log k against percent B",
             "Straight lines of log k against percent B for a small molecule, a peptide and a protein. The slope grows with molecular size, "
             "so a protein goes from strongly retained to unretained over a few percent B, while a small molecule needs about fifty percent B.")
    s.text(14, 24, "Why proteins elute in a narrow %B window (LSS model, illustrative values)", 15, theme.INK_HEADING, weight="600")
    PX0, PX1, PY0, PY1 = 78, 668, 44, 324
    LK0, LK1 = -1.0, 4.0
    X = lambda pct: PX0 + (PX1 - PX0) * pct / 100.0
    Y = lambda lk: PY1 - (PY1 - PY0) * (lk - LK0) / (LK1 - LK0)
    s.rect(PX0, Y(1.0), PX1 - PX0, Y(0.0) - Y(1.0), fill="rgba(15,76,92,0.08)")
    s.text(PX1 - 6, Y(1.0) + 15, "usual isocratic window: k = 1\u201310", 12, theme.TEAL, "end")
    for lk in range(-1, 5):
        s.line(PX0, Y(lk), PX1, Y(lk), stroke="#EEF1F3", sw=1)
        s.text(PX0 - 8, Y(lk) + 4, f"{lk}", 12.5, theme.INK_BODY, "end")
    for pc in range(0, 101, 20):
        s.line(X(pc), PY0, X(pc), PY1, stroke="#EEF1F3", sw=1)
        s.text(X(pc), PY1 + 18, f"{pc}", 12.5, theme.INK_BODY, "middle")
    s.rect(PX0, PY0, PX1 - PX0, PY1 - PY0, stroke="#B6C2CA", sw=1.2)
    s.text((PX0 + PX1) / 2, PY1 + 38, "%B (organic modifier) in the mobile phase", 13, theme.INK_HEADING, "middle")
    s.add(f'<text transform="translate(22 {(PY0 + PY1) / 2:.0f}) rotate(-90)" font-size="13" fill="{theme.INK_HEADING}" text-anchor="middle">log\u2081\u2080 k</text>')
    rows = []
    for name, S_, lkw, col, dash in (("small molecule", 4.0, 2.4, _BLUE, None), ("peptide", 10.0, 4.2, _VERM, "7 4"), ("protein", 40.0, 16.4, _GREEN, "2 4")):
        p0 = max(0.0, 100.0 * (lkw - LK1) / S_)                       # clip analytically to the plot box
        p1 = min(100.0, 100.0 * (lkw - LK0) / S_)
        s.line(X(p0), Y(lkw - S_ * p0 / 100.0), X(p1), Y(lkw - S_ * p1 / 100.0), stroke=col, sw=3.2, dash=dash)
        rows.append((name, S_, col, 200.0 / S_))
    s.text(X(64), Y(2.4 - 4.0 * 0.64 + 0.62), "small molecule, S = 4", 12.5, _BLUE, "start", "700")
    s.text(X(54), Y(-0.72), "peptide, S = 10", 12.5, _VERM, "start", "700")
    s.text(X(29.5), Y(3.7), "protein, S = 40", 12.5, _GREEN, "end", "700")
    bx = PX1 - 262
    s.rect(bx, PY0 + 8, 254, 76, fill="#FFFFFF", stroke=theme.BORDER_SOFT, rx=6)
    s.text(bx + 8, PY0 + 26, "%B change that lowers k from 10 to 0.1 (= 2/S):", 12, theme.INK_HEADING, weight="700")
    for j, (name, S_, col, d) in enumerate(rows):
        s.circle(bx + 16, PY0 + 41 + j * 15, 5, fill=col)
        s.text(bx + 27, PY0 + 45 + j * 15, f"{name}: {d:.0f} % B", 12, theme.INK_BODY)
    y = s.para(14, 386, "log k = log kw \u2212 S\u00b7\u03c6 (\u03c6 = organic fraction). Each line is one analyte; S is the slope. A large S makes k extremely sensitive to %B: a protein is stuck, then suddenly released within a few % B. This is why gradients must be shallow for large molecules and why isocratic runs rarely work for them.", 672, 12.5, theme.INK_HEADING)
    s.para(14, y + 8, "Illustrative lines, not data. Typical S rises with size (small molecules a few units, peptides around ten, proteins tens); the values here are round numbers chosen for the picture. S also depends on the organic modifier and the column.", 672, 12, theme.INK_CAPTION)
    return s.render()


def svg_system_flow(method: engine.Method) -> str:
    """System flow diagram with the delays of *this* method: pump/mixer -> (dwell volume, t_D) ->
    injector -> column (V0, t0) -> detector, extra-column volume, and a to-scale time ruler."""
    m = method
    col = m.column
    F = float(m.flow_mL_min)
    tD, t0 = float(m.t_dwell_min), float(m.t0_min)
    v0 = float(col.v0_mL)
    sec_ec = float(m.sigma_ec_uL) / 1000.0 / F * 60.0            # sigma_ec expressed in time: uL -> mL, / (mL/min), min -> s
    s = _Svg("sf", 522, "HPLC system flow diagram",
             f"Pump and mixer, dwell volume {m.dwell_mL:g} mL, injector, column {col.length_mm:g} by {col.id_mm:g} mm with void volume {v0:.2f} mL, and detector. "
             f"At {F:g} mL/min the gradient reaches the column after {tD:.2f} min and the detector after {tD + t0:.2f} min.")
    s.text(14, 24, f"Where the delays come from (flow {F:g} mL/min, {m.temp_C:g} \u00b0C)", 15, theme.INK_HEADING, weight="600")
    Y0, YM = 54, 90

    def box(x, w, h, title, lines, fill="#FFFFFF", stroke=theme.BORDER_STRONG, y=Y0):
        s.rect(x, y, w, h, fill=fill, stroke=stroke, sw=1.6, rx=8)
        s.text(x + w / 2, y + 20, title, 13.5, theme.INK_HEADING, "middle", "700")
        for k, ln in enumerate(lines):
            s.text(x + w / 2, y + 37 + k * 15, ln, 11.5, theme.INK_BODY, "middle")
    box(14, 130, 72, "Pump + mixer", ["A: water + additive", f"B: {m.organic}", "gradient program"], fill=theme.AMBER_TINT, stroke=theme.AMBER_BORDER)
    box(234, 100, 72, "Injector", [f"V_inj = {m.inj_uL:g} \u00b5L"])
    box(580, 106, 72, "Detector", [f"UV {m.detector.wavelength_nm:g} nm", f"\u03c4 = {m.detector.tau_s:g} s"])
    cx0, cw = 390, 140
    s.rect(cx0, Y0 - 8, cw, 88, fill=theme.TEAL_TINT, stroke=theme.TEAL, sw=2, rx=10)
    s.text(cx0 + cw / 2, Y0 + 12, "Column", 13.5, theme.INK_HEADING, "middle", "700")
    s.text(cx0 + cw / 2, Y0 + 29, f"{col.length_mm:g} \u00d7 {col.id_mm:g} mm, {col.ligand}", 11.5, theme.INK_BODY, "middle")
    s.text(cx0 + cw / 2, Y0 + 44, f"{col.dp_um:g} \u00b5m, {col.pore_A:g} \u00c5 pores", 11.5, theme.INK_BODY, "middle")
    for k in range(8):
        s.circle(cx0 + 16 + k * 15.5, Y0 + 62 + (k % 2) * 6, 4.5, fill="rgba(15,76,92,0.20)", stroke="rgba(15,76,92,0.4)", sw=0.8)
    for x1, x2 in ((144, 234), (334, 390), (530, 580)):
        s.line(x1, YM, x2 - 2, YM, stroke="#8795A1", sw=3.2, marker="ak")
    yb = 150
    s.path(f"M 144,{yb - 10} L 144,{yb} L 390,{yb} L 390,{yb - 10}", stroke=theme.AMBER, sw=2)
    s.text(267, yb + 20, f"Dwell volume V_D = {m.dwell_mL:g} mL", 12.5, theme.AMBER, "middle", "700")
    s.text(267, yb + 36, f"t_D = V_D / F = {tD:.2f} min", 12.5, theme.AMBER, "middle", "700")
    s.text(267, yb + 52, "(mixer, tubing, injector loop)", 11.5, theme.AMBER, "middle")
    s.path(f"M 398,{yb - 10} L 398,{yb} L 522,{yb} L 522,{yb - 10}", stroke=theme.TEAL, sw=2)
    s.text(460, yb + 20, f"V0 = {v0:.2f} mL", 12.5, theme.TEAL, "middle", "700")
    s.text(460, yb + 36, f"t0 = V0 / F = {t0:.2f} min", 12.5, theme.TEAL, "middle")
    ye = 246
    s.path(f"M 336,{ye - 8} L 336,{ye} L 388,{ye} L 388,{ye - 8}", stroke=theme.INDIGO, sw=2)
    s.path(f"M 532,{ye - 8} L 532,{ye} L 578,{ye} L 578,{ye - 8}", stroke=theme.INDIGO, sw=2)
    s.text(362, ye + 18, "extra-column", 11.5, theme.INDIGO, "middle"); s.text(555, ye + 18, "extra-column", 11.5, theme.INDIGO, "middle")
    s.para(14, ye + 42, f"Extra-column volume (injector to column, column to detector, flow cell): \u03c3_ec = {m.sigma_ec_uL:g} \u00b5L, which is {sec_ec:.2f} s at this flow. It broadens peaks but adds no retention.",
           672, 12.5, theme.INDIGO, weight="600")
    rx0, rx1, ry = 40, 660, 368
    span = max(tD + t0, 1e-9) * 1.25
    sx = lambda t: rx0 + (rx1 - rx0) * t / span
    s.text(14, ry - 26, "Time for the programmed gradient to travel (to scale)", 13, theme.INK_HEADING, weight="700")
    s.rect(sx(0), ry - 14, max(sx(tD) - sx(0), 1.5), 26, fill=theme.AMBER_TINT, stroke=theme.AMBER, sw=1.4)
    s.rect(sx(tD), ry - 14, max(sx(tD + t0) - sx(tD), 1.5), 26, fill=theme.TEAL_TINT, stroke=theme.TEAL, sw=1.4)
    s.line(rx0, ry + 18, rx1, ry + 18, stroke="#8795A1", sw=1)
    for t_, lab, anc in ((0.0, "0 (pump)", "start"), (tD, f"{tD:.2f}", "middle"), (tD + t0, f"{tD + t0:.2f} min (detector)", "start")):
        s.line(sx(t_), ry + 14, sx(t_), ry + 22, stroke="#8795A1", sw=1.2)
        s.text(sx(t_) + (2 if anc == "start" else 0), ry + 38, lab, 12, theme.INK_BODY, anc)
    if sx(tD) - sx(0) > 26:
        s.text((sx(0) + sx(tD)) / 2, ry + 4, "t_D", 12.5, theme.AMBER, "middle", "700")
    s.text((sx(tD) + sx(tD + t0)) / 2, ry + 4, "t0", 12.5, theme.TEAL, "middle", "700")
    y = s.para(14, 436, "The sample is injected into the moving stream and enters the column at once, but the programmed gradient needs t_D to arrive: the sample first sits at the starting %B (an effective initial hold). An unretained solute needs t0 to cross the column; a retained one needs about t0\u00b7(1 + k) while k is constant.", 672, 12, theme.INK_BODY)
    s.para(14, y + 6, "Peak variance also gets contributions from the injection volume, the extra-column tubing and flow cell, and the detector time constant (see the peak width budget).", 672, 12, theme.INK_CAPTION)
    return s.render()
