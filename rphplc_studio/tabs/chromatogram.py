"""Tab 1 - Chromatogram: the simulated trace, a tidy peak table and "why does this peak elute here?".

Layout (top to bottom)
    1. a short alert strip (only advisor messages of level error / warn; the full text lives in the app banner);
    2. the main figure with local controls (gradient, labels, components, highlight, time window, noise);
    3. the peak table with CSV downloads and an auto-scale note;
    4. "Why does this peak elute here?": k at start, %B at elution, column volumes, neighbours + sequence or
       logP/pKa model details;
    5. expanders: gradient program, LSS lines, peak-width budget + compression, pressure, resolution advice.

Everything is computed from ``ctx.sim`` (exact LSS gradient migration) and from ``method_dev.resolution_summary`` (engine
re-simulations of the same analytes); nothing here changes the model.  Interactive blocks are ``st.fragment`` s, figures are cached with
explicit string keys (see :func:`sim_key`) so a full rerun stays well below half a second.
"""
from __future__ import annotations

import html
import math
import zlib
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from rplc import method_dev, peptides, phases, smallmol, viz
from ui.style import callout, fmt_k, kpi_grid, pill, section_title

_OK, _WARN, _BAD = "#1B7837", "#9A5B13", "#B42318"
_VAR_LABELS = {
    "col": "the column itself",
    "inj": "the injection (volume and sample solvent)",
    "ec": "extra-column tubing, injector and flow cell",
    "det": "the detector time constant",
    "tail": "peak tailing",
}


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _esc(x) -> str:
    return html.escape(str(x))


def _fin(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _is_void(a) -> bool:
    return bool(getattr(a, "meta", {}).get("void_marker"))


def _f(x, nd: int = 2, unit: str = "") -> str:
    return f"{float(x):.{nd}f}{unit}" if _fin(x) else "n/a"


def sim_key(sim) -> str:
    """Explicit cache key for a simulation: repr of the Method plus the LSS parameters of every analyte."""
    parts = [repr(sim.method)]
    for a in sim.analytes:
        parts.append(f"{a.name}|{a.log_kw:.7g}|{a.S:.7g}|{a.mw:.6g}|{a.kind}|{a.amount_nmol:.7g}|{a.epsilon:.6g}|"
                     f"{a.tailing_s:.4g}|{a.color}|{int(_is_void(a))}")
    return "\n".join(parts)


def _names_sig(names) -> str:
    """Short deterministic signature of the analyte names, used inside widget keys so stale selections cannot survive a sample change."""
    return format(zlib.crc32("\x1f".join(map(str, names)).encode("utf-8")), "08x")


def _rs_class(rs: float) -> Tuple[str, str, str]:
    """(pill colour, colour hex, wording) for a resolution value."""
    if rs >= 1.5:
        return "green", _OK, "baseline-resolved"
    if rs >= 1.0:
        return "amber", _WARN, "partly overlapping"
    return "red", _BAD, "overlapping"


def _compact_legend(fig) -> None:
    """Drop the per-analyte entries from the legend of the main chromatogram (the peaks carry labels, hover text and the Highlight
    selector, and 40 legend rows would swallow the plot) and shorten the figure by the rows saved, so every pixel-based position that
    ``viz`` computed (plot height, label offsets, caption anchor) stays valid.  Purely cosmetic; any surprise leaves the figure untouched."""
    try:
        def legend_names():
            return [t.name for t in fig.data if t.showlegend is not False and t.name]
        old_rows = viz._legend_rows(legend_names())
        for t in fig.data:
            if t.mode == "markers" and t.x is not None and len(t.x) and t.x[0] is not None:
                t.showlegend = False
        rest = legend_names()
        drop = old_rows - (viz._legend_rows(rest) if rest else 0)
        if drop <= 0:
            return
        px = float(viz._LEGEND_ROW_PX) * drop
        total = float(fig.layout.height) - px
        top = float(fig.layout.margin.t) - px
        if total < 300 or top < 30:
            return
        fig.update_layout(height=total, margin=dict(t=top), title=dict(y=1.0 - 12.0 / total))
    except Exception:  # noqa: BLE001
        pass


@st.cache_data(show_spinner=False, max_entries=64)
def _cached_fig(which: str, key: str, opts: str, _sim):
    """Figure cache. ``key`` identifies the simulation, ``opts`` the figure options (both explicit strings)."""
    if which == "chrom":
        o = dict(p.split("=", 1) for p in opts.split(";") if p)
        xr = None if o["xr"] == "none" else tuple(float(v) for v in o["xr"].split(","))
        hl = None if o["hl"] == "none" else int(o["hl"])
        fig = viz.fig_chromatogram(_sim, show_gradient=o["g"] == "1", label_peaks=o["lab"] == "1", noise=o["nz"] == "1",
                                   highlight=hl, x_range=xr, overlay_components=o["comp"] == "1")
        if o["lab"] == "1" or len(_sim.analytes) > 12:
            _compact_legend(fig)
        return fig
    if which == "gradient":
        return viz.fig_gradient_program(_sim)
    if which == "lss":
        return viz.fig_lss_lines(_sim, as_k=(opts == "k"))
    if which == "budget":
        return viz.fig_peak_width_budget(_sim)
    if which == "compression":
        return viz.fig_compression(_sim)
    if which == "pressure":
        return viz.fig_pressure(_sim, limit_bar=float(opts))
    raise ValueError(which)


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_resolution(key: str, _sim) -> dict:
    return method_dev.resolution_summary(_sim)


def _pressure_limit(ctx) -> float:
    try:
        return float(phases.pressure_limit_bar(ctx.column_key, ctx.instrument_key))
    except Exception:  # noqa: BLE001 - unknown preset key: fall back to the library default
        return 400.0


# --------------------------------------------------------------------------- #
# 1. alert strip
# --------------------------------------------------------------------------- #
def _alert_strip(ctx) -> None:
    adv = [a for a in ctx.advisories if getattr(a, "level", "") in ("error", "warn")]
    if not adv:
        return
    worst = "error" if any(a.level == "error" for a in adv) else "warn"
    items = "".join(f"<li>{_esc(a.title)}</li>" for a in adv[:6])
    more = f"<li>and {len(adv) - 6} more</li>" if len(adv) > 6 else ""
    st.markdown(callout(
        worst, "Read this trace with care",
        f'<ul style="margin:2px 0 4px 18px;padding:0">{items}{more}</ul>'
        '<div class="caption-note">Explanations and fixes are in the method-alert banner above the tabs.</div>'),
        unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# 2. main figure
# --------------------------------------------------------------------------- #
@st.fragment
def _main_figure(ctx) -> None:
    sim = ctx.sim
    names = [a.name for a in ctx.analytes]
    sig = _names_sig(names)
    run = float(sim.run_time)
    noise_default = bool(ctx.notes.get("noise", False))

    c1, c2, c3, c4 = st.columns([1, 0.9, 1.5, 0.9])
    show_g = c1.checkbox("Gradient", True, key="chrom_grad")
    crowded = len(names) > 20            # labels of 20+ peaks only clutter the trace (and are slow to place): off by default
    labels = c2.checkbox("Labels", not crowded, key=f"chrom_labels_{int(crowded)}")
    comps = c3.checkbox("Components", False, key="chrom_comp")
    # the key carries the sidebar default, so switching the sidebar checkbox re-seeds this one
    noise = c4.checkbox("Noise", noise_default, key=f"chrom_noise_{int(noise_default)}")
    st.caption(f"Gradient: programmed %B and the composition leaving the column. Labels: peak names (off by default above 20 analytes). "
               f"Components: colour the area under each analyte's own peak. Noise: white noise of {ctx.method.detector.noise_mAU:g} mAU rms from the instrument preset.")
    d1, d2 = st.columns([1, 2])
    hl = d1.selectbox("Highlight", [-1] + list(range(len(names))), key=f"chrom_hl_{sig}",
                      format_func=lambda i: "none" if i < 0 else names[i])
    step = 0.1 if run <= 20 else (0.5 if run <= 120 else 1.0)
    hi_max = round(run, 1)
    lo, hi = d2.slider("Time window (min)", 0.0, hi_max, (0.0, hi_max), step=step, key=f"chrom_x_{hi_max}_{step}")
    xr = "none" if (lo <= 1e-9 and hi >= hi_max - 1e-9) else f"{lo:.3f},{hi:.3f}"
    if hi - lo < step:
        st.info("The time window is too narrow - widen it.")
        xr = "none"
    opts = f"g={int(show_g)};lab={int(labels)};nz={int(noise)};hl={'none' if hl < 0 else hl};xr={xr};comp={int(comps)}"
    fig = _cached_fig("chrom", sim_key(sim), opts, sim)
    st.plotly_chart(fig, key="chrom_fig", config={"displaylogo": False}, width="stretch")
    st.markdown(
        '<div class="caption-note"><b>Try this:</b> change <i>Gradient time</i> in the sidebar (4 · Gradient &amp; injection) and watch '
        'the peaks move closer together or further apart; tick <i>Components</i> to see how overlapping peaks add up. '
        '<b>Model note:</b> retention times, widths and heights are teaching-grade model output (see Validation &amp; scope).</div>',
        unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# 3. peak table
# --------------------------------------------------------------------------- #
def _peak_frame(ctx) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(display frame with NaN for meaningless cells, raw export frame) in elution order."""
    sim = ctx.sim
    base = sim.to_dataframe()
    rows, raw_rows = [], []
    ids = [int(i) for i in sim.order]
    for rank, i in enumerate(ids, 1):
        a, r = ctx.analytes[i], base.iloc[i]
        void, el = _is_void(a), bool(sim.eluted[i]) and _fin(sim.t_R[i])
        status = "void marker (t0)" if void else ("eluted" if el else f"not eluted in {sim.run_time:g} min")
        rs = float(r["Rs to next"])
        nxt = ids[rank] if rank < len(ids) else None
        rs_ok = el and not void and nxt is not None and bool(sim.eluted[nxt]) and not _is_void(ctx.analytes[nxt]) and _fin(rs)
        nan = float("nan")
        rows.append({
            "#": rank, "Analyte": a.name,
            "tR (min)": float(r["tR (min)"]) if el else nan,
            "%B at elution": float(r["%B at elution"]) if (el and not void) else nan,
            "k at start": nan if void else float(r["k at start"]),
            "k at elution": float(r["k at elution"]) if (el and not void) else nan,
            "σ (s)": float(r["σ (s)"]) if el else nan,
            "Width 4σ (s)": float(r["Width 4σ (s)"]) if el else nan,
            "Height (mAU)": float(r["Height (mAU)"]) if el else nan,
            "Area (mAU·min)": float(r["Area (mAU·min)"]) if el else nan,
            "Rs to next": rs if rs_ok else nan, "Status": status})
        raw = {**{k: v for k, v in r.items() if k != "Eluted in run"}, "Order": rank, "Status": status}
        if not rs_ok:
            raw["Rs to next"] = nan
        raw_rows.append(raw)
    disp = pd.DataFrame(rows)
    raw = pd.DataFrame(raw_rows)[["Order", "Analyte", "tR (min)", "%B at elution", "k at start", "k at elution", "σ (s)",
                                  "Width 4σ (s)", "Height (mAU)", "Area (mAU·min)", "Rs to next", "Status"]]
    return disp, raw


def _style_table(num: pd.DataFrame):
    """Display version of the peak table: every number pre-formatted to text (so missing cells show a dash instead of
    Streamlit's "None"), right-aligned through the column config, with row dimming and Rs tints from the numeric frame."""
    fmt = {"tR (min)": "{:.2f}", "%B at elution": "{:.1f}", "k at start": fmt_k, "k at elution": fmt_k, "σ (s)": "{:.2f}",
           "Width 4σ (s)": "{:.1f}", "Height (mAU)": "{:.1f}", "Area (mAU·min)": "{:.2f}", "Rs to next": "{:.2f}"}
    txt = num.copy()
    for col, f in fmt.items():
        txt[col] = [("–" if not _fin(v) else (f(v) if callable(f) else f.format(v))) for v in num[col]]
    gone = [str(x).startswith("not eluted") for x in num["Status"]]

    def dim(col):
        return ["color:#6B7785;font-style:italic" if g else "" for g in gone]

    def rs_tint(col):
        return ["" if not _fin(v) else ("background-color:#F0F8F2" if v >= 1.5 else ("background-color:#FDF8EF" if v >= 1.0 else "background-color:#FEF3F2"))
                for v in num["Rs to next"]]
    return txt.style.apply(dim, subset=["Analyte", "Status"]).apply(rs_tint, subset=["Rs to next"])


def _trace_csv(ctx) -> str:
    sim, m = ctx.sim, ctx.method
    t, y = sim.chromatogram(n=4000)
    df = pd.DataFrame({"time_min": t, "signal_mAU": y})
    if m.detector.noise_mAU > 0:
        df["signal_with_noise_mAU"] = sim.chromatogram(t=t, noise=True)[1]
    df["pump_pct_B"] = np.asarray(m.gradient.pct_at(t), dtype=float)
    df["column_outlet_pct_B"] = np.asarray(m.pct_from_phi(m.phi_outlet(t)), dtype=float)
    return df.to_csv(index=False, float_format="%.6g")


def _peak_table(ctx) -> None:
    sim = ctx.sim
    st.markdown(section_title("Peak table"), unsafe_allow_html=True)
    st.caption("Peaks in order of elution. Rs is the resolution to the next peak (green ≥ 1.5, amber 1.0-1.5, red < 1.0). "
               "A dash means the number is meaningless (void marker, or peak not eluted).")
    disp, raw = _peak_frame(ctx)
    right = ["tR (min)", "%B at elution", "k at start", "k at elution", "σ (s)", "Width 4σ (s)", "Height (mAU)", "Area (mAU·min)", "Rs to next"]
    cfg = {c: st.column_config.Column(alignment="right") for c in right}
    cfg["k at start"] = st.column_config.Column(alignment="right", help="Retention factor at the starting %B (the injection composition). Huge values for proteins are extrapolations.")
    cfg["k at elution"] = st.column_config.Column(alignment="right", help="Retention factor when the band leaves the column.")
    cfg["Rs to next"] = st.column_config.Column(alignment="right", help="Resolution to the next-eluting peak: dt / (2 (σ1 + σ2)).")
    cfg["σ (s)"] = st.column_config.Column(alignment="right", help="Total peak standard deviation in time units (column + injection + extra-column + detector + tail).")
    cfg["#"] = st.column_config.Column(width="small")
    st.dataframe(_style_table(disp), hide_index=True, width="stretch", height=int(min(40 + 35 * len(disp), 440)), column_config=cfg)
    b1, b2, _ = st.columns([1, 1, 2])
    b1.download_button("Download peak table (CSV)", data=lambda: raw.to_csv(index=False, float_format="%.6g"), file_name="peak_table.csv",
                       mime="text/csv", key="chrom_dl_peaks", on_click="ignore", width="stretch")
    b2.download_button("Download trace (CSV)", data=lambda: _trace_csv(ctx), file_name="chromatogram_trace.csv",
                       mime="text/csv", key="chrom_dl_trace", on_click="ignore", width="stretch",
                       help="Time, noise-free signal (and a noisy copy if the instrument preset has noise), pump %B and outlet %B.")
    n = ctx.notes
    real = [i for i in range(len(ctx.analytes)) if sim.eluted[i] and _fin(sim.height_mAU[i]) and not _is_void(ctx.analytes[i])]
    tall = max((float(sim.height_mAU[i]) for i in real), default=0.0)
    scale = float(n.get("amount_scale", 1.0))
    if n.get("autoscale", True):
        if abs(scale - 1.0) > 1e-3:
            st.caption(f"Amounts were auto-scaled by ×{scale:.3g} so that the tallest peak is about 400 mAU; heights therefore show "
                       "relative amounts only. Untick *Auto-scale* (sidebar ▸ Amounts) to use the nmol you typed.")
    else:
        msg = f"Auto-scale is off: heights use the amounts as entered (tallest peak {tall:.0f} mAU)."
        if tall > 1000:
            msg += " That is beyond the roughly 1-2 AU linear range of a UV detector, so a real detector would saturate."
        st.caption(msg)


# --------------------------------------------------------------------------- #
# 4. why does this peak elute here?
# --------------------------------------------------------------------------- #
def _k_start_phrase(k0: float) -> str:
    if not _fin(k0) or k0 < 1:
        return "barely retained at the start: elutes near t₀"
    if k0 < 10:
        return "retained at the start, but not focused"
    return "focused at the column head until the gradient arrives"


def _kpis_eluted(ctx, i: int, kmid: Optional[float]) -> str:
    sim, m = ctx.sim, ctx.method
    t0 = sim.t0
    vol_ml = m.flow_mL_min * sim.t_R[i]
    return kpi_grid([
        ("k at start", fmt_k(float(sim.k0[i])), "", _k_start_phrase(float(sim.k0[i])), "indigo"),
        ("%B at elution", f"{sim.pct_b_e[i]:.1f}", "%B", f"φ = {100 * sim.phi_e[i]:.1f} % {_esc(m.organic)}; k = {fmt_k(float(sim.k_e[i]))} when it leaves", "amber"),
        ("Mobile phase needed", f"{sim.t_R[i] / t0:.1f}", "× V₀", f"{vol_ml:.1f} mL; the first {m.dwell_mL:.2f} mL is dwell volume", "teal"),
        ("k* (mid-column)", _f(kmid, 2) if kmid is not None else "n/a", "", "k when the band is half-way down; smaller k* = steeper gradient", "slate"),
    ])


def _fold(S: float) -> str:
    """Factor by which k falls per +10 percentage points of organic solvent: 10^(S/10), written compactly."""
    x = 10.0 ** (S / 10.0)
    return f"{x:.1f}" if x < 100 else (f"{x:,.0f}" if x < 1e6 else f"10^{S / 10.0:.0f}")


def _neighbours_html(ctx, i: int) -> str:
    sim = ctx.sim
    ids = [int(j) for j in sim.order if sim.eluted[j] and _fin(sim.t_R[j]) and not _is_void(ctx.analytes[int(j)])]
    if i not in ids:
        return ""
    p = ids.index(i)
    rows = []
    for label, j in (("just before", ids[p - 1] if p > 0 else None), ("just after", ids[p + 1] if p + 1 < len(ids) else None)):
        if j is None:
            rows.append(f"<tr><td>Elutes {label}</td><td colspan='3'>nothing: this is the {'first' if label == 'just before' else 'last'} peak</td></tr>")
            continue
        rs = sim.resolution(i, j)
        colour, _, word = _rs_class(rs)
        rows.append(f"<tr><td>Elutes {label}</td><td>{_esc(ctx.analytes[j].name)}</td><td>{sim.t_R[j] - sim.t_R[i]:+.2f} min</td>"
                    f"<td>{pill('Rs %.2f - %s' % (rs, word), colour)}</td></tr>")
    return ('<table class="simple"><tr><th>Neighbour</th><th>Analyte</th><th>Δ tR</th><th>Resolution</th></tr>' + "".join(rows) + "</table>")


def _why_eluted(ctx, i: int) -> None:
    sim, m = ctx.sim, ctx.method
    a = ctx.analytes[i]
    pct0 = float(m.gradient.b_initial)
    kmid = None
    try:
        prof = sim.band_profile(i, 60)
        kmid = float(np.interp(0.5, prof["x"], prof["k"]))
    except Exception:  # noqa: BLE001 - diagnostic only
        pass
    st.markdown(_kpis_eluted(ctx, i, kmid), unsafe_allow_html=True)
    st.markdown(
        f'<div class="card"><p style="margin:0 0 6px">At injection the column holds <b>{pct0:.0f} %B</b>, where {_esc(a.name)} has '
        f'<b>k = {fmt_k(float(sim.k0[i]))}</b>. As the gradient front sweeps through, k falls steeply (S = {a.S:.1f}: every extra 10 points of organic solvent divide it by about {_fold(a.S)}); '
        f'the band leaves when the composition reaching the outlet is <b>{sim.pct_b_e[i]:.1f} %B</b>, after <b>{sim.t_R[i] / sim.t0:.1f} column volumes</b> '
        f'of mobile phase (t<sub>R</sub> = {sim.t_R[i]:.2f} min, t₀ = {sim.t0:.2f} min).</p>{_neighbours_html(ctx, i)}</div>',
        unsafe_allow_html=True)


def _why_not_eluted(ctx, i: int) -> None:
    sim, m = ctx.sim, ctx.method
    a = ctx.analytes[i]
    b_max = float(max(p[1] for p in m.gradient.points))
    pct_k1 = float(m.pct_from_phi(a.log_kw / a.S)) if a.S > 0 else float("nan")
    tr = float(sim.t_R[i])
    tr_txt = f"{tr:,.0f} min" if (_fin(tr) and tr < 1e4) else "far beyond the run"
    st.markdown(kpi_grid([
        ("k at start", fmt_k(float(sim.k0[i])), "", _k_start_phrase(float(sim.k0[i])), "indigo"),
        ("k = 1 at", _f(pct_k1, 0), "%B" if _fin(pct_k1) else "", f"the gradient tops out at {b_max:.0f} %B", "amber"),
        ("Predicted tR", tr_txt, "", f"run time is {sim.run_time:g} min", "red"),
    ]), unsafe_allow_html=True)
    st.markdown(callout(
        "warn", f"{a.name} is still in the column when the run ends",
        f"In the model it needs roughly {_f(pct_k1, 0)} %B (where k falls to about 1; a little more for steep gradients), while the program reaches "
        f"{b_max:.0f} %B. Raise <i>End %B</i> or the <i>Final hold</i> (sidebar ▸ 4 · Gradient &amp; injection), or lengthen the run."),
        unsafe_allow_html=True)


def _why_void(ctx, i: int) -> None:
    sim, m = ctx.sim, ctx.method
    st.markdown(callout(
        "info", f"{ctx.analytes[i].name} is the void marker",
        f"It is treated as unretained (k ≈ 0), so it elutes at the column dead time t₀ = {sim.t0:.2f} min "
        f"(V₀ = {m.column.v0_mL:.2f} mL ÷ {m.flow_mL_min:g} mL/min). Everything else elutes at t₀ (1 + k) while k is constant - "
        "use it to read k directly from the chromatogram: k = (t<sub>R</sub> − t₀) / t₀ in an isocratic run."), unsafe_allow_html=True)


def _peptide_details(ctx, i: int) -> None:
    comp = ctx.compounds[i]
    try:
        ps = peptides.prediction_summary(comp, ctx.cond)
    except Exception as exc:  # noqa: BLE001
        st.info(f"Sequence model details are not available for this compound ({_esc(exc)}).")
        return
    sim = ctx.sim
    n_res = int(ps["n_residues"])
    model = {"peptide": "additive residue model", "blend": "blend of peptide and protein models", "protein": "coarse protein model"}.get(ps["retention_model"], ps["retention_model"])
    cal = abs(ps["phi_calibrated"] - ps["phi_model"]) > 1e-9
    cal_txt = f" (calibrated from {100 * ps['phi_model']:.1f} %)" if cal else ""
    add_lab = phases.ADDITIVES.get(ps["additive"], {}).get("label", str(ps["additive"]))
    st.markdown(section_title("What the sequence model says"), unsafe_allow_html=True)
    st.markdown(kpi_grid([
        ("Reference elution", f"{ps['pct_b_reference']:.1f}", "% ACN", f"1 %B/min reference gradient, {_esc(add_lab)}{_esc(cal_txt)}", "teal"),
        ("In your method", _f(sim.pct_b_e[i], 1) if sim.eluted[i] else "n/a", "%B", "gradient, column, temperature and additive shift it", "amber"),
        ("Size and S", f"{n_res}", "residues", f"S = {ps['S']:.1f}, log k<sub>w</sub> = {ps['log_kw']:.2f}; {_esc(model)}", "indigo"),
    ]), unsafe_allow_html=True)
    with st.expander("Caveats of this prediction", expanded=False):
        for c in ps["caveats"]:
            st.markdown(f"- {_esc(c)}")
        st.caption("Model note: the reference value is the additive-model prediction before the engine converts it into LSS parameters (log kw, S) for your method.")
    if n_res > 80:
        st.caption(f"Per-residue bars are not shown for {n_res} residues: above ~80 residues the app uses a coarse protein model "
                   "(mean residue hydrophobicity and size), and the additive per-residue picture of short peptides would be misleading.")
        return
    try:
        meta = comp.meta
        df = peptides.residue_contributions(meta["sequence"], ctx.cond.additive, n_disulfide=int(meta.get("n_disulfide", 0)),
                                            nterm_acetyl=bool(meta.get("nterm_acetyl", False)), cterm_amide=bool(meta.get("cterm_amide", False)))
    except Exception as exc:  # noqa: BLE001
        st.info(f"Residue contributions are not available for this compound ({_esc(exc)}).")
        return
    if ps["protein_model_weight"] > 0:
        st.caption(f"The bars show the peptide sub-model only; at {n_res} residues the prediction blends in the protein model (weight {ps['protein_model_weight']:.2f}).")
    st.plotly_chart(viz.fig_residue_contributions(df), key="chrom_residues", config={"displaylogo": False}, width="stretch")


def _small_details(ctx, i: int) -> None:
    comp, sim = ctx.compounds[i], ctx.sim
    try:
        pct = float(sim.pct_b_e[i]) if sim.eluted[i] else 50.0
        ex = smallmol.explain_retention(comp, ctx.cond, pct)
        warns = smallmol.model_warnings(comp, ctx.cond)
    except Exception as exc:  # noqa: BLE001 - custom compound without logP etc.
        st.info(f"The logP/pKa breakdown is not available for this compound ({_esc(exc)}).")
        return
    pka = " / ".join(f"{v:.1f}" for v in (ex["pKa_acid"], ex["pKa_base"]) if v is not None) or "none"
    which = "acid" if ex["pKa_acid"] is not None and ex["pKa_base"] is None else ("base" if ex["pKa_base"] is not None and ex["pKa_acid"] is None else "acid / base")
    st.markdown(section_title("What the logP / pKa model says"), unsafe_allow_html=True)
    st.markdown(kpi_grid([
        ("logP (neutral)", _f(ex["logP"], 2), "", "octanol/water; library or user value", "teal"),
        ("pKa", pka, "" if pka == "none" else which, "ionisable groups recorded", "indigo"),
        ("Eluent pH", _f(ex["pH"], 1), "", "aqueous eluent pH of the additive", "amber"),
        ("logD at that pH", _f(ex["logD_eff"], 2), "", f"{100 * ex['frac_neutral']:.0f} % neutral, {100 * ex['frac_anion']:.0f} % anion, {100 * ex['frac_cation']:.0f} % cation", "slate"),
    ]), unsafe_allow_html=True)
    lines = [ln for ln in ex["lines"] if not ln.startswith(("Caution:", "Note:"))]
    if lines:
        st.markdown('<div class="caption-note">' + " ".join(_esc(ln) for ln in lines) + "</div>", unsafe_allow_html=True)
    for w in warns:
        st.markdown(callout("warn", "Model limitation", _esc(w["text"])), unsafe_allow_html=True)


@st.fragment
def _why_block(ctx) -> None:
    sim = ctx.sim
    st.markdown(section_title("Why does this peak elute here?"), unsafe_allow_html=True)
    ids = [int(j) for j in sim.order]
    sig = _names_sig([a.name for a in ctx.analytes])
    cp = sim.critical_pair()
    default = cp[0] if (cp and cp[0] in ids and not _is_void(ctx.analytes[cp[0]])) else next(
        (j for j in ids if not _is_void(ctx.analytes[j])), ids[0])

    def label(j: int) -> str:
        a = ctx.analytes[j]
        if _is_void(a):
            return f"{a.name} (void marker, tR {sim.t_R[j]:.2f} min)"
        return f"{a.name} (tR {sim.t_R[j]:.2f} min)" if sim.eluted[j] else f"{a.name} (not eluted)"

    st.caption("Pick a peak: its retention factor k at the start, the %B at which it leaves, how much mobile phase it needed and who its neighbours are.")
    i = st.selectbox("Peak", ids, index=ids.index(default), format_func=label, key=f"chrom_why_{sig}")
    a = ctx.analytes[i]
    if _is_void(a):
        _why_void(ctx, i)
    elif sim.eluted[i] and _fin(sim.t_R[i]):
        _why_eluted(ctx, i)
    else:
        _why_not_eluted(ctx, i)
    if i < len(ctx.compounds) and not _is_void(a):
        if ctx.compounds[i].kind in ("peptide", "protein"):
            _peptide_details(ctx, i)
        elif ctx.compounds[i].kind == "small":
            _small_details(ctx, i)
    st.caption("Try this: raise the Start %B by 5-10 points (sidebar ▸ 4 · Gradient & injection) and watch k at start fall while %B at elution stays within "
               "a point or two (in the model, the earliest peaks move most).")


# --------------------------------------------------------------------------- #
# 5. expanders
# --------------------------------------------------------------------------- #
def _gradient_expander(ctx) -> None:
    sim, m = ctx.sim, ctx.method
    st.plotly_chart(_cached_fig("gradient", sim_key(sim), "", sim), key="chrom_fig_grad", config={"displaylogo": False}, width="stretch")
    st.caption(f"The pump program reaches the column inlet {sim.t_dwell:.2f} min late (dwell volume {m.dwell_mL:.2f} mL ÷ {m.flow_mL_min:g} mL/min) and the "
               f"detector {sim.t_dwell + sim.t0:.2f} min late (plus t₀ = {sim.t0:.2f} min). A peak elutes at the composition that has just "
               "reached the column outlet, so read its %B from the outlet curve, not from the pump curve.")


@st.fragment
def _lss_expander(ctx) -> None:
    sim = ctx.sim
    mode = st.radio("Vertical axis", ["log k", "k (log scale)"], horizontal=True, key="chrom_lss_axis", label_visibility="collapsed")
    st.plotly_chart(_cached_fig("lss", sim_key(sim), "k" if mode.startswith("k") else "logk", sim), key="chrom_fig_lss",
                    config={"displaylogo": False}, width="stretch")
    st.caption("Each line is log k = log k<sub>w</sub> − S·φ for one analyte; the diamond marks where it elutes in this gradient. Steeper lines (large S: peptides, "
               "proteins) go from retained to unretained within a few per cent organic solvent; lines that cross can swap elution order when the gradient changes. "
               "Model note: log k<sub>w</sub> and S are estimated, not measured.", unsafe_allow_html=True)


def _width_story(ctx) -> str:
    """Exactly three sentences, computed from the engine's variance budget and compression factors."""
    sim = ctx.sim
    idx = [i for i in range(len(ctx.analytes)) if sim.eluted[i] and _fin(sim.t_R[i]) and not _is_void(ctx.analytes[i])]
    if not idx:
        idx = [i for i in range(len(ctx.analytes)) if sim.eluted[i] and _fin(sim.t_R[i])]
    if not idx:
        return "No analyte elutes within the run, so there is no peak width to interpret. Extend the run or raise the final %B. The width charts appear once a peak elutes."
    parts = {"col": sim.sigma_col[idx] ** 2, "inj": sim.sigma_inj[idx] ** 2, "ec": np.full(len(idx), float(sim.sigma_ec) ** 2),
             "det": np.full(len(idx), float(sim.sigma_det) ** 2), "tail": sim.tau_tail[idx] ** 2}
    tot = np.maximum(sum(parts.values()), 1e-30)
    share = {k: float(np.mean(v / tot)) * 100.0 for k, v in parts.items()}
    ranked = sorted(share, key=share.get, reverse=True)
    top, second = ranked[0], ranked[1]
    sig_med = float(np.median(sim.sigma_t[idx])) * 60.0
    s1 = (f"For the median peak (σ ≈ {sig_med:.1f} s, 4σ ≈ {4 * sig_med:.1f} s; peak capacity ≈ {sim.peak_capacity:.0f}) the largest share of the variance, "
          f"{share[top]:.0f} %, comes from {_VAR_LABELS[top]}, followed by {_VAR_LABELS[second]} ({share[second]:.0f} %).")
    rows = [r for r in viz.compression_table(sim) if r["index"] in idx]
    g = float(np.nanmedian([r["G"] for r in rows])) if rows else float("nan")
    if _fin(g) and g < 0.97:
        s2 = (f"The gradient narrows the column contribution by about {100 * (1 - g):.0f} % compared with an isocratic run at the same k (median compression factor "
              f"G = {g:.2f}), and the effect grows with S and gradient steepness (strongest for proteins).")
    else:
        s2 = (f"Gradient band compression is small here (median G = {_f(g, 2)}), as expected for a shallow gradient or small S; the effect grows with S and gradient steepness.")
    lever = {
        "col": "Because the column dominates, only more efficiency narrows peaks: smaller or core-shell particles, a longer column, or (for large solutes) a higher temperature, each at the cost of pressure or time.",
        "inj": "Because injection dominates, inject a smaller volume or dissolve the sample in a weaker solvent than the starting mobile phase (sidebar ▸ Injection, dwell volume, detector).",
        "ec": "Because extra-column volume dominates, shorter and narrower tubing, a smaller flow cell or the UHPLC instrument preset will help more than any change to the column.",
        "det": "Because the detector time constant dominates, a faster detector response setting would sharpen the trace without changing the separation.",
        "tail": "Because tailing dominates, look at what causes it (secondary interactions, overload, additive) rather than at plate count.",
    }[top]
    return f"{s1} {s2} {lever}"


def _width_expander(ctx) -> None:
    sim = ctx.sim
    key = sim_key(sim)
    # stacked, not side by side: both figures carry a long caption that is clipped in a half-width column
    st.plotly_chart(_cached_fig("budget", key, "", sim), key="chrom_fig_budget", config={"displaylogo": False}, width="stretch")
    st.plotly_chart(_cached_fig("compression", key, "", sim), key="chrom_fig_comp", config={"displaylogo": False}, width="stretch")
    st.markdown(callout("tip", "Reading the two charts", _esc(_width_story(ctx))), unsafe_allow_html=True)
    st.caption("Model note: absolute widths depend on the assumed plate-height constants (teaching values) and are probably optimistic, especially for proteins.")


def _pressure_expander(ctx) -> None:
    sim = ctx.sim
    lim = _pressure_limit(ctx)
    st.plotly_chart(_cached_fig("pressure", sim_key(sim), f"{lim:g}", sim), key="chrom_fig_pressure", config={"displaylogo": False}, width="stretch")
    _, p = sim.pressure_trace(n=200)
    pmax = float(np.max(p))
    st.caption(f"Peak column pressure {pmax:.0f} bar = {100 * pmax / lim:.0f} % of the {lim:g} bar limit (the lower of the column and instrument ratings). "
               "Model estimate (about ±30 %): it covers the column only, not frits, tubing or injector.")


def _resolution_expander(ctx) -> None:
    sim = ctx.sim
    try:
        res = _cached_resolution(sim_key(sim), sim)
    except ValueError as exc:
        st.info(f"Resolution advice needs a method with at least two eluting peaks ({_esc(exc)}). Change the gradient or run time in the sidebar.")
        return
    crit = res.get("critical_pair")
    if crit is None:
        st.info("Fewer than two peaks elute, so there is no resolution to improve. " + " ".join(res.get("actions", [])))
        return
    rs = float(crit["rs"])
    colour, _, word = _rs_class(rs)
    kind = "ok" if rs >= 1.5 else ("warn" if rs >= 1.0 else "error")
    st.markdown(callout(kind, f"Critical pair: {crit['name_i']} / {crit['name_j']}: Rs = {rs:.2f} ({word})",
                        f"{res['n_resolved']} of {res['n_pairs']} adjacent pairs reach Rs ≥ 1.5; limiting factor in the model: <b>{_esc(res['limiting_factor'])}</b>."),
                unsafe_allow_html=True)
    rows = "".join(
        f"<tr><td>{_esc(r['name_i'])} → {_esc(r['name_j'])}</td><td>{r['tR_i']:.2f} → {r['tR_j']:.2f}</td><td>{r['delta_pct_b']:.2f}</td>"
        f"<td>{pill('%.2f' % r['rs'], _rs_class(r['rs'])[0])}</td></tr>" for r in sorted(res["pairs"], key=lambda r: r["rs"]))
    st.markdown('<table class="simple"><tr><th>Adjacent pair</th><th>tR (min)</th><th>Δ %B at elution</th><th>Rs</th></tr>' + rows + "</table>", unsafe_allow_html=True)
    if res["actions"]:
        st.markdown(section_title("What to change"), unsafe_allow_html=True)
        st.markdown('<ul style="margin:0 0 8px 18px">' + "".join(f"<li>{_esc(a)}</li>" for a in res["actions"]) + "</ul>", unsafe_allow_html=True)
    wi = res.get("what_if") or []
    if wi:
        df = pd.DataFrame([{"Change tried in the model": w["action"], "Min Rs": w["min_rs"], "Critical-pair Rs": w["critical_pair_rs"],
                            "Run time (min)": w["run_time_min"], "Order swaps": "yes" if w["order_swapped"] else "no"} for w in wi])
        st.dataframe(df.style.format({"Min Rs": "{:.2f}", "Critical-pair Rs": "{:.2f}", "Run time (min)": "{:.0f}"}, na_rep="–"),
                     hide_index=True, width="stretch")
    st.caption("Model note: these are engine re-simulations of the same analytes (heuristic advice, not a guarantee). Temperature, pH or organic modifier change "
               "the analytes' LSS parameters and are explored in the Method development tab.")


# --------------------------------------------------------------------------- #
def render(ctx) -> None:
    _alert_strip(ctx)
    st.markdown(section_title("Detector trace"), unsafe_allow_html=True)
    st.markdown(
        '<div class="caption-note"><b>What to notice:</b> each peak is one analyte. The grey dotted line marks t₀ (an unretained solute) and the amber dash-dot line '
        'the dwell time t<sub>D</sub>; the amber curves are the programmed %B and the composition leaving the column (delayed by t<sub>D</sub> + t₀). '
        'Hover a marker for t<sub>R</sub>, %B at elution, k and Rs.</div>', unsafe_allow_html=True)
    _main_figure(ctx)
    _peak_table(ctx)
    _why_block(ctx)
    st.markdown(section_title("Going deeper"), unsafe_allow_html=True)
    with st.expander("Gradient program and what the column sees"):
        _gradient_expander(ctx)
    with st.expander("Retention vs %B (LSS lines)"):
        _lss_expander(ctx)
    with st.expander("Why are my peaks this wide?"):
        _width_expander(ctx)
    with st.expander("Pressure"):
        _pressure_expander(ctx)
    with st.expander("Resolution & what to change"):
        _resolution_expander(ctx)
