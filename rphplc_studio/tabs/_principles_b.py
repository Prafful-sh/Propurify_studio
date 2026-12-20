"""How RP-HPLC works, sections 5-8: additives & ion pairing, pH & ionisation, organic / temperature / phase,
sample solvent & injection.

Each section is a small what-if experiment on the CURRENT sample and method (``ctx``): the same compounds are
re-simulated with ONE variable changed (additive, eluent pH, organic modifier, temperature, bonded phase,
injection volume / sample solvent) and the outcome is shown as a table, an overlay and a short reading.
Nothing here mutates ``ctx``; what-ifs use ``Method.replace`` / ``dataclasses.replace`` and the library builders.

Public entry points (called by ``tabs/principles.py``): :func:`additives`, :func:`ph_ionisation`,
:func:`solvent_temperature_phase`, :func:`sample_solvent`.

Honesty: every number is teaching-grade model output.  Where the model deliberately does NOT capture a real effect
(organic-solvent selectivity, phenyl pi-pi selectivity, compound-specific temperature selectivity, peak tailing,
the true strong-solvent effect) the section says so.  Pure helpers (:func:`net_charge`, :func:`group_counts`,
:func:`iso_eluotropic_gradient`) are importable for tests.
"""
from __future__ import annotations

import dataclasses
import hashlib
import html
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from rplc import compounds as cmp
from rplc import engine, peptides, phases, physics, smallmol, theme, viz
from ui import callout, fmt_k, kpi_grid, section_title

_COL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]          # Okabe-Ito, colour-blind safe
_DASH = ["solid", "dash", "dot", "dashdot", "longdash"]
_PLOT_CFG = {"displaylogo": False}
_ION_PAIR = ["TFA_0.1", "TFA_0.05", "DFA_0.1", "FA_0.1", "HFBA_0.1"]
_ADD_SHORT = {
    "TFA_0.1": "0.1 % TFA", "TFA_0.05": "0.05 % TFA", "FA_0.1": "0.1 % FA", "DFA_0.1": "0.1 % DFA",
    "HFBA_0.1": "0.1 % HFBA", "H3PO4_20mM": "20 mM H3PO4", "NH4FA_10mM_pH3.5": "NH4 formate pH 3.5",
    "NH4OAc_10mM_pH6.8": "NH4 acetate pH 6.8", "NH4HCO3_10mM_pH10": "NH4 bicarbonate pH 10",
}
_PH_DEMO = ["FA_0.1", "NH4OAc_10mM_pH6.8", "NH4HCO3_10mM_pH10"]


# --------------------------------------------------------------------------------------------------------------
# small shared helpers
# --------------------------------------------------------------------------------------------------------------
def _esc(x) -> str:
    return html.escape(str(x))


def _md(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def _short_add(k: str) -> str:
    return _ADD_SHORT.get(k) or phases.ADDITIVES.get(k, {}).get("label", k)


def _add_ph_label(k: str) -> str:
    """Short additive name with its pH (not repeated when the name already carries it)."""
    n = _short_add(k)
    return n if "pH" in n else f"{n} (pH {phases.ADDITIVES[k]['ph']:g})"


def _rgba(hex_color: str, a: float) -> str:
    h = (hex_color or "").lstrip("#")
    if len(h) != 6:
        return f"rgba(90,90,90,{a})"
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{a})"


def _md5(*parts) -> str:
    h = hashlib.md5()
    for p in parts:
        h.update(repr(p).encode("utf-8", "replace"))
    return h.hexdigest()


def _comp_sig(compounds) -> str:
    return _md5([(c.name, c.kind, round(float(c.mw), 4), round(float(c.amount_nmol), 9), float(c.tailing_s),
                  sorted((str(k), repr(v)) for k, v in c.meta.items())) for c in compounds])


def _is_void(c) -> bool:
    return bool(c.meta.get("void_marker"))


def _is_ionisable(c) -> bool:
    return c.kind == "small" and not _is_void(c) and (c.meta.get("pKa_acid") is not None or c.meta.get("pKa_base") is not None)


def _col_ph_range(ctx) -> Tuple[float, float]:
    spec = phases.COLUMNS.get(ctx.column_key, {})
    lig = phases.LIGANDS.get(ctx.method.column.ligand, {})
    return float(spec.get("ph_min", lig.get("ph_min", 2.0))), float(spec.get("ph_max", lig.get("ph_max", 8.0)))


def _col_tmax(ctx) -> float:
    spec = phases.COLUMNS.get(ctx.column_key, {})
    lig = phases.LIGANDS.get(ctx.method.column.ligand, {})
    return float(spec.get("max_temp_C", lig.get("max_temp_C", 60.0)))


def _ph_warning(ctx, keys: Sequence[str]) -> Optional[str]:
    """Plain-language column pH-stability warning for the given additive keys (None if all are inside the window)."""
    lo, hi = _col_ph_range(ctx)
    bad = [(k, phases.ADDITIVES[k]["ph"]) for k in keys if k in phases.ADDITIVES and not (lo - 1e-9 <= phases.ADDITIVES[k]["ph"] <= hi + 1e-9)]
    if not bad:
        return None
    txt = "; ".join(_esc(_add_ph_label(k)) for k, _ in bad)
    over = any(p > hi for _, p in bad)
    why = ("silica dissolves above about pH 8 and the packed bed can collapse, so a pH-stable (hybrid-silica or polymeric) column is needed"
           if over else "acid hydrolysis strips the bonded phase")
    return (f"{txt} lies outside the generic pH window {lo:g}-{hi:g} of the selected column: {why}. The simulation shows what a "
            f"pH-stable column would do, not what this column would survive.")


def _grad_pts_text(pts) -> str:
    b = [p[1] for p in pts]
    return f"{min(b):.0f}→{max(b):.0f} %B" if abs(max(b) - min(b)) > 1e-9 else f"isocratic {b[0]:.0f} %B"


def _plot(fig: go.Figure, key: str, title: str = "") -> None:
    if title:
        _md(f'<div class="caption-note" style="font-weight:700;color:var(--ink-h);margin:8px 0 2px">{_esc(title)}</div>')
    st.plotly_chart(fig, key=key, config=_PLOT_CFG, width="stretch")


# --------------------------------------------------------------------------------------------------------------
# generic what-if runner (cached with explicit string keys)
# --------------------------------------------------------------------------------------------------------------
def iso_eluotropic_gradient(method: engine.Method, target_organic: str) -> Tuple[List[Tuple[float, float]], bool]:
    """Gradient breakpoints (time, %B) that give the same ACN-equivalent composition in ``target_organic`` as ``method``
    has in its own organic (phi_equiv = phi / phi_scale).  Returns ``(points, capped)``; ``capped`` is True when a point
    would need more than 100 %B (or less than 0) and was clipped, i.e. the iso-eluotropic program cannot be run."""
    ratio = phases.ORGANICS[target_organic]["phi_scale"] / phases.ORGANICS[method.organic]["phi_scale"]
    pts, capped = [], False
    for t, b in method.gradient.points:
        nb = float(method.pct_from_phi(ratio * float(method.phi_from_pct(b))))
        capped = capped or nb > 100.0 + 1e-9 or nb < -1e-9
        pts.append((float(t), min(max(nb, 0.0), 100.0)))
    return pts, capped


def _make_variant(compounds, cond, method, detect_nm, mode: str, v: str):
    """(method, analytes, label, note) for one variant of one what-if mode."""
    if mode in ("additive", "ph"):
        return method, cmp.build_analytes(compounds, dataclasses.replace(cond, additive=v), detect_nm), _short_add(v), ""
    if mode == "ligand":
        m2 = method.replace(column=dataclasses.replace(method.column, ligand=v))
        return m2, cmp.build_analytes(compounds, dataclasses.replace(cond, ligand=v), detect_nm), v, ""
    builder = cmp.make_builder(compounds, cond, detect_nm)
    if mode == "temp":
        m2 = method.replace(temp_C=float(v))
        return m2, builder(m2), f"{float(v):g} °C", ""
    if mode in ("organic_same", "organic_iso"):
        if mode == "organic_iso":
            pts, capped = iso_eluotropic_gradient(method, v)
        else:
            pts, capped = [(float(t), float(b)) for t, b in method.gradient.points], False
        m2 = method.replace(organic=v, gradient=engine.Gradient(pts))
        return m2, builder(m2), v, (_grad_pts_text(pts) + (" (capped at 100 %B)" if capped else ""))
    raise ValueError(f"unknown mode {mode!r}")


def _window(sims: Sequence[engine.Simulation]) -> Tuple[float, float]:
    """Time window that covers every eluted peak of every simulation with generous margins (min)."""
    xs = [float(s.t_R[i]) for s in sims for i in range(len(s.analytes)) if s.eluted[i] and np.isfinite(s.t_R[i])]
    run = max(float(s.run_time) for s in sims)
    if not xs:
        return 0.0, max(run, 1e-6)
    lo, hi = min(xs), max(xs)
    pad = max(0.6, 0.12 * (hi - lo))
    return max(0.0, lo - 3.0 * pad), min(run, hi + 3.0 * pad)


def _summarise(sim: engine.Simulation, variant: str, label: str, note: str, peaks: bool, win: Tuple[float, float]) -> dict:
    n = int(np.clip((win[1] - win[0]) / 0.006, 1200, 3500))
    t = np.linspace(win[0], win[1], n)
    t, y, pk = sim.chromatogram(t=t, baseline=False, per_peak=True)
    el = np.asarray(sim.eluted, bool)
    crit = sim.critical_pair()
    d = dict(
        variant=variant, label=label, note=note, names=[a.name for a in sim.analytes],
        colors=[a.color or "#444444" for a in sim.analytes], void=[bool(a.meta.get("void_marker")) for a in sim.analytes],
        t_R=np.asarray(sim.t_R, float), eluted=el, pct_b_e=np.where(el, np.asarray(sim.pct_b_e, float), np.nan),
        sigma_s=np.asarray(sim.sigma_t, float) * 60.0, min_rs=float(sim.min_rs),
        crit=None if crit is None else (int(crit[0]), int(crit[1])), peak_capacity=float(sim.peak_capacity),
        pmax=float(np.max(sim.pressure_trace(n=160)[1])), order=[int(i) for i in sim.order],
        t=np.asarray(t, float), y=np.asarray(y, float), run_time=float(sim.run_time),
    )
    if peaks:
        d["peaks"] = np.asarray(pk, dtype=np.float32)
    return d


@st.cache_data(show_spinner=False, max_entries=96)
def _runs_cached(key: str, _compounds, _cond, _method, detect_nm: float, mode: str, variants: tuple, peaks: bool) -> list:
    built = [_make_variant(_compounds, _cond, _method, detect_nm, mode, v) for v in variants]
    sims = [engine.simulate(m2, an2) for m2, an2, _, _ in built]
    win = _window(sims)
    return [_summarise(sim, v, label, note, peaks, win) for sim, v, (_, _, label, note) in zip(sims, variants, built)]


def _runs(compounds, cond, method, detect_nm, mode: str, variants: Sequence[str], peaks: bool = False) -> List[dict]:
    variants = tuple(variants)
    key = _md5(_comp_sig(compounds), repr(cond), repr(method), float(detect_nm), mode, variants, peaks)
    return _runs_cached(key, compounds, cond, method, float(detect_nm), mode, variants, bool(peaks))


def _autoscale(compounds, cond, method, detect_nm, target_mAU: float = 400.0) -> None:
    """Scale amounts in place so the tallest non-void peak is ~target (mirrors ui.build; for built-in demo compounds)."""
    sim = engine.simulate(method, cmp.build_analytes(compounds, cond, detect_nm))
    real = [i for i, c in enumerate(compounds) if not _is_void(c)]
    h = float(np.max(sim.height_mAU[real])) if real else 0.0
    if np.isfinite(h) and h > 0:
        for c in compounds:
            c.amount_nmol = float(c.amount_nmol) * target_mAU / h


# --------------------------------------------------------------------------------------------------------------
# shared figures / tables
# --------------------------------------------------------------------------------------------------------------
def _auto_xrange(runs: Sequence[dict]) -> Optional[List[float]]:
    xs = [r["t_R"][i] for r in runs for i in range(len(r["names"])) if r["eluted"][i] and np.isfinite(r["t_R"][i])]
    if not xs:
        return None
    lo, hi = float(min(xs)), float(max(xs))
    pad = max(0.6, 0.12 * (hi - lo))
    return [max(0.0, lo - 1.5 * pad), hi + pad]


def _overlay_fig(runs: Sequence[dict], height: int = 380) -> go.Figure:
    """Overlay of chromatograms; one colour AND one dash style per variant; apex markers carry hover text."""
    fig = go.Figure()
    for j, r in enumerate(runs):
        col, dash = _COL[j % len(_COL)], _DASH[j % len(_DASH)]
        fig.add_trace(go.Scatter(x=r["t"], y=r["y"], mode="lines", name=_esc(r["label"]), hoverinfo="skip",
                                 line=dict(color=col, width=2.0, dash=dash)))
        idx = [i for i in range(len(r["names"])) if r["eluted"][i] and np.isfinite(r["t_R"][i])]
        if idx:
            fig.add_trace(go.Scatter(
                x=r["t_R"][idx], y=np.interp(r["t_R"][idx], r["t"], r["y"]), mode="markers", showlegend=False,
                marker=dict(color=col, size=6), text=[_esc(r["names"][i]) for i in idx], customdata=r["pct_b_e"][idx],
                hovertemplate="<b>%{text}</b><br>" + _esc(r["label"]) + "<br>tR %{x:.2f} min<br>%B at elution %{customdata:.1f}<extra></extra>"))
    fig.update_layout(**theme.plotly_layout("", height))
    rng = _auto_xrange(runs)
    fig.update_xaxes(title_text="Time (min)", **({"range": rng} if rng else {}))
    fig.update_yaxes(title_text="Signal (mAU)", rangemode="tozero")
    return fig


def _stacked_fig(runs: Sequence[dict], titles: Sequence[str], height_per: int = 230) -> go.Figure:
    """One panel per run, one coloured peak per compound (same colour in every panel), labelled at the apex."""
    n = len(runs)
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.09, subplot_titles=[_esc(t) for t in titles])
    short = viz._unique_short(runs[0]["names"], 14)
    ymax = max(float(np.max(r["y"])) for r in runs) * 1.35 + 1e-9
    label = len(runs[0]["names"]) <= 12
    for p, r in enumerate(runs, 1):
        for rank, i in enumerate([i for i in r["order"] if r["eluted"][i]]):
            col = r["colors"][i]
            fig.add_trace(go.Scatter(
                x=r["t"], y=r["peaks"][i], mode="lines", name=_esc(r["names"][i]), legendgroup=r["names"][i], showlegend=(p == 1 and label),
                fill="tozeroy", fillcolor=_rgba(col, 0.30), line=dict(color=col, width=1.4),
                hovertemplate=f"<b>{_esc(r['names'][i])}</b><br>t = %{{x:.2f}} min<extra></extra>"), row=p, col=1)
            if label:
                ya = float(np.interp(r["t_R"][i], r["t"], r["y"]))
                fig.add_annotation(x=float(r["t_R"][i]), y=ya, text=_esc(short[i]), showarrow=False,
                                   yshift=9 + 11 * (rank % 3), font=dict(size=10, color=col), row=p, col=1)
        fig.update_yaxes(title_text="mAU" if p == 1 else None, range=[0, ymax], row=p, col=1)
        notel = [r["names"][i] for i in range(len(r["names"])) if not r["eluted"][i]]
        if notel:
            fig.add_annotation(xref="paper", yref="paper", x=1.0, y=1.0 - (p - 1) / n - 0.01, xanchor="right", yanchor="top",
                               text=_esc("not eluted: " + ", ".join(viz._short(x, 12) for x in notel[:4])), showarrow=False,
                               font=dict(size=10, color=theme.RED))
    fig.update_layout(**theme.plotly_layout("", height_per * n + 70))
    fig.update_layout(margin=dict(l=60, r=30, t=70, b=50), legend=dict(orientation="h", y=1.0 + 0.045 * 3 / n, yanchor="bottom", x=0.0))
    for ann in fig.layout.annotations[:n]:
        ann.update(x=0.0, xanchor="left", font=dict(size=13, color=theme.INK_HEADING))
    rng = _auto_xrange(runs)
    fig.update_xaxes(showgrid=True, gridcolor="#EEF1F3")
    fig.update_xaxes(title_text="Time (min)", row=n, col=1, **({"range": rng} if rng else {}))
    return fig


def _compare_df(runs: Sequence[dict], base_pct: np.ndarray, base_label: str, shift: bool, rows: Optional[List[int]] = None) -> pd.DataFrame:
    names, void = runs[0]["names"], runs[0]["void"]
    rows = [i for i in range(len(names)) if not void[i]] if rows is None else rows
    data: Dict[str, list] = {"Compound": [names[i] for i in rows]}

    def cell(v):
        return None if not np.isfinite(v) else float(v)

    if not shift:
        data[base_label] = [cell(base_pct[i]) for i in rows]
    for r in runs:
        data[r["label"]] = [cell(r["pct_b_e"][i] - (base_pct[i] if shift else 0.0)) for i in rows]
    return pd.DataFrame(data)


def _show_compare(df: pd.DataFrame, shift: bool, key: str) -> None:
    cfg = {c: st.column_config.NumberColumn(c, format="%+.1f" if shift else "%.1f") for c in df.columns if c != "Compound"}
    st.dataframe(df, hide_index=True, width="stretch", column_config=cfg, key=key)


def _kind_tag(c) -> str:
    if _is_void(c):
        return "void marker"
    a, b = c.meta.get("pKa_acid"), c.meta.get("pKa_base")
    parts = ([f"acid pKa {a:g}"] if a is not None else []) + ([f"base pKa {b:g}"] if b is not None else [])
    return ", ".join(parts) if parts else "neutral"


# ==============================================================================================================
# 1. ADDITIVES & ION PAIRING
# ==============================================================================================================
def additives(ctx) -> None:
    _md(section_title("Additives & ion pairing"))
    if ctx.sample_kind == "small":
        _additives_small(ctx)
    else:
        _additives_bio(ctx)


def _additive_property_df(ctx=None) -> pd.DataFrame:
    kinds = {"ion_pair_acid": "ion-pairing acid", "acid": "acid", "buffer": "buffer (low-mid pH)", "base_buffer": "buffer (high pH)"}
    rows = []
    lo, hi = _col_ph_range(ctx) if ctx is not None else (2.0, 8.0)
    for k, a in phases.ADDITIVES.items():
        rows.append({
            "Additive": a["label"], "Type": kinds.get(a.get("kind"), a.get("kind", "")), "Eluent pH": float(a["ph"]),
            "In column pH window?": "yes" if lo <= a["ph"] <= hi else "NO",
            "UV cut-off (nm)": float(a["uv_cutoff_nm"]), "Ion pairing (ordinal 0-3)": float(a["ion_pair_strength"]),
            "MS suppression (ordinal 0-3)": float(a["ms_suppression"]), "Volatile": "yes" if a["volatile"] else "no"})
    return pd.DataFrame(rows)


def _property_table(ctx, key: str, small: bool = False) -> None:
    df = _additive_property_df(ctx)
    df = df[["Additive", "Type", "Eluent pH", "In column pH window?", "Ion pairing (ordinal 0-3)", "Volatile"]] if small else df.drop(columns=["Type"])
    cfg = {"Eluent pH": st.column_config.NumberColumn(format="%.1f", help="Approximate pH of the aqueous eluent (DFA is the least certain, ±0.3)."),
           "Ion pairing (ordinal 0-3)": st.column_config.NumberColumn(format="%.1f", help="Ordinal teaching score, NOT a measured quantity."),
           "MS suppression (ordinal 0-3)": st.column_config.NumberColumn(format="%.1f", help="Ordinal teaching score, NOT a measured quantity."),
           "UV cut-off (nm)": st.column_config.NumberColumn(format="%.0f", help="Wavelength where the eluent absorbs about 1 AU in a 1 cm cell (approximate).")}
    st.dataframe(df, hide_index=True, width="stretch", column_config={k: v for k, v in cfg.items() if k in df.columns}, key=key)
    st.caption("Ion-pairing and MS-suppression scores are ordinal teaching scores (0 to 3), not measured quantities; pH and UV cut-offs are "
               "approximate catalogue values from rplc.phases (generic, not vendor data).")


def _additives_bio(ctx) -> None:
    _md("**What to notice.** The same compounds and gradient are re-simulated with each additive. Peptides rich in Lys, Arg and His "
        "(and the N-terminus) move most; peptides without basic residues barely move. The additive anion pairs with protonated "
        "basic groups and the more hydrophobic the anion, the more retention rises: **HFBA > TFA > DFA > FA** in this model.")
    _additive_explorer(ctx)
    _md(section_title("Why the anion matters: ion pairing"))
    a, b = st.columns([1, 1])
    with a:
        _md(viz.svg_ion_pairing())
    with b:
        _md("**Reading the picture**\n"
            "- At pH ≈ 2 the carboxylates (Asp, Glu, C-terminus) are largely protonated and neutral; the N-terminus, Lys, Arg and His carry a + charge.\n"
            "- The additive anion pairs with each + group. The pair has no net charge and a fluorinated, non-polar face (CF₃ for TFA, C₃F₇ for HFBA), "
            "so the peptide behaves as more hydrophobic: retention rises and peaks usually sharpen.\n"
            "- With a weak pairing anion (formate) the + groups stay hydrated: basic peptides elute earlier and are more likely to tail on "
            "silanol-rich columns.\n"
            "- Stronger pairing agents are harder to wash out (HFBA) and TFA/HFBA suppress electrospray signal.")
    _md(section_title("Additive properties (catalogue values)"))
    _property_table(ctx, "pb_add_props")
    st.caption("Model note: the retention shifts come from heuristic per-residue ion-pair terms (differences between published TFA/FA and TFA/HFBA "
               "coefficient sets, rescaled; DFA, 0.05 % TFA and the buffers are interpolated or illustrative). The direction of the shifts is the "
               "robust message; their size is uncertain and not benchmarked.")
    st.markdown(callout("info", "Try this", "Sidebar ▸ <b>3 · Mobile phase ▸ Additive</b>: switch 0.1 % TFA to 0.1 % formic acid and watch the "
                        "basic peptides (many K/R/H) move more than the neutral ones. The <b>Basic peptides (ion-pairing demo)</b> starter mix is made for this."),
                unsafe_allow_html=True)


def _basic_metric(ctx, c) -> Tuple[float, str]:
    seq = str(c.meta.get("sequence") or "")
    n = sum(seq.count(a) for a in "KRH")
    if ctx.sample_kind == "protein":
        return 100.0 * n / max(len(seq), 1), "Basic residues K+R+H (% of sequence)"
    return float(n), "Basic residues (K + R + H count)"


@st.fragment
def _additive_explorer(ctx) -> None:
    cur = ctx.cond.additive
    others = [k for k in phases.ADDITIVES if k != cur]
    c1, c2 = st.columns([3, 2])
    sel = c1.multiselect("Additives to compare with the current one", others, default=[k for k in _ION_PAIR if k != cur],
                         format_func=_short_add, key=f"pb_add_sel_{cur}")
    view = c2.radio("Table shows", ["Shift vs current (Δ %B)", "%B at elution"], horizontal=True, key="pb_add_view")
    if not sel:
        st.info("Pick at least one additive above to compare with the current one.")
        return
    shift = view.startswith("Shift")
    base = np.where(ctx.sim.eluted, ctx.sim.pct_b_e, np.nan)
    runs = _runs(ctx.compounds, ctx.cond, ctx.method, ctx.detect_nm, "additive", sel)
    df = _compare_df(runs, base, f"Current ({_short_add(cur)})", shift)
    _show_compare(df, shift, "pb_add_table")
    st.caption("%B at elution = pump %B at which each peak apex leaves the column (blank = not eluted within the run). "
               "Shift = additive minus current additive; positive = retained longer.")
    warn = _ph_warning(ctx, sel)
    if warn:
        st.markdown(callout("warn", "Column pH window", warn), unsafe_allow_html=True)

    ov_default = ([cur] + [k for k in ("TFA_0.1", "FA_0.1", "HFBA_0.1", "DFA_0.1") if k != cur])[:3]
    ov = st.multiselect("Overlay up to three additives", [cur] + others, default=ov_default, max_selections=3,
                        format_func=lambda k: _short_add(k) + (" (current)" if k == cur else ""), key=f"pb_add_ov_{cur}")
    if ov:
        _plot(_overlay_fig(_runs(ctx.compounds, ctx.cond, ctx.method, ctx.detect_nm, "additive", ov), 380), "pb_add_overlay",
              "Same sample, same gradient, different additive")
        st.caption("Each additive has its own colour and dash style; hover the dots for compound, tR and %B at elution. "
                   "Baseline drift is not drawn (it would differ by additive).")
    else:
        st.info("Pick one to three additives to overlay.")
    left, right = st.columns([3, 2])
    with left:
        rows_i = [i for i, c in enumerate(ctx.compounds) if c.meta.get("sequence")]
        if rows_i:
            fig = go.Figure()
            xs, xlab = zip(*[_basic_metric(ctx, ctx.compounds[i]) for i in rows_i])
            for j, r in enumerate(runs):
                dy = [r["pct_b_e"][i] - base[i] for i in rows_i]
                keep = [q for q, v in enumerate(dy) if np.isfinite(v)]
                fig.add_trace(go.Scatter(
                    x=[xs[q] for q in keep], y=[dy[q] for q in keep], mode="markers", name=_esc(r["label"]),
                    marker=dict(color=_COL[j % 5], size=9, symbol=["circle", "square", "diamond", "triangle-up", "x"][j % 5]),
                    text=[_esc(ctx.compounds[rows_i[q]].name) for q in keep],
                    hovertemplate="<b>%{text}</b><br>" + _esc(r["label"]) + "<br>Δ %B = %{y:+.1f}<extra></extra>"))
            fig.add_hline(y=0, line=dict(color="#8C96A0", width=1, dash="dot"))
            fig.update_layout(**theme.plotly_layout("", 360))
            fig.update_xaxes(title_text=xlab[0], **({} if ctx.sample_kind == "protein" else {"dtick": 1}))
            fig.update_yaxes(title_text="Δ %B at elution vs current")
            _plot(fig, "pb_add_scatter", "Who moves? Shift vs number of basic residues")
            st.caption("In the model, the more K/R/H a peptide has, the larger its additive-dependent shift" +
                       (" (the protein model is coarse, so this trend is only rough for proteins)." if ctx.sample_kind == "protein" else "."))
        else:
            st.info("No sequences available to count basic residues.")
    with right:
        st.markdown(callout(
            "tip", "Trade-off: peak shape vs MS signal",
            "<b>TFA</b>: sharp peaks for basic peptides in UV work, but strong electrospray suppression and extra absorbance below ~215 nm. "
            "<b>FA</b>: MS-friendly, but weaker ion pairing, so basic peptides elute earlier and peaks are often broader. "
            "<b>DFA</b> lies in between; <b>HFBA</b> retains hydrophilic basic peptides most but lingers in the system. "
            "<i>The model changes retention only; it does not predict these peak-shape differences.</i>"), unsafe_allow_html=True)
        for k in [k for k in ov if k != cur]:
            if st.button(f"Set sidebar additive to {_short_add(k)}", key=f"pb_add_apply_{k}"):
                st.session_state["_pending"] = {"additive": k}
                st.rerun()


def _additives_small(ctx) -> None:
    _md("**What to notice.** For a small molecule the additive matters mainly because it sets the **eluent pH**, which decides how much of an "
        "acid or base is ionised (ionised forms are far less retained on C18). In the model, protonated bases also get a small ion-pairing "
        "bonus (0.2 log k per ion-pairing score point). Neutral compounds do not care.")
    _additive_small_explorer(ctx)
    _md(section_title("Additive properties (catalogue values)"))
    _property_table(ctx, "pb_add_props_small", small=True)
    st.caption("Model note: small-molecule retention uses the aqueous eluent pH only; apparent pH and pKa shift in acetonitrile/water and are not modelled.")
    st.markdown(callout("info", "Try this", "Load the <b>Acids &amp; bases (pH demo)</b> starter mix, then Sidebar ▸ <b>3 · Mobile phase ▸ Additive</b>: step from 0.1 % formic acid (pH 2.7) "
                        "to ammonium acetate (pH 6.8) and watch the acids move earlier while neutrals stay put."), unsafe_allow_html=True)


@st.fragment
def _additive_small_explorer(ctx) -> None:
    cur = ctx.cond.additive
    ion = [c for c in ctx.compounds if _is_ionisable(c)]
    demo = False
    comps = ion
    if not ion:
        comps = [smallmol.library_compound("Ibuprofen"), smallmol.library_compound("Propranolol")]
        demo = True
        st.markdown(callout(
            "info", "No ionisable compound in your sample",
            "None of your compounds has a pKa in this model, so every additive gives the same retention and every row below would read 0. "
            "To see an acid or a base respond, use the <b>Acids &amp; bases (pH demo)</b> starter mix, or open <b>pH &amp; ionisation</b> above. "
            "Meanwhile, the built-in <b>ibuprofen</b> (acid, pKa 4.4) and <b>propranolol</b> (base, pKa 9.5) are run under your gradient:"),
            unsafe_allow_html=True)
    others = [k for k in phases.ADDITIVES if k != cur]
    default = [k for k in ("TFA_0.1", "FA_0.1", "NH4FA_10mM_pH3.5", "NH4OAc_10mM_pH6.8", "NH4HCO3_10mM_pH10") if k != cur]
    sel = st.multiselect("Additives to compare with the current one", others, default=default, format_func=_add_ph_label,
                         key=f"pb_add_small_sel_{cur}")
    if not sel:
        st.info("Pick at least one additive above.")
        return
    runs = _runs(comps, ctx.cond, ctx.method, ctx.detect_nm, "additive", sel)
    base_sim = engine.simulate(ctx.method, cmp.build_analytes(comps, ctx.cond, ctx.detect_nm))
    base = np.where(base_sim.eluted, base_sim.pct_b_e, np.nan)
    df = _compare_df(runs, base, f"Current ({_short_add(cur)})", shift=False)
    df.insert(1, "Type", [_kind_tag(c) for c in comps])
    cfg = {c: st.column_config.NumberColumn(c, format="%.1f") for c in df.columns if c not in ("Compound", "Type")}
    st.dataframe(df, hide_index=True, width="stretch", column_config=cfg, key="pb_add_small_table")
    moved = [c.name for i, c in enumerate(comps)
             if any(np.isfinite(r["pct_b_e"][i]) and np.isfinite(base[i]) and abs(r["pct_b_e"][i] - base[i]) > 0.05 for r in runs)]
    if moved:
        st.caption("%B at elution under each additive" + (" (built-in demo compounds)" if demo else "") +
                   f". Compounds whose retention responds: {', '.join(moved)}. A compound whose pKa lies far from every eluent pH shown stays put.")
    else:
        st.caption("No compound shifts: every pKa here lies far from the pH of the chosen additives (acids need pH near or above pKa, bases near or below).")
    warn = _ph_warning(ctx, sel)
    if warn:
        st.markdown(callout("warn", "Column pH window", warn), unsafe_allow_html=True)


# ==============================================================================================================
# 2. pH & IONISATION
# ==============================================================================================================
_GROUP_NAME = {"Nterm": "N-terminus (NH₃⁺)", "Cterm": "C-terminus (COOH)", "K": "Lys (K)", "R": "Arg (R)", "H": "His (H)",
               "D": "Asp (D)", "E": "Glu (E)", "C": "Cys, free (C)", "Y": "Tyr (Y)"}
_POS, _NEG = ("Nterm", "K", "R", "H"), ("Cterm", "D", "E", "C", "Y")
_PKA = dict(getattr(peptides, "_PKA", {"Cterm": 3.2, "D": 3.9, "E": 4.1, "H": 6.0, "Nterm": 8.0, "C": 8.3, "Y": 10.1, "K": 10.5, "R": 12.5}))


def group_counts(c) -> Optional[Dict[str, int]]:
    """Ionisable-group counts of a peptide/protein Compound (None without a sequence).  Free Cys = Cys - 2 x disulfides;
    each chain contributes one N- and one C-terminus (minus an acetylated N-terminus / amidated C-terminus)."""
    seq = str(c.meta.get("sequence") or "")
    if not seq:
        return None
    chains = max(1, len(c.meta.get("chain_lengths") or [1]))
    d = {a: seq.count(a) for a in "KRHDEY"}
    d["C"] = max(0, seq.count("C") - 2 * int(c.meta.get("n_disulfide") or 0))
    d["Nterm"] = max(0, chains - (1 if c.meta.get("nterm_acetyl") else 0))
    d["Cterm"] = max(0, chains - (1 if c.meta.get("cterm_amide") else 0))
    return d


def net_charge(counts: Dict[str, float], pH) -> np.ndarray:
    """Net charge vs pH by a Henderson-Hasselbalch sum over independent groups with the model pKa values of
    ``rplc.peptides`` (C-term 3.2, Asp 3.9, Glu 4.1, His 6.0, N-term 8.0, Cys 8.3, Tyr 10.1, Lys 10.5, Arg 12.5)."""
    pH = np.asarray(pH, dtype=float)
    z = np.zeros_like(pH)
    for g in _POS:
        z = z + counts.get(g, 0) / (1.0 + 10.0 ** (pH - _PKA[g]))
    for g in _NEG:
        z = z - counts.get(g, 0) / (1.0 + 10.0 ** (_PKA[g] - pH))
    return z


def isoelectric_pH(counts: Dict[str, float]) -> float:
    grid = np.linspace(0.0, 14.0, 1401)
    z = net_charge(counts, grid)
    j = int(np.argmax(z <= 0.0))
    if z[0] <= 0.0:
        return 0.0
    if z[j] > 0.0:
        return 14.0
    return float(np.interp(0.0, [z[j], z[j - 1]], [grid[j], grid[j - 1]]))


def ph_ionisation(ctx) -> None:
    _md(section_title("pH & ionisation"))
    if ctx.sample_kind == "small":
        _md("**What to notice.** The ionised form of an acid or base is far less retained on C18 than its neutral form, so retention changes "
            "most within about ±1 pH unit of the pKa and is flat more than ~2 units away. Choose a pH at least ~2 units from the pKa for a robust method.")
        _ph_small_explorer(ctx)
    else:
        _md("**What to notice.** Peptides and proteins have many ionisable groups, so their net charge swings with pH. At pH ≈ 2 every carboxylate is "
            "largely neutral and every basic site is protonated: the simplest, best-behaved picture and the reason TFA/formic acid methods dominate. "
            "Raise the pH and acidic groups ionise first (model pKa 3-4), His neutralises near 6, the N-terminus near 8 and Lys above ~10, so selectivity changes strongly.")
        _ph_bio_explorer(ctx)
    _ph_three_explorer(ctx)


@st.cache_data(show_spinner=False, max_entries=64)
def _scan_cached(key: str, _c, _cond, pct: float) -> dict:
    """ph_scan on the CURRENT column / organic / temperature (reference scan + condition_modifiers)."""
    scan = smallmol.ph_scan(_c, _cond, pct_b=pct)
    d_logkw, s_scale = phases.condition_modifiers(_cond, "small")
    phi = pct / 100.0
    logk = (scan["log_kw"] + d_logkw) - scan["S"] * s_scale * phi
    i = int(np.argmax(scan["frac_neutral"]))
    scan["logk_neutral"] = float(scan["logk_neutral"] + d_logkw - scan["S"][i] * (s_scale - 1.0) * phi)
    scan["logk"], scan["k"] = logk, 10.0 ** logk
    scan["note"] = "Model scan on your column, organic and temperature at a fixed % organic; aqueous pH. Apparent-pKa shifts in organic are not modelled."
    return scan


def _ph_point(c, cond, pH: float, pct: float) -> dict:
    s = smallmol.ph_scan(c, cond, [pH], pct_b=pct)
    d_logkw, s_scale = phases.condition_modifiers(cond, "small")
    logk = (float(s["log_kw"][0]) + d_logkw) - float(s["S"][0]) * s_scale * pct / 100.0
    return dict(neutral=float(s["frac_neutral"][0]), anion=float(s["frac_anion"][0]), cation=float(s["frac_cation"][0]),
                zwit=float(s["frac_zwitterion"][0]), ionised=float(s["frac_ionised"][0]), logD=float(s["logD"][0]), k=10.0 ** logk)


@st.fragment
def _ph_small_explorer(ctx) -> None:
    cond = ctx.cond
    cur_ph = float(phases.ADDITIVES[cond.additive]["ph"])
    sample = [c for c in ctx.compounds if c.kind == "small" and not _is_void(c)]
    opts: Dict[str, object] = {f"{c.name} (sample)": c for c in sample if _is_ionisable(c)}
    have = {c.name for c in sample}
    for nm, tag in (("Ibuprofen", "built-in acid"), ("Propranolol", "built-in base")):
        if nm not in have:
            opts[f"{nm} ({tag})"] = smallmol.library_compound(nm)
    opts["Custom compound (logP / pKa)"] = None
    labels = list(opts)
    choice = st.selectbox("Compound", labels, key=f"pb_ph_cmp_{_md5(labels)[:8]}")
    c = opts[choice]
    if c is None:
        f1, f2, f3, f4 = st.columns(4)
        logp = f1.number_input("logP (neutral form)", -3.0, 9.0, 3.0, 0.1, key="pb_ph_cust_logp")
        mw = f2.number_input("MW (Da)", 50.0, 1500.0, 250.0, 1.0, key="pb_ph_cust_mw")
        pa = f3.number_input("Acid pKa (0 = none)", 0.0, 14.0, 4.5, 0.1, key="pb_ph_cust_pka")
        pb = f4.number_input("Base pKa (0 = none)", 0.0, 14.0, 0.0, 0.1, key="pb_ph_cust_pkb")
        c = smallmol.small_molecule_compound("Custom", logP=logp, mw=mw, pKa_acid=pa or None, pKa_base=pb or None)
    eluted_pct = None
    for i, a in enumerate(ctx.analytes):
        if a.name == c.name and ctx.sim.eluted[i] and not _is_void(c):
            eluted_pct = float(ctx.sim.pct_b_e[i])
    s1, s2 = st.columns(2)
    pct = s1.slider("Organic in the eluent for the scan (%)", 0, 100, int(round(eluted_pct)) if eluted_pct is not None else 40, 1,
                    key=f"pb_ph_pct_{choice}", help="Fixed %organic at which log k is plotted. Default = where the compound elutes in your run (if it is in the sample).")
    pH = s2.slider("Eluent pH (marker)", 1.5, 11.0, min(max(cur_ph, 1.5), 11.0), 0.1, key=f"pb_ph_ph_{cond.additive}",
                   help=f"Default = pH {cur_ph:g} of the current additive ({_short_add(cond.additive)}).")
    key = _md5(_comp_sig([c]), repr(cond), float(pct))
    scan = _scan_cached(key, c, cond, float(pct))
    pt = _ph_point(c, cond, float(pH), float(pct))
    parts = [f"{100 * pt[k]:.0f} % {n}" for k, n in (("anion", "anionic"), ("cation", "cationic"), ("zwit", "zwitterionic")) if pt[k] >= 0.005]
    ncol = "green" if pt["neutral"] > 0.9 else ("amber" if pt["neutral"] > 0.1 else "red")
    _md(kpi_grid([
        ("Eluent pH", f"{pH:.1f}", "", "slider marker" if abs(pH - cur_ph) > 0.05 else f"= {_esc(_short_add(cond.additive))}", "indigo"),
        ("Neutral form", f"{100 * pt['neutral']:.0f}", "%", "fully neutral species", ncol),
        ("Ionised", f"{100 * pt['ionised']:.0f}", "%", ", ".join(parts) if parts else "no charged species", "teal"),
        ("logD (effective)", f"{pt['logD']:.2f}", "", f"logP of neutral = {float(c.meta['logP']):.2f}", "slate"),
        ("k at this pH", fmt_k(pt["k"]), "", f"at {pct} % organic, your column/T", "amber"),
    ]))
    left, right = st.columns([2, 1])
    with left:
        fig = viz.fig_ph_scan(scan)
        fig.add_vline(x=float(pH), line=dict(color=theme.TEAL, width=2.2))
        fig.add_annotation(x=float(pH), yref="paper", y=0.99, text="slider", showarrow=False, yanchor="top", xanchor="left", font=dict(size=10, color=theme.TEAL))
        _plot(fig, "pb_ph_scan")
    with right:
        f2 = go.Figure()
        for k, n, col in (("frac_neutral", "neutral", "#009E73"), ("frac_anion", "anion", "#D55E00"), ("frac_cation", "cation", "#0072B2"), ("frac_zwitterion", "zwitterion", "#CC79A7")):
            v = np.asarray(scan[k], float)
            if np.max(v) > 0.005:
                f2.add_trace(go.Scatter(x=scan["pH"], y=100 * v, mode="lines", name=n, line=dict(color=col, width=2.4)))
        f2.add_vline(x=float(pH), line=dict(color=theme.TEAL, width=2.2))
        f2.update_layout(**theme.plotly_layout("", 430))
        f2.update_xaxes(title_text="Aqueous eluent pH")
        f2.update_yaxes(title_text="% of the compound", range=[0, 103])
        _plot(f2, "pb_ph_species", "Species present vs pH")
    for w in (smallmol.model_warnings(c, cond) or [])[:1]:
        st.markdown(callout("warn", "Model limit for this compound", _esc(w["text"])), unsafe_allow_html=True)
    st.markdown(callout(
        "tip", "Rule of thumb, and its caveat",
        "Retention of an acid or base changes most within <b>±1 pH unit of its pKa</b> (that is where ionisation changes); more than ~2 units away it is flat. "
        "Work <b>≥ 2 units from the pKa</b>, or use a real buffer near its pKa, so small pH errors do not move peaks. "
        "<b>Caveat:</b> apparent pKa values shift in acetonitrile/water (carboxylic and phenolic acids typically move up, of the order of 1 unit at ~50 % ACN; "
        "protonated amines move much less). The model uses the aqueous pKa, so the real transition in your eluent can sit a little away from the one drawn here."),
        unsafe_allow_html=True)
    st.caption("Model note: logD uses two ionisation steps and a tuned 'ion drop' (anions 2.5, cations 2.0 log units, plus a small ion-pairing bonus for cations); "
               "values were tuned for plausibility, not fitted to data.")
    st.markdown(callout("info", "Try this", "Load the <b>Acids &amp; bases (pH demo)</b> starter mix, then Sidebar ▸ <b>3 · Mobile phase ▸ Additive</b>: pick the pH 6.8 ammonium acetate and watch the acids "
                        "(e.g. ibuprofen) move toward t₀ while propranolol (base) barely changes; at pH 10 the base is mostly neutral and retained much longer (needs a pH-stable column)."),
                unsafe_allow_html=True)


@st.fragment
def _ph_bio_explorer(ctx) -> None:
    cond = ctx.cond
    cur_ph = float(phases.ADDITIVES[cond.additive]["ph"])
    cand = [c for c in ctx.compounds if group_counts(c)]
    if not cand:
        st.info("No sequence information is available for these compounds, so the net-charge curve cannot be drawn.")
        return
    names = [c.name for c in cand]
    pick = st.selectbox("Compound", names, key=f"pb_ph_bio_{_md5(names)[:8]}")
    c = cand[names.index(pick)]
    counts = group_counts(c)
    pHs = np.linspace(0.0, 14.0, 281)
    z = net_charge(counts, pHs)
    pi = isoelectric_pH(counts)
    z_cur, z7 = float(net_charge(counts, cur_ph)), float(net_charge(counts, 7.0))
    lo, hi = _col_ph_range(ctx)
    fig = go.Figure()
    fig.add_vrect(x0=lo, x1=hi, fillcolor=theme.TEAL_TINT, line_width=0, layer="below")
    fig.add_annotation(xref="x", yref="paper", x=(lo + hi) / 2, y=0.02, yanchor="bottom", showarrow=False, font=dict(size=10, color=theme.TEAL),
                       text=f"pH window of this column (generic, {lo:g}-{hi:g})")
    fig.add_trace(go.Scatter(x=pHs, y=z, mode="lines", name="net charge", line=dict(color="#0072B2", width=2.8),
                             hovertemplate="pH %{x:.1f}<br>net charge %{y:+.1f}<extra></extra>"))
    fig.add_hline(y=0, line=dict(color="#8C96A0", width=1, dash="dot"))
    fig.add_vline(x=cur_ph, line=dict(color=theme.AMBER, width=1.8, dash="dash"))
    fig.add_annotation(x=cur_ph, yref="paper", y=0.92, text=f"eluent pH {cur_ph:g}", showarrow=False, xanchor="left", font=dict(size=10, color=theme.AMBER),
                       bgcolor="rgba(255,255,255,0.8)")
    fig.add_trace(go.Scatter(x=[pi], y=[0], mode="markers+text", text=[f"pI ≈ {pi:.1f}"], textposition="top right", name="isoelectric point",
                             marker=dict(symbol="diamond-open", size=11, color="#D55E00", line=dict(width=2)), showlegend=False))
    fig.update_layout(**theme.plotly_layout("", 400, legend=False))
    fig.update_xaxes(title_text="pH", range=[0, 14])
    fig.update_yaxes(title_text="Net charge (elementary charges)")
    left, right = st.columns([3, 2])
    with left:
        _plot(fig, "pb_ph_charge", f"Net charge vs pH: {c.name}")
    with right:
        rows = []
        for g in _POS + _NEG:
            n = counts.get(g, 0)
            if n:
                sgn = 1.0 if g in _POS else -1.0
                f_at = lambda p: 1.0 / (1.0 + 10.0 ** ((p - _PKA[g]) * sgn))        # noqa: E731 - protonated (pos) / deprotonated (neg) fraction
                rows.append({"Group": _GROUP_NAME[g], "Count": n, "Model pKa": _PKA[g],
                             f"At pH {cur_ph:g}": sgn * n * f_at(cur_ph), "At pH 7": sgn * n * f_at(7.0)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", key="pb_ph_groups", column_config={
            "Model pKa": st.column_config.NumberColumn(format="%.1f"), f"At pH {cur_ph:g}": st.column_config.NumberColumn(format="%+.2f"),
            "At pH 7": st.column_config.NumberColumn(format="%+.2f")})
        st.caption(f"Charge contributed by each group; net charge **{z_cur:+.1f}** at pH {cur_ph:g} and **{z7:+.1f}** at pH 7 (model pKa values of rplc.peptides).")
    acid_pct = max(1.0 / (1.0 + 10.0 ** (_PKA[g] - cur_ph)) for g in ("Cterm", "D", "E"))
    st.markdown(callout(
        "tip", f"Why pH ≈ 2 is the standard for peptides",
        f"At pH {cur_ph:g} the carboxylates (model pKa {_PKA['Cterm']:g} C-terminus, {_PKA['D']:g} Asp, {_PKA['E']:g} Glu) are at most {100 * acid_pct:.0f} % ionised, so they are "
        "essentially neutral; every basic site is protonated and paired with the additive anion (see <b>Additives &amp; ion pairing</b>); and silanol ionisation on silica "
        "is suppressed, which reduces tailing of the cationic peptide. The price: pH 2 sits at the lower edge of silica-phase stability (hydrolysis of the bonded phase, "
        "faster when hot)."), unsafe_allow_html=True)
    short_g = {"Cterm": "C-terminus", "Nterm": "N-terminus", "D": "Asp", "E": "Glu", "H": "His", "C": "Cys", "Y": "Tyr", "K": "Lys", "R": "Arg"}
    pk = ", ".join(f"{short_g[g]} {_PKA[g]:g}" for g in sorted(_PKA, key=_PKA.get))
    st.caption(f"Model note: Henderson-Hasselbalch sum over independent groups using the pKa values of rplc.peptides ({pk}); real pKa values depend on sequence "
               "context, neighbouring charges and folding, so net charge and pI are approximate. Free Cys = Cys - 2 x disulfides; cofactors are ignored.")
    st.markdown(callout("info", "Try this", "Sidebar ▸ <b>3 · Mobile phase ▸ Additive</b>: compare 0.1 % TFA (pH 2.0) with ammonium acetate (pH 6.8) or ammonium bicarbonate (pH 10), "
                        "then check the three-pH comparison below to see which peptides move."), unsafe_allow_html=True)


@st.fragment
def _ph_three_explorer(ctx) -> None:
    _md(section_title("Three pH values side by side"))
    comps, tag = ctx.compounds, "your sample"
    if ctx.sample_kind == "small":
        ion = [c for c in ctx.compounds if _is_ionisable(c)]
        use_demo = st.radio("Compounds", ["Built-in acids & bases demo mix", "My sample"], index=1 if len(ion) >= 2 else 0, horizontal=True, key="pb_ph3_set") \
            .startswith("Built-in")
        if use_demo:
            comps = [smallmol.library_compound(n) for n in smallmol.MIXES["Acids & bases (pH demo)"]]
            _autoscale(comps, ctx.cond, ctx.method, ctx.detect_nm)
            tag = "built-in mix (uracil = void marker, benzoic acid, ketoprofen, ibuprofen, naphthalene, lidocaine, propranolol, amitriptyline)"
    sel = st.multiselect("Three eluents (pH of the aqueous eluent in brackets)", list(phases.ADDITIVES), default=_PH_DEMO, max_selections=3,
                         format_func=_add_ph_label, key="pb_ph3_sel")
    if not sel:
        st.info("Pick one to three eluents to compare.")
        return
    sel = sorted(sel, key=lambda k: phases.ADDITIVES[k]["ph"])
    runs = _runs(comps, ctx.cond, ctx.method, ctx.detect_nm, "ph", sel, peaks=True)
    lo, hi = _col_ph_range(ctx)
    titles = [_add_ph_label(k) + ("  (OUTSIDE this column's pH window)" if not lo <= phases.ADDITIVES[k]["ph"] <= hi else "") for k in sel]
    _plot(_stacked_fig(runs, titles), "pb_ph3_fig")
    st.caption(f"Same gradient, same compounds ({_esc(tag)}), each compound keeps its colour in every panel. " + (
        "Acids lose retention as the eluent pH rises past their pKa; bases gain retention when the pH rises toward and past theirs; neutrals stay put."
        if comps[0].kind == "small" else
        "Net charge changes with pH (table below): acidic groups ionise above pH 3-4 and amines lose their charge above pH 8-10, so selectivity shifts; "
        "whether a given peptide moves up or down depends on its composition."))
    warn = _ph_warning(ctx, sel)
    if warn:
        st.markdown(callout("warn", "Column pH stability", warn), unsafe_allow_html=True)
    rows = [i for i in range(len(comps)) if not _is_void(comps[i])]
    data: Dict[str, list] = {"Compound": [comps[i].name for i in rows]}
    if comps[0].kind == "small":
        data["Type"] = [_kind_tag(comps[i]) for i in rows]
    for r, k in zip(runs, sel):
        data[f"tR at pH {phases.ADDITIVES[k]['ph']:g} (min)"] = [float(r["t_R"][i]) if r["eluted"][i] else None for i in rows]
    tr = np.array([[r["t_R"][i] if r["eluted"][i] else np.nan for i in rows] for r in runs])
    data["Spread (min)"] = [float(np.nanmax(tr[:, q]) - np.nanmin(tr[:, q])) if np.isfinite(tr[:, q]).sum() > 1 else None for q in range(len(rows))]
    if comps[0].kind != "small":
        for k in sel:
            data[f"Net charge at pH {phases.ADDITIVES[k]['ph']:g}"] = [(float(net_charge(group_counts(comps[i]), phases.ADDITIVES[k]["ph"])) if group_counts(comps[i]) else None) for i in rows]
    df = pd.DataFrame(data)
    cfg = {c: st.column_config.NumberColumn(c, format="%.2f") for c in df.columns if c.startswith("tR") or c == "Spread (min)"}
    cfg.update({c: st.column_config.NumberColumn(c, format="%+.1f") for c in df.columns if c.startswith("Net charge")})
    st.dataframe(df, hide_index=True, width="stretch", column_config=cfg, key="pb_ph3_table")
    st.caption("Model note: only the aqueous eluent pH enters. Buffer concentration, apparent pH in organic, silanol ionisation and tailing of bases at mid pH are not modelled.")


# ==============================================================================================================
# 3. ORGANIC, TEMPERATURE, PHASE
# ==============================================================================================================
def solvent_temperature_phase(ctx) -> None:
    _md(section_title("Organic modifier, temperature and stationary phase"))
    _md("**What to notice.** Three knobs change retention differently. The organic modifier changes solvent *strength* and *viscosity* (pressure); "
        "temperature changes *retention, viscosity and diffusion* together; the bonded phase changes *how much* a solute sticks. "
        "Pick one experiment below; only the selected one is computed.")
    _stp_experiments(ctx)


def _viscosity_fig(temp_C: float, organics: Sequence[str]) -> go.Figure:
    phi = np.linspace(0, 1, 101)
    fig = go.Figure()
    for j, o in enumerate(organics):
        fig.add_trace(go.Scatter(x=100 * phi, y=physics.viscosity_cP(phi, temp_C, o), mode="lines", name=o,
                                 line=dict(color=_COL[j % 5], width=2.4, dash=_DASH[j % 5])))
    fig.update_layout(**theme.plotly_layout("", 330))
    fig.update_xaxes(title_text="Organic (% v/v)")
    fig.update_yaxes(title_text="Viscosity (cP)", rangemode="tozero")
    return fig


def _summary_row(r: dict, label_col: str, label: str, ref_order: List[int]) -> dict:
    el = [i for i in range(len(r["names"])) if r["eluted"][i] and not r["void"][i]]
    crit = r["crit"]
    sig = float(np.mean(r["sigma_s"][el])) if el else float("nan")
    return {label_col: label, "Rs min": r["min_rs"] if np.isfinite(r["min_rs"]) else None,
            "Critical pair": f"{viz._short(r['names'][crit[0]], 14)} / {viz._short(r['names'][crit[1]], 14)}" if crit else "n/a",
            "Mean σ (s)": sig if np.isfinite(sig) else None, "Peak capacity": r["peak_capacity"], "Max ΔP (bar)": r["pmax"],
            "Elution order": "same" if r["order"] == ref_order else "different"}


def _summary_cfg(label_col: str) -> dict:
    return {"Rs min": st.column_config.NumberColumn(format="%.2f"), "Mean σ (s)": st.column_config.NumberColumn(format="%.2f"),
            "Peak capacity": st.column_config.NumberColumn(format="%.0f"), "Max ΔP (bar)": st.column_config.NumberColumn(format="%.0f")}


def _tr_df(runs: Sequence[dict], names_label: str = "Compound") -> pd.DataFrame:
    rows = [i for i in range(len(runs[0]["names"])) if not runs[0]["void"][i]]
    data = {names_label: [runs[0]["names"][i] for i in rows]}
    for r in runs:
        data[f"tR {r['label']} (min)"] = [float(r["t_R"][i]) if r["eluted"][i] else None for i in rows]
    return pd.DataFrame(data)


@st.fragment
def _stp_experiments(ctx) -> None:
    exp = st.radio("Experiment", ["Organic modifier", "Temperature series", "Stationary phase"], horizontal=True, key="pb_stp_exp")
    if exp == "Organic modifier":
        _exp_organic(ctx)
    elif exp == "Temperature series":
        _exp_temperature(ctx)
    else:
        _exp_phase(ctx)


def _exp_organic(ctx) -> None:
    cur = ctx.method.organic
    iso = st.radio("Gradient used", ["Same %B range for all three", "Iso-eluotropic %B range (scaled by solvent strength)"], horizontal=True, key="pb_stp_iso").startswith("Iso")
    mode = "organic_iso" if iso else "organic_same"
    orgs = ["ACN", "MeOH", "IPA"]
    runs = _runs(ctx.compounds, ctx.cond, ctx.method, ctx.detect_nm, mode, orgs)
    _plot(_overlay_fig(runs, 400), "pb_stp_org_fig", "Organic modifier: " + ("iso-eluotropic gradients" if iso else "same %B program"))
    cap = " · ".join(f"{r['label']}: {r['note']}" for r in runs)
    st.caption("Gradient actually run: " + cap + ". " + ("Each organic is scaled by its solvent-strength factor "
               f"({', '.join(f'{o} {phases.ORGANICS[o]['phi_scale']:g}' for o in orgs)}) so that the ACN-equivalent composition is the same." if iso else
               "The pump program is left unchanged, so the weaker solvent (MeOH) elutes later and the stronger one (IPA) earlier."))
    if any("capped" in r["note"] for r in runs):
        st.markdown(callout("warn", "Cannot match exactly", "A weaker solvent needs more than 100 %B at the top of this gradient, so it was capped at 100 %B: that run is "
                            "shallower in ACN-equivalent terms than the others. Shorten the gradient range in the sidebar to see a perfect match."), unsafe_allow_html=True)
    ref_order = runs[0]["order"]
    st.dataframe(pd.DataFrame([_summary_row(r, "Organic", r["label"], ref_order) for r in runs]), hide_index=True, width="stretch",
                 column_config=_summary_cfg("Organic"), key="pb_stp_org_sum")
    t1, t2 = st.columns([1, 1])
    with t1:
        trd = _tr_df(runs)
        st.dataframe(trd, hide_index=True, width="stretch", key="pb_stp_org_tr",
                     column_config={c: st.column_config.NumberColumn(format="%.2f") for c in trd.columns if c != "Compound"})
    with t2:
        _plot(_viscosity_fig(ctx.method.temp_C, orgs), "pb_stp_visc", f"Viscosity of organic/water at {ctx.method.temp_C:g} °C (model)")
    same_order = all(r["order"] == ref_order for r in runs)
    pmax = {r["label"]: r["pmax"] for r in runs}
    bullets = [
        f"**Strength:** the model scales organic by {phases.ORGANICS['MeOH']['phi_scale']:g} for MeOH (weaker: ~25 % more organic for equal retention) and "
        f"{phases.ORGANICS['IPA']['phi_scale']:g} for IPA (stronger). With the same %B program MeOH therefore elutes later and IPA earlier.",
        f"**Pressure:** the viscous solvents cost back-pressure at the same flow: max ΔP {pmax['ACN']:.0f} bar (ACN), {pmax['MeOH']:.0f} (MeOH), {pmax['IPA']:.0f} (IPA) in this run "
        "(column only, ±30 %). Heat or lower flow to compensate.",
        "**Selectivity:** " + ("in the model the elution order is " + ("identical for all three solvents." if same_order else "NOT identical for all three (see the tables): compounds with different S respond differently to the shifted window.")),
    ]
    _md("\n".join("- " + b for b in bullets))
    st.caption("Model note: a solvent enters only through its strength (φ scale) and its viscosity/diffusivity. Real ACN/MeOH/IPA also differ in selectivity (hydrogen bonding, dipole, "
               "π-π interactions) and can reorder peaks; that is NOT predicted here, so use this panel for strength and pressure, not for choosing a solvent for a critical pair.")
    st.markdown(callout("info", "Try this", f"Sidebar ▸ <b>3 · Mobile phase ▸ Organic (B)</b>: switch {_esc(cur)} to MeOH and compare the pressure KPI and the shifted peaks "
                        "(the %B program is kept)."), unsafe_allow_html=True)
    cols = st.columns(3)
    for col, o in zip(cols, orgs):
        if o != cur and col.button(f"Set sidebar organic to {o}", key=f"pb_stp_org_apply_{o}"):
            st.session_state["_pending"] = {"organic": o}
            st.rerun()


def _temp_defaults(cur: float, lim: float) -> List[float]:
    s = {25.0, float(round(cur)), float(lim)}
    s = {min(max(t, 15.0), 90.0) for t in s}
    while len(s) < 4:
        v = sorted(s)
        gaps = [(v[i + 1] - v[i], i) for i in range(len(v) - 1)]
        if not gaps or max(gaps)[0] < 10:
            break
        g, i = max(gaps)
        new = float(5 * round((v[i] + g / 2) / 5))
        if new in s:
            break
        s.add(new)
    return sorted(s)


def _exp_temperature(ctx) -> None:
    kind = ctx.sample_kind
    lim, cur = _col_tmax(ctx), float(ctx.method.temp_C)
    opts = sorted({float(t) for t in range(15, 95, 5)} | {cur})
    default = [t for t in _temp_defaults(cur, lim) if t in opts][:4]
    sel = st.multiselect("Temperatures (°C), up to four", opts, default=default, max_selections=4, format_func=lambda t: f"{t:g} °C" + (" (current)" if t == cur else ""),
                         key=f"pb_stp_T_{kind}_{cur:g}")
    if len(sel) < 2:
        st.info("Pick two to four temperatures to compare.")
        return
    sel = sorted(sel)
    runs = _runs(ctx.compounds, ctx.cond, ctx.method, ctx.detect_nm, "temp", [f"{t:g}" for t in sel])
    _plot(_overlay_fig(runs, 400), "pb_stp_T_fig", "Temperature series, same gradient and flow")
    hot = [t for t in sel if t > lim]
    if hot:
        st.markdown(callout("warn", "Above the column temperature limit", f"{', '.join(f'{t:g} °C' for t in hot)} exceeds the generic {lim:g} °C limit of this column: "
                            "faster loss of bonded phase (especially at low pH). Simulated anyway, but not a recommendation."), unsafe_allow_html=True)
    ref_order = runs[0]["order"]
    rows = [_summary_row(r, "Temperature", r["label"], ref_order) for r in runs]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config=_summary_cfg("Temperature"), key="pb_stp_T_sum")
    st.dataframe(_tr_df(runs), hide_index=True, width="stretch", key="pb_stp_T_tr",
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in _tr_df(runs).columns if c != "Compound"})
    pk = phases.percent_k_change_per_degC(kind, cur)
    order_txt = ("The elution order is the same at every temperature." if all(r["order"] == ref_order for r in runs) else
                 "The elution order changes with temperature (see the 'Elution order' column and the dips in Rs min where two peaks cross).")
    _md("- **Retention falls as T rises**: the model's van't Hoff term gives about " + f"{pk:.1f} % in k per °C near {cur:g} °C for this kind of sample (effective, unbenchmarked value).\n"
        "- **Pressure falls and peaks narrow**: viscosity drops and diffusion rises with T (see Max ΔP and Mean σ). The gain is largest for big solutes (proteins).\n"
        "- **Selectivity can change with T** (real analytes differ in enthalpy): " + order_txt + " ('Elution order' compares each row with the first one.)")
    st.caption("Model note: one effective enthalpy per sample class is used, so any reordering here comes from differences in S (crossing log k lines). Real selectivity changes are "
               "compound-specific (different ΔH, conformation, ionisation) and are not predicted.")
    st.markdown(callout("info", "Try this", "Sidebar ▸ <b>2 · Column &amp; instrument ▸ Temperature (°C)</b>: step through the values above and watch the Max ΔP KPI at the top. "
                        "For proteins, heat is often the most useful single parameter."), unsafe_allow_html=True)
    tgt = st.selectbox("Apply a temperature to the sidebar", [t for t in sel if t != cur], format_func=lambda t: f"{t:g} °C", key="pb_stp_T_pick") if [t for t in sel if t != cur] else None
    if tgt is not None and st.button("Apply to sidebar", key="pb_stp_T_apply"):
        st.session_state["_pending"] = {"temp_C": float(tgt)}
        st.rerun()


def _exp_phase(ctx) -> None:
    kind, cur = ctx.sample_kind, ctx.method.column.ligand
    opts = ["C18", "C8", "C4", "PHENYL", "POLYMER"]
    sel = st.multiselect("Bonded phases to compare (same pore size, same column dimensions)", opts, default=["C18", "C8", "C4", "PHENYL"], max_selections=5,
                         format_func=lambda k: phases.LIGANDS[k]["label"].split(" on ")[0] + (" (current)" if k == cur else ""), key="pb_stp_lig")
    if not sel:
        st.info("Pick at least one phase.")
        return
    runs = _runs(ctx.compounds, ctx.cond, ctx.method, ctx.detect_nm, "ligand", sel)
    base = np.where(ctx.sim.eluted, ctx.sim.pct_b_e, np.nan)
    _plot(_overlay_fig(runs, 400), "pb_stp_lig_fig", "Stationary phase: same gradient, same sample")
    c1, c2 = st.columns([3, 2])
    with c1:
        shift = st.radio("Table shows", ["%B at elution", "Shift vs current phase (Δ %B)"], horizontal=True, key="pb_stp_lig_view").startswith("Shift")
        _show_compare(_compare_df(runs, base, f"Current ({cur})", shift), shift, "pb_stp_lig_table")
    with c2:
        ref_order = runs[0]["order"]
        st.dataframe(pd.DataFrame([_summary_row(r, "Phase", r["label"], ref_order) for r in runs])[["Phase", "Rs min", "Mean σ (s)", "Elution order"]],
                     hide_index=True, width="stretch", key="pb_stp_lig_sum",
                     column_config={"Rs min": st.column_config.NumberColumn(format="%.2f"), "Mean σ (s)": st.column_config.NumberColumn(format="%.2f")})
    props = []
    for k in ["C18", "C8", "C4", "PHENYL", "POLYMER"]:
        L = phases.LIGANDS[k]
        props.append({"Phase": k, "Carbon load (%)": float(L["carbon_load_pct"]) if L.get("carbon_load_pct") is not None else float("nan"), f"k vs C18 ({kind}, model)": float(L["rel_retention"][kind]), "pH range": f"{L['ph_min']:g}-{L['ph_max']:g}",
                      "Max T (°C)": float(L["max_temp_C"]), "π-π selectivity modelled?": "no" if k in ("PHENYL", "POLYMER") else "n/a"})
    st.dataframe(pd.DataFrame(props), hide_index=True, width="stretch", key="pb_stp_lig_props", column_config={
        "Carbon load (%)": st.column_config.NumberColumn(format="%.0f", help="Approximate, typical for the class."),
        f"k vs C18 ({kind}, model)": st.column_config.NumberColumn(format="%.2f", help="Class-average retention relative to C18 used by the model (approximate).")})
    _md("- **Chain length:** a shorter chain retains less (C18 > C8 > C4), so the same gradient elutes everything at lower %B. The same k ratio costs more %B for small molecules "
        "(small S) than for proteins (large S): compare the C4 rows for the three sample types.\n"
        "- **C4 for proteins:** short chains with wide pores often give better recovery and shape for large solutes (see 'Choosing the stationary phase' in the Learn tab); the model only shows the lower retention.\n"
        "- **Phenyl:** adds π-π selectivity for aromatics (stronger with MeOH than ACN). **That is NOT modelled**: here it only appears as a lower hydrophobic retention.")
    st.caption("Model note: ligand factors are class averages (approximate, not benchmarked). Pore size and column dimensions are unchanged, so only the bonded chain differs; "
               "real phases also differ in carbon load, end-capping and silica purity. Any reordering in the table comes only from the shifted elution window (compounds with "
               "different S cross), not from phase-specific selectivity, which the model does not have.")
    st.markdown(callout("info", "Try this", "Sidebar ▸ <b>2 · Column &amp; instrument ▸ Column</b>: choose a C4 wide-pore preset for the protein mix and a C18 for peptides, "
                        "then compare the elution %B with this table."), unsafe_allow_html=True)


# ==============================================================================================================
# 4. SAMPLE SOLVENT & INJECTION
# ==============================================================================================================
def _vol_options(instrument_key: str, cur: float) -> List[float]:
    base = [50, 100, 200, 500, 1000, 2000, 5000] if instrument_key == "SEMIPREP" else [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
    return sorted({float(v) for v in base} | {float(cur)})


@st.cache_data(show_spinner=False, max_entries=64)
def _ss_curve(key: str, _method, _analyte, vols: tuple, pcts: tuple) -> dict:
    out = {}
    for V in vols:
        out[V] = [float(engine.simulate(_method.replace(inj_uL=float(V), sample_phi=p / 100.0), [_analyte]).sigma_t[0] * 60.0) for p in pcts]
    return out


def sample_solvent(ctx) -> None:
    _md(section_title("Sample solvent & injection"))
    _md("**What to notice.** The injected plug carries its own solvent. In a solvent as weak as the starting mobile phase the analyte sticks at the column head "
        "(large k in the plug) and the gradient re-focuses it, so even a large volume gives a narrow peak. In a *stronger* solvent k collapses, the analyte is no longer "
        "held at the head, and early peaks broaden, front or split.")
    _sample_solvent_explorer(ctx)
    _md(section_title("Why a weak solvent focuses the sample"))
    a, b = st.columns([1, 1])
    with a:
        _md(viz.svg_gradient_focusing())
    with b:
        _md("**Practical advice**\n"
            "- **Dissolve in the starting mobile phase (or weaker)** whenever solubility allows; acidify for basic peptides.\n"
            "- **Large volumes in weak solvent are fine for retained analytes**: on-column focusing concentrates them. Early, weakly retained peaks (k ≲ 1) are not focused and stay about as wide as the plug.\n"
            "- **DMSO, DMF, HFIP or neat organic** (for hydrophobic samples) cause fronting or splitting of early peaks: inject a small volume (a conservative start is ~1 % of V₀ "
            "or less), dilute with aqueous eluent as far as solubility permits, or start the gradient at a higher %B.\n"
            "- **Unretained compounds** (void marker) show the plug itself: their width is set by the injection volume.")
        st.markdown(callout("warn", "Model note", "The strong-solvent effect here is an <b>illustrative heuristic</b>, not a measured law: the injection band is "
                            "σ<sub>inj</sub> = (k<sub>e</sub> / k<sub>inj</sub>) × plug σ (plug σ = V<sub>inj</sub>/F/√12), capped at 20× the plug σ. It shows where trouble starts; "
                            "real peaks distort (fronting, splitting) in ways a Gaussian width cannot show."), unsafe_allow_html=True)
    st.markdown(callout("info", "Try this", "Sidebar ▸ <b>4 · Gradient &amp; injection ▸ Injection, dwell volume, detector</b>: set 'Organic in sample solvent (%)' above the start %B "
                        "and watch the early peaks widen in the Chromatogram tab."), unsafe_allow_html=True)


@st.fragment
def _sample_solvent_explorer(ctx) -> None:
    m = ctx.method
    phi0 = float(m.phi_from_pct(m.gradient.b_initial))
    pct0 = 100.0 * phi0
    cur_s = 100.0 * m.sample_phi if m.sample_phi is not None else pct0
    start_s = cur_s if m.sample_phi is not None else min(100.0, pct0 + 40.0)      # open on the 'mistake' unless the sidebar already sets one
    vols = _vol_options(ctx.instrument_key, m.inj_uL)
    sig = f"{m.inj_uL:g}_{cur_s:.0f}_{pct0:.0f}_{ctx.instrument_key}"
    kv, ks = f"pb_ss_vol_{sig}", f"pb_ss_org_{sig}"

    def _preset(v: float, s: float) -> None:
        st.session_state[kv] = min(vols, key=lambda x: abs(x - v))
        st.session_state[ks] = int(round(min(max(s, 0.0), 100.0)))

    b1, b2, b3 = st.columns(3)
    b1.button("Reset to sidebar values", key="pb_ss_p0", on_click=_preset, args=(m.inj_uL, cur_s))
    b2.button("Large volume in weak solvent (10× volume)", key="pb_ss_p1", on_click=_preset, args=(m.inj_uL * 10, pct0))
    b3.button("Strong solvent (start + 40 % organic)", key="pb_ss_p2", on_click=_preset, args=(m.inj_uL, pct0 + 40))
    s1, s2 = st.columns(2)
    V = float(s1.select_slider("Injection volume (µL)", options=vols, value=min(vols, key=lambda x: abs(x - m.inj_uL)), key=kv, format_func=lambda v: f"{v:g}"))
    S = float(s2.slider("Organic in the sample solvent (%)", 0, 100, int(round(start_s)), 1, key=ks,
                        help=f"The starting mobile phase has {pct0:.0f} % organic. The model treats anything at or below the start composition as 'weak'."))
    if st.button("Apply these two values to the sidebar", key="pb_ss_apply"):
        st.session_state["_pending"] = {"inj_uL": V, "sample_org": S}
        st.rerun()
    m2 = m.replace(inj_uL=V, sample_phi=S / 100.0)
    sim2 = engine.simulate(m2, ctx.analytes)
    simw = engine.simulate(m.replace(inj_uL=V, sample_phi=None), ctx.analytes)          # same volume, solvent = start composition
    void = [bool(a.meta.get("void_marker")) for a in ctx.analytes]
    first = [int(i) for i in sim2.order if sim2.eluted[i]][:6]
    if not first:
        st.info("No compound elutes within the run time, so injection effects cannot be shown. Extend the gradient or run time in the sidebar.")
        return
    phi_eff = max(S / 100.0, phi0)
    k_inj = np.array([10.0 ** (a.log_kw - a.S * phi_eff) for a in ctx.analytes])
    factor = sim2.sigma_t / np.maximum(simw.sigma_t, 1e-12)
    ret = [i for i in first if not void[i]]
    stronger = S / 100.0 > phi0 + 1e-9
    v0_mL = m.column.v0_mL
    f0 = ret[0] if ret else first[0]
    fmax = max((factor[i] for i in ret), default=1.0)
    wcol = "red" if fmax > 1.5 else ("amber" if fmax > 1.1 else "green")
    _md(kpi_grid([
        ("Plug volume", f"{100 * V / 1000.0 / v0_mL:.2f}", "% of V₀", f"{V:g} µL = {V / 1000.0 / m.flow_mL_min * 60:.1f} s of flow; V₀ = {v0_mL:.2f} mL", "indigo"),
        ("Sample solvent", f"{S:.0f}", "% organic", f"start composition {pct0:.0f} %: " + ("STRONGER" if stronger else "not stronger"), "amber" if stronger else "green"),
        ("k in the plug (first retained)", fmt_k(float(k_inj[f0])), "", f"{_esc(ctx.analytes[f0].name)}: k at start {fmt_k(float(sim2.k0[f0]))} · at elution {sim2.k_e[f0]:.2f}", "teal"),
        ("Widest peak vs weak solvent", f"×{fmax:.2f}", "", "same volume, solvent = start (first 6 peaks)", wcol),
    ]))
    if not stronger:
        st.markdown(callout("ok", "Focused", f"The sample solvent is not stronger than the start composition ({pct0:.0f} % organic), so every retained analyte starts with a large k in the plug "
                            f"and is focused at the column head. Only unretained peaks reflect the plug volume. (The model does not reward a solvent weaker than the start.)"), unsafe_allow_html=True)
    elif fmax < 1.1:
        st.markdown(callout("ok", "Stronger than the start, but no visible penalty", f"k in the plug stays well above k at elution for these peaks (smallest k_inj = "
                            f"{fmt_k(float(min(k_inj[i] for i in ret))) if ret else 'n/a'}), so they are still focused."), unsafe_allow_html=True)
    else:
        bad = [i for i in ret if factor[i] > 1.1]
        worst = max(bad, key=lambda i: factor[i])
        st.markdown(callout(
            "warn", "Strong-solvent effect", f"{len(bad)} of the first {len(ret)} retained peaks are broadened (worst: <b>{_esc(ctx.analytes[worst].name)}</b>, ×{factor[worst]:.1f}; "
            f"σ<sub>inj</sub> = {sim2.sigma_inj[worst] * 60:.1f} s against σ<sub>col</sub> = {sim2.sigma_col[worst] * 60:.1f} s). Cause: in the sample solvent k<sub>inj</sub> = "
            f"{fmt_k(float(k_inj[worst]))} is {'below' if k_inj[worst] < sim2.k_e[worst] else 'not much above'} its k at elution ({sim2.k_e[worst]:.2f}), "
            "so the analyte is not held at the column head and travels with the plug. "
            "Weaken the solvent, shrink the volume, or start the gradient at a higher %B."), unsafe_allow_html=True)

    sel_t = [sim2.t_R[i] for i in first]
    smax = float(max(sim2.sigma_t[first].max(), ctx.sim.sigma_t[first].max()))
    x0, x1 = max(0.0, min(sel_t) - 6 * smax - 0.2), max(sel_t) + 8 * smax + 0.2
    tg = np.linspace(x0, x1, 1800)
    fig = go.Figure()
    for sim, nm, col, dash in ((ctx.sim, "Sidebar settings", "#7B8794", "dash"), (sim2, "What-if (sliders)", "#0072B2", "solid")):
        fig.add_trace(go.Scatter(x=tg, y=sim.chromatogram(t=tg, baseline=False)[1], mode="lines", name=nm, line=dict(color=col, width=2.2, dash=dash)))
    fig.update_layout(**theme.plotly_layout("", 360))
    fig.update_xaxes(title_text="Time (min)")
    fig.update_yaxes(title_text="Signal (mAU)", rangemode="tozero")
    names = [ctx.analytes[i].name for i in first]
    wf = go.Figure()
    wf.add_trace(go.Bar(x=names, y=sim2.sigma_col[first] * 60, name="σ column", marker_color="#0F4C5C"))
    wf.add_trace(go.Bar(x=names, y=sim2.sigma_inj[first] * 60, name="σ injection", marker_color="#E69F00"))
    wf.add_trace(go.Scatter(x=names, y=sim2.sigma_t[first] * 60, mode="markers", name="σ total (what-if)", marker=dict(color="#111827", size=9, symbol="diamond")))
    wf.add_trace(go.Scatter(x=names, y=simw.sigma_t[first] * 60, mode="markers", name="σ total, weak solvent", marker=dict(color="#7B8794", size=9, symbol="circle-open", line=dict(width=2))))
    wf.update_layout(**theme.plotly_layout("", 360), barmode="group")
    wf.update_yaxes(title_text="σ (s)", rangemode="tozero")
    left, right = st.columns(2)
    with left:
        _plot(fig, "pb_ss_zoom", "First eluting peaks (zoom)")
        st.caption("Grey dashed = your sidebar injection; blue = the what-if. Equal areas: a broader peak is shorter.")
    with right:
        _plot(wf, "pb_ss_budget", "Peak-width budget of the first peaks: injection vs column")
        st.caption("Widths add in quadrature (variances), so σ total is not the sum of the bars. Extra-column and detector terms are in the total only.")

    rows = [{"Compound": ctx.analytes[i].name, "tR (min)": float(sim2.t_R[i]), "k at start": fmt_k(float(sim2.k0[i])), "k in sample solvent": fmt_k(float(k_inj[i])),
             "k at elution": float(sim2.k_e[i]), "σ injection (s)": float(sim2.sigma_inj[i] * 60), "σ column (s)": float(sim2.sigma_col[i] * 60),
             "σ total (s)": float(sim2.sigma_t[i] * 60), "Width vs weak solvent": "plug-wide (unretained)" if void[i] else f"×{factor[i]:.2f}"} for i in first]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", key="pb_ss_table", column_config={
        "tR (min)": st.column_config.NumberColumn(format="%.2f"), "k at elution": st.column_config.NumberColumn(format="%.2f"),
        "σ injection (s)": st.column_config.NumberColumn(format="%.2f"), "σ column (s)": st.column_config.NumberColumn(format="%.2f"),
        "σ total (s)": st.column_config.NumberColumn(format="%.2f")})

    if ret:
        pick = st.selectbox("When does the effect start? Pick a peak", [ctx.analytes[i].name for i in ret], key=f"pb_ss_pick_{sig}")
        a = ctx.analytes[[x.name for x in ctx.analytes].index(pick)]
        pcts = tuple(range(0, 101, 2))
        vols_c = tuple(sorted({max(vols[0], V / 5.0), V, min(vols[-1], V * 5.0)}))
        key = _md5(repr(m), a.name, round(a.log_kw, 6), round(a.S, 6), vols_c, pcts)
        curve = _ss_curve(key, m, a, vols_c, pcts)
        cf = go.Figure()
        for j, v in enumerate(vols_c):
            cf.add_trace(go.Scatter(x=list(pcts), y=curve[v], mode="lines", name=f"{v:g} µL", line=dict(color=_COL[j % 5], width=2.4, dash=_DASH[j % 5])))
        cf.add_vline(x=pct0, line=dict(color="#7B8794", width=1.2, dash="dot"))
        cf.add_annotation(x=pct0, yref="paper", y=1.0, text="start %B", showarrow=False, yanchor="bottom", font=dict(size=10, color="#52606D"))
        cf.add_trace(go.Scatter(x=[S], y=[float(sim2.sigma_t[[x.name for x in ctx.analytes].index(pick)] * 60)], mode="markers", name="your what-if", marker=dict(color="#111827", size=11, symbol="diamond")))
        cf.update_layout(**theme.plotly_layout("", 380))
        cf.update_xaxes(title_text="Organic in the sample solvent (%)")
        cf.update_yaxes(title_text="σ total (s)", rangemode="tozero")
        _plot(cf, "pb_ss_curve", f"{pick}: total σ vs sample-solvent strength")
        st.caption("Flat while the plug is as weak as the start; then σ rises steeply once k in the plug approaches k at elution, up to the model's cap. Larger volumes rise earlier and higher.")
