"""Method development, part A: Scouting & LSS fit, Resolution map, Auto-optimise.

Three section functions ``fn(ctx)`` called by ``tabs/develop.py``:

* :func:`scouting`       two scouting gradients -> per-analyte (log kw, S) -> predict any gradient.
  Mode A simulates the experiment (optionally with retention-time noise) and compares the fit with the model's
  true values; mode B fits the user's own measured retention times.
* :func:`resolution_map` 2-D sweep of two method parameters (``method_dev.sweep_2d``) shown as a heat map.
* :func:`optimise`       ``method_dev.optimize_gradient`` with before/after comparison and apply-to-sidebar.

Everything shown is teaching-grade model output (see ``rplc.method_dev``): the fit inverts the engine's exact LSS
model, while widths, Rs, peak capacity and pressure come from the engine's approximate dispersion/Darcy models.
Interactive blocks are ``st.fragment`` functions; sweeps/optimisations run behind buttons, are cached with
``st.cache_data`` on explicit string keys and their last result is kept in ``st.session_state``.  The context
object is never mutated; settings go back to the sidebar only through ``st.session_state["_pending"]``.
"""
from __future__ import annotations

import hashlib
import html
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from rplc import engine, method_dev as md, phases, theme, viz
from ui import callout, kpi_grid, pills, section_title
from ui.style import fmt_k

_CFG = {"displaylogo": False}
_GRADIENT_NAMES = {"t_gradient", "b_start", "b_end", "initial_hold", "final_hold", "gradient_cv"}
_LINEAR_HINT = ("Set the sidebar **Program** (section 4, Gradient & injection) to **Linear**: this tool changes the "
                "start %B, end %B or length of a single linear ramp.")


# =========================================================================== #
# Small generic helpers
# =========================================================================== #
def _esc(x: Any) -> str:
    return html.escape(str(x))


class _Raw(str):
    """Marks a table cell that already is trusted HTML."""


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """``table.simple`` HTML; every cell is escaped unless wrapped in :class:`_Raw`."""
    cell = lambda v: v if isinstance(v, _Raw) else _esc(v)
    head = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell(v)}</td>" for v in r) + "</tr>" for r in rows)
    return f'<table class="simple"><tr>{head}</tr>{body}</table>'


def _is_void(a: engine.Analyte) -> bool:
    return bool((a.meta or {}).get("void_marker"))


def _real_idx(analytes: Sequence[engine.Analyte]) -> List[int]:
    return [i for i, a in enumerate(analytes) if not _is_void(a)]


def _fin(x: Any) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def _f(x: Any, nd: int = 2, unit: str = "") -> str:
    return f"{float(x):.{nd}f}{unit}" if _fin(x) else "n/a"


def _sig(ctx) -> str:
    """Explicit cache/staleness key built from the method and the analytes' retention parameters."""
    rows = [(a.name, round(float(a.log_kw), 4), round(float(a.S), 3), round(float(a.mw), 1), a.kind,
             round(float((a.meta or {}).get("ref_log_kw", 0.0)), 4)) for a in ctx.analytes]
    txt = repr(ctx.method) + repr(rows) + repr(ctx.cond) + str(ctx.column_key) + str(ctx.instrument_key)
    return hashlib.md5(txt.encode("utf-8"), usedforsecurity=False).hexdigest()


def _nice(x: float, step: float = 0.5) -> float:
    return round(x / step) * step


def _ramp_defaults(ctx) -> Tuple[float, float, float, float, float, bool]:
    """(start %B, end %B, gradient time, initial hold, final hold, is_single_linear_ramp) of the sidebar method."""
    spec = md.parse_linear_gradient(ctx.method.gradient)
    if spec is not None:
        return spec.b_start, spec.b_end, spec.t_gradient, spec.initial_hold, spec.final_hold, True
    r = ctx.method.gradient.main_ramp()
    if r is not None and r[3] > r[2] and r[1] > r[0]:
        return float(r[2]), float(r[3]), float(r[1] - r[0]), 0.0, 0.0, False
    return 5.0, 95.0, 30.0, 0.0, 0.0, False


def _apply_to_sidebar(pending: Dict[str, Any], note: str) -> None:
    """Hand settings to ``ui.sidebar.apply_pending`` and rerun the app."""
    st.session_state["_pending"] = pending
    st.session_state["dva_applied_note"] = note
    st.rerun()


def _show_applied_note() -> None:
    note = st.session_state.pop("dva_applied_note", None)
    if note:
        st.markdown(callout("ok", "Applied to the sidebar", _esc(note)), unsafe_allow_html=True)


def _warn_list(items: Sequence[str], title: str, kind: str = "warn", limit: int = 8) -> None:
    items = [i for i in items if i]
    if not items:
        return
    shown = "".join(f"<li>{_esc(i)}</li>" for i in items[:limit])
    more = f"<li>... and {len(items) - limit} more</li>" if len(items) > limit else ""
    st.markdown(callout(kind, title, f"<ul style='margin:2px 0 0 18px'>{shown}{more}</ul>"), unsafe_allow_html=True)


def _number(col, label: str, value: float, lo: float, hi: float, step: float, key: str, fmt: str = "%.1f", help: str = None):
    return col.number_input(label, min_value=float(lo), max_value=float(hi), value=float(min(max(value, lo), hi)),
                            step=float(step), key=key, format=fmt, help=help)


# =========================================================================== #
# 1. Scouting & LSS fit
# =========================================================================== #
_SC_MODES = ["Simulate the experiment", "Enter my own data"]


def scouting(ctx) -> None:
    """Section 'Scouting & LSS fit'."""
    st.markdown(section_title("Scouting runs and the LSS fit"), unsafe_allow_html=True)
    st.markdown(
        "**What to notice:** two gradients that differ only in length give every analyte two retention times, which is "
        "exactly enough to solve for its own log k<sub>w</sub> and S. With those two numbers the engine can predict the "
        "chromatogram of any other gradient on the same column, temperature, eluent and flow.", unsafe_allow_html=True)
    st.latex(r"\log_{10} k = \log_{10} k_w - S\,\varphi \qquad (\varphi = \text{organic volume fraction})")
    st.markdown(callout(
        "info", "The standard two-run scouting workflow",
        "<ol style='margin:2px 0 0 18px'>"
        "<li>Run two <b>linear gradients over the same %B range</b> (for example 10 and 30 min; a ratio of about 3 or more is a common choice), same column, flow, temperature, eluent and dwell volume.</li>"
        "<li>Read the <b>apex retention time of every peak in both runs</b>, tracking identities (MS, standards).</li>"
        "<li>Fit <b>log k<sub>w</sub> and S for each analyte</b>, then predict any other gradient: shallower, focused, a different %B window.</li>"
        "<li>Verify with <b>one extra injection</b> (a third gradient time). Two runs fit exactly, so only a third run can reveal model error.</li>"
        "</ol>"), unsafe_allow_html=True)
    _scouting_body(ctx)


@st.fragment
def _scouting_body(ctx) -> None:
    mode = st.radio("Mode", _SC_MODES, horizontal=True, key="dva_sc_mode", label_visibility="collapsed")
    if not ctx.analytes:
        st.info("Add compounds in the sidebar first.")
        return
    if mode == _SC_MODES[0]:
        _scout_simulate(ctx)
    else:
        _scout_own_data(ctx)
    _scout_assumptions()


def _scout_inputs(ctx, tag: str, n_runs: int = 3) -> Optional[Dict[str, float]]:
    """Gradient-time / %B-range widgets shared by both modes; defaults follow the sidebar method."""
    b0d, b1d, tGd, hold_d, _, _ = _ramp_defaults(ctx)
    t2d = float(min(max(_nice(tGd), 1.0), 400.0))
    t1d = float(min(max(_nice(tGd / 3.0), 1.0), 400.0))
    t3d = float(min(max(_nice(math.sqrt(t1d * t2d)), 1.0), 400.0))
    suf = f"{tag}_{b0d:g}_{b1d:g}_{tGd:g}"
    c = st.columns(4)
    t1 = _number(c[0], "Gradient time, run 1 (min)", t1d, 0.5, 400.0, 1.0, f"dva_sc_t1_{suf}")
    t2 = _number(c[1], "Gradient time, run 2 (min)", t2d, 0.5, 400.0, 1.0, f"dva_sc_t2_{suf}")
    t3 = _number(c[2], "Run 3 / verification (min)", t3d, 0.5, 400.0, 1.0, f"dva_sc_t3_{suf}") if n_runs >= 3 else None
    c2 = st.columns(4)
    b0 = _number(c2[0], "Start %B", b0d, 0.0, 99.0, 1.0, f"dva_sc_b0_{suf}", "%.1f")
    b1 = _number(c2[1], "End %B", b1d, 1.0, 100.0, 1.0, f"dva_sc_b1_{suf}", "%.1f")
    if b1 <= b0:
        st.warning("End %B must be larger than start %B.")
        return None
    out = {"t1": t1, "t2": t2, "b0": b0, "b1": b1, "hold": 0.0, "col": c2[2:], "suf": suf}
    if t3 is not None:
        out["t3"] = t3
    return out


def _status_label(fit: Dict[str, Any], i: int) -> str:
    s = fit["status"][i]
    if s != "degenerate":
        return s
    if fit["unretained"][i]:
        return "unretained"
    if fit["k0_known"][i]:
        return "before gradient"
    return "not determined"


def _short_note(fit: Dict[str, Any], i: int) -> str:
    rs = fit["reasons"][i]
    if not rs:
        return ""
    r = rs[0]
    for key, txt in (("isocratic hold after", "elutes in final hold"), ("poorly conditioned", "poorly conditioned"),
                     ("only one gradient time", "S taken from prior"), ("void marker", "void marker"),
                     ("unretained", "unretained"), ("before the gradient reached", "elutes before gradient"),
                     ("never observed", "no t_R"), ("not separately identifiable", "no consistent LSS solution"),
                     ("could not match", "no solution")):
        if key in r:
            return txt
    return r[:60]


def _fit_table(ctx, fit: Dict[str, Any], *, truth: bool, sigma: bool, resid: bool) -> pd.DataFrame:
    """One row per analyte: fitted parameters, status and (truth=True) the model's true values."""
    an = ctx.analytes
    phi0 = float(fit["phi0"])
    rows = []
    for i, a in enumerate(an):
        row: Dict[str, Any] = {"Analyte": a.name + (" (void marker)" if _is_void(a) else "")}
        lkw, S = fit["log_kw"][i], fit["S"][i]
        if truth:
            row["log kw (true)"] = float(a.log_kw)
        row["log kw (fit)"] = float(lkw) if _fin(lkw) else None
        if truth:
            row["S (true)"] = float(a.S)
        row["S (fit)"] = float(S) if _fin(S) else None
        if truth:
            row["S error (%)"] = round(100.0 * (float(S) - a.S) / a.S, 6) + 0.0 if _fin(S) and a.S else None
        else:
            row["log kw (app model)"] = float(a.log_kw)
            row["S (app model)"] = float(a.S)
        if sigma:
            row["S s.e."] = float(fit["S_se"][i]) if _fin(fit["S_se"][i]) else None
        lk0 = fit["log_k0"][i]
        row["k at start %B (fit)"] = fmt_k(10.0 ** float(lk0)) if _fin(lk0) and float(lk0) < 300 else "n/a"
        row["Status"] = _status_label(fit, i)
        row["Note"] = _short_note(fit, i)
        if resid:
            row["Runs used"] = int(fit["n_runs_used"][i])
            r = fit["rms_resid_min"][i]
            row["RMS resid (s)"] = float(r) * 60.0 if _fin(r) else None
        rows.append(row)
    return pd.DataFrame(rows)


def _show_fit_table(df: pd.DataFrame, height_rows: int = 8) -> None:
    cfg: Dict[str, Any] = {}
    for c in df.columns:
        if c.startswith(("log kw", "S s.e.", "RMS")):
            cfg[c] = st.column_config.NumberColumn(c, format="%.3f")
        elif c.startswith("S ("):
            cfg[c] = st.column_config.NumberColumn(c, format="%.2f")
        elif c == "S error (%)":
            cfg[c] = st.column_config.NumberColumn(c, format="%.2f")
    st.dataframe(df, hide_index=True, width="stretch", column_config=cfg,
                 height=int(min(36 * (len(df) + 1) + 4, 36 * (height_rows + 1) + 4)))


def _fit_detail_expander(fit: Dict[str, Any]) -> None:
    items = [f"{fit['names'][i]}: {fit['reasons'][i][0]}" for i in range(len(fit["names"]))
             if fit["reasons"][i] and fit["status"][i] != "ok" and "flagged as a void marker" not in fit["reasons"][i][0]]
    generic = [w for w in fit["warnings"] if not any(w.startswith(n + ":") for n in fit["names"])]
    with st.expander(f"Fit notes and warnings ({len(items) + len(generic)})", expanded=bool(items)):
        for w in generic:
            st.caption(w)
        for it in items:
            st.markdown(f"- {it}")
        if not items and not generic:
            st.caption("No warnings.")


def _fig_tr(gts: Sequence[float], tR: np.ndarray, names: Sequence[str], colors: Sequence[Optional[str]], t0: float,
            phase: Optional[Sequence[Sequence[str]]] = None) -> go.Figure:
    """``viz.fig_tR_vs_tG`` with the runs sorted by gradient time and its wide in-figure caption removed (it is
    written for a full-width plot; a shorter caption is shown under the figure instead)."""
    order = np.argsort(np.asarray(gts, dtype=float), kind="stable")
    tR = np.asarray(tR, dtype=float)[order]
    runs = {"gradient_times_min": [float(gts[i]) for i in order], "tR": tR, "names": list(names), "eluted": np.isfinite(tR),
            "colors": list(colors), "t0": t0}
    if phase is not None:
        runs["phase"] = [phase[i] for i in order]
    fig = viz.fig_tR_vs_tG(runs)
    keep = [a for a in fig.layout.annotations if not str(a.text).startswith("tR grows roughly")]
    if len(keep) != len(fig.layout.annotations):
        old_b = int(fig.layout.margin.b or 60)
        fig.layout.annotations = keep
        fig.update_layout(margin=dict(b=60), height=int(fig.layout.height - max(old_b - 60, 0)))
    return fig


_TR_CAPTION = ("One line per analyte. The further a line departs from proportionality to t_G, the more it tells the fit about S: "
               "that departure is what separates S from log kw.")


def _fig_pred_vs_true(names: Sequence[str], colors: Sequence[str], true_t: np.ndarray, pred_t: np.ndarray,
                      title: str) -> go.Figure:
    """Predicted vs true t_R with the 1:1 line (top) and the error in seconds (bottom)."""
    err_s = (pred_t - true_t) * 60.0
    lo, hi = float(np.min(true_t)), float(np.max(true_t))
    pad = 0.05 * max(hi - lo, 1.0)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.07)
    fig.add_trace(go.Scatter(x=[lo - pad, hi + pad], y=[lo - pad, hi + pad], mode="lines", name="1:1",
                             line=dict(color="#6B7785", dash="dash", width=1.3), hoverinfo="skip", showlegend=False), 1, 1)
    hover = [f"<b>{_esc(n)}</b><br>true t_R = {t:.3f} min<br>predicted = {p:.3f} min<br>error = {e:+.2f} s"
             for n, t, p, e in zip(names, true_t, pred_t, err_s)]
    mk = dict(size=10, color=list(colors), line=dict(color="#FFFFFF", width=1.2))
    fig.add_trace(go.Scatter(x=true_t, y=pred_t, mode="markers", marker=mk, text=hover, hovertemplate="%{text}<extra></extra>",
                             showlegend=False), 1, 1)
    fig.add_trace(go.Scatter(x=true_t, y=err_s, mode="markers", marker=mk, text=hover, hovertemplate="%{text}<extra></extra>",
                             showlegend=False), 2, 1)
    half = max(1.0, 1.3 * float(np.max(np.abs(err_s))))
    fig.add_hline(y=0.0, line=dict(color="#6B7785", width=1.0), row=2, col=1)
    fig.update_layout(**theme.plotly_layout(title, 470, legend=False))
    fig.update_layout(margin=dict(l=70, r=20, t=50, b=50))
    fig.update_yaxes(title_text="Predicted t_R (min)", row=1, col=1, gridcolor="#EEF1F3")
    fig.update_yaxes(title_text="Error (s)", range=[-half, half], row=2, col=1, gridcolor="#EEF1F3", tickformat=".2f")
    fig.update_xaxes(title_text="True t_R in the verification gradient (min)", row=2, col=1, gridcolor="#EEF1F3")
    fig.update_xaxes(range=[lo - pad, hi + pad], row=1, col=1)
    return fig


def _scout_simulate(ctx) -> None:
    inp = _scout_inputs(ctx, "sim", n_runs=3)
    if inp is None:
        return
    c = inp["col"]
    noise_s = c[0].slider("Retention-time noise σ (s)", 0.0, 12.0, 0.0, 0.1, key="dva_sc_noise",
                          help="Gaussian noise added to every observed retention time. 1.2 s = 0.02 min.")
    seed = int(c[1].number_input("Noise seed", 0, 9999, 1, 1, key="dva_sc_seed", help="Change it to draw new noise."))
    fit_all = st.checkbox("Also use run 3 in the fit (3-point fit: residuals become informative)", value=False,
                          key="dva_sc_fit3")
    gts = [inp["t1"], inp["t2"], inp["t3"]]
    try:
        sc = md.scouting_runs(ctx.method, ctx.analytes, gts, inp["b0"], inp["b1"])
    except ValueError as exc:
        st.warning(f"Cannot simulate the scouting runs: {exc}")
        return
    obs = np.array(sc["observed"], dtype=float)                       # runs x analytes, NaN = not eluted
    noisy = obs + np.random.default_rng(seed).standard_normal(obs.shape) * (noise_s / 60.0) if noise_s > 0 else obs
    use = [0, 1, 2] if fit_all else [0, 1]
    sig_min = noise_s / 60.0 if noise_s > 0 else None
    try:
        fit = md.fit_lss(noisy[use], [gts[i] for i in use], ctx.method, inp["b0"], inp["b1"], analytes=ctx.analytes,
                         sigma_tR_min=sig_min)
    except ValueError as exc:
        st.warning(f"The LSS fit could not be performed: {exc}")
        return

    an = ctx.analytes
    real = _real_idx(an)
    true_k = np.array([a.log_kw for a in an])
    true_S = np.array([a.S for a in an])
    m3 = sc["methods"][2]
    true_t = engine.retention_times(m3, true_k, true_S)
    pred_t = md.predict_tR(fit, m3)
    ok3 = np.array([i in real and bool(sc["eluted"][2][i]) and _fin(pred_t[i]) for i in range(len(an))])
    err_s = (pred_t - true_t) * 60.0

    used = [gts[i] for i in use]
    ratio = max(used) / max(min(used), 1e-9)
    det = [i for i in real if fit["status"][i] in ("ok", "extrapolated") and _fin(fit["S"][i])]
    dS = [abs(fit["S"][i] - an[i].S) / an[i].S * 100.0 for i in det]
    kp = [
        ("Gradient-time ratio", f"{ratio:.1f}", "×", "a ratio of about 3 or more is common" if ratio >= 3 else "closer times amplify noise in S",
         "green" if ratio >= 3 else ("amber" if ratio >= 1.5 else "red")),
        ("Fits determined", f"{len(det)} / {len(real)}", "", f"ok {fit['n_ok']} · extrapolated {fit['n_extrapolated']} · other {fit['n_degenerate']}",
         "green" if len(det) == len(real) else "amber"),
        ("Median S error", _f(np.median(dS), 2) if dS else "n/a", "%" if dS else "", "fitted S vs the model's true S",
         "teal"),
    ]
    if ok3.any():
        e = np.abs(err_s[ok3])
        kp.append(("Max error, run 3" if not fit_all else "Max error, run 3 (in fit)", f"{e.max():.2f}", "s",
                   f"t_G = {gts[2]:g} min · median {np.median(e):.2f} s", "indigo"))
    else:
        kp.append(("Run-3 check", "n/a", "", "no analyte eluted in run 3", "slate"))
    st.markdown(kpi_grid(kp), unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        st.plotly_chart(_fig_tr(gts, noisy, sc["names"], sc["colors"], sc["t0"], sc["phase"]), key="dva_sc_trtg", config=_CFG, width="stretch")
        st.caption("Observed retention times in the scouting runs (with noise, if set). " + _TR_CAPTION)
    with right:
        if ok3.any():
            idx = np.nonzero(ok3)[0]
            ttl = "Verification gradient" + (" (run 3 was also fitted)" if fit_all else " (held out)") + f", t_G = {gts[2]:g} min"
            st.plotly_chart(_fig_pred_vs_true([an[i].name for i in idx], [an[i].color or "#0072B2" for i in idx],
                                              true_t[idx], pred_t[idx], ttl),
                            key="dva_sc_pred", config=_CFG, width="stretch")
            n_skip = len(real) - int(ok3.sum())
            st.caption("Does the fit predict a gradient it was not fitted on?" + (f" {n_skip} analyte(s) are left out (not eluted or not fitted)." if n_skip else ""))
        else:
            st.info("No analyte elutes in the verification gradient, so there is nothing to compare. Lengthen run 3 or raise the end %B.")

    st.markdown(section_title("Fitted vs true parameters"), unsafe_allow_html=True)
    _show_fit_table(_fit_table(ctx, fit, truth=True, sigma=noise_s > 0, resid=fit_all or noise_s > 0))
    _warn_list(sc["warnings"], "Scouting-run warnings")
    _fit_detail_expander(fit)
    st.markdown(
        "**Try this:** set the noise to 1.2 s (0.02 min), then compare gradient times 20 / 30, 10 / 30 and 10 / 60 in the two "
        "run boxes: the S errors in the table shrink as the two gradient times move apart (checked on the default peptide mix, "
        "100 noise draws; the exact size depends on the sample). "
        "<b>Model note:</b> here the data come from the same model the fit inverts, so with noise 0 the fit is exact by construction. "
        "Real data add LSS curvature, extra-column effects and peak-tracking mistakes that this simulation cannot show.",
        unsafe_allow_html=True)


# ---- mode B: the user's own retention times --------------------------------- #
def _example_times(ctx, gts: Sequence[float], b0: float, b1: float) -> np.ndarray:
    """Model-simulated apex times rounded to 0.01 min (only used to pre-fill the editor)."""
    sc = md.scouting_runs(ctx.method, ctx.analytes, list(gts), b0, b1)
    return np.round(np.array(sc["observed"], dtype=float), 2)                # runs x analytes


def _own_df(ctx, names: Sequence[str], arr: Optional[np.ndarray]) -> pd.DataFrame:
    n = len(names)
    cols = {"Analyte": list(names)}
    for j in range(3):
        cols[f"t_R run {j + 1} (min)"] = [float(arr[j, i]) if arr is not None else np.nan for i in range(n)]
    return pd.DataFrame(cols)


def _scout_own_data(ctx) -> None:
    inp = _scout_inputs(ctx, "own", n_runs=3)
    if inp is None:
        return
    an = ctx.analytes
    ss = st.session_state
    names = tuple(a.name for a in an)
    c = inp["col"]
    hold = _number(c[0], "Initial hold (min)", 0.0, 0.0, 60.0, 0.5, f"dva_sc_hold_{inp['suf']}", "%.1f",
                   help="Isocratic hold at the start %B before the ramp begins in your real runs (0 = none).")
    sig_s = _number(c[1], "Assumed t_R noise (s, optional)", 0.0, 0.0, 60.0, 0.5, "dva_sc_ownsig", "%.1f",
                    help="Used only for the standard errors in the table; 0 = not used.")
    use3 = st.checkbox("I have a third run", value=True, key="dva_sc_own3")
    gts_all = [inp["t1"], inp["t2"], inp["t3"]]

    m = ctx.method
    st.markdown(callout(
        "warn", "These conditions must match your real runs",
        "The fit assumes the app's current settings: " + pills([
            (f"column {m.column.length_mm:g} × {m.column.id_mm:g} mm", "indigo"),
            (f"flow {m.flow_mL_min:g} mL/min", "indigo"),
            (f"dwell {m.dwell_mL:g} mL = {m.t_dwell_min:.2f} min", "indigo"),
            (f"t0 = {m.t0_min:.2f} min", "indigo"),
            (f"{inp['b0']:g}→{inp['b1']:g} %B", "amber"),
            (f"{m.temp_C:g} °C · {m.organic}", "amber"),
        ]) + "<br>Change the sidebar to your real column, flow, dwell volume, temperature and eluent before trusting the fit. "
             "Retention times are apex times from injection (min); leave a cell empty if the analyte did not elute."),
        unsafe_allow_html=True)

    if ss.get("dva_own_names") != names:                               # new sample -> new table
        ss["dva_own_names"] = names
        ss["dva_own_ver"] = ss.get("dva_own_ver", 0) + 1
        ss["dva_own_base"] = None
        ss["dva_own_example"] = True
    b1_, b2_ = st.columns([1, 1])
    if b1_.button("Fill with model-simulated example times", key="dva_own_fill"):
        ss["dva_own_ver"] += 1
        ss["dva_own_example"] = True
        ss["dva_own_base"] = None
    if b2_.button("Clear the table", key="dva_own_clear"):
        ss["dva_own_ver"] += 1
        ss["dva_own_example"] = False
        ss["dva_own_base"] = _own_df(ctx, [a.name for a in an], None)
    if ss.get("dva_own_base") is None:
        if ss.get("dva_own_example", True):
            try:
                arr = _example_times(ctx, gts_all, inp["b0"], inp["b1"])
            except ValueError:
                arr = None
            ss["dva_own_base"] = _own_df(ctx, [a.name for a in an], arr)
        else:
            ss["dva_own_base"] = _own_df(ctx, [a.name for a in an], None)
    if ss.get("dva_own_example", True):
        st.caption("The table starts with times simulated by the app's own model (rounded to 0.01 min) so you can see the workflow. "
                   "Overwrite them with your measured values; you can also paste a block from a spreadsheet.")
    run_cols = [f"t_R run {j + 1} (min)" for j in range(3 if use3 else 2)]
    base = ss["dva_own_base"]
    edited = st.data_editor(
        base, key=f"dva_own_editor_{ss['dva_own_ver']}", hide_index=True, width="stretch", disabled=["Analyte"],
        column_order=["Analyte"] + run_cols, height=int(min(36 * (len(an) + 1) + 4, 330)),
        column_config={c_: st.column_config.NumberColumn(c_, min_value=0.0, format="%.3f") for c_ in run_cols})
    ss["dva_own_base"] = edited.copy()          # widget state is dropped when the section is left; keep the user's numbers

    mat, gts, bad = [], [], 0
    for j, col in enumerate(run_cols):
        v = pd.to_numeric(edited[col], errors="coerce").to_numpy(dtype=float)
        bad += int(np.sum(np.isfinite(v) & (v <= 0)))
        v = np.where(v > 0, v, np.nan)
        if np.isfinite(v).any():
            mat.append(v)
            gts.append(gts_all[j])
    if bad:
        st.caption(f"{bad} cell(s) with t_R <= 0 were ignored.")
    if len(mat) < 2:
        st.info("Enter retention times for at least two runs (with different gradient times) to fit. Leave cells empty for analytes that did not elute.")
        return
    if len({round(g, 6) for g in gts}) < 2:
        st.warning("The runs have identical gradient times, so S cannot be determined (the fit falls back on the model's S). Use different gradient times.")
    try:
        fit = md.fit_lss(np.array(mat), gts, ctx.method, inp["b0"], inp["b1"], analytes=an, initial_hold_min=hold,
                         sigma_tR_min=(sig_s / 60.0 if sig_s > 0 else None))
    except ValueError as exc:
        st.warning(f"The LSS fit could not be performed: {exc}")
        return

    real = _real_idx(an)
    det = [i for i in real if fit["status"][i] in ("ok", "extrapolated") and _fin(fit["S"][i])]
    ratio = max(gts) / max(min(gts), 1e-9)
    st.markdown(kpi_grid([
        ("Runs used", f"{len(mat)}", "", "gradient times " + " / ".join(f"{g:g}" for g in gts) + " min", "indigo"),
        ("Gradient-time ratio", f"{ratio:.1f}", "×", "a ratio of about 3 or more is common" if ratio >= 3 else "closer times amplify noise in S",
         "green" if ratio >= 3 else "amber"),
        ("Fits determined", f"{len(det)} / {len(real)}", "", f"ok {fit['n_ok']} · extrapolated {fit['n_extrapolated']} · other {fit['n_degenerate']}",
         "green" if len(det) == len(real) else "amber"),
    ]), unsafe_allow_html=True)

    st.markdown(section_title("Fitted parameters"), unsafe_allow_html=True)
    _show_fit_table(_fit_table(ctx, fit, truth=False, sigma=sig_s > 0, resid=True), height_rows=9)
    _fit_detail_expander(fit)
    left, right = st.columns([1, 1])
    with left:
        st.plotly_chart(_fig_tr(gts, np.array(mat), [a.name for a in an], [a.color for a in an], m.t0_min), key="dva_own_trtg",
                        config=_CFG, width="stretch")
    with right:
        st.markdown("**Reading the plot**")
        st.markdown("- Lines normally rise with gradient time. " + _TR_CAPTION + "\n"
                    "- Analytes with different S can legitimately swap order between runs, but a swap is also what a mis-assigned peak looks like: "
                    "confirm identities (MS, standards) before fitting.\n"
                    "- Analytes you left blank have no line; they cannot be fitted.")
    _scout_predict(ctx, fit, inp, gts)


def _scout_predict(ctx, fit: Dict[str, Any], inp: Dict[str, float], gts: Sequence[float]) -> None:
    st.markdown(section_title("Predict a gradient from the fit"), unsafe_allow_html=True)
    b0d, b1d, tGd, _, fhold, _ = _ramp_defaults(ctx)
    suf = f"{b0d:g}_{b1d:g}_{tGd:g}"
    c = st.columns(4)
    pb0 = _number(c[0], "Predict: start %B", b0d, 0.0, 99.0, 1.0, f"dva_pr_b0_{suf}")
    pb1 = _number(c[1], "Predict: end %B", b1d, 1.0, 100.0, 1.0, f"dva_pr_b1_{suf}")
    ptg = _number(c[2], "Predict: gradient time (min)", tGd, 0.5, 400.0, 1.0, f"dva_pr_tg_{suf}")
    pfh = _number(c[3], "Final hold (min)", fhold, 0.0, 60.0, 0.5, f"dva_pr_fh_{suf}")
    if pb1 <= pb0:
        st.warning("End %B must be larger than start %B.")
        return
    cautions = []
    if pb0 < inp["b0"] - 1e-9 or pb1 > inp["b1"] + 1e-9:
        cautions.append("the predicted %B window extends beyond the scouted window; LSS extrapolation outside the scouted range is least reliable")
    if ptg > 2.0 * max(gts):
        cautions.append("the gradient is more than 2× longer than the longest scouting run, so errors in S grow")
    if cautions:
        st.markdown(callout("warn", "Extrapolation", "; ".join(c_ + "." for c_ in cautions).capitalize()), unsafe_allow_html=True)
    m2 = ctx.method.replace(gradient=engine.Gradient.linear(pb0, pb1, ptg, 0.0, pfh), run_time_min=None)
    an_fit = md.predict_from_fit(fit, m2)
    if not an_fit:
        st.info("None of the analytes has a usable fit, so nothing can be predicted. Check the warnings above.")
        return
    sim_fit = engine.simulate(m2, an_fit)
    sim_mod = engine.simulate(m2, ctx.builder(m2))
    xr = (0.0, float(max(sim_fit.run_time, sim_mod.run_time)))
    st.markdown("**From your scouting fit**")
    st.plotly_chart(viz.fig_chromatogram(sim_fit, x_range=xr), key="dva_pr_fit", config=_CFG, width="stretch")
    st.markdown("**From the app's own retention model** (same gradient, same time axis)")
    st.plotly_chart(viz.fig_chromatogram(sim_mod, x_range=xr), key="dva_pr_model", config=_CFG, width="stretch")
    by_name = {a.name: k for k, a in enumerate(sim_mod.analytes)}
    rows = []
    for k, a in enumerate(sim_fit.analytes):
        j = by_name.get(a.name)
        tf = float(sim_fit.t_R[k]) if sim_fit.eluted[k] else None
        tm = float(sim_mod.t_R[j]) if j is not None and sim_mod.eluted[j] else None
        rows.append({"Analyte": a.name, "t_R from fit (min)": tf, "t_R from app model (min)": tm,
                     "Fit - model (min)": round(tf - tm, 4) + 0.0 if tf is not None and tm is not None else None})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 height=int(min(36 * (len(rows) + 1) + 4, 300)),
                 column_config={c_: st.column_config.NumberColumn(c_, format="%.2f") for c_ in
                                ("t_R from fit (min)", "t_R from app model (min)", "Fit - model (min)")})
    st.caption("Peaks only appear if they elute within the run. A large 'Fit - model' difference means the app's sequence- or logP-based retention "
               "model disagrees with your measurements for that analyte: trust the fit near the scouted conditions, and consider "
               "Calibrate to my column for the rest.")


def _scout_assumptions() -> None:
    with st.expander("What the LSS fit assumes, and when it fails"):
        st.markdown(
            "- **LSS with a constant S:** log k is linear in the organic fraction φ over the range the analyte actually sees. Real peptides and "
            "proteins curve, especially over wide %B ranges, so S fitted from a narrow window can mispredict outside it.\n"
            "- **Identical conditions in all runs:** column, flow, temperature, eluent, dwell volume and %B window. Errors in t0 or in the dwell "
            "volume appear directly as errors in S.\n"
            "- **Two runs fit exactly**, so zero residuals say nothing about whether LSS holds. A third gradient time is the proper check.\n"
            "- **Peak tracking:** the same analyte must be matched across runs (MS, standards, peak shape and area).\n"
            "- **'extrapolated':** the analyte elutes in the final isocratic hold, the fit is poorly conditioned, or only one gradient time was usable "
            "(S then comes from the model). **'degenerate':** unretained, eluted before the gradient reached the column, never observed, or no consistent LSS "
            "solution exists (for example very strongly retained, large-S proteins): at most a bound on k is known.\n"
            "- **log k<sub>w</sub> and S are strongly correlated** (their errors move together), so trust *predictions near the scouted conditions* "
            "rather than the individual log k<sub>w</sub> and S values.", unsafe_allow_html=True)


# =========================================================================== #
# 2. Resolution map
# =========================================================================== #
_MAP_VARS: Dict[str, Dict[str, Any]] = {
    "t_gradient": dict(label="Gradient time (min)", side="tg"),
    "temp_C": dict(label="Temperature (°C)", side="temp_C"),
    "b_start": dict(label="Start %B", side="b0"),
    "b_end": dict(label="End %B", side="b1"),
    "flow_mL_min": dict(label="Flow (mL/min)", side="flow"),
    "gradient_cv": dict(label="Gradient length (column volumes)", side="tg"),
    "length_mm": dict(label="Column length (mm)", side=None),
    "organic": dict(label="Organic modifier", side="organic"),
}
_MAP_METRICS = ["min_rs", "peak_capacity", "run_time", "pressure_max", "n_resolved"]
_MAP_ALSO = ("pressure_max", "run_time", "peak_capacity")


def resolution_map(ctx) -> None:
    """Section 'Resolution map'."""
    st.markdown(section_title("Resolution map: where in method space do the peaks separate?"), unsafe_allow_html=True)
    st.markdown(
        "**What to notice:** each cell is one simulated method. Bright cells separate the hardest pair best, and the white-outlined contour marks "
        "Rs = 1.5 (baseline). Dark valleys inside the bright region are places where two peaks cross and swap elution order, so Rs falls to about zero there.")
    st.markdown(callout(
        "info", "How to read the map",
        "<ul style='margin:2px 0 0 18px'>"
        "<li><b>Colour</b> is the chosen metric; <b>bright is always better</b> (the colour scale is reversed for run time and pressure).</li>"
        "<li><b>Star</b> = your current sidebar method; <b>diamond</b> = best cell that respects your limits. <b>Grey cells</b> break a limit you set and are excluded from 'best'.</li>"
        "<li><b>Blank cells:</b> at least one analyte is not completely eluted within the run (peak end beyond the run, 4σ rule), or the method is invalid (end %B below start %B).</li>"
        "<li><b>Model note:</b> the temperature axis uses the retention model's heuristic enthalpies: one effective value per sample class "
        "(small molecule / peptide / protein), so every compound of a class shifts alike in log k<sub>w</sub>. Compound-specific enthalpies, which reorder peaks "
        "with temperature in real separations, are not modelled: treat valleys along that axis as hypotheses to test. Widths and pressures are teaching-grade estimates.</li>"
        "</ul>"), unsafe_allow_html=True)
    _show_applied_note()
    _map_body(ctx)


def _axis_range(name: str, ctx) -> Tuple[float, float, float, str, float, float]:
    """(default lo, default hi, step, format, allowed min, allowed max) of a numeric sweep variable."""
    m = ctx.method
    b0, b1, tG, _, _, _ = _ramp_defaults(ctx)
    spec = phases.COLUMNS.get(ctx.column_key, {})
    if name == "t_gradient":
        return max(2.0, float(round(0.3 * tG))), float(round(2.5 * tG)), 1.0, "%.1f", 0.5, 400.0
    if name == "gradient_cv":
        cv = tG / max(m.t0_min, 1e-9)
        return max(2.0, float(round(0.3 * cv))), float(round(2.5 * cv)), 1.0, "%.1f", 1.0, 400.0
    if name == "temp_C":
        hi = min(float(spec.get("max_temp_C", 60.0)), m.temp_C + 20.0, 90.0)
        hi = max(hi, m.temp_C)
        lo = max(15.0, min(m.temp_C - 20.0, hi - 10.0))
        return lo, hi, 5.0, "%.0f", 15.0, 90.0
    if name == "b_start":
        return max(0.0, b0 - 5.0), min(b0 + 25.0, max(b1 - 10.0, b0 + 5.0)), 1.0, "%.1f", 0.0, 99.0
    if name == "b_end":
        return max(b0 + 10.0, b1 - 30.0), min(100.0, b1 + 20.0), 1.0, "%.1f", 1.0, 100.0
    if name == "flow_mL_min":
        lo_f, hi_f = spec.get("flow_range", (0.05, 3.0))
        return max(float(lo_f), 0.5 * m.flow_mL_min), min(float(hi_f), 1.5 * m.flow_mL_min), 0.05, "%.3f", 0.01, 20.0
    if name == "length_mm":
        L = float(m.column.length_mm)
        return max(30.0, 0.33 * L), min(500.0, 2.0 * L), 10.0, "%.0f", 10.0, 500.0
    raise ValueError(name)


def _axis_values(ctx, tag: str, name: str, cols) -> Optional[List[Any]]:
    """Widgets for one sweep axis (in the given 3 columns); returns the swept values or None if invalid."""
    if name == "organic":
        orgs = cols[0].multiselect("Organic modifiers", list(phases.ORGANICS), default=["ACN", "MeOH"], key=f"dva_map_{tag}org")
        if len(orgs) < 2:
            cols[0].caption("Pick at least two.")
            return None
        return list(orgs)
    lo_d, hi_d, step, fmt, amin, amax = _axis_range(name, ctx)
    if hi_d <= lo_d:
        hi_d = lo_d + step * 4
    suf = f"{name}_{lo_d:g}_{hi_d:g}"
    lo = _number(cols[0], "from", lo_d, amin, amax, step, f"dva_map_{tag}lo_{suf}", fmt)
    hi = _number(cols[1], "to", hi_d, amin, amax, step, f"dva_map_{tag}hi_{suf}", fmt)
    n = int(cols[2].slider("points", 3, 25, 12, key=f"dva_map_{tag}n"))
    if hi <= lo:
        cols[1].caption("'to' must exceed 'from'.")
        return None
    return [float(v) for v in np.round(np.linspace(lo, hi, n), 4)]


@st.cache_data(show_spinner=False, max_entries=24)
def _cached_sweep(sig: str, xname: str, xvals: tuple, yname: str, yvals: tuple, metric: str, _builder, _method):
    return md.sweep_2d(_builder, _method, dict(name=xname, values=list(xvals)), dict(name=yname, values=list(yvals)),
                       metric, also=_MAP_ALSO)


def _extra(r: Dict[str, Any], name: str) -> np.ndarray:
    z = r["Z"] if r["metric"] == name else r["extra"].get(name)
    return np.array(z, dtype=float) if z is not None else np.full(np.array(r["Z"]).shape, np.nan)


def _pick_best(r: Dict[str, Any], plim: Optional[float], max_rt: Optional[float]) -> Tuple[Optional[Dict[str, Any]], np.ndarray]:
    """Best feasible cell that respects the limits; also returns the boolean mask of cells excluded by a limit."""
    Z = np.array(r["Z"], dtype=float)
    P, T = _extra(r, "pressure_max"), _extra(r, "run_time")
    excl = np.zeros(Z.shape, dtype=bool)
    if plim:
        excl |= np.isfinite(P) & (P > plim)
    if max_rt:
        excl |= np.isfinite(T) & (T > max_rt)
    ok = np.isfinite(Z) & np.array(r["feasible"], dtype=bool) & ~excl
    if not ok.any():
        return None, excl
    zf = np.where(ok, Z, np.nan)
    flat = int(np.nanargmax(zf) if r["higher_is_better"] else np.nanargmin(zf))
    iy, ix = divmod(flat, Z.shape[1])
    PC, NE = _extra(r, "peak_capacity"), _extra(r, "n_eluted")
    return {"ix": ix, "iy": iy, "x": r["X"][ix], "y": r["Y"][iy], "z": float(Z[iy, ix]), "pressure": float(P[iy, ix]),
            "run_time": float(T[iy, ix]), "peak_capacity": float(PC[iy, ix]), "n_eluted": NE[iy, ix]}, excl


def _fig_map(r: Dict[str, Any], best: Optional[Dict[str, Any]], excl: np.ndarray) -> go.Figure:
    h = md.heatmap_axes(r)
    metric = r["metric"]
    contours = [1.5] if metric == "min_rs" else []
    marker = h["marker"]
    if marker is not None:                                              # skip a marker that lies outside the swept range
        for pos, vals, cat in ((marker[0], r["X_index"], r["x_categorical"]), (marker[1], r["Y_index"], r["y_categorical"])):
            if not cat and not (min(vals) - 1e-9 <= pos <= max(vals) + 1e-9):
                marker = None
    fig = viz.fig_heatmap(r["X"], r["Y"], r["Z"], x_label=r["labels"]["x"], y_label=r["labels"]["y"], z_label=r["labels"]["z"],
                          contour_levels=contours, marker=marker,
                          colorscale="Viridis" if r["higher_is_better"] else "Viridis_r")
    if excl.any():
        grey = "rgba(110,118,128,0.78)"
        ov = go.Heatmap(x=r["X"], y=r["Y"], z=np.where(excl, 1.0, np.nan), zmin=0, zmax=1, colorscale=[[0, grey], [1, grey]],
                        showscale=False, hoverinfo="skip", zsmooth=False)
        fig.add_trace(ov)
        fig.data = (fig.data[0], fig.data[-1]) + tuple(fig.data[1:-1])      # overlay just above the colour map, below contours/markers
    if best is not None:
        fig.add_trace(go.Scatter(
            x=[best["x"]], y=[best["y"]], mode="markers", showlegend=False,
            marker=dict(symbol="diamond", size=15, color="#E69F00", line=dict(color="#111827", width=1.6)),
            hovertemplate=f"best under your limits<br>{_esc(r['labels']['x'])}: %{{x}}<br>{_esc(r['labels']['y'])}: %{{y}}<br>"
                          f"{_esc(r['labels']['z'])}: {best['z']:.3g}<extra></extra>"))
    return fig


def _map_body_controls(ctx) -> Optional[Dict[str, Any]]:
    """Widgets of the map form; returns the validated settings or None."""
    ctrl = st.columns([1.5, 1, 1, 1])
    xname = ctrl[0].selectbox("X axis", list(_MAP_VARS), index=0, key="dva_map_x", format_func=lambda k: _MAP_VARS[k]["label"])
    xv = _axis_values(ctx, "x", xname, ctrl[1:])
    ctrl = st.columns([1.5, 1, 1, 1])
    yname = ctrl[0].selectbox("Y axis", list(_MAP_VARS), index=1, key="dva_map_y", format_func=lambda k: _MAP_VARS[k]["label"])
    yv = _axis_values(ctx, "y", yname, ctrl[1:])
    c3 = st.columns([1.5, 1, 1, 1])
    metric = c3[0].selectbox("Metric", _MAP_METRICS, key="dva_map_metric", format_func=lambda k: md.METRICS[k][0])
    plim_val = phases.pressure_limit_bar(ctx.column_key, ctx.instrument_key)
    use_p = c3[1].checkbox(f"Pressure ≤ {plim_val:g} bar", value=True, key="dva_map_usep",
                           help="Column + instrument limit. Cells above it turn grey and cannot be 'best'.")
    max_rt = _number(c3[2], "Max run time (min, 0 = none)", 0.0, 0.0, 1000.0, 5.0, "dva_map_maxrt", "%.0f")
    if xname == yname:
        st.warning("Choose two different variables for the X and Y axes.")
        return None
    if (xname in _GRADIENT_NAMES or yname in _GRADIENT_NAMES) and md.parse_linear_gradient(ctx.method.gradient) is None:
        st.info("The chosen axes change a linear ramp, but the sidebar program is not a single linear gradient. " + _LINEAR_HINT +
                " (Temperature, flow, organic and column length can be mapped with any program.)")
        return None
    if xv is None or yv is None:
        return None
    return {"xname": xname, "yname": yname, "xv": xv, "yv": yv, "metric": metric, "plim": plim_val if use_p else None,
            "max_rt": max_rt or None, "run": c3[3].button("Run map", type="primary", key="dva_map_run", width="stretch")}


@st.fragment
def _map_body(ctx) -> None:
    if not ctx.analytes:
        st.info("Add compounds in the sidebar first.")
        return
    cfg = _map_body_controls(ctx)
    if cfg is None:
        return
    real = _real_idx(ctx.analytes)
    if len(real) < 2 and cfg["metric"] in ("min_rs", "n_resolved"):
        st.info("Resolution metrics need at least two non-void analytes. Add compounds, or choose peak capacity, run time or pressure.")
        return
    sig = _sig(ctx)
    key = "|".join([sig, cfg["xname"], repr(cfg["xv"]), cfg["yname"], repr(cfg["yv"]), cfg["metric"]])
    store: Dict[str, Any] = st.session_state.get("dva_map")
    n_cells = len(cfg["xv"]) * len(cfg["yv"])
    cheap = n_cells * max(len(ctx.analytes), 1) <= 12 * 12 * 12          # cheap maps (about 0.3 s) follow the controls and sidebar by themselves
    if cfg["run"] or (cheap and (store is None or store["sig"] != sig or store["key"] != key)):
        with st.spinner(f"Simulating {n_cells} methods ..."):
            try:
                res = _cached_sweep(sig, cfg["xname"], tuple(cfg["xv"]), cfg["yname"], tuple(cfg["yv"]), cfg["metric"],
                                    ctx.builder, ctx.method)
            except ValueError as exc:
                st.warning(f"This map could not be computed: {exc}")
                return
        store = {"sig": sig, "key": key, "res": res, "builder": ctx.builder, "method": ctx.method,
                 "plim_default": phases.pressure_limit_bar(ctx.column_key, ctx.instrument_key)}
        st.session_state["dva_map"] = store
    if store is None:
        st.info("Press **Run map** to simulate the grid.")
        return
    if store["sig"] != sig:
        st.markdown(callout("warn", "Sidebar changed", "The sample or method changed after this map was computed: it still shows the "
                            "old method. Large maps are not recomputed automatically: press <b>Run map</b>."), unsafe_allow_html=True)
    elif store["key"] != key:
        st.caption("The axes, ranges or metric changed since this map was computed: press Run map to update it (large grids are not recomputed automatically).")
    _map_results(ctx, store, cfg)


def _map_results(ctx, store: Dict[str, Any], cfg: Dict[str, Any]) -> None:
    r = store["res"]
    best, excl = _pick_best(r, cfg["plim"], cfg["max_rt"])
    Z = np.array(r["Z"], dtype=float)
    _warn_list(r["warnings"], "The grid contains cells that are not usable")
    if not np.isfinite(Z).any():
        st.markdown(callout(
            "warn", "No usable cell",
            "Every cell is blank: at least one analyte does not elute completely within the run (or the method is invalid), so there is no "
            "resolution to map. Widen the ranges toward a higher <b>end %B</b> or a longer <b>gradient time</b>, or check the sidebar for analytes that never elute."),
            unsafe_allow_html=True)
        return
    left, right = st.columns([3, 1.1])
    with left:
        st.plotly_chart(_fig_map(r, best, excl), key="dva_map_fig", config=_CFG, width="stretch")
    with right:
        _best_panel(ctx, store, r, best, excl, cfg)
    cap = []
    if r["n_infeasible"]:
        cap.append(f"{r['n_infeasible']} cell(s) are blank because an analyte is not completely eluted.")
    if excl.any():
        cap.append("Grey cells break your pressure or run-time limit.")
    if r["metric"] == "min_rs" and not cfg["max_rt"]:
        cap.append("Without a run-time limit the best Rs usually sits at the slowest corner: set 'Max run time' to find the best compromise.")
    if cap:
        st.caption(" ".join(cap))
    with st.expander("Grid values as a table"):
        df = pd.DataFrame(Z, index=[f"{v:g}" if not isinstance(v, str) else v for v in r["Y"]],
                          columns=[f"{v:g}" if not isinstance(v, str) else v for v in r["X"]])
        df.index.name = f"{r['labels']['y']}  \\  {r['labels']['x']}"
        st.dataframe(df, width="stretch")
    if best is not None:
        _map_preview(store, r, best)


def _fmt_axis(v: Any) -> str:
    return v if isinstance(v, str) else f"{float(v):.4g}"


def _best_panel(ctx, store: Dict[str, Any], r: Dict[str, Any], best: Optional[Dict[str, Any]], excl: np.ndarray, cfg: Dict[str, Any]) -> None:
    if best is None:
        st.markdown(callout("warn", "No best cell", "No cell is both completely eluted and inside your pressure / run-time limits. "
                            "Relax a limit or widen the ranges."), unsafe_allow_html=True)
        return
    plim = store["plim_default"]
    st.markdown(kpi_grid([
        ("Best " + ("Rs" if r["metric"] == "min_rs" else "value"), f"{best['z']:.3g}", "", r["labels"]["z"][:38], "green"),
        ("At", f"{_fmt_axis(best['x'])} · {_fmt_axis(best['y'])}", "", f"{r['labels']['x']} · {r['labels']['y']}", "teal"),
        ("Run time / pressure", f"{best['run_time']:.1f} min", "", f"{best['pressure']:.0f} bar (limit {plim:g})",
         "green" if best["pressure"] <= plim else "red"),
    ]), unsafe_allow_html=True)
    xn, yn = r["x_name"], r["y_name"]
    todo, manual = {}, []
    base = store["method"].replace(run_time_min=None) if (xn in _GRADIENT_NAMES or yn in _GRADIENT_NAMES) else store["method"]
    try:
        mb = md.with_parameters(base, {xn: best["x"], yn: best["y"]})
    except ValueError:
        mb = None
    if mb is not None:
        spec = md.parse_linear_gradient(mb.gradient)
        for nm, val in ((xn, best["x"]), (yn, best["y"])):
            side = _MAP_VARS[nm]["side"]
            if side is None:
                manual.append(f"{_MAP_VARS[nm]['label']} = {_fmt_axis(val)} (type it into Advanced column geometry)")
            elif side in ("b0", "b1", "tg") and spec is not None:
                todo.update({"grad_mode": "Linear", "b0": float(spec.b_start), "b1": float(spec.b_end),
                             "tg": float(min(max(spec.t_gradient, 0.5), 400.0)),        # sidebar limits
                             "hold0": float(spec.initial_hold), "hold1": float(spec.final_hold)})
            elif side == "temp_C":
                todo["temp_C"] = float(mb.temp_C)
            elif side == "flow":
                todo["flow"] = float(mb.flow_mL_min)
            elif side == "organic":
                todo["organic"] = str(mb.organic)
    if todo:
        if st.button("Apply best to sidebar", key="dva_map_apply", width="stretch"):
            _apply_to_sidebar(todo, "Best map cell: " + ", ".join(f"{k} = {v:.4g}" if not isinstance(v, str) else f"{k} = {v}"
                                                               for k, v in todo.items() if k in ("b0", "b1", "tg", "temp_C", "flow", "organic")) + ".")
    if manual:
        st.caption("Type in by hand: " + "; ".join(manual) + ".")


def _map_preview(store: Dict[str, Any], r: Dict[str, Any], best: Dict[str, Any]) -> None:
    st.markdown(section_title("Preview any cell"), unsafe_allow_html=True)
    rk = abs(hash(store["key"])) % 10**8                # stable within the process; resets the sliders for a new map
    c = st.columns(2)
    xv = c[0].select_slider(r["labels"]["x"], options=list(r["X"]), value=best["x"], key=f"dva_map_px_{rk}", format_func=_fmt_axis)
    yv = c[1].select_slider(r["labels"]["y"], options=list(r["Y"]), value=best["y"], key=f"dva_map_py_{rk}", format_func=_fmt_axis)
    xn, yn = r["x_name"], r["y_name"]
    base = store["method"].replace(run_time_min=None) if (xn in _GRADIENT_NAMES or yn in _GRADIENT_NAMES) else store["method"]
    try:
        m = md.with_parameters(base, {xn: xv, yn: yv})
        sim = engine.simulate(m, store["builder"](m))
    except ValueError as exc:
        st.info(f"This cell is not a valid method ({exc}).")
        return
    ix, iy = list(r["X"]).index(xv), list(r["Y"]).index(yv)
    z = np.array(r["Z"], dtype=float)[iy, ix]
    P, T, PC = (_extra(r, k)[iy, ix] for k in ("pressure_max", "run_time", "peak_capacity"))
    st.markdown(pills([(f"{r['labels']['z']}: {_f(z, 2)}", "teal"), (f"run time {_f(T, 1)} min", "indigo"),
                       (f"pressure {_f(P, 0)} bar", "indigo"), (f"peak capacity {_f(PC, 0)}", "indigo")]), unsafe_allow_html=True)
    st.plotly_chart(viz.fig_chromatogram(sim), key="dva_map_prev", config=_CFG, width="stretch")
    st.caption("Chromatogram of the selected cell: every other setting is the same as your sidebar method.")


# =========================================================================== #
# 3. Auto-optimise
# =========================================================================== #
_OPT_FREE = {"Gradient time": "t_gradient", "Start %B": "b_start", "End %B": "b_end", "Temperature": "temp_C"}
_OPT_LABEL = {v: k for k, v in _OPT_FREE.items()}


def optimise(ctx) -> None:
    """Section 'Auto-optimise'."""
    st.markdown(section_title("Auto-optimise the gradient in the model"), unsafe_allow_html=True)
    st.markdown(
        "**What to notice:** once the target resolution is reached the optimiser trades the surplus resolution for a shorter run, so the "
        "'after' method can have a *lower* Rs than a very slow 'before' method and still be the better method.")
    st.markdown(callout(
        "warn", "It optimises the model, not your column",
        "The search runs on the app's retention parameters. A result is only as good as those parameters: measure them with "
        "<b>Scouting &amp; LSS fit</b> or calibrate the peptide model in <b>Calibrate to my column</b>, then confirm any optimised "
        "method with a real injection. Widths and pressures are teaching-grade model estimates."), unsafe_allow_html=True)
    _show_applied_note()
    _opt_body(ctx)


@st.cache_data(show_spinner=False, max_entries=12)
def _cached_optimise(sig: str, target: float, max_rt: Optional[float], max_p: float, free: tuple, bounds: tuple, _builder, _method):
    return md.optimize_gradient(_builder, _method, target_rs=target, max_run_time=max_rt, max_pressure=max_p,
                                free=list(free), bounds={k: tuple(v) for k, v in bounds})


def _opt_bounds_defaults(ctx, max_rt: Optional[float]) -> Dict[str, Tuple[float, float]]:
    """Default search ranges, mirroring the optimiser's own defaults but respecting the column's temperature limit."""
    m = ctx.method
    spec = md.parse_linear_gradient(m.gradient)
    holds = (spec.initial_hold + spec.final_hold) if spec else 0.0
    hi = 120.0
    if max_rt:
        hi = min(hi, max(max_rt - m.t_dwell_min - 2.0 * m.t0_min - holds, 1.0))
    lo = min(max(1.0, 3.0 * m.t0_min), hi * 0.5)
    tmax = max(float(phases.COLUMNS.get(ctx.column_key, {}).get("max_temp_C", 60.0)), m.temp_C)
    return {"t_gradient": (float(round(lo, 1)), float(round(hi, 1))), "b_start": (0.0, 80.0), "b_end": (20.0, 100.0),
            "temp_C": (float(min(20.0, m.temp_C)), float(min(max(60.0, m.temp_C), tmax)))}


@st.fragment
def _opt_body(ctx) -> None:
    if not ctx.analytes:
        st.info("Add compounds in the sidebar first.")
        return
    real = _real_idx(ctx.analytes)
    spec = md.parse_linear_gradient(ctx.method.gradient)
    plim = phases.pressure_limit_bar(ctx.column_key, ctx.instrument_key)
    run0 = float(ctx.method.effective_run_time)
    suf = f"{run0:.1f}_{plim:g}"
    c = st.columns(3)
    target = _number(c[0], "Target min Rs", 1.5, 0.5, 5.0, 0.1, "dva_opt_target", "%.2f",
                     help="1.5 is baseline resolution for equal-height Gaussian peaks.")
    max_rt = _number(c[1], "Max run time (min, 0 = none)", float(math.ceil(run0)), 0.0, 1000.0, 5.0, f"dva_opt_rt_{suf}", "%.0f",
                     help="Defaults to the current run time, so the optimiser does not make the method slower.")
    max_p = _number(c[2], "Max pressure (bar)", plim, 10.0, 2000.0, 10.0, f"dva_opt_p_{suf}", "%.0f",
                    help="Default: the lower of the column and instrument limits. Column pressure only.")
    default_free = list(_OPT_FREE) if spec is not None else ["Temperature"]
    free_lbl = st.multiselect("Free parameters (the optimiser may change these)", list(_OPT_FREE), default=default_free,
                              key=f"dva_opt_free_{spec is not None}")
    free = [_OPT_FREE[k] for k in free_lbl]
    bd = _opt_bounds_defaults(ctx, max_rt or None)
    bounds: Dict[str, Tuple[float, float]] = {}
    with st.expander("Search ranges (advanced)"):
        cols = st.columns(len(free)) if free else []
        for col, nm in zip(cols, free):
            lo, hi = bd[nm]
            vmin, vmax = {"t_gradient": (0.5, 240.0), "b_start": (0.0, 100.0), "b_end": (0.0, 100.0), "temp_C": (15.0, 90.0)}[nm]
            val = col.slider(_OPT_LABEL[nm], vmin, vmax, (float(lo), float(hi)), step=0.5 if nm != "temp_C" else 1.0,
                             key=f"dva_opt_b_{nm}_{lo:g}_{hi:g}")
            bounds[nm] = (float(val[0]), float(val[1]))
        st.caption("Ranges default to the optimiser's own defaults; temperature is capped at the column's limit. "
                   "Gradient time is searched on a log scale, at least 3 column volumes by default.")
    problems = []
    if not free:
        problems.append("Select at least one free parameter.")
    if len(real) < 2:
        problems.append("The optimiser needs at least two non-void analytes (a pair to resolve).")
    if spec is None and any(n in _GRADIENT_NAMES for n in free):
        problems.append("The sidebar program is not a single linear gradient, so gradient time and %B cannot be optimised. " + _LINEAR_HINT)
    for nm, (lo, hi) in bounds.items():
        if hi <= lo:
            problems.append(f"Range of {_OPT_LABEL[nm]}: 'to' must exceed 'from'.")
    for p in problems:
        st.info(p)
    sig = _sig(ctx)
    go_btn = st.button("Run the optimiser", type="primary", key="dva_opt_run", disabled=bool(problems))
    store = st.session_state.get("dva_opt")
    if go_btn and not problems:
        key = repr((sig, target, max_rt, max_p, tuple(free), tuple(sorted(bounds.items()))))
        m0 = ctx.method.replace(run_time_min=None)
        with st.spinner("Searching the model (coarse grid + local refinement) ..."):
            try:
                res = _cached_optimise(sig, float(target), float(max_rt) if max_rt else None, float(max_p), tuple(free),
                                       tuple(sorted(bounds.items())), ctx.builder, m0)
            except ValueError as exc:
                st.warning(f"The optimiser could not run: {exc}")
                return
            sim0 = engine.simulate(ctx.method, ctx.builder(ctx.method))              # the method exactly as it is in the sidebar
            sim1 = engine.simulate(res["best_method"], ctx.builder(res["best_method"]))
            before = md.method_metrics(ctx.builder, ctx.method, metrics=("min_rs", "pressure_max", "peak_capacity", "n_resolved", "run_time"))
        store = {"sig": sig, "key": key, "res": res, "sim0": sim0, "sim1": sim1, "before": before, "target": float(target),
                 "max_p": float(max_p), "max_rt": float(max_rt) if max_rt else None, "free": list(free),
                 "start_method": m0}
        st.session_state["dva_opt"] = store
    if store is None:
        st.info("Set your target and limits, then press **Run the optimiser**. It takes about a second for a typical sample.")
        return
    if store["sig"] != sig and not _is_applied(ctx, store):
        st.markdown(callout("warn", "Sidebar changed", "The sample or method changed after this optimisation ran, so 'before' refers to the "
                            "earlier method. Press <b>Run the optimiser</b> to start from the current one."), unsafe_allow_html=True)
    _opt_results(ctx, store)


def _violations(met: Dict[str, Any], store: Dict[str, Any]) -> List[str]:
    out = []
    if store["max_rt"] and met["run_time"] > store["max_rt"] * (1 + 1e-9):
        out.append(f"run time {met['run_time']:.1f} min > {store['max_rt']:g} min")
    if met["pressure_max"] > store["max_p"]:
        out.append(f"pressure {met['pressure_max']:.0f} bar > {store['max_p']:g} bar")
    if met["n_total"] and met["n_eluted"] < met["n_total"]:
        cut = f", {met['n_cut_off']} cut off at the run end" if met.get("n_cut_off") else ""
        out.append(f"only {met['n_eluted']} of {met['n_total']} analytes completely eluted{cut}")
    return out


def _yn(flag: bool, why: Sequence[str] = ()) -> _Raw:
    if flag:
        return _Raw('<span class="pill green">yes</span>')
    return _Raw('<span class="pill red">no</span> ' + _esc("; ".join(why)))


def _delta(a: float, b: float, nd: int = 2, unit: str = "") -> str:
    return f"{b - a:+.{nd}f}{unit}" if _fin(a) and _fin(b) else ""


def _opt_results(ctx, store: Dict[str, Any]) -> None:
    res = store["res"]
    s, b = store["before"], res["best_metrics"]          # 'before' = current sidebar method (incl. any run-time override)
    sp, bp = res["start_params"], res["best_params"]
    target = store["target"]
    viol_b, viol_s = _violations(b, store), _violations(s, store)
    if res["feasible"] and res["reached_target"]:
        st.markdown(callout("ok", f"Target reached in the model: min Rs {b['min_rs']:.2f} ≥ {target:g}",
                            f"Run time {s['run_time']:.1f} → <b>{b['run_time']:.1f} min</b>, max pressure {b['pressure_max']:.0f} bar."),
                    unsafe_allow_html=True)
    elif res["feasible"]:
        st.markdown(callout("warn", f"Target not reached: best min Rs = {_f(b['min_rs'])} (target {target:g})",
                            "The best feasible method found is shown. Relax the limits, widen the search ranges, or consider changing the chemistry "
                            "(organic modifier, additive, column): a pair limited by selectivity cannot be fixed by the gradient alone."),
                    unsafe_allow_html=True)
    else:
        st.markdown(callout("error", "No method met all limits",
                            "The least-violating method is shown (" + _esc("; ".join(viol_b) or "see warnings") +
                            "). Relax the run-time or pressure limit, widen the search ranges or extend the end %B."),
                    unsafe_allow_html=True)
    if not res["improved"]:
        st.caption("The current method is already as good as anything the search found under these limits.")

    cp = lambda m_: " / ".join(m_["critical_pair"]) if m_.get("critical_pair") else "n/a"
    n_pairs = lambda m_: max(int(m_["n_eluted"]) - 1, 0)
    rows = [
        ("Minimum Rs", _f(s["min_rs"]), _f(b["min_rs"]), _delta(s["min_rs"], b["min_rs"])),
        ("Critical pair", cp(s), cp(b), ""),
        ("Run time (min)", _f(s["run_time"], 1), _f(b["run_time"], 1), _delta(s["run_time"], b["run_time"], 1)),
        ("Max column pressure (bar)", _f(s["pressure_max"], 0), _f(b["pressure_max"], 0), _delta(s["pressure_max"], b["pressure_max"], 0)),
        ("Peak capacity", _f(s["peak_capacity"], 0), _f(b["peak_capacity"], 0), _delta(s["peak_capacity"], b["peak_capacity"], 0)),
        ("Adjacent pairs with Rs ≥ 1.5", f"{s['n_resolved']} of {n_pairs(s)}", f"{b['n_resolved']} of {n_pairs(b)}", ""),
        ("Analytes completely eluted", f"{s['n_eluted']} / {s['n_total']}", f"{b['n_eluted']} / {b['n_total']}", ""),
        ("Feasible under your limits", _yn(not viol_s, viol_s), _yn(res["feasible"], viol_b), ""),
    ]
    for nm in ("t_gradient", "b_start", "b_end", "temp_C"):
        if nm in bp:
            unit = {"t_gradient": " min", "temp_C": " °C"}.get(nm, " %B")
            rows.append((_OPT_LABEL[nm] + " (free)", f"{sp[nm]:.2f}{unit}", f"{bp[nm]:.2f}{unit}", _delta(sp[nm], bp[nm], 2)))
    st.markdown(_table(["", "Before (current method)", "After (optimised)", "Change"], rows), unsafe_allow_html=True)
    st.caption("Minimum Rs counts adjacent, completely eluted (t_R + 4σ inside the run), non-void peaks, as the optimiser does; the Rs shown on the "
               "chromatogram brackets can differ slightly. The optimised method's run time follows its gradient (no run-time override).")

    x1 = max(store["sim0"].run_time, store["sim1"].run_time)
    st.markdown("**Before** (current method)")
    st.plotly_chart(viz.fig_chromatogram(store["sim0"], x_range=(0.0, x1)), key="dva_opt_before", config=_CFG, width="stretch")
    st.markdown("**After** (optimised)")
    st.plotly_chart(viz.fig_chromatogram(store["sim1"], x_range=(0.0, x1)), key="dva_opt_after", config=_CFG, width="stretch")
    st.caption("Same time axis in both plots. Peak capacity in the engine is 1 + t_G / 4σ, so it scales with gradient time and falls for a shorter "
               "gradient: it measures room for unknown peaks, not how well your known analytes are separated.")

    _warn_list(res["warnings"], "Optimiser warnings")
    if res["landscape_hint"]:
        st.markdown(callout("info", "What the search found", _esc(res["landscape_hint"])), unsafe_allow_html=True)
    hl, hr = st.columns(2)
    hist = res["history"]
    with hl:
        st.plotly_chart(_fig_opt_history(hist, target), key="dva_opt_hist", config=_CFG, width="stretch")
    with hr:
        st.plotly_chart(_fig_opt_landscape(hist, s, b, target, store["max_rt"]), key="dva_opt_land", config=_CFG, width="stretch")
    st.caption(f"{res['n_evals']} candidate methods were simulated: a coarse grid over the free parameters followed by a local compass search around the "
               "best seeds. The objective is non-smooth (peaks change order), so the result is a good point in the model, not a proven global optimum.")
    _opt_apply(ctx, store)


def _is_applied(ctx, store: Dict[str, Any]) -> bool:
    """True if the sidebar method already equals the optimiser's best method (gradient and temperature)."""
    mb = store["res"]["best_method"]
    a, b = md.parse_linear_gradient(ctx.method.gradient), md.parse_linear_gradient(mb.gradient)
    if abs(ctx.method.temp_C - mb.temp_C) > 1e-6:
        return False
    if a is None or b is None:
        return a is None and b is None
    return all(abs(getattr(a, f) - getattr(b, f)) < 1e-6 for f in ("b_start", "b_end", "t_gradient", "initial_hold", "final_hold"))


def _opt_apply(ctx, store: Dict[str, Any]) -> None:
    res = store["res"]
    mb = res["best_method"]
    spec = md.parse_linear_gradient(mb.gradient)
    pend: Dict[str, Any] = {"temp_C": float(mb.temp_C)}
    if spec is not None:
        pend.update({"grad_mode": "Linear", "b0": float(spec.b_start), "b1": float(spec.b_end), "tg": float(spec.t_gradient),
                     "hold0": float(spec.initial_hold), "hold1": float(spec.final_hold)})
    if _is_applied(ctx, store):
        st.markdown(pills([("The sidebar already holds the optimised method", "green")]), unsafe_allow_html=True)
        return
    if st.button("Apply to sidebar", key="dva_opt_apply", disabled=not res["improved"]):
        txt = (f"Optimised method: {spec.b_start:.1f}→{spec.b_end:.1f} %B in {spec.t_gradient:.2f} min, " if spec is not None else "Optimised method: ") + f"{mb.temp_C:.1f} °C."
        _apply_to_sidebar(pend, txt)


def _running_best(hist: Sequence[Dict[str, Any]]) -> Tuple[List[float], List[float]]:
    best_key, rs, rt, out_rs, out_rt = None, np.nan, np.nan, [], []
    for h in hist:
        if h.get("valid", True) and (best_key is None or h["key"] > best_key):
            best_key, rs, rt = h["key"], h["min_rs"], h["run_time"]
        out_rs.append(rs)
        out_rt.append(rt)
    return out_rs, out_rt


def _fig_opt_history(hist: Sequence[Dict[str, Any]], target: float) -> go.Figure:
    rs, rt = _running_best(hist)
    n = list(range(1, len(hist) + 1))
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=n, y=rs, mode="lines", name="best min Rs so far", line=dict(color=theme.SIGNAL_COLOR, width=2.4, shape="hv")), secondary_y=False)
    fig.add_trace(go.Scatter(x=n, y=rt, mode="lines", name="its run time (min)", line=dict(color=theme.GRADIENT_COLOR, width=2.0, dash="dot", shape="hv")), secondary_y=True)
    fig.add_hline(y=target, line=dict(color="#6B7785", dash="dash", width=1.2), secondary_y=False)
    fig.add_annotation(xref="paper", yref="y", x=0.01, y=target, text=f"target Rs {target:g}", showarrow=False, xanchor="left", yanchor="bottom",
                       font=dict(size=11, color=theme.INK_CAPTION))
    stages = [h.get("stage") for h in hist]
    if "refine" in stages:
        k = stages.index("refine") + 1
        fig.add_vline(x=k, line=dict(color="#B6C2CA", width=1.0))
        fig.add_annotation(x=k, yref="paper", y=1.0, text="local refinement starts", showarrow=False, xanchor="left", yanchor="top",
                           font=dict(size=11, color=theme.INK_CAPTION))
    fig.update_layout(**theme.plotly_layout("Search history: best method found so far", 420, legend=True))
    fig.update_layout(margin=dict(l=65, r=65, t=95, b=50), legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0.0))
    fig.update_xaxes(title_text="Candidate method number")
    fig.update_yaxes(title_text="min Rs (model)", secondary_y=False)
    fig.update_yaxes(title_text="run time (min)", secondary_y=True, showgrid=False, tickformat=".0f")
    return fig


def _fig_opt_landscape(hist: Sequence[Dict[str, Any]], s: Dict[str, Any], b: Dict[str, Any], target: float, max_rt: Optional[float]) -> go.Figure:
    valid = [h for h in hist if h.get("valid", True) and _fin(h["min_rs"]) and _fin(h["run_time"])]
    fig = go.Figure()
    for flag, name, col, size in ((False, "violates a limit", "#B6C2CA", 5), (True, "feasible", "#0072B2", 6)):
        sel = [h for h in valid if bool(h["feasible"]) == flag]
        if sel:
            fig.add_trace(go.Scatter(x=[h["run_time"] for h in sel], y=[h["min_rs"] for h in sel], mode="markers", name=name,
                                     marker=dict(size=size, color=col, opacity=0.65), hoverinfo="skip"))
    if _fin(s["min_rs"]):
        fig.add_trace(go.Scatter(x=[s["run_time"]], y=[s["min_rs"]], mode="markers", name="before",
                                 marker=dict(symbol="star", size=16, color="#FFFFFF", line=dict(color="#111827", width=1.6))))
    if _fin(b["min_rs"]):
        fig.add_trace(go.Scatter(x=[b["run_time"]], y=[b["min_rs"]], mode="markers", name="after",
                                 marker=dict(symbol="diamond", size=14, color="#E69F00", line=dict(color="#111827", width=1.6))))
    fig.add_hline(y=target, line=dict(color="#6B7785", dash="dash", width=1.2))
    if max_rt:
        fig.add_vline(x=max_rt, line=dict(color="#B42318", dash="dash", width=1.2))
    fig.update_layout(**theme.plotly_layout("Every candidate tried: speed vs resolution", 420, legend=True))
    fig.update_layout(margin=dict(l=65, r=30, t=95, b=50), legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0.0))
    fig.update_xaxes(title_text="Run time (min)")
    fig.update_yaxes(title_text="min Rs (model)")
    return fig
