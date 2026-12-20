"""Tab 2 - Inside the column: the interactive cutaway studio plus four guided experiments.

The studio itself is ``viz.column_studio_html`` (self-contained HTML/JS, no network) shown with
``streamlit.components.v1.html``.  Around it:

* three "how to read it" cards (colour = organic fraction, band = where the molecules are, trace = detector);
* "Try this": four experiments (steeper gradient, additive, temperature, start %B).  The text of each is a *model result*:
  the what-if is simulated with the engine (``ctx.builder`` for temperature, a rebuilt analyte list for the additive) and
  the numbers are printed, so the card is always true for the current sample and method.  An *Apply* button sends the
  change to the sidebar through ``st.session_state["_pending"]`` and an *Undo* button restores the previous values;
* expanders: system volumes, the retention mechanism, how the animation is computed.
"""
from __future__ import annotations

import dataclasses
import html
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from rplc import compounds as cmp
from rplc import engine, method_dev, phases, viz
from ui.style import callout, card, fmt_k, section_title

STUDIO_HEIGHT = 740          # px; the studio needs ~700 px to show the column, controls and trace without inner scrollbars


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


def _sim_key(sim) -> str:
    """Explicit cache key: repr of the Method plus the LSS parameters of every analyte."""
    parts = [repr(sim.method)]
    for a in sim.analytes:
        parts.append(f"{a.name}|{a.log_kw:.7g}|{a.S:.7g}|{a.mw:.6g}|{a.kind}|{a.amount_nmol:.7g}|{a.epsilon:.6g}|"
                     f"{a.tailing_s:.4g}|{a.color}|{int(_is_void(a))}")
    return "\n".join(parts)


@st.cache_data(show_spinner=False, max_entries=6)
def _studio_html(key: str, height: int, _sim) -> str:
    """The studio page for one simulation (``key`` identifies it; the engine object itself is not hashed)."""
    return viz.column_studio_html(_sim, height=height)


# --------------------------------------------------------------------------- #
# what-if helpers
# --------------------------------------------------------------------------- #
def _real(ctx, sim) -> List[int]:
    """Indices of eluted, non-void analytes in elution order."""
    return [int(i) for i in sim.order if sim.eluted[i] and _fin(sim.t_R[i]) and not _is_void(ctx.analytes[int(i)])]


def _min_rs(ctx, sim) -> float:
    ids = _real(ctx, sim)
    vals = [sim.resolution(ids[k], ids[k + 1]) for k in range(len(ids) - 1)]
    return float(min(vals)) if vals else float("nan")


def _summary(ctx, sim) -> Dict[str, float]:
    ids = _real(ctx, sim)
    _, p = sim.pressure_trace(n=120)
    return {"n": len(ids), "first": float(sim.t_R[ids[0]]) if ids else float("nan"),
            "last": float(sim.t_R[ids[-1]]) if ids else float("nan"),
            "k0_first": float(sim.k0[ids[0]]) if ids else float("nan"),
            "spread": (float(sim.t_R[ids[-1]] - sim.t_R[ids[0]]) if len(ids) > 1 else float("nan")), "rs": _min_rs(ctx, sim), "sigma": float(np.median([sim.sigma_t[i] for i in ids])) * 60.0 if ids else float("nan"),
            "pmax": float(np.max(p))}


def _arrow(a: float, b: float, nd: int = 1, unit: str = "") -> str:
    return f"{a:.{nd}f}{unit} → {b:.{nd}f}{unit}" if _fin(a) and _fin(b) else "n/a"


def _arrow_k(a: float, b: float) -> str:
    return f"{fmt_k(a)} → {fmt_k(b)}" if _fin(a) and _fin(b) else "n/a"


def _count_note(a: Dict[str, float], b: Dict[str, float]) -> str:
    """' Peaks eluting in the run: 2 -> 5.' when the what-if changes how many analytes elute (comparisons then involve different peaks)."""
    return f" Peaks eluting in the run: {int(a['n'])} → {int(b['n'])}." if int(a["n"]) != int(b["n"]) else ""


def _order_of(ctx, sim) -> List[int]:
    return _real(ctx, sim)


@dataclass
class _Experiment:
    title: str
    control: str                  # where in the sidebar
    action: str                   # what to change
    result: str                   # model result (plain text, already escaped)
    watch: str                    # what to look for in the studio
    apply: Optional[Dict] = None  # {sidebar key: value}
    blocked: Optional[str] = None # reason the Apply button is disabled


def _queue(changes: Dict) -> None:
    ss = st.session_state
    ss["studio_undo"] = {k: ss[k] for k in changes if k in ss}
    ss["_pending"] = dict(changes)


def _undo() -> None:
    prev = st.session_state.pop("studio_undo", None)
    if prev:
        st.session_state["_pending"] = prev


def _experiments(ctx) -> List[_Experiment]:
    sim, m = ctx.sim, ctx.method
    base = _summary(ctx, sim)
    linear = method_dev.parse_linear_gradient(m.gradient)
    if linear is not None and not linear.b_end > linear.b_start:
        linear = None
    in_linear_mode = st.session_state.get("grad_mode", "Linear") == "Linear"
    no_lin = "needs a linear gradient: set Program ▸ Linear in the sidebar first."
    out: List[_Experiment] = []

    # 1 -- steeper gradient -------------------------------------------------------------------
    if linear is not None and linear.t_gradient >= 2.0:
        tg2 = max(1.0, round(linear.t_gradient / 2.0, 1))
        m2 = m.replace(gradient=linear.replace(t_gradient=tg2).to_gradient())
        s2 = engine.simulate(m2, ctx.builder(m2))
        r = _summary(ctx, s2)
        res = (f"Model: gradient time {linear.t_gradient:g} → {tg2:g} min. Last peak {_arrow(base['last'], r['last'], 1, ' min')}; "
               f"first-to-last spread {_arrow(base['spread'], r['spread'], 1, ' min')}; smallest Rs {_arrow(base['rs'], r['rs'], 2)}." + _count_note(base, r))
        out.append(_Experiment("1 · Make the gradient steeper", "4 · Gradient & injection ▸ Gradient time (min)", f"set it to {tg2:g} (half)", res,
                               "The colour stripe sweeps through the column twice as fast and k falls twice as quickly, so overall the bands leave closer together; pairs with different S can behave differently (the smallest Rs may even rise).",
                               {"b0": linear.b_start, "b1": linear.b_end, "tg": tg2, "hold0": linear.initial_hold, "hold1": linear.final_hold},
                               None if in_linear_mode else no_lin))
    else:
        out.append(_Experiment("1 · Make the gradient steeper", "4 · Gradient & injection ▸ Gradient time (min)", "halve it", no_lin.capitalize(),
                               "The colour stripe sweeps through the column faster and the bands leave closer together.", None, no_lin))

    # 2 -- additive -----------------------------------------------------------------------------
    new_add = "FA_0.1" if ctx.cond.additive != "FA_0.1" else "TFA_0.1"
    old_lab = phases.ADDITIVES.get(ctx.cond.additive, {}).get("label", ctx.cond.additive)
    new_lab = phases.ADDITIVES.get(new_add, {}).get("label", new_add)
    try:
        cond2 = dataclasses.replace(ctx.cond, additive=new_add)
        s2 = engine.simulate(m, cmp.build_analytes(ctx.compounds, cond2, ctx.detect_nm))
        ids = _real(ctx, sim)
        both = [i for i in ids if sim.eluted[i] and s2.eluted[i]]
        if both:
            d = np.array([s2.t_R[i] - sim.t_R[i] for i in both])
            swap = _order_of(ctx, sim) != _order_of(ctx, s2)
            if float(np.max(np.abs(d))) < 0.005:
                res = f"Model: {old_lab} → {new_lab}. No peak moves by more than 0.01 min: none of these analytes responds to this additive in the model."
            else:
                res = (f"Model: {old_lab} → {new_lab}. Peaks move by {d.mean():+.2f} min on average ({d.min():+.2f} to {d.max():+.2f}); "
                       f"the elution order {'changes' if swap else 'stays the same'}.")
        else:
            res = f"Model: {old_lab} → {new_lab}; no peak elutes in both cases, so there is nothing to compare."
    except Exception as exc:  # noqa: BLE001 - what-if only
        res = f"The what-if could not be computed ({exc})."
    weak = new_add == "FA_0.1"
    out.append(_Experiment(
        "2 · Swap the ion-pairing additive", "3 · Mobile phase ▸ Additive", f"choose {new_lab}", res,
        ("Formic acid pairs only weakly with positively charged groups (Lys, Arg, His, N-terminus), so basic peptides lose retention; neutral molecules barely react. "
         "Real peaks in formic acid are also often broader - the model does not include that." if weak else
         "TFA pairs strongly with positively charged groups, so basic peptides gain retention; neutral molecules barely react."),
        {"additive": new_add} if new_add in phases.ADDITIVES else None))

    # 3 -- temperature ----------------------------------------------------------------------------
    t_now = float(m.temp_C)
    t_max = float(phases.COLUMNS.get(ctx.column_key, {}).get("max_temp_C", 60.0))
    t_new = t_now + 20.0 if t_now + 20.0 <= t_max else t_now - 20.0
    if t_new < 15.0:
        t_new = min(t_now + 5.0, t_max) if t_now + 5.0 <= t_max else max(15.0, t_now - 5.0)
    try:
        m2 = m.replace(temp_C=t_new)
        s2 = engine.simulate(m2, ctx.builder(m2))
        a, b = _summary(ctx, sim), _summary(ctx, s2)
        res = (f"Model: {t_now:g} → {t_new:g} °C. Last peak {_arrow(a['last'], b['last'], 1, ' min')}; median peak σ {_arrow(a['sigma'], b['sigma'], 1, ' s')}; "
               f"column pressure {_arrow(a['pmax'], b['pmax'], 0, ' bar')}." + _count_note(a, b))
    except Exception as exc:  # noqa: BLE001
        res = f"The what-if could not be computed ({exc})."
    out.append(_Experiment(
        f"3 · {'Raise' if t_new > t_now else 'Lower'} the temperature", "2 · Column & instrument ▸ Temperature (°C)", f"set it to {t_new:g}", res,
        "Warmer eluent has lower k (bands leave earlier), lower viscosity (less pressure) and faster diffusion (narrower peaks, most for large solutes); "
        "selectivity can shift too." if t_new > t_now else
        "Cooler eluent has higher k (bands leave later), higher viscosity (more pressure) and slower diffusion (wider peaks, most for large solutes).",
        {"temp_C": t_new}))

    # 4 -- start %B ---------------------------------------------------------------------------------
    if linear is not None:
        ids = _real(ctx, sim)
        first_pct = min((float(sim.pct_b_e[i]) for i in ids), default=float("nan"))
        target = round(first_pct - 6.0) if _fin(first_pct) else linear.b_start + 10.0
        b0 = target if target > linear.b_start + 2.0 else linear.b_start + 10.0
        b0 = float(min(max(b0, linear.b_start + 2.0), linear.b_end - 10.0))
        if b0 > linear.b_start:
            slope = (linear.b_end - linear.b_start) / linear.t_gradient
            tg2 = round((linear.b_end - b0) / slope, 1)
            g2 = linear.replace(b_start=b0, t_gradient=tg2).to_gradient()
            m2 = m.replace(gradient=g2)
            s2 = engine.simulate(m2, ctx.builder(m2))
            a, b = _summary(ctx, sim), _summary(ctx, s2)
            res = (f"Model: start {linear.b_start:g} → {b0:g} %B at the same slope (gradient time {linear.t_gradient:g} → {tg2:g} min). "
                   f"Last peak {_arrow(a['last'], b['last'], 1, ' min')}; k at start of the first peak {_arrow_k(a['k0_first'], b['k0_first'])}; "
                   f"smallest Rs {_arrow(a['rs'], b['rs'], 2)}." + _count_note(a, b))
            out.append(_Experiment(
                "4 · Move the starting %B", "4 · Gradient & injection ▸ Start %B and Gradient time", f"set Start %B to {b0:g} and Gradient time to {tg2:g}", res,
                "The stripe starts out less blue and the first band is held less tightly at the head (smaller k at start); the unused front of the gradient disappears.",
                {"b0": b0, "b1": linear.b_end, "tg": tg2, "hold0": linear.initial_hold, "hold1": linear.final_hold},
                None if in_linear_mode else no_lin))
            return out
    why = no_lin.capitalize() if linear is None else "The gradient range is too narrow (End %B is less than 12 %B above Start %B) to move the start."
    out.append(_Experiment("4 · Move the starting %B", "4 · Gradient & injection ▸ Start %B", "raise it towards the first peak's elution %B", why,
                           "The stripe starts out less blue and the first band is held less tightly at the head.", None,
                           no_lin if linear is None else "no room to raise the start"))
    return out


_GRID = "display:grid;grid-template-columns:repeat(auto-fit,minmax({min}px,1fr));gap:12px"


def _try_this(ctx) -> None:
    st.markdown(section_title("Try this: four experiments"), unsafe_allow_html=True)
    st.caption("Each card is a what-if computed with the engine for your current sample. Press its Apply button to send the change to the sidebar, "
               "then press Play in the studio above.")
    exps = _experiments(ctx)
    cards = []
    for e in exps:
        body = (f'<p style="margin:0 0 5px"><b>Sidebar:</b> {_esc(e.control)} - {_esc(e.action)}.</p>'
                f'<p style="margin:0 0 5px">{_esc(e.result)}</p>'
                f'<p class="caption-note" style="margin:0"><b>Watch for:</b> {_esc(e.watch)}</p>')
        cards.append(card(e.title, body))
    st.markdown(f'<div style="{_GRID.format(min=420)}">' + "".join(cards) + "</div>", unsafe_allow_html=True)   # 2 x 2 when wide, stacked when narrow
    cols = st.columns(len(exps))
    for col, e in zip(cols, exps):
        n = e.title.split(" ", 1)[0]
        col.button(f"Apply {n}", key=f"studio_apply_{n}", on_click=_queue, args=(e.apply or {},), disabled=e.apply is None or e.blocked is not None,
                   help=e.blocked or f"Send experiment {n} ({e.title[4:]}) to the sidebar.", width="stretch")
    if st.session_state.get("studio_undo"):
        st.button("Undo the last change", key="studio_undo_btn", on_click=_undo,
                  help="Restores the sidebar values from before the last Apply.")
    st.caption("Model note: these are teaching-grade model results. The sign and rough size of each effect are physically sensible; the exact numbers need your own runs.")


def _embed(page: str, height: int) -> None:
    """Show the self-contained studio page in an iframe.

    The page sizes its root as ``min(100vh, <height>px)`` and switches to a single stacked column (``height:auto``, about 1150 px) when the
    frame is narrower than 760 px.  A fixed-height frame would therefore crop the stacked layout on narrow screens.  With ``st.iframe`` the frame
    can follow the page's own height instead: the ``100vh`` clause is dropped (otherwise the frame height and the page height would chase each
    other) and the frame is sized to its content.  Older Streamlit versions without ``st.iframe`` get the classic fixed-height
    ``components.v1.html`` (scrolling off)."""
    if os.environ.get("RPLC_STUDIO_LEGACY_IFRAME") != "1" and hasattr(st, "iframe"):
        try:
            st.iframe(page.replace(f"min(100vh,{height}px)", f"{height}px"), height="content")
            return
        except Exception:  # noqa: BLE001 - fall through to the legacy embed
            pass
    components.html(page, height=height, scrolling=False)


# --------------------------------------------------------------------------- #
def _read_card(title: str, body: str) -> str:
    return f'<div class="card"><h4>{_esc(title)}</h4><p style="margin:0">{body}</p></div>'


def _how_to_read() -> None:
    st.markdown(section_title("How to read it"), unsafe_allow_html=True)
    cards = [
        _read_card("Colour = organic fraction", "The stripe along the column is the mobile-phase composition: darker teal means more organic solvent (higher %B). "
                   "It changes with time because the gradient front enters at the inlet and is carried along with the flow."),
        _read_card("Band = where the molecules are", "Each coloured hump is one analyte's molecules spread along the column. While k is large it sits almost still at the head; "
                   "as k falls it is carried towards the outlet, and its width grows with distance (model dispersion)."),
        _read_card("Trace = what the detector sees", "The chromatogram under the column builds up as bands cross the outlet. The cursor shows the "
                   "animation time; a peak is the band's spread in time as it leaves."),
    ]
    st.markdown(f'<div style="{_GRID.format(min=240)}">' + "".join(cards) + "</div>", unsafe_allow_html=True)


def _animation_note(ctx) -> None:
    sim = ctx.sim
    n, ne = len(ctx.analytes), int(np.sum(sim.eluted))
    if ne == 0:
        st.markdown(callout("warn", "Nothing elutes within this run",
                            f"All {n} analyte(s) stay in the column for the whole {sim.run_time:g} min, so the bands creep forward but never reach the outlet and the trace stays flat. "
                            "Raise <i>End %B</i> or the final hold, or lengthen the run (sidebar ▸ 4 · Gradient &amp; injection)."), unsafe_allow_html=True)
    elif ne < n:
        gone = [a.name for i, a in enumerate(ctx.analytes) if not sim.eluted[i]]
        shown = ", ".join(_esc(g) for g in gone[:4]) + (f" and {len(gone) - 4} more" if len(gone) > 4 else "")
        st.markdown(callout("info", f"{n - ne} of {n} analytes do not elute in {sim.run_time:g} min",
                            f"{shown} stay in the column (greyed in the list on the right)."), unsafe_allow_html=True)
    if n > 12:
        st.caption(f"With {n} analytes the list on the right scrolls; click a name to follow its band.")


# --------------------------------------------------------------------------- #
def render(ctx) -> None:
    st.markdown(section_title("Inside the column"), unsafe_allow_html=True)
    st.markdown(
        '<div class="caption-note"><b>What to notice:</b> press <b>Play</b>. Bands with a large k hardly move until the gradient front reaches them; '
        'each is released when the local %B has made its k small enough. Weakly retained analytes start travelling at once. Click a band or a name to follow it; '
        'keyboard: Space = play/pause, arrow keys = step, Home = reset.</div>', unsafe_allow_html=True)
    _how_to_read()
    _animation_note(ctx)
    try:
        page = _studio_html(_sim_key(ctx.sim), STUDIO_HEIGHT, ctx.sim)
        _embed(page, STUDIO_HEIGHT)
    except Exception as exc:  # noqa: BLE001 - never take the app down
        st.error(f"The interactive studio could not be built for this method: {exc}")
    st.caption("Model note: retention follows the exact LSS migration of the engine; widths and heights are teaching-grade estimates, and the drawing of particles and bristles is schematic.")

    _try_this(ctx)

    with st.expander("What the column and system volumes do"):
        st.markdown(viz.svg_system_flow(ctx.method), unsafe_allow_html=True)
    with st.expander("The retention mechanism in one picture"):
        st.markdown(viz.svg_retention_mechanism(), unsafe_allow_html=True)
    with st.expander("How the animation is computed"):
        st.markdown(
            "The column is a line from the inlet (x = 0) to the outlet (x = 1). A piece of mobile phase that is at position x at time t entered the column "
            "at time s = t − t₀·x, so its composition is the inlet composition φ(t − t₀·x), delayed by the dwell time; that is the colour map. "
            "A band moves at dx/dt = 1/(t₀ (1 + k)), where k = 10^(log k<sub>w</sub> − S·φ) is set by the composition φ at the band's own position; "
            "integrating this is exact for the LSS model, and the engine does it analytically for each straight segment of the gradient. "
            "The width of each band comes from the dispersion integral of a Knox-type plate height along its path, which already contains gradient compression. "
            "All of it is teaching-grade: the parameters log k<sub>w</sub> and S are model estimates, and particle size, bristle length and outlet tube in the drawing are schematic.",
            unsafe_allow_html=True)
