"""
RP-HPLC Studio - an interactive, offline reversed-phase HPLC simulator and method-development lab.

Sibling of ProPurify Studio.  Sequence / structure / logP in -> chromatogram, band migration inside the
column, method development and teaching content out.  All predictions are teaching-grade physical models
(Linear-Solvent-Strength gradient theory + additive retention models) - see the "Validation & scope" tab.

Run:  cd rphplc_studio && streamlit run app.py
"""

from __future__ import annotations

import html
import importlib
import os
import sys
import traceback

_APP_ROOT = os.path.dirname(os.path.abspath(__file__))
if _APP_ROOT not in sys.path:
    sys.path.insert(0, _APP_ROOT)

import streamlit as st  # noqa: E402

st.set_page_config(
    page_title="RP-HPLC Studio | Reversed-Phase HPLC Simulator & Method Lab",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="auto",
    menu_items={},
)

import numpy as np  # noqa: E402

from ui import CSS, callout, hero, kpi_grid, pills  # noqa: E402
from ui.build import build_ctx  # noqa: E402
from ui.sidebar import KIND_LABEL, render_sidebar  # noqa: E402

st.markdown(CSS, unsafe_allow_html=True)

TABS = [
    ("📈 Chromatogram", "tabs.chromatogram"),
    ("🔬 Inside the column", "tabs.studio"),
    ("🧠 How RP-HPLC works", "tabs.principles"),
    ("🎛️ Method development", "tabs.develop"),
    ("⚙️ Column & hardware", "tabs.hardware"),
    ("📚 Learn & troubleshoot", "tabs.learn_tab"),
    ("✅ Validation & scope", "tabs.validation"),
]


def _glance(ctx) -> str:
    m, c = ctx.method, ctx.method.column
    g = m.gradient
    names = ", ".join(x.name for x in ctx.compounds[:4]) + (f" +{len(ctx.compounds) - 4} more" if len(ctx.compounds) > 4 else "")
    ramp = g.ramp_time()
    b_lo, b_hi = float(np.min([p[1] for p in g.points])), float(np.max([p[1] for p in g.points]))
    slope = f"{(b_hi - b_lo) / ramp:.2f} %B/min" if ramp > 0 else "isocratic"
    return pills([
        (f"{KIND_LABEL.get(ctx.sample_kind, ctx.sample_kind)}: {names}", "teal"),
        (f"{c.length_mm:g} × {c.id_mm:g} mm · {c.dp_um:g} µm · {c.pore_A:g} Å · {c.ligand}", "indigo"),
        (f"{m.flow_mL_min:g} mL/min · {m.temp_C:g} °C", "indigo"),
        (f"{b_lo:g}→{b_hi:g} %B in {ramp:g} min ({slope})", "amber"),
        (f"{ctx.cond.organic} / {ctx.cond.additive.replace('_', ' ')}", "amber"),
        (f"detect {ctx.detect_nm:g} nm", ""),
    ])


def _kpis(ctx) -> str:
    sim, m = ctx.sim, ctx.method
    _, p = sim.pressure_trace()
    pmax = float(np.max(p))
    plim = None
    try:
        from rplc import phases
        plim = phases.COLUMNS[ctx.column_key].get("max_pressure_bar")
    except Exception:  # noqa: BLE001
        pass
    p_col = "red" if (plim and pmax > plim) else ("amber" if (plim and pmax > 0.8 * plim) else "green")
    crit = sim.critical_pair()
    if crit is not None:
        rs = sim.min_rs
        rs_sub = html.escape(f"{ctx.analytes[crit[0]].name} / {ctx.analytes[crit[1]].name}")   # user-supplied names: escape
        rs_col = "green" if rs >= 1.5 else ("amber" if rs >= 1.0 else "red")
        rs_val = f"{rs:.2f}"
    else:
        rs_val, rs_sub, rs_col = "n/a", "need ≥ 2 eluted peaks", "slate"
    el = sim.eluted
    if el.any():
        win = f"{sim.t_R[el].min():.1f}–{sim.t_R[el].max():.1f}"
        win_sub = f"{int(el.sum())} of {len(el)} eluted in {sim.run_time:.0f} min run"
    else:
        win, win_sub = "none", "nothing eluted - extend or steepen the gradient"
    return kpi_grid([
        ("Dead time t₀", f"{m.t0_min:.2f}", "min", f"V₀ = {m.column.v0_mL:.2f} mL · u₀ = {m.u0_cm_s * 10:.1f} mm/s", "teal"),
        ("Dwell time", f"{m.t_dwell_min:.2f}", "min", f"{m.dwell_mL:.2f} mL = {m.t_dwell_min / max(m.t0_min, 1e-9):.2f} × t₀", "amber"),
        ("Elution window", win, "min", win_sub, "indigo"),
        ("Peak capacity", f"{sim.peak_capacity:.0f}", "", "gradient estimate, 4σ peaks", "teal"),
        ("Critical Rs", rs_val, "", rs_sub, rs_col),
        ("Max pressure", f"{pmax:.0f}", "bar", (f"limit {plim:g} bar" if plim else "model estimate ±30 %"), p_col),
    ])


def _safe_render(modname: str, ctx):
    try:
        mod = importlib.import_module(modname)
        mod.render(ctx)
    except ModuleNotFoundError as exc:
        if exc.name == modname:
            st.info(f"This tab ({modname}) is not available in this build.")
        else:
            st.error(f"Missing dependency while loading {modname}: {exc}")
    except Exception as exc:  # noqa: BLE001 - one broken tab must not take down the app
        st.error(f"This tab hit an unexpected error: {exc}")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())


def main():
    settings = render_sidebar()
    st.markdown(hero(
        "Reversed-phase HPLC · peptides · proteins · small molecules",
        "RP-HPLC Studio",
        "See <b>why</b> molecules separate on a C18/C4 column: simulate a gradient run, watch bands move through the column, "
        "tune the method, and learn the theory behind each knob. Built on exact <b>Linear-Solvent-Strength</b> gradient theory "
        "with sequence-based peptide retention and logP/pKa-based small-molecule retention. "
        "<b>Teaching-grade estimates</b> - always confirm with your own runs.",
    ), unsafe_allow_html=True)

    try:
        ctx = build_ctx(settings)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not simulate this method: {exc}")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())
        return
    if not settings.compounds:
        st.markdown(callout("warn", "No compounds selected", "Pick a starter mix or add compounds in the sidebar."), unsafe_allow_html=True)
        return

    st.markdown(_glance(ctx), unsafe_allow_html=True)
    st.markdown(_kpis(ctx), unsafe_allow_html=True)

    adv = [a for a in ctx.advisories if getattr(a, "level", "") in ("error", "warn")]
    if adv:
        worst = "error" if any(a.level == "error" for a in adv) else "warn"
        with st.expander(f"{'⛔' if worst == 'error' else '⚠️'} {len(adv)} method alert{'s' if len(adv) != 1 else ''} - click to review", expanded=(worst == "error")):
            for a in adv:
                st.markdown(callout(a.level, a.title, html.escape(a.detail)), unsafe_allow_html=True)   # advisor text echoes compound names
    elif ctx.advisories:
        notes = [a for a in ctx.advisories if getattr(a, "level", "") == "info"]
        oks = [a for a in ctx.advisories if getattr(a, "level", "") == "ok"]
        if oks and not notes:
            st.markdown(callout("ok", oks[0].title, html.escape(oks[0].detail)), unsafe_allow_html=True)
        elif notes:
            st.caption(f"ℹ️ {len(notes)} note{'s' if len(notes) != 1 else ''} about this method (for example: {notes[0].title}). "
                       "See Learn & troubleshoot ▸ Method advisor.")

    tabs = st.tabs([t for t, _ in TABS])
    for tab, (_, mod) in zip(tabs, TABS):
        with tab:
            _safe_render(mod, ctx)

    st.markdown(
        '<div class="caption-note" style="margin-top:18px">RP-HPLC Studio is an educational and planning tool. Retention, widths and '
        'pressures are model estimates, not measurements or vendor specifications. Companion to ProPurify Studio.</div>',
        unsafe_allow_html=True,
    )


main()
