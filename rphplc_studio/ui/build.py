"""Settings -> Ctx (conditions, method, analytes, simulation, advisories)."""
from __future__ import annotations

import dataclasses
from typing import Optional, Tuple

import numpy as np
import streamlit as st

from rplc import compounds as cmp
from rplc import engine, learn, phases
from rplc.phases import Conditions

from .context import Ctx
from .sidebar import Settings


TARGET_MAX_HEIGHT_MAU = 400.0        # auto-scaled tallest peak (UV detectors are typically linear to ~1-2 AU)


def build_method(s: Settings) -> engine.Method:
    method = phases.make_method(
        s.column_key, s.instrument_key, gradient=s.gradient, flow_mL_min=s.flow_mL_min, temp_C=s.temp_C,
        organic=s.organic, additive=s.additive, detect_nm=s.detect_nm, inj_uL=s.inj_uL,
        sample_phi=s.sample_phi, phi_B=s.phi_B, run_time_min=s.run_time_min,
    )
    col = method.column
    if s.column_overrides:
        col = dataclasses.replace(col, **s.column_overrides)
    return method.replace(column=col, dwell_mL=s.dwell_mL, phi_A=s.phi_A)


def build_ctx(s: Settings) -> Ctx:
    cal: Tuple[float, float] = tuple(st.session_state.get("cal", (1.0, 0.0)))  # set by the Method-development tab
    ligand = phases.COLUMNS[s.column_key]["column"].get("ligand", "C18")
    cond = Conditions(ligand=ligand, organic=s.organic, additive=s.additive, temp_C=s.temp_C, cal=cal)
    method = build_method(s)
    cmp.assign_colors(s.compounds)
    builder = cmp.make_builder(s.compounds, cond, s.detect_nm)
    analytes = builder(method)
    sim = engine.simulate(method, analytes)
    amount_scale = 1.0
    if s.autoscale:
        real = [i for i, c in enumerate(s.compounds) if not c.meta.get("void_marker")]
        hmax = float(np.max(sim.height_mAU[real])) if real else 0.0
        if np.isfinite(hmax) and hmax > 0:
            amount_scale = TARGET_MAX_HEIGHT_MAU / hmax     # heights are linear in amount, widths are not affected
            for c in s.compounds:
                c.amount_nmol = float(c.amount_nmol) * amount_scale
            analytes = builder(method)
            sim = engine.simulate(method, analytes)
    ctx = Ctx(sample_kind=s.sample_kind, compounds=s.compounds, cond=cond, method=method, detect_nm=s.detect_nm,
              analytes=analytes, sim=sim, column_key=s.column_key, instrument_key=s.instrument_key, builder=builder)
    try:
        ctx.advisories = learn.advise(method, sim, cond, s.compounds, s.detect_nm, column_key=s.column_key,
                                      instrument_key=s.instrument_key)
    except Exception as exc:  # noqa: BLE001 - advisor must never take the app down
        ctx.advisories = []
        ctx.notes["advisor_error"] = str(exc)
    ctx.notes["noise"] = s.noise
    ctx.notes["amount_scale"] = amount_scale
    ctx.notes["autoscale"] = s.autoscale
    return ctx
