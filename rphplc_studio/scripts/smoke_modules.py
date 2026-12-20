#!/usr/bin/env python
"""Integration smoke test for the RP-HPLC Studio modules (phases, peptides, smallmol, method_dev, viz, learn).

Exercises the FULL chain that the app uses, on real library content:

    library compounds (peptide / protein starter mixes, small-molecule mixes)
      -> Conditions (ligand x organic x additive)          phases
      -> phases.make_method(column preset, instrument)     phases
      -> compounds.build_analytes -> engine.simulate       compounds + peptides/smallmol + engine
      -> viz (every fig_* / svg_* function, column_studio_html)
      -> learn.advise
      -> method_dev (scouting_runs, fit_lss recovery, sweep_2d, optimize_gradient, focused_gradient, scale_up)
      -> peptides.calibrate round trip

Stages (a PASS/FAIL line each):
    catalogue    schema / key contract of the phases, peptides, smallmol and learn catalogues
    matrix       every (mix x ligand x organic x additive) combination valid for the sample kind (~1300 chains)
    columns      every COLUMNS preset on a matching mix at its default conditions (+ pressure consistency)
    sample       builds the deep-test sample (>= 12 combos covering every additive, organic and ligand)
    viz          every fig_* / svg_* function and column_studio_html on the sample
    advise       learn.advise on the sample + targeted trigger cases (a swallowed rule exception is a FAIL)
    method_dev   scouting + LSS fit recovery + sweep_2d + optimize_gradient + focused_gradient + scale_up
    calibrate    peptides.calibrate round trip (known alpha, beta recovered; error paths)
    physics      monotonicity / ordering invariants across modules (see --strict)
    realism      prints the REALISM TABLE for four reference scenarios (plausibility notes are WARN lines)
    budget       total wall time < 90 s

Exit status is non-zero on any exception, on NaN/inf in a numeric output that is not documented as
"may be NaN" (``rs_next`` of the last peak, infeasible cells of a sweep, undefined LSS fits), on a violated
contract, or when the run exceeds the time budget.  Soft plausibility findings are printed as WARN and only
turn into failures with ``--strict``.

Run from ``rphplc_studio/``::

    PYTHONPATH=. python scripts/smoke_modules.py [--strict] [--quick] [--only STAGE[,STAGE...]]
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
import io
import math
import os
import re
import sys
import time
import traceback
import warnings
import xml.etree.ElementTree as ET
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import plotly.graph_objects as go  # noqa: E402
import plotly.io as pio  # noqa: E402

try:  # the app imports streamlit before any figure is built; doing the same makes viz run under the SAME plotly default
    import streamlit  # noqa: F401,E402   # template ('streamlit') that the app will use (importing streamlit changes it)
except ImportError:                                                                  # pragma: no cover
    streamlit = None


def _quiet_streamlit() -> None:
    """Streamlit logs 'missing ScriptRunContext' warnings in bare mode (this script is not run by `streamlit run`)."""
    import logging
    for name in list(logging.root.manager.loggerDict):
        if name == "streamlit" or name.startswith("streamlit."):
            lg = logging.getLogger(name)
            lg.setLevel(logging.CRITICAL)
            lg.disabled = True


_quiet_streamlit()

from rplc import compounds as cmp  # noqa: E402
from rplc import engine, learn, method_dev, peptides, phases, smallmol, viz  # noqa: E402
from rplc.phases import Conditions  # noqa: E402

TIME_BUDGET_S = 90.0
KINDS = ("peptide", "protein", "small")
# per-kind defaults (mirror ui/sidebar.KIND_DEFAULTS): temperature degC, %B start/end, gradient time min, detection nm
KIND_DEFAULTS = {
    "peptide": dict(temp=40.0, b0=5.0, b1=65.0, tg=30.0, detect=214.0),
    "protein": dict(temp=60.0, b0=5.0, b1=95.0, tg=30.0, detect=214.0),
    "small": dict(temp=30.0, b0=5.0, b1=95.0, tg=20.0, detect=254.0),
}
DETECT_ROTATION = (214.0, 220.0, 254.0, 280.0, 210.0)


# =========================================================================== #
# Tiny test framework (stage objects collect findings; nothing aborts the run)
# =========================================================================== #
class Stage:
    """Collects failures / warnings of one stage; repeated messages are counted, not repeated."""

    def __init__(self, name: str):
        self.name = name
        self.errors: Dict[str, List[Any]] = {}
        self.warns: Dict[str, List[Any]] = {}
        self.notes: List[str] = []
        self.seconds = 0.0
        self.strict = False

    @staticmethod
    def _add(store: Dict[str, List[Any]], msg: str, ctx: str) -> None:
        if msg in store:
            store[msg][0] += 1
        else:
            store[msg] = [1, ctx]

    def fail(self, msg: str, ctx: str = "") -> None:
        self._add(self.errors, msg, ctx)

    def warn(self, msg: str, ctx: str = "") -> None:
        self._add(self.warns, msg, ctx)

    def note(self, msg: str) -> None:
        self.notes.append(msg)

    def check(self, ok: Any, msg: str, ctx: str = "") -> bool:
        if not bool(ok):
            self.fail(msg, ctx)
        return bool(ok)

    def finite(self, value: Any, what: str, ctx: str = "", allow_nan: bool = False) -> bool:
        """Fail if ``value`` (scalar / array / nested list) contains inf (always) or NaN (unless allow_nan)."""
        try:
            arr = np.asarray(value, dtype=float)
        except (TypeError, ValueError):
            return True                                           # not numeric (strings etc.): nothing to check
        bad_inf = bool(np.isinf(arr).any())
        bad_nan = bool(np.isnan(arr).any()) and not allow_nan
        if bad_inf or bad_nan:
            kind = "inf" if bad_inf else "NaN"
            self.fail(f"non-finite ({kind}) in {what}", ctx)
            return False
        return True

    @property
    def failed(self) -> bool:
        return bool(self.errors) or (self.strict and bool(self.warns))


def _fmt_block(store: Dict[str, List[Any]], tag: str, limit: int = 14) -> List[str]:
    lines = []
    for i, (msg, (n, ctx)) in enumerate(store.items()):
        if i >= limit:
            lines.append(f"      ... {len(store) - limit} more distinct {tag} messages")
            break
        lines.append(f"      {tag}: {msg}" + (f"   [x{n}; e.g. {ctx}]" if ctx else (f"   [x{n}]" if n > 1 else "")))
    return lines


RESULTS: List[Stage] = []
STATE: Dict[str, Any] = {}


def run_stage(name: str, fn: Callable[[Stage], None], strict: bool) -> Stage:
    st = Stage(name)
    st.strict = strict
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        try:
            fn(st)
        except Exception as exc:  # noqa: BLE001 - the whole point is to report every exception
            tb = traceback.extract_tb(exc.__traceback__)
            where = " <- ".join(f"{os.path.basename(f.filename)}:{f.lineno}({f.name})" for f in tb[-4:][::-1])
            st.fail(f"EXCEPTION {type(exc).__name__}: {exc}", where)
    # numpy / python warnings raised inside the stage are latent NaN/overflow sources
    seen: Dict[str, int] = {}
    for w in wlist:
        cat = w.category.__name__
        if issubclass(w.category, (RuntimeWarning, FutureWarning, DeprecationWarning)) or "rplc" in str(w.filename):
            key = f"{cat}: {str(w.message)[:90]} @ {os.path.basename(str(w.filename))}:{w.lineno}"
            seen[key] = seen.get(key, 0) + 1
    for key, n in seen.items():
        st.warn(f"python warning {key}", f"x{n}")
    st.seconds = time.perf_counter() - t0
    RESULTS.append(st)
    status = "FAIL" if st.failed else "PASS"
    extra = ""
    if st.warns and not st.failed:
        extra = f"  ({len(st.warns)} warning type{'s' if len(st.warns) != 1 else ''})"
    print(f"[{status}] {name:<11s} {st.seconds:6.2f} s{extra}")
    for n in st.notes:
        print(f"      {n}")
    for line in _fmt_block(st.errors, "ERROR"):
        print(line)
    for line in _fmt_block(st.warns, "WARN "):
        print(line)
    sys.stdout.flush()
    return st


# =========================================================================== #
# Helpers shared by the stages
# =========================================================================== #
def _decode_plotly(v: Any) -> Any:
    """Plotly >= 6 stores numeric arrays as {'dtype':..., 'bdata': base64}; decode to numpy."""
    if isinstance(v, dict) and "bdata" in v and "dtype" in v:
        a = np.frombuffer(base64.b64decode(v["bdata"]), dtype=np.dtype(v["dtype"]))
        if "shape" in v:
            a = a.reshape([int(s) for s in str(v["shape"]).split(",")])
        return a
    return v


def scan_figure(fig: go.Figure) -> Dict[str, Tuple[int, int]]:
    """{path: (n_nan, n_inf)} for every numeric array / number in the figure (traces, layout ranges, shapes,
    annotations).  Heatmap/contour ``z`` NaN are reported too; the caller decides what is allowed."""
    out: Dict[str, Tuple[int, int]] = {}

    def visit(obj: Any, path: str) -> None:
        obj = _decode_plotly(obj)
        if isinstance(obj, dict):
            for k, v in obj.items():
                visit(v, f"{path}.{k}" if path else str(k))
        elif isinstance(obj, (list, tuple)):
            if obj and all(isinstance(x, (int, float, np.number)) and not isinstance(x, bool) for x in obj):
                a = np.asarray(obj, dtype=float)
                n_nan, n_inf = int(np.isnan(a).sum()), int(np.isinf(a).sum())
                if n_nan or n_inf:
                    out[path] = (n_nan, n_inf)
            else:
                for i, v in enumerate(obj):
                    visit(v, f"{path}[{i}]")
        elif isinstance(obj, np.ndarray):
            if obj.dtype.kind in "fc":
                n_nan, n_inf = int(np.isnan(obj).sum()), int(np.isinf(obj).sum())
                if n_nan or n_inf:
                    out[path] = (n_nan, n_inf)
            elif obj.dtype.kind == "O":
                for i, v in enumerate(obj.ravel().tolist()):
                    visit(v, f"{path}[{i}]")
        elif isinstance(obj, float):
            if math.isnan(obj):
                out[path] = (1, 0)
            elif math.isinf(obj):
                out[path] = (0, 1)

    visit(fig.to_dict(), "")
    return out


def valid_ligands(kind: str) -> List[str]:
    """Ligands for which at least one COLUMNS preset accepts this sample kind."""
    return sorted({v["column"]["ligand"] for v in phases.COLUMNS.values() if kind in v["sample_kinds"]})


def columns_for(kind: str, ligand: str) -> List[str]:
    return [k for k, v in phases.COLUMNS.items() if kind in v["sample_kinds"] and v["column"]["ligand"] == ligand]


def all_mixes() -> List[Dict[str, Any]]:
    mixes = []
    for label, names in peptides.STARTER_MIXES.items():
        mixes.append(dict(label=label, kind=peptides.STARTER_MIX_KINDS[label], names=list(names),
                          lib=peptides.library_compound))
    for label, names in smallmol.MIXES.items():
        mixes.append(dict(label=label, kind="small", names=list(names), lib=smallmol.library_compound))
    return mixes


def default_gradient(kind: str, final_hold: float = 3.0) -> engine.Gradient:
    d = KIND_DEFAULTS[kind]
    return engine.Gradient.linear(d["b0"], d["b1"], d["tg"], final_hold=final_hold)


def build_case(mix: Dict[str, Any], ligand: str, organic: str, additive: str, column_key: str,
               detect_nm: Optional[float] = None, temp_C: Optional[float] = None,
               compounds: Optional[list] = None, gradient: Optional[engine.Gradient] = None,
               instrument_key: Optional[str] = None, flow: Optional[float] = None) -> Dict[str, Any]:
    """The chain the app runs: mix -> compounds -> Conditions -> Method -> analytes -> Simulation."""
    kind = mix["kind"]
    kd = KIND_DEFAULTS[kind]
    detect = float(kd["detect"] if detect_nm is None else detect_nm)
    temp = float(kd["temp"] if temp_C is None else temp_C)
    comps = compounds if compounds is not None else [mix["lib"](n) for n in mix["names"]]
    cmp.assign_colors(comps)
    inst = instrument_key or phases.COLUMNS[column_key]["instrument"]
    cond = Conditions(ligand=ligand, organic=organic, additive=additive, temp_C=temp)
    method = phases.make_method(column_key, inst, gradient=gradient or default_gradient(kind), flow_mL_min=flow,
                                temp_C=temp, organic=organic, additive=additive, detect_nm=detect)
    analytes = cmp.build_analytes(comps, cond, detect)
    sim = engine.simulate(method, analytes)
    return dict(mix=mix, kind=kind, comps=comps, cond=cond, method=method, analytes=analytes, sim=sim,
                column_key=column_key, instrument_key=inst, detect=detect, ligand=ligand, organic=organic,
                additive=additive, builder=cmp.make_builder(comps, cond, detect))


SIM_ARRAYS = ("t_R", "s_e", "phi_e", "pct_b_e", "k0", "k_e", "sigma_col", "sigma_inj", "sigma_g", "tau_tail",
              "sigma_t", "w4", "area_mAU_min", "height_mAU", "h_eff", "N_app")


def check_simulation(st: Stage, sim: engine.Simulation, ctx: str) -> None:
    for name in SIM_ARRAYS:
        st.finite(getattr(sim, name), f"Simulation.{name}", ctx)
    st.finite([sim.t0, sim.t_dwell, sim.sigma_ec, sim.sigma_det, sim.peak_capacity], "Simulation scalars", ctx)
    # rs_next: NaN only for the last-eluting peak
    rs = np.asarray(sim.rs_next, dtype=float)
    last = int(sim.order[-1])
    mask = np.ones(rs.size, dtype=bool)
    mask[last] = False
    st.finite(rs[mask], "Simulation.rs_next (all but the last peak)", ctx)
    st.check(np.isinf(rs).sum() == 0, "Simulation.rs_next contains inf", ctx)
    st.check(np.all(sim.t_R >= sim.t0 * (1 - 1e-9)), "t_R < t0", ctx)
    st.check(np.all(sim.sigma_t > 0), "sigma_t <= 0", ctx)


def check_analytes(st: Stage, analytes: Sequence[engine.Analyte], comps: Sequence[cmp.Compound], ctx: str) -> None:
    st.check(len(analytes) == len(comps), "build_analytes returned a different number of analytes", ctx)
    for a, c in zip(analytes, comps):
        st.finite([a.log_kw, a.S, a.mw, a.amount_nmol, a.epsilon, a.tailing_s], f"Analyte {a.name} fields", ctx)
        st.check(a.name == c.name and a.kind == c.kind, "analyte name/kind differs from compound", ctx)
        st.check(0.5 <= a.S <= 300.0, f"S outside [0.5, 300] ({a.name}: {a.S:.3g})", ctx)
        st.check(a.epsilon >= 0, f"negative epsilon ({a.name})", ctx)
        st.check(-6 <= a.log_kw <= 60, f"log_kw implausible ({a.name}: {a.log_kw:.3g})", ctx)
        st.check(bool(a.color), f"analyte {a.name} has no colour (assign_colors/to_analyte)", ctx)


def non_void_indices(analytes: Sequence[engine.Analyte]) -> List[int]:
    return [i for i, a in enumerate(analytes) if not (a.meta or {}).get("void_marker")]


# =========================================================================== #
# Stage: catalogue schema (contract section 2.x dict schemas and library sizes)
# =========================================================================== #
def stage_catalogue(st: Stage) -> None:
    need = {
        "LIGANDS": (phases.LIGANDS, ("C18", "C8", "C4", "PHENYL", "POLYMER"),
                    ("label", "carbon_load_pct", "ph_min", "ph_max", "max_temp_C", "rel_retention", "selectivity",
                     "best_for", "pitfalls", "confidence")),
        "ORGANICS": (phases.ORGANICS, ("ACN", "MeOH", "IPA"),
                     ("label", "phi_scale", "uv_cutoff_nm", "ms_ok", "high_pressure", "notes", "best_for")),
        "ADDITIVES": (phases.ADDITIVES, ("TFA_0.1", "TFA_0.05", "FA_0.1", "DFA_0.1", "HFBA_0.1", "H3PO4_20mM",
                                         "NH4FA_10mM_pH3.5", "NH4OAc_10mM_pH6.8", "NH4HCO3_10mM_pH10"),
                      ("label", "conc_text", "ph", "kind", "uv_cutoff_nm", "ms_suppression", "ion_pair_strength",
                       "volatile", "notes", "confidence")),
        "INSTRUMENTS": (phases.INSTRUMENTS, ("HPLC", "UHPLC", "SEMIPREP"),
                        ("label", "dwell_mL", "sigma_ec_uL", "detector_tau_s", "max_pressure_bar", "inj_uL_default",
                         "flow_range", "notes")),
    }
    for nm, (tab, keys, fields) in need.items():
        st.check(set(tab) == set(keys), f"phases.{nm} keys differ from the contract: extra={sorted(set(tab) - set(keys))} "
                                        f"missing={sorted(set(keys) - set(tab))}")
        for k, v in tab.items():
            miss = [f for f in fields if f not in v]
            st.check(not miss, f"phases.{nm}[{k!r}] lacks keys {miss}")
    for k, v in phases.LIGANDS.items():
        rr = v.get("rel_retention", {})
        st.check(set(rr) >= {"small", "peptide", "protein"} and all(x > 0 for x in rr.values()),
                 f"LIGANDS[{k!r}].rel_retention must hold positive small/peptide/protein values")
    for k, v in phases.ORGANICS.items():
        st.check(v["phi_scale"] > 0, f"ORGANICS[{k!r}].phi_scale <= 0")
    for k, v in phases.ADDITIVES.items():
        st.check(v["kind"] in ("ion_pair_acid", "acid", "buffer", "base_buffer"), f"ADDITIVES[{k!r}].kind invalid")
        st.check(0 <= v["ms_suppression"] <= 3 and 0 <= v["ion_pair_strength"] <= 3, f"ADDITIVES[{k!r}] 0..3 scales")
    # COLUMNS
    st.check(len(phases.COLUMNS) >= 10, "fewer than 10 COLUMNS presets")
    col_fields = ("label", "column", "sample_kinds", "default_flow_mL_min", "flow_range", "max_pressure_bar", "ph_min",
                  "ph_max", "max_temp_C", "instrument", "notes")
    for k, v in phases.COLUMNS.items():
        miss = [f for f in col_fields if f not in v]
        st.check(not miss, f"COLUMNS[{k!r}] lacks keys {miss}")
        c = v.get("column", {})
        for f in ("name", "ligand", "pore_A", "dp_um", "eps_t", "flow_resistance", "length_mm", "id_mm"):
            st.check(f in c, f"COLUMNS[{k!r}]['column'] lacks {f!r}")
        st.check(c.get("ligand") in phases.LIGANDS, f"COLUMNS[{k!r}] ligand {c.get('ligand')!r} not in LIGANDS")
        st.check(v.get("instrument") in phases.INSTRUMENTS, f"COLUMNS[{k!r}] instrument unknown")
        st.check(set(v.get("sample_kinds", [])) <= set(KINDS) and v.get("sample_kinds"), f"COLUMNS[{k!r}] sample_kinds")
        lo, hi = v.get("flow_range", (0, 0))
        st.check(lo <= v.get("default_flow_mL_min", -1) <= hi, f"COLUMNS[{k!r}] default flow outside flow_range")
        try:
            col = phases.make_column(k)
            st.check(isinstance(col, engine.Column), f"make_column({k!r}) is not an engine.Column")
            st.finite(col.v0_mL, f"v0 of {k}")
        except Exception as exc:  # noqa: BLE001
            st.fail(f"make_column({k!r}) raised {type(exc).__name__}: {exc}")
    # required presets (contract 2.1)
    have = {(v["column"]["ligand"], v["column"]["length_mm"], v["column"]["id_mm"], v["column"]["dp_um"],
             v["column"]["pore_A"]) for v in phases.COLUMNS.values()}
    wanted = {"classic C18 4.6x150 5 um 100 A": ("C18", 150.0, 4.6, 5.0, 100.0),
              "UHPLC C18 2.1x100 1.7 um": ("C18", 100.0, 2.1, 1.7, 100.0),
              "wide-pore C18 4.6x250 5 um 300 A": ("C18", 250.0, 4.6, 5.0, 300.0),
              "wide-pore C4 4.6x250": ("C4", 250.0, 4.6, 5.0, 300.0)}
    for label, tup in wanted.items():
        st.check(tup in have, f"required column preset missing: {label}")
    st.check(any(c["column"]["ligand"] == "C4" and c["column"]["id_mm"] == 2.1 for c in phases.COLUMNS.values()),
             "required preset missing: wide-pore C4 2.1x100")
    st.check(any(c["column"]["ligand"] == "POLYMER" and c["column"]["pore_A"] >= 1000 for c in phases.COLUMNS.values()),
             "required preset missing: polymeric 1000 A")
    st.check(any(c["column"]["id_mm"] >= 20 for c in phases.COLUMNS.values()), "required preset missing: semi-prep 21.2 mm")
    # peptide / protein / small libraries
    st.check(len(peptides.LIBRARY_PEPTIDES) >= 12, "LIBRARY_PEPTIDES < 12")
    st.check(len(peptides.LIBRARY_PROTEINS) >= 8, "LIBRARY_PROTEINS < 8")
    st.check(len(smallmol.LIBRARY_SMALL) >= 25, "LIBRARY_SMALL < 25")
    for n in list(peptides.LIBRARY_PEPTIDES) + list(peptides.LIBRARY_PROTEINS):
        c = peptides.library_compound(n)
        st.check(c.kind in ("peptide", "protein") and c.mw > 0, f"library_compound({n!r}) kind/mw")
    for n in smallmol.LIBRARY_SMALL:
        c = smallmol.library_compound(n)
        st.check(c.kind == "small" and c.mw > 0, f"smallmol.library_compound({n!r}) kind/mw")
    # starter mixes must resolve exactly the way ui/sidebar._libs filters them
    for label, names in peptides.STARTER_MIXES.items():
        kind = peptides.STARTER_MIX_KINDS.get(label)
        lib = peptides.LIBRARY_PEPTIDES if kind == "peptide" else peptides.LIBRARY_PROTEINS
        st.check(kind in ("peptide", "protein"), f"STARTER_MIX_KINDS[{label!r}] = {kind!r}")
        st.check(all(n in lib for n in names), f"starter mix {label!r} is not wholly inside the {kind} library "
                                               "(ui/sidebar would hide it)")
    for label, names in smallmol.MIXES.items():
        st.check(all(n in smallmol.LIBRARY_SMALL for n in names), f"smallmol.MIXES[{label!r}] has unknown names")
    # learn content
    st.check(len(learn.CONCEPTS) >= 14, "learn.CONCEPTS < 14")
    st.check(len(learn.GLOSSARY) >= 40, "learn.GLOSSARY < 40")
    st.check(len(learn.QUIZ) >= 15, "learn.QUIZ < 15")
    st.check(len(learn.TROUBLESHOOTING) >= 20, "learn.TROUBLESHOOTING < 20")
    for c in learn.CONCEPTS:
        st.check({"id", "title", "summary", "body", "formula", "try_this", "level"} <= set(c), f"concept {c.get('id')} keys")
        st.check(c.get("level") in ("basics", "intermediate", "advanced"), f"concept {c.get('id')} level")
    for q in learn.QUIZ:
        st.check(len(q["options"]) == 4 and 0 <= q["answer_index"] < 4, f"quiz item {q.get('question','')[:40]!r}")
    for t in learn.TROUBLESHOOTING:
        st.check(t["category"] in ("pressure", "retention", "peak shape", "baseline", "sensitivity", "carryover",
                                   "peptide", "protein", "prep"), f"troubleshooting category {t['category']!r}")
    # Compound / palette
    comps = [smallmol.library_compound(n) for n in list(smallmol.LIBRARY_SMALL)[:20]]
    cmp.assign_colors(comps)
    st.check(len({c.color for c in comps[:len(cmp.PALETTE)]}) == len(cmp.PALETTE),
             "assign_colors gives duplicate colours within the first len(PALETTE) compounds")
    if len({c.color for c in comps}) < len(comps):
        st.warn(f"more than {len(cmp.PALETTE)} compounds in one sample reuse palette colours (peaks become ambiguous)")
    # helper functions of phases / compounds over their whole domain
    for add in phases.ADDITIVES:
        for org in phases.ORGANICS:
            for wl in (205.0, 210.0, 214.0, 220.0, 254.0, 280.0):
                st.finite(phases.baseline_drift_mAU_per_phi(add, wl, org), "baseline_drift_mAU_per_phi", f"{add} {org} {wl}")
        for phi_b in (1.0, 0.95, 0.5):
            txt = phases.mobile_phase_text(Conditions(ligand="C18", organic="ACN", additive=add), phi_b)
            st.check(isinstance(txt, str) and "A:" in txt and "B:" in txt, "mobile_phase_text format", f"{add} {phi_b}")
    for kind in KINDS:
        for lig in phases.LIGANDS:
            for T in (5.0, 25.0, 60.0, 90.0):
                d, sc = phases.condition_modifiers(Conditions(ligand=lig, temp_C=T), kind)
                st.finite([d, sc], "condition_modifiers", f"{kind} {lig} {T}")
    wl_grid = (200.0, 205.0, 210.0, 214.0, 220.0, 230.0, 254.0, 260.0, 280.0, 300.0)
    for n in list(peptides.LIBRARY_PEPTIDES) + list(peptides.LIBRARY_PROTEINS):
        c = peptides.library_compound(n)
        for wl in wl_grid:
            e = cmp.epsilon_at(c, wl)
            st.check(np.isfinite(e) and e >= 0, f"epsilon_at({n}, {wl}) = {e}")
        for add in phases.ADDITIVES:
            st.finite(peptides.hydrophobicity_index(c.meta["sequence"] if "sequence" in c.meta else "ACDEFG", add), "hydrophobicity_index", f"{n} {add}")
    for n in smallmol.LIBRARY_SMALL:
        c = smallmol.library_compound(n)
        for wl in wl_grid:
            e = cmp.epsilon_at(c, wl)
            st.check(np.isfinite(e) and e >= 0, f"epsilon_at({n}, {wl}) = {e}")
        sc = smallmol.ph_scan(c, Conditions(ligand="C18"), pct_b=50.0)
        st.finite([sc["pH"], sc["logk"]], "ph_scan", n)
    # scientific-integrity flags (contract section 0): every catalogue entry carries a confidence marker
    for nm in ("LIGANDS", "ADDITIVES"):
        for k, v in getattr(phases, nm).items():
            st.check(v.get("confidence") in ("approx", "illustrative"), f"phases.{nm}[{k!r}].confidence = {v.get('confidence')!r}")
    # no emoji / pictographs in data modules (contract section 4)
    emoji = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B50\u2B55\uFE0F]")

    def walk(o: Any, path: str) -> None:
        if isinstance(o, str):
            m = emoji.search(o)
            if m:
                st.warn(f"emoji / pictograph U+{ord(m.group()):04X} in data module content", path)
        elif isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{path}[{k!r}]"[:60])
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                walk(v, f"{path}[{i}]"[:60])

    for nm, tab in (("phases.LIGANDS", phases.LIGANDS), ("phases.ORGANICS", phases.ORGANICS), ("phases.ADDITIVES", phases.ADDITIVES),
                    ("phases.COLUMNS", phases.COLUMNS), ("phases.INSTRUMENTS", phases.INSTRUMENTS), ("learn.CONCEPTS", learn.CONCEPTS),
                    ("learn.GLOSSARY", learn.GLOSSARY), ("learn.QUIZ", learn.QUIZ), ("learn.TROUBLESHOOTING", learn.TROUBLESHOOTING),
                    ("peptides.LIBRARY_PEPTIDES", peptides.LIBRARY_PEPTIDES), ("peptides.LIBRARY_PROTEINS", peptides.LIBRARY_PROTEINS),
                    ("smallmol.LIBRARY_SMALL", smallmol.LIBRARY_SMALL)):
        walk(tab, nm)
    st.note(f"catalogue sizes: columns={len(phases.COLUMNS)} peptides={len(peptides.LIBRARY_PEPTIDES)} "
            f"proteins={len(peptides.LIBRARY_PROTEINS)} small={len(smallmol.LIBRARY_SMALL)} "
            f"concepts={len(learn.CONCEPTS)} glossary={len(learn.GLOSSARY)} quiz={len(learn.QUIZ)} "
            f"troubleshooting={len(learn.TROUBLESHOOTING)}")


# =========================================================================== #
# Stage: signatures against CONTRACT.md (introspection; catches API drift between modules)
# =========================================================================== #
_REQ = object()          # marker: keyword is required (no default)
_ANY = object()          # marker: a default must exist, its value is not prescribed


def _contract_table() -> List[Tuple[str, Any, List[str], Dict[str, Any]]]:
    """(label, callable, leading positional parameter names, {keyword parameter: default}) taken from CONTRACT.md."""
    return [
        ("phases.condition_modifiers", phases.condition_modifiers, ["cond", "kind"], {}),
        ("phases.make_column", phases.make_column, ["key"], {}),
        ("phases.make_method", phases.make_method, ["column_key", "instrument_key"],
         dict(instrument_key="HPLC", gradient=None, flow_mL_min=None, temp_C=None, organic="ACN", additive="TFA_0.1",
              detect_nm=214.0, inj_uL=None, sample_phi=None, phi_B=None, run_time_min=None)),
        ("phases.mobile_phase_text", phases.mobile_phase_text, ["cond", "phi_B"], dict(phi_B=1.0)),
        ("phases.baseline_drift_mAU_per_phi", phases.baseline_drift_mAU_per_phi,
         ["additive_key", "wavelength_nm", "organic"], dict(organic="ACN")),
        ("phases.column_volumes", phases.column_volumes, ["method"], {}),
        ("phases.equilibration_time_min", phases.equilibration_time_min, ["method", "n_column_volumes"],
         dict(n_column_volumes=10)),
        ("peptides.clean_sequence", peptides.clean_sequence, ["s"], {}),
        ("peptides.parse_sequences", peptides.parse_sequences, ["text"], {}),
        ("peptides.sequence_mass", peptides.sequence_mass, ["seq", "monoisotopic", "n_disulfide", "nterm_acetyl", "cterm_amide"],
         dict(monoisotopic=False, n_disulfide=0, nterm_acetyl=False, cterm_amide=False)),
        ("peptides.peptide_compound", peptides.peptide_compound, ["sequence", "name"],
         dict(name=None, amount_nmol=1.0, n_disulfide=0, nterm_acetyl=False, cterm_amide=False, **{"**meta": _ANY})),
        ("peptides.protein_compound", peptides.protein_compound, ["sequence", "name"],
         dict(name=None, mw=None, cofactor_mass=0.0, n_disulfide=0, amount_nmol=1.0, **{"**meta": _ANY})),
        ("peptides.ref_params", peptides.ref_params, ["c", "cond"], {}),
        ("peptides.epsilon_at", peptides.epsilon_at, ["c", "detect_nm"], {}),
        ("peptides.hydrophobicity_index", peptides.hydrophobicity_index, ["seq", "additive_key"], dict(additive_key="TFA_0.1")),
        ("peptides.residue_contributions", peptides.residue_contributions, ["seq", "additive_key"], {}),
        ("peptides.library_compound", peptides.library_compound, ["name"], {}),
        ("peptides.calibrate", peptides.calibrate, ["observed", "method", "cond", "detect_nm"], dict(detect_nm=214.0)),
        ("smallmol.logD", smallmol.logD, ["logP", "pKa_acid", "pKa_base", "pH"], {}),
        ("smallmol.small_molecule_compound", smallmol.small_molecule_compound, ["name"],
         dict(logP=_REQ, mw=_REQ, pKa_acid=None, pKa_base=None, epsilon_254=None, amount_nmol=1.0, void_marker=False,
              **{"**meta": _ANY})),
        ("smallmol.ref_params", smallmol.ref_params, ["c", "cond"], {}),
        ("smallmol.epsilon_at", smallmol.epsilon_at, ["c", "detect_nm"], {}),
        ("smallmol.ph_scan", smallmol.ph_scan, ["c", "cond", "pH_values"], dict(pct_b=_ANY)),
        ("smallmol.library_compound", smallmol.library_compound, ["name"], {}),
        ("compounds.ref_params", cmp.ref_params, ["c", "cond"], {}),
        ("compounds.epsilon_at", cmp.epsilon_at, ["c", "detect_nm"], {}),
        ("compounds.to_analyte", cmp.to_analyte, ["c", "cond", "detect_nm"], dict(detect_nm=214.0)),
        ("compounds.build_analytes", cmp.build_analytes, ["compounds", "cond", "detect_nm"], dict(detect_nm=214.0)),
        ("compounds.make_builder", cmp.make_builder, ["compounds", "cond", "detect_nm"], dict(detect_nm=214.0)),
        ("method_dev.scouting_runs", method_dev.scouting_runs, ["method", "analytes", "gradient_times_min", "b_start", "b_end"],
         dict(b_start=None, b_end=None)),
        ("method_dev.fit_lss", method_dev.fit_lss, ["tR_runs", "gradient_times_min", "method_template", "b_start", "b_end"], {}),
        ("method_dev.predict_from_fit", method_dev.predict_from_fit, ["fit", "method"], {}),
        ("method_dev.sweep_2d", method_dev.sweep_2d, ["builder", "method", "x", "y", "metric"], dict(metric="min_rs")),
        ("method_dev.optimize_gradient", method_dev.optimize_gradient, ["builder", "method"],
         dict(target_rs=1.5, max_run_time=None, max_pressure=None, free=_ANY, bounds=_ANY)),
        ("method_dev.focused_gradient", method_dev.focused_gradient, ["sim", "target_index"],
         dict(window_pct=3.0, steepness_factor=0.25, wash_to=95.0)),
        ("method_dev.scale_up", method_dev.scale_up, ["method"],
         dict(prep_id_mm=_REQ, prep_length_mm=None, prep_dp_um=None, loading_factor=None)),
        ("method_dev.gradient_slope_in_column_volumes", method_dev.gradient_slope_in_column_volumes, ["method"], {}),
        ("method_dev.resolution_summary", method_dev.resolution_summary, ["sim"], {}),
        ("viz.fig_chromatogram", viz.fig_chromatogram, ["sim"],
         dict(show_gradient=True, label_peaks=True, noise=False, highlight=None, x_range=None, show_void=True,
              overlay_components=False)),
        ("viz.fig_gradient_program", viz.fig_gradient_program, ["sim"], {}),
        ("viz.fig_lss_lines", viz.fig_lss_lines, ["sim"], {}),
        ("viz.fig_peak_width_budget", viz.fig_peak_width_budget, ["sim"], {}),
        ("viz.fig_compression", viz.fig_compression, ["sim"], {}),
        ("viz.fig_van_deemter", viz.fig_van_deemter, ["method", "analytes"], dict(flow_range=None)),
        ("viz.fig_pressure", viz.fig_pressure, ["sim"], {}),
        ("viz.fig_heatmap", viz.fig_heatmap, ["X", "Y", "Z"],
         dict(x_label=_REQ, y_label=_REQ, z_label=_REQ, contour_levels=None, marker=None, colorscale=None)),
        ("viz.fig_tR_vs_tG", viz.fig_tR_vs_tG, ["runs"], {}),
        ("viz.fig_residue_contributions", viz.fig_residue_contributions, ["df"], {}),
        ("viz.fig_ph_scan", viz.fig_ph_scan, ["scan"], {}),
        ("viz.column_studio_html", viz.column_studio_html, ["sim"], dict(height=640, initial_time_fraction=0.0)),
        ("viz.svg_system_flow", viz.svg_system_flow, ["method"], {}),
        ("viz.svg_retention_mechanism", viz.svg_retention_mechanism, [], {}),
        ("viz.svg_ion_pairing", viz.svg_ion_pairing, [], {}),
        ("viz.svg_gradient_focusing", viz.svg_gradient_focusing, [], {}),
        ("viz.svg_solvent_strength", viz.svg_solvent_strength, [], {}),
        ("learn.advise", learn.advise, ["method", "sim", "cond", "compounds", "detect_nm", "column_key", "instrument_key"],
         dict(detect_nm=214.0, column_key=None, instrument_key=None)),
    ]


def stage_contract(st: Stage) -> None:
    import inspect
    for label, fn, pos, kws in _contract_table():
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError) as exc:
            st.fail(f"{label}: no signature ({exc})")
            continue
        params = sig.parameters
        names = [n for n, p in params.items() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        if names[:len(pos)] != pos:
            st.fail(f"{label}: leading positional parameters {names[:len(pos)]} != contract {pos}")
        has_var_kw = any(p.kind == p.VAR_KEYWORD for p in params.values())
        for k, expected in kws.items():
            if k == "**meta":
                st.check(has_var_kw, f"{label}: contract has **meta but the function takes no **kwargs")
                continue
            if k not in params:
                st.fail(f"{label}: contract keyword {k!r} missing")
                continue
            default = params[k].default
            if expected is _REQ:
                st.check(default is inspect.Parameter.empty, f"{label}: {k!r} should be required")
            elif expected is _ANY:
                st.check(default is not inspect.Parameter.empty, f"{label}: {k!r} should have a default")
            else:
                st.check(default == expected, f"{label}: default of {k!r} is {default!r}, contract says {expected!r}")
    # dataclasses / constants
    st.check([f.name for f in dataclasses.fields(Conditions)][:5] == ["ligand", "organic", "additive", "temp_C", "cal"],
             "phases.Conditions fields differ from the contract")
    c = Conditions()
    st.check((c.ligand, c.organic, c.additive, c.temp_C, c.cal) == ("C18", "ACN", "TFA_0.1", 30.0, (1.0, 0.0)),
             "phases.Conditions defaults differ from the contract")
    try:
        c.temp_C = 40.0                                         # contract: frozen dataclass
        st.fail("phases.Conditions is not frozen")
    except dataclasses.FrozenInstanceError:
        pass
    st.check(phases.REF_TEMP_C == 25.0, f"phases.REF_TEMP_C = {phases.REF_TEMP_C}, contract says 25.0")
    if peptides.REF_TEMP_C != phases.REF_TEMP_C:
        st.warn(f"reference temperature differs: peptides.REF_TEMP_C = {peptides.REF_TEMP_C} degC vs phases.REF_TEMP_C = "
                f"{phases.REF_TEMP_C} degC (contract: reference system 25 degC); a peptide simulated at "
                f"{phases.REF_TEMP_C:g} degC gets a {peptides.REF_TEMP_C - phases.REF_TEMP_C:g} degC van't Hoff offset")
    adv = learn.Advisory("info", "t", "d", None)
    st.check((adv.level, adv.title, adv.detail, adv.topic) == ("info", "t", "d", None), "learn.Advisory(level, title, detail, topic)")
    st.check(cmp.PALETTE and all(re.fullmatch(r"#[0-9A-Fa-f]{6}", x) for x in cmp.PALETTE), "compounds.PALETTE not hex colours")
    # return-type contract
    st.check(isinstance(phases.make_method("C18_4.6x150_5um_100A"), engine.Method), "make_method default instrument 'HPLC' failed")
    for k in ("STARTER_MIXES", "LIBRARY_PEPTIDES", "LIBRARY_PROTEINS"):
        st.check(isinstance(getattr(peptides, k), dict), f"peptides.{k} is not a dict")
    for k in ("MIXES", "LIBRARY_SMALL"):
        st.check(isinstance(getattr(smallmol, k), dict), f"smallmol.{k} is not a dict")
    for k in ("CONCEPTS", "QUIZ", "TROUBLESHOOTING"):
        st.check(isinstance(getattr(learn, k), list), f"learn.{k} is not a list")
    st.check(isinstance(learn.GLOSSARY, dict), "learn.GLOSSARY is not a dict")
    # dependency rules of the contract: method_dev -> engine only; viz -> engine, theme, physics, compounds
    import ast
    for mod, allowed in (("method_dev", {"engine"}), ("viz", {"engine", "physics", "theme", "compounds", "_studio_js"}),
                         ("learn", {"engine", "physics", "phases", "compounds"})):
        tree = ast.parse(open(os.path.join(ROOT, "rplc", mod + ".py"), encoding="utf-8").read())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                names = {a.name for a in node.names} if node.module is None else {node.module}
                bad = {n for n in names if n not in allowed}
                if bad:
                    st.warn(f"rplc/{mod}.py imports {sorted(bad)} (contract dependency list: {sorted(allowed)})",
                            f"line {node.lineno}")
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                top = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else [(node.module or "").split(".")[0]]
                for t in top:
                    if t in ("pyteomics", "Bio", "rdkit"):
                        st.fail(f"rplc/{mod}.py imports verification-only library {t}", f"line {node.lineno}")
    for fname in ("phases", "peptides", "smallmol", "compounds", "engine", "physics", "theme", "_studio_js"):
        src = open(os.path.join(ROOT, "rplc", fname + ".py"), encoding="utf-8").read()
        for t in ("pyteomics", "Bio", "rdkit"):
            if re.search(rf"^\s*(import|from)\s+{t}\b", src, flags=re.M):
                st.fail(f"rplc/{fname}.py imports verification-only library {t}")
    st.note(f"{len(_contract_table())} public signatures compared with CONTRACT.md")


# =========================================================================== #
# Stage: full matrix mix x ligand x organic x additive
# =========================================================================== #
def stage_matrix(st: Stage) -> None:
    results: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    n_cases = 0
    n_advise = 0
    n_not_eluted = 0
    not_eluted_cases: List[str] = []
    ncomb_by_kind: Dict[str, int] = {}
    mixes = all_mixes()
    comps_cache = {m["label"]: [m["lib"](n) for n in m["names"]] for m in mixes}
    for mix in mixes:
        kind = mix["kind"]
        ligs = valid_ligands(kind)
        if not ligs:
            st.fail(f"no COLUMNS preset accepts sample kind {kind!r}")
            continue
        for li, lig in enumerate(ligs):
            cands = columns_for(kind, lig)
            col_key = cands[0]
            for org in phases.ORGANICS:
                for add in phases.ADDITIVES:
                    ctx = f"{mix['label'][:30]} | {lig} | {org} | {add} | {col_key}"
                    comps = [dataclasses.replace(c, color=None) for c in comps_cache[mix["label"]]]
                    case = build_case(mix, lig, org, add, col_key, compounds=comps)
                    n_cases += 1
                    ncomb_by_kind[kind] = ncomb_by_kind.get(kind, 0) + 1
                    sim, method = case["sim"], case["method"]
                    check_analytes(st, case["analytes"], comps, ctx)
                    check_simulation(st, sim, ctx)
                    # the modifier layer must be finite and consistent with the analyte it produced
                    d_logkw, s_scale = phases.condition_modifiers(case["cond"], kind)
                    st.finite([d_logkw, s_scale], "condition_modifiers", ctx)
                    st.check(s_scale > 0, "condition_modifiers S_scale <= 0", ctx)
                    # builder (used by method_dev) must reproduce build_analytes for the method's own T/organic
                    b = case["builder"](method)
                    st.check(all(abs(x.log_kw - y.log_kw) < 1e-12 and abs(x.S - y.S) < 1e-12
                                 for x, y in zip(b, case["analytes"])), "make_builder(method) != build_analytes", ctx)
                    p = phases.max_pressure_estimate_bar(method)
                    st.finite(p, "max_pressure_estimate_bar", ctx)
                    n_not_eluted += int((~sim.eluted).sum())
                    if (~sim.eluted).any():
                        not_eluted_cases.append(ctx + " :: " + ", ".join(a.name for a, e in zip(case["analytes"], sim.eluted) if not e))
                    adv = learn.advise(method, sim, case["cond"], comps, case["detect"], column_key=col_key,
                                       instrument_key=case["instrument_key"])
                    n_advise += 1
                    check_advisories(st, adv, ctx)
                    if (~sim.eluted[non_void_indices(case["analytes"])]).any():
                        st.check(any(a.level in ("warn", "error") and "elut" in (a.title + a.detail).lower() for a in adv),
                                 "an analyte does not elute within the run but learn.advise has no elution warning", ctx)
                    # keep a compact record for the physics stage
                    nv = non_void_indices(case["analytes"])
                    results[(mix["label"], lig, org, add)] = dict(
                        pct=sim.pct_b_e[nv].copy(), tR=sim.t_R[nv].copy(), eluted=sim.eluted[nv].copy(),
                        k0=sim.k0[nv].copy(), names=[case["analytes"][i].name for i in nv], col=col_key,
                        log_kw=np.array([case["analytes"][i].log_kw for i in nv]),
                        S=np.array([case["analytes"][i].S for i in nv]))
    STATE["matrix"] = results
    st.note(f"{n_cases} chains (mix x ligand x organic x additive), {n_advise} advise() calls, "
            f"combinations per kind: {ncomb_by_kind}; analyte-runs not eluted within the run: {n_not_eluted}")
    for line in not_eluted_cases[:8]:
        st.note("  not eluted: " + line)
    STATE["not_eluted_cases"] = not_eluted_cases
    # every organic, additive and ligand must appear
    st.check({k[2] for k in results} == set(phases.ORGANICS), "not every organic covered")
    st.check({k[3] for k in results} == set(phases.ADDITIVES), "not every additive covered")
    st.check({k[1] for k in results} == set(phases.LIGANDS), "not every ligand covered by some sample kind")


def check_advisories(st: Stage, adv: Sequence[Any], ctx: str) -> None:
    st.check(isinstance(adv, list) and len(adv) >= 1, "advise() returned an empty/non-list result", ctx)
    for a in adv:
        st.check(isinstance(a, learn.Advisory), "advise() element is not learn.Advisory", ctx)
        st.check(a.level in ("error", "warn", "info", "ok"), f"advisory level {a.level!r} invalid", ctx)
        st.check(bool(a.title) and bool(a.detail), "advisory with empty title/detail", ctx)
        if a.level == "info" and "could not be evaluated" in a.title:      # swallowed rule exception
            st.fail(f"learn.advise rule raised: {a.title} :: {a.detail[:140]}", ctx)
        st.finite([], "advisory", ctx)


# =========================================================================== #
# Stage: every COLUMNS preset
# =========================================================================== #
def stage_columns(st: Stage) -> None:
    mixes = {m["label"]: m for m in all_mixes()}
    prefer = {"peptide": "Peptide standards (angiotensin II, bradykinin, enkephalins, substance P ...)",
              "protein": "Protein test mix", "small": "Alkylphenone ladder"}
    n = 0
    for key, spec in phases.COLUMNS.items():
        kinds = spec["sample_kinds"]
        kind = kinds[0] if "small" not in kinds or len(kinds) == 1 else "peptide"
        label = prefer[kind]
        if label not in mixes:
            label = next(m["label"] for m in all_mixes() if m["kind"] == kind)
        mix = mixes[label]
        lig = spec["column"]["ligand"]
        # default conditions of the preset, then the instrument override (HPLC dwell on a UHPLC column)
        for inst in {spec["instrument"], "HPLC", "UHPLC"}:
            ctx = f"{key} on {inst}"
            case = build_case(mix, lig, "ACN", "FA_0.1" if kind == "small" else "TFA_0.1", key,
                              temp_C=spec.get("default_temp_C"), instrument_key=inst,
                              flow=spec["default_flow_mL_min"])
            n += 1
            sim, m = case["sim"], case["method"]
            check_simulation(st, sim, ctx)
            tr, dp = sim.pressure_trace()
            st.finite(dp, "pressure_trace", ctx)
            pe = phases.max_pressure_estimate_bar(m)
            st.check(abs(pe - float(np.max(dp))) <= 0.02 * pe + 1e-9,
                     f"phases.max_pressure_estimate_bar {pe:.1f} != engine pressure_trace max {np.max(dp):.1f}", ctx)
            if inst == spec["instrument"]:
                limit = phases.pressure_limit_bar(key, inst)
                if pe > limit:
                    st.warn(f"default pressure {pe:.0f} bar above the {limit:.0f} bar limit of the preset", ctx)
                if pe < 0.05 * limit:
                    st.warn(f"default pressure only {pe:.0f} bar vs limit {limit:.0f} bar (implausibly low?)", ctx)
                st.check(sim.t0 > 0 and abs(sim.t0 - m.column.v0_mL / m.flow_mL_min) < 1e-12, "t0 != V0/F", ctx)
            lim_phases = phases.pressure_limit_bar(key, inst)
            lim_viz = viz._pressure_limit(m, None)[0]            # what fig_pressure(sim) draws when the app passes no limit
            if abs(lim_phases - lim_viz) > 1e-9:
                st.warn(f"fig_pressure default limit {lim_viz:.0f} bar != phases.pressure_limit_bar {lim_phases:.0f} bar "
                        "(viz ignores the instrument rating; pass limit_bar=phases.pressure_limit_bar(...))", ctx)
            wlist = phases.compatibility_warnings(case["cond"], key, inst, flow_mL_min=m.flow_mL_min,
                                                  detect_nm=case["detect"])
            st.check(isinstance(wlist, list) and all(isinstance(w, str) for w in wlist), "compatibility_warnings type", ctx)
        eq = phases.equilibration_time_min(m)
        st.finite([eq, phases.column_volumes(m)], "equilibration/column volume", key)
        st.check(eq > 0, "equilibration_time_min <= 0", key)
    st.note(f"{n} method builds over {len(phases.COLUMNS)} presets")


# =========================================================================== #
# Stage: deep sample
# =========================================================================== #
def stage_sample(st: Stage, n: int = 30) -> None:
    mixes = all_mixes()
    adds, orgs = list(phases.ADDITIVES), list(phases.ORGANICS)
    sample = []
    for j in range(n):
        mx = mixes[j % len(mixes)]
        kind = mx["kind"]
        ligs = valid_ligands(kind)
        lig = ligs[(j // len(mixes) + j) % len(ligs)]
        cands = columns_for(kind, lig)
        col = cands[j % len(cands)]
        org, add = orgs[j % len(orgs)], adds[j % len(adds)]
        detect = DETECT_ROTATION[j % len(DETECT_ROTATION)]
        case = build_case(mx, lig, org, add, col, detect_nm=detect)
        case["id"] = f"#{j} {mx['label'][:24]}|{lig}|{org}|{add}|{col[:22]}|{detect:g}nm"
        check_simulation(st, case["sim"], case["id"])
        sample.append(case)
    STATE["sample"] = sample
    st.check(len(sample) >= 12, "sample has fewer than 12 combos")
    st.check({c["additive"] for c in sample} == set(adds), "sample lacks some additive")
    st.check({c["organic"] for c in sample} == set(orgs), "sample lacks some organic")
    st.check({c["ligand"] for c in sample} == set(phases.LIGANDS), "sample lacks some ligand")
    st.check({c["kind"] for c in sample} == set(KINDS), "sample lacks some sample kind")
    st.note(f"{len(sample)} deep-test combos; columns used: {len({c['column_key'] for c in sample})}")


# =========================================================================== #
# Stage: viz
# =========================================================================== #
def check_figure(st: Stage, fig: Any, label: str, ctx: str, nan_ok_prefixes: Tuple[str, ...] = ()) -> None:
    if not isinstance(fig, go.Figure):
        st.fail(f"{label} did not return a plotly Figure (got {type(fig).__name__})", ctx)
        return
    # a figure without traces is the documented graceful degradation (nothing eluted / nothing to plot) only if it
    # carries an explanatory annotation
    st.check(len(fig.data) > 0 or len(fig.layout.annotations) > 0, f"{label} is empty and has no explanatory message", ctx)
    for path, (n_nan, n_inf) in scan_figure(fig).items():
        if n_inf:
            st.fail(f"{label}: inf in {path.split('.')[0]}.{path.split('.')[-1]}", f"{ctx}; {path}")
        elif n_nan and not any(path.startswith(p) for p in nan_ok_prefixes):
            st.fail(f"{label}: NaN in {path.split('.')[0]}.{path.split('.')[-1]}", f"{ctx}; {path}")
    try:
        fig.to_json()
    except Exception as exc:  # noqa: BLE001
        st.fail(f"{label}: to_json failed {type(exc).__name__}: {exc}", ctx)
    st.check(bool(fig.layout.template is not None), f"{label}: no theme template applied", ctx)


def check_svg(st: Stage, svg: Any, label: str, ctx: str = "") -> None:
    if not isinstance(svg, str):
        st.fail(f"{label} did not return str", ctx)
        return
    try:
        root = ET.fromstring(svg)
    except ET.ParseError as exc:
        st.fail(f"{label}: not well-formed XML ({exc})", ctx)
        return
    st.check(root.tag.endswith("svg"), f"{label}: root element is not <svg>", ctx)
    st.check(bool(re.search(r"viewBox", svg)), f"{label}: no viewBox", ctx)
    bad = re.findall(r"""(?:href|src|url\()\s*=?\s*["']?(https?://[^"')\s]+)""", svg)
    st.check(not bad, f"{label}: external reference {bad[:1]}", ctx)
    st.check(not re.search(r"(?i)\bNaN\b|\binf(inity)?\b", re.sub(r"<[^>]*>", " ", svg)), f"{label}: NaN/inf text", ctx)
    nums = re.findall(r'(?:x|y|width|height|cx|cy|r|x1|x2|y1|y2)="(-?[\d.eE+-]+)"', svg)
    bad_n = [v for v in nums if not re.fullmatch(r"-?\d+(\.\d+)?([eE][+-]?\d+)?", v)]
    st.check(not bad_n, f"{label}: malformed numeric attribute {bad_n[:1]}", ctx)


def check_studio_html(st: Stage, html: Any, ctx: str) -> None:
    if not isinstance(html, str):
        st.fail("column_studio_html did not return str", ctx)
        return
    st.check("<html" in html.lower() and "</html>" in html.lower(), "studio html: not a complete document", ctx)
    st.check("<canvas" in html.lower(), "studio html: no <canvas>", ctx)
    ext = re.findall(r"""(?:src|href)\s*=\s*["'](https?:)?//[^"']+""", html, flags=re.I)
    ext += re.findall(r"""(?:fetch|XMLHttpRequest|importScripts)\s*\(\s*["']https?:""", html)
    ext += re.findall(r"""@import\s+url\(\s*["']?https?:""", html)
    ext += re.findall(r"""<script[^>]+src\s*=""", html, flags=re.I)
    st.check(not ext, "studio html: external request / script src", ctx)
    st.check(not re.search(r"[:\[,]\s*-?(NaN|Infinity)\b", html), "studio html: NaN/Infinity literal in embedded JSON", ctx)
    st.check(len(html) < 2_500_000, f"studio html is huge ({len(html) / 1e6:.1f} MB)", ctx)


def viz_objects(st: Stage, case: Dict[str, Any], sweeps: bool = True,
                gradient_sweeps: bool = True) -> List[Tuple[str, Any]]:
    """Every viz figure builder the app calls for one case (label, figure).  Needs sweep/scouting results for
    fig_heatmap / fig_tR_vs_tG exactly as the app tab builds them."""
    sim, method, analytes = case["sim"], case["method"], case["analytes"]
    run = sim.run_time
    figs: List[Tuple[str, Any]] = []
    figs.append(("fig_chromatogram", viz.fig_chromatogram(sim)))
    figs.append(("fig_chromatogram[no gradient/labels]", viz.fig_chromatogram(sim, show_gradient=False, label_peaks=False)))
    figs.append(("fig_chromatogram[noise/highlight/zoom/overlay]",
                 viz.fig_chromatogram(sim, noise=True, highlight=[0], x_range=(0.0, 0.8 * run), show_void=False,
                                      overlay_components=True)))
    figs.append(("fig_gradient_program", viz.fig_gradient_program(sim)))
    figs.append(("fig_lss_lines", viz.fig_lss_lines(sim)))
    figs.append(("fig_lss_lines[as_k]", viz.fig_lss_lines(sim, as_k=True)))
    figs.append(("fig_peak_width_budget", viz.fig_peak_width_budget(sim)))
    figs.append(("fig_compression", viz.fig_compression(sim)))
    figs.append(("fig_van_deemter", viz.fig_van_deemter(method, analytes)))
    figs.append(("fig_van_deemter[flow_range]", viz.fig_van_deemter(method, analytes, flow_range=(0.05, 2.0))))
    figs.append(("fig_pressure", viz.fig_pressure(sim)))
    figs.append(("fig_pressure[limit]", viz.fig_pressure(sim, limit_bar=phases.pressure_limit_bar(
        case["column_key"], case["instrument_key"]))))
    if sweeps:
        # scouting + sweeps feed fig_tR_vs_tG / fig_heatmap exactly as the app tab does; a ValueError from method_dev
        # is its documented input rejection (the app tab must catch it) -> WARN and skip those figures
        def guarded(label: str, build: Callable[[], List[Tuple[str, Any]]]) -> None:
            try:
                figs.extend(build())
            except ValueError as exc:
                st.warn(f"method_dev rejects input for {label}: {str(exc)[:80]}", case["id"])

        def f_runs() -> List[Tuple[str, Any]]:
            runs = method_dev.scouting_runs(method, analytes, (10, 30))
            return [("fig_tR_vs_tG", viz.fig_tR_vs_tG(runs))]

        def f_grad_sweeps() -> List[Tuple[str, Any]]:
            sw = method_dev.sweep_2d(case["builder"], method, dict(name="t_gradient", values=[10, 20, 40]),
                                     dict(name="temp_C", values=[30.0, 45.0, 60.0]), metric="min_rs")
            hx0 = method_dev.heatmap_axes(sw)
            sw3 = method_dev.sweep_2d(case["builder"], method, dict(name="t_gradient", values=[10, 20, 40]),
                                      dict(name="temp_C", values=[30.0, 45.0, 60.0]), metric="peak_capacity")
            return [("fig_heatmap", viz.fig_heatmap(hx0["X"], hx0["Y"], sw["Z"], x_label=sw["labels"]["x"],
                                                    y_label=sw["labels"]["y"], z_label=sw["labels"]["z"],
                                                    marker=hx0["marker"])),
                    ("fig_heatmap[peak_capacity]", viz.fig_heatmap(sw3["X"], sw3["Y"], sw3["Z"], x_label="tG",
                                                                    y_label="T", z_label="Peak capacity",
                                                                    contour_levels=[100, 200]))]

        def f_cat_sweep() -> List[Tuple[str, Any]]:
            sw2 = method_dev.sweep_2d(case["builder"], method, dict(name="organic", values=["ACN", "MeOH"]),
                                      dict(name="temp_C", values=[30.0, 50.0]), metric="min_rs")
            hx = method_dev.heatmap_axes(sw2)
            fh = viz.fig_heatmap(hx["X"], hx["Y"], sw2["Z"], x_label="organic", y_label="T (degC)", z_label="Min Rs",
                                 marker=hx["marker"])
            fh.update_layout(xaxis=hx["xaxis"], yaxis=hx["yaxis"])
            return [("fig_heatmap[categorical]", fh)]

        guarded("scouting_runs -> fig_tR_vs_tG", f_runs)
        if gradient_sweeps:
            guarded("sweep_2d(t_gradient x temp_C) -> fig_heatmap", f_grad_sweeps)
        guarded("sweep_2d(organic x temp_C) -> fig_heatmap", f_cat_sweep)
    if case["kind"] in ("peptide", "protein"):
        seq = None
        for c in case["comps"]:
            seq = c.meta.get("sequence") or c.meta.get("seq")
            if seq:
                break
        if not seq:
            seq = peptides.clean_sequence(next(iter(peptides.LIBRARY_PEPTIDES.values()))["sequence"])
        df = peptides.residue_contributions(seq, case["additive"])
        figs.append(("fig_residue_contributions", viz.fig_residue_contributions(df)))
    else:
        ion = [c for c in case["comps"] if c.meta.get("pKa_acid") or c.meta.get("pKa_base")]
        targets = ion[:4] or case["comps"][:2]
        scans = [smallmol.ph_scan(c, case["cond"], pct_b=40.0) for c in targets]
        figs.append(("fig_ph_scan[list]", viz.fig_ph_scan(scans)))
        figs.append(("fig_ph_scan[single]", viz.fig_ph_scan(scans[0])))
    return figs


def check_viz_case(st: Stage, case: Dict[str, Any], sweeps: bool = True, gradient_sweeps: bool = True) -> int:
    ctx = case["id"]
    n = 0
    n_real = len(non_void_indices(case["analytes"]))
    for label, fig in viz_objects(st, case, sweeps, gradient_sweeps):
        n += 1
        # heatmap Z may legitimately contain NaN for infeasible cells (documented); everything else may not
        nan_ok = ("data[0].z",) if label.startswith("fig_heatmap") else ()
        check_figure(st, fig, label, ctx, nan_ok_prefixes=nan_ok)
        if label.startswith("fig_heatmap"):
            z = _decode_plotly(fig.to_dict()["data"][0].get("z"))
            if z is None or not np.isfinite(np.asarray(z, dtype=float)).any():
                # min Rs needs two real peaks and a method that elutes them all; an all-NaN map is the documented
                # answer otherwise, but it is worth seeing where the app will show an empty heat map
                (st.warn if n_real < 2 or "categorical" in label else st.fail)(
                    f"{label}: Z has no finite cell (all infeasible / undefined)", ctx)
    for f in (0.0, 0.5, 1.0):                                     # studio at several initial positions
        check_studio_html(st, viz.column_studio_html(case["sim"], height=600, initial_time_fraction=f), f"{ctx} f={f}")
        n += 1
    check_svg(st, viz.svg_system_flow(case["method"]), "svg_system_flow", ctx)
    return n + 1


def stage_viz(st: Stage) -> None:
    sample = STATE["sample"]
    n_fig = 0
    for case in sample:
        n_fig += check_viz_case(st, case)
    for name in ("svg_retention_mechanism", "svg_ion_pairing", "svg_gradient_focusing", "svg_solvent_strength"):
        check_svg(st, getattr(viz, name)(), name)
    n_fig += 4
    # appearance must not depend on whichever plotly default template happens to be active
    fig0 = viz.fig_chromatogram(sample[0]["sim"])
    default_t = pio.templates[pio.templates.default]
    if fig0.layout.template.to_plotly_json() == default_t.to_plotly_json():
        st.warn(f"viz figures inherit plotly's global default template ('{pio.templates.default}'; importing streamlit switches it) "
                "instead of pinning one, so axis/title spacing differs between a plain test run and the app; "
                "tests/test_viz.py headless-chromium layout test fails when it runs after anything that imports streamlit")
    # edge cases the app can hit: one analyte, an analyte that never elutes
    c0 = sample[0]
    one = engine.simulate(c0["method"], c0["analytes"][:1])
    for label, fn in (("fig_chromatogram", viz.fig_chromatogram), ("fig_gradient_program", viz.fig_gradient_program),
                      ("fig_lss_lines", viz.fig_lss_lines), ("fig_peak_width_budget", viz.fig_peak_width_budget),
                      ("fig_compression", viz.fig_compression), ("fig_pressure", viz.fig_pressure)):
        check_figure(st, fn(one), f"{label}[single analyte]", "edge")
    check_studio_html(st, viz.column_studio_html(one), "single analyte")
    stuck = dataclasses.replace(c0["analytes"][0], name="never elutes", log_kw=25.0, S=5.0)
    sim_stuck = engine.simulate(c0["method"], list(c0["analytes"][:2]) + [stuck])
    check_figure(st, viz.fig_chromatogram(sim_stuck), "fig_chromatogram[never elutes]", "edge")
    check_studio_html(st, viz.column_studio_html(sim_stuck), "never elutes")
    for label, fn in (("fig_lss_lines", viz.fig_lss_lines), ("fig_peak_width_budget", viz.fig_peak_width_budget),
                      ("fig_compression", viz.fig_compression)):
        check_figure(st, fn(sim_stuck), f"{label}[never elutes]", "edge")
    st.note(f"{n_fig} figures / html / svg objects built from {len(sample)} cases")


# =========================================================================== #
# Stage: learn.advise  (+ targeted triggers)
# =========================================================================== #
def stage_advise(st: Stage) -> None:
    sample = STATE["sample"]
    levels: Dict[str, int] = {}
    for case in sample:
        adv = learn.advise(case["method"], case["sim"], case["cond"], case["comps"], case["detect"],
                           column_key=case["column_key"], instrument_key=case["instrument_key"])
        check_advisories(st, adv, case["id"])
        for a in adv:
            levels[a.level] = levels.get(a.level, 0) + 1
        # advise must also work without a simulation and with only the method (the app passes None on error)
        adv2 = learn.advise(case["method"], None, case["cond"], case["comps"], case["detect"])
        check_advisories(st, adv2, case["id"] + " (sim=None)")
        # consistency with phases.compatibility_warnings: a pH / temperature violation must be visible in advise()
        cw = phases.compatibility_warnings(case["cond"], case["column_key"], case["instrument_key"],
                                           flow_mL_min=case["method"].flow_mL_min, detect_nm=case["detect"])
        spec = phases.COLUMNS[case["column_key"]]
        ph_val = phases.ADDITIVES[case["additive"]]["ph"]
        if ph_val > spec["ph_max"] + 1e-9 or ph_val < spec["ph_min"] - 1e-9:
            st.check(any(a.level in ("warn", "error") and ("pH" in a.title or "pH" in a.detail) for a in adv),
                     "pH outside the column's range but learn.advise has no pH warning/error", case["id"])
            st.check(any("pH" in w for w in cw), "pH outside the column's range but phases.compatibility_warnings is silent", case["id"])
        if case["method"].temp_C > spec["max_temp_C"] + 1e-9:
            st.check(any(a.level in ("warn", "error") and "emperature" in (a.title + a.detail) for a in adv),
                     "temperature above the column limit but learn.advise is silent", case["id"])
        pe = phases.max_pressure_estimate_bar(case["method"])
        lim = phases.pressure_limit_bar(case["column_key"], case["instrument_key"])
        if pe > 1.3 * lim:
            st.check(any(a.level in ("warn", "error") and "ressure" in (a.title + a.detail) for a in adv),
                     f"pressure {pe:.0f} bar > 1.3x limit {lim:.0f} bar but advise is silent", case["id"])
    # targeted triggers (each must produce its own advisory)
    mixes = {m["label"]: m for m in all_mixes()}
    pep_mix = mixes[list(peptides.STARTER_MIXES)[0]]
    prot_mix = mixes["Protein test mix"]
    small_mix = mixes["Acids & bases (pH demo)"]
    c_bad_ph = build_case(small_mix, "C18", "ACN", "NH4HCO3_10mM_pH10", "C18_4.6x150_5um_100A")
    adv = learn.advise(c_bad_ph["method"], c_bad_ph["sim"], c_bad_ph["cond"], c_bad_ph["comps"], 254.0,
                       column_key=c_bad_ph["column_key"], instrument_key="HPLC")
    st.check(any(a.level in ("warn", "error") and "pH" in (a.title + a.detail) for a in adv),
             "trigger: pH 10 on a silica C18 (pH 2-8) gives no pH advisory")
    c_hot = build_case(small_mix, "C18", "ACN", "TFA_0.1", "C18_4.6x150_5um_100A", temp_C=95.0)
    adv = learn.advise(c_hot["method"], c_hot["sim"], c_hot["cond"], c_hot["comps"], 254.0,
                       column_key=c_hot["column_key"], instrument_key="HPLC")
    st.check(any(a.level in ("warn", "error") and "emperature" in (a.title + a.detail) for a in adv),
             "trigger: 95 degC on a silica C18 gives no temperature advisory")
    c_small_pore = build_case(prot_mix, "C18", "ACN", "TFA_0.1", "C18_4.6x150_5um_100A" if False else columns_for("protein", "C18")[0])
    sp_method = c_small_pore["method"].replace(column=dataclasses.replace(c_small_pore["method"].column, pore_A=100.0))
    sp_sim = engine.simulate(sp_method, c_small_pore["analytes"])
    adv = learn.advise(sp_method, sp_sim, c_small_pore["cond"], c_small_pore["comps"], 214.0)
    st.check(any("pore" in (a.title + a.detail).lower() for a in adv), "trigger: protein on a 100 A column gives no pore-size advisory")
    c_meoh = build_case(pep_mix, "C18", "MeOH", "TFA_0.1", "C18_2.1x100_1.7um_UHPLC", flow=0.6, instrument_key="UHPLC")
    adv = learn.advise(c_meoh["method"], c_meoh["sim"], c_meoh["cond"], c_meoh["comps"], 214.0,
                       column_key="C18_2.1x100_1.7um_UHPLC", instrument_key="UHPLC")
    check_advisories(st, adv, "meoh/uhplc")
    adv = learn.advise(c_meoh["method"], c_meoh["sim"], c_meoh["cond"], c_meoh["comps"], 214.0, ms_detection=True)
    st.check(any("TFA" in (a.title + a.detail) or "suppress" in (a.title + a.detail).lower() for a in adv),
             "trigger: TFA with ms_detection=True gives no ion-suppression advisory")
    # short gradient that cannot reach the analytes
    short = build_case(pep_mix, "C18", "ACN", "TFA_0.1", "C18WP_4.6x250_5um_300A",
                       gradient=engine.Gradient.linear(5.0, 12.0, 10.0))
    adv = learn.advise(short["method"], short["sim"], short["cond"], short["comps"], 214.0)
    st.check(any(a.level in ("warn", "error") and ("elut" in (a.title + a.detail).lower()) for a in adv),
             "trigger: 5->12 %B gradient (peptides do not elute) gives no elution advisory")
    st.note("advisory levels over the sample: " + ", ".join(f"{k}={v}" for k, v in sorted(levels.items())))


# =========================================================================== #
# Stage: method_dev
# =========================================================================== #
def stage_method_dev(st: Stage) -> None:
    sample = STATE["sample"]
    worst_logkw, worst_S, n_fit_ok, n_fit_other = 0.0, 0.0, 0, 0
    n_opt_improved = 0
    for case in sample:
        sim, method, analytes, builder, ctx = case["sim"], case["method"], case["analytes"], case["builder"], case["id"]
        nv = non_void_indices(analytes)
        # --- scouting + LSS fit recovery ------------------------------------------------------ #
        sc = method_dev.scouting_runs(method, analytes, (10, 30, 90))
        for key in ("tR", "observed", "eluted", "pct_b_e", "sigma_t_min"):
            arr = np.asarray(sc[key], dtype=float)
            st.check(arr.shape == (3, len(analytes)), f"scouting_runs[{key}] shape {arr.shape}", ctx)
        st.finite(sc["tR"], "scouting_runs tR", ctx)
        st.finite(sc["sigma_t_min"], "scouting_runs sigma", ctx)
        st.finite(sc["min_rs"], "scouting_runs min_rs", ctx, allow_nan=True)
        fit = method_dev.fit_lss(sc, None, method)
        n = len(analytes)
        for key in ("log_kw", "S", "status", "names"):
            st.check(len(fit[key]) == n, f"fit_lss[{key}] length", ctx)
        fit_b = method_dev.fit_lss(sc["observed"], sc["gradient_times_min"], method, sc["b_start"], sc["b_end"],
                                   analytes=analytes)
        st.check(fit_b["status"] == fit["status"], "fit_lss(dict) != fit_lss(matrix) status", ctx)
        for i in nv:
            stat = fit["status"][i]
            lk, S = fit["log_kw"][i], fit["S"][i]
            if stat in ("ok", "extrapolated"):
                st.finite([lk, S], f"fit_lss values ({stat})", ctx)
                # the fit inverts the exact engine model on exact data: parameters must be recovered
                a = analytes[i]
                e_lk = abs(lk - a.log_kw) / (1.0 + abs(a.log_kw))
                e_S = abs(S - a.S) / a.S
                if stat == "ok":
                    n_fit_ok += 1
                    worst_logkw, worst_S = max(worst_logkw, e_lk), max(worst_S, e_S)
                    st.check(e_lk < 2e-3 and e_S < 2e-3, f"fit_lss recovery off: log_kw rel err {e_lk:.1e}, S rel err {e_S:.1e}",
                             f"{ctx}; {a.name}")
                else:
                    n_fit_other += 1
            else:
                n_fit_other += 1
        pred = method_dev.predict_from_fit(fit, method)
        st.check(all(isinstance(a, engine.Analyte) for a in pred), "predict_from_fit element type", ctx)
        if pred:
            sim_p = engine.simulate(method, pred)
            check_simulation(st, sim_p, ctx + " (predict_from_fit)")
            # recovered analytes must reproduce the original retention times
            by_name = {a.name: j for j, a in enumerate(pred)}
            for i in nv:
                if fit["status"][i] == "ok" and analytes[i].name in by_name:
                    dt = abs(sim_p.t_R[by_name[analytes[i].name]] - sim.t_R[i])
                    st.check(dt < 0.02, f"predict_from_fit tR differs from truth by {dt:.3f} min", f"{ctx}; {analytes[i].name}")
        # --- 2-D sweeps ------------------------------------------------------------------------ #
        for metric in ("min_rs", "peak_capacity", "run_time", "pressure_max", "n_resolved"):
            sw = method_dev.sweep_2d(builder, method, dict(name="t_gradient", values=[10, 20, 40]),
                                     dict(name="temp_C", values=[30.0, 45.0, 60.0]), metric=metric)
            Z = np.asarray(sw["Z"], dtype=float)
            st.check(Z.shape == (3, 3), f"sweep_2d[{metric}] Z shape {Z.shape}, expected (len(Y), len(X))", ctx)
            st.finite(Z, f"sweep_2d[{metric}] Z", ctx, allow_nan=(metric in ("min_rs", "n_resolved")))
            st.check(set(sw) >= {"X", "Y", "Z", "labels", "best"}, "sweep_2d result lacks X/Y/Z/labels/best", ctx)
            if metric == "min_rs":
                st.check(np.isfinite(Z).any() or sw.get("n_infeasible", 0) > 0,
                         "sweep_2d min_rs: all NaN without infeasibility flag", ctx)
        sw = method_dev.sweep_2d(builder, method, dict(name="organic", values=["ACN", "MeOH"]),
                                 dict(name="flow", values=[0.5 * method.flow_mL_min, method.flow_mL_min]), metric="min_rs")
        st.check(len(sw["X"]) == 2 and len(sw["Y"]) == 2, "sweep_2d categorical axes length", ctx)
        # --- optimisation ----------------------------------------------------------------------- #
        opt = method_dev.optimize_gradient(builder, method.replace(run_time_min=None), max_evals=120,
                                           free=("t_gradient", "b_start", "b_end"))
        st.check(isinstance(opt["best_method"], engine.Method), "optimize_gradient best_method type", ctx)
        st.check(isinstance(opt["landscape_hint"], str) and opt["landscape_hint"], "optimize_gradient landscape_hint", ctx)
        st.finite(opt["best_value"], "optimize_gradient best_value", ctx, allow_nan=True)
        st.check(isinstance(opt["history"], (list, tuple)) and len(opt["history"]) >= 1, "optimize_gradient history", ctx)
        sim_o = engine.simulate(opt["best_method"], builder(opt["best_method"]))
        check_simulation(st, sim_o, ctx + " (optimised)")
        n_opt_improved += int(bool(opt.get("improved")))
        # --- focused gradient ------------------------------------------------------------------- #
        eluted_nv = [i for i in nv if sim.eluted[i]]
        if eluted_nv:
            order = [int(i) for i in sim.order if int(i) in eluted_nv]
            tgt = order[len(order) // 2]
            g = method_dev.focused_gradient(sim, tgt, window_pct=3.0)
            st.check(isinstance(g, engine.Gradient), "focused_gradient return type", ctx)
            st.finite(np.asarray(g.points, dtype=float), "focused_gradient points", ctx)
            fm = method.replace(gradient=g, run_time_min=None)
            sim_f = engine.simulate(fm, builder(fm))
            check_simulation(st, sim_f, ctx + " (focused)")
            st.check(bool(sim_f.eluted[tgt]), "target does not elute in its own focused gradient", ctx)
            plan = method_dev.focused_gradient_plan(sim, tgt)
            st.check("gradient" in plan and "predicted" in plan, "focused_gradient_plan keys", ctx)
        # --- scale-up --------------------------------------------------------------------------- #
        if method.column.id_mm < 10:
            su = method_dev.scale_up(method, prep_id_mm=21.2, loading_factor=1.0)
            pm = su["method"]
            ratio = (21.2 / method.column.id_mm) ** 2
            st.check(abs(pm.flow_mL_min / method.flow_mL_min - ratio) < 1e-6 * ratio, "scale_up flow != F (d_p/d_a)^2", ctx)
            st.check(abs(method_dev.gradient_slope_in_column_volumes(pm)
                         - method_dev.gradient_slope_in_column_volumes(method)) < 1e-6 * (1 + abs(
                             method_dev.gradient_slope_in_column_volumes(method))),
                     "scale_up changed the gradient slope in column volumes", ctx)
            sim_s = engine.simulate(pm, analytes)
            check_simulation(st, sim_s, ctx + " (scaled up)")
            st.finite(su["inj_uL"], "scale_up inj_uL", ctx)
            st.check(isinstance(su["warnings"], list), "scale_up warnings is not a list", ctx)
        # --- summaries -------------------------------------------------------------------------- #
        rsum = method_dev.resolution_summary(sim)
        st.check(isinstance(rsum, dict) and rsum, "resolution_summary empty", ctx)
        ss = method_dev.snyder_steepness(method, analytes)
        st.check(isinstance(ss, dict), "snyder_steepness type", ctx)
        st.finite(method_dev.gradient_slope_in_column_volumes(method), "gradient_slope_in_column_volumes", ctx)
    st.note(f"LSS recovery on exact data: worst rel. error log_kw={worst_logkw:.1e}, S={worst_S:.1e} "
            f"({n_fit_ok} 'ok' fits, {n_fit_other} extrapolated/degenerate); optimiser improved the start in "
            f"{n_opt_improved}/{len(sample)} cases")


# =========================================================================== #
# Stage: peptides.calibrate round trip
# =========================================================================== #
def stage_calibrate(st: Stage) -> None:
    mixes = {m["label"]: m for m in all_mixes()}
    pep_label = list(peptides.STARTER_MIXES)[0]
    scenarios = [("peptides", pep_label, "C18WP_4.6x250_5um_300A", "TFA_0.1", (1.12, -0.03)),
                 ("peptides FA", pep_label, "C18WP_4.6x250_5um_300A", "FA_0.1", (0.90, 0.04)),
                 ("peptides UHPLC", pep_label, "C18_2.1x100_1.7um_UHPLC", "TFA_0.1", (1.05, 0.01)),
                 ("proteins", "Protein test mix", "C4WP_4.6x250_5um_300A", "TFA_0.1", (0.95, 0.03))]
    for tag, label, col, add, (alpha, beta) in scenarios:
        mix = mixes[label]
        comps = [mix["lib"](n) for n in mix["names"]]
        true_cond = Conditions(ligand=phases.COLUMNS[col]["column"]["ligand"], organic="ACN", additive=add,
                               temp_C=KIND_DEFAULTS[mix["kind"]]["temp"], cal=(alpha, beta))
        method = phases.make_method(col, phases.COLUMNS[col]["instrument"], gradient=default_gradient(mix["kind"], 0.0),
                                    temp_C=true_cond.temp_C, additive=add)
        an = cmp.build_analytes(comps, true_cond)
        sim = engine.simulate(method, an)
        obs = [(c, float(t)) for c, t in zip(comps, sim.t_R)]
        base_cond = dataclasses.replace(true_cond, cal=(1.0, 0.0))
        cal = peptides.calibrate(obs, method, base_cond)
        ctx = tag
        st.finite([cal.alpha, cal.beta, cal.rmse_min], "Calibration numbers", ctx)
        st.check(abs(cal.alpha - alpha) < 2e-3 and abs(cal.beta - beta) < 2e-3,
                 f"calibrate did not recover (alpha, beta)=({alpha}, {beta}); got ({cal.alpha:.4f}, {cal.beta:.4f})", ctx)
        st.check(cal.rmse_min < 5e-3, f"calibrate rmse {cal.rmse_min:.4f} min on exact data", ctx)
        st.check(isinstance(cal.cal, tuple) and len(cal.cal) == 2, "Calibration.cal is not a 2-tuple", ctx)
        # applying the fitted map through Conditions.cal reproduces the 'measured' times via the app's path
        cond2 = dataclasses.replace(base_cond, cal=cal.cal)
        sim2 = engine.simulate(method, cmp.build_analytes(comps, cond2))
        st.check(float(np.max(np.abs(sim2.t_R - sim.t_R))) < 0.02,
                 f"simulate with fitted cal differs from the measured times by {np.max(np.abs(sim2.t_R - sim.t_R)):.3f} min", ctx)
        # noisy standards, only 3 of them
        rng = np.random.default_rng(3)
        noisy = [(c, float(t + rng.normal(0, 0.03))) for c, t in list(zip(comps, sim.t_R))[:3]]
        cal_n = peptides.calibrate(noisy, method, base_cond)
        st.finite([cal_n.alpha, cal_n.beta, cal_n.rmse_min], "noisy Calibration numbers", ctx)
        st.check(0.2 < cal_n.alpha < 5.0 and abs(cal_n.beta) <= 0.5, "noisy calibration outside the parameter bounds", ctx)
        # small molecules must be unaffected by cal (cal acts on peptide/protein hydrophobicity)
    sm = [smallmol.library_compound(n) for n in smallmol.MIXES["Acids & bases (pH demo)"]]
    cA = Conditions(ligand="C18", additive="FA_0.1", temp_C=30.0, cal=(1.0, 0.0))
    cB = dataclasses.replace(cA, cal=(1.3, 0.1))
    for a, b in zip(cmp.build_analytes(sm, cA), cmp.build_analytes(sm, cB)):
        st.check(abs(a.log_kw - b.log_kw) < 1e-12 and abs(a.S - b.S) < 1e-12,
                 "Conditions.cal changed a small molecule's retention (contract: cal is for peptides/proteins)", a.name)
    # error paths
    c0 = [peptides.library_compound(n) for n in peptides.STARTER_MIXES[pep_label]]
    method = phases.make_method("C18WP_4.6x250_5um_300A", "HPLC", temp_C=40.0)
    cond = Conditions(ligand="C18", temp_C=40.0)
    for label, obs in (("one standard", [(c0[0], 12.0)]),
                       ("duplicate", [(c0[0], 12.0), (c0[0], 13.0)]),
                       ("t_R < t0", [(c0[0], 1.0), (c0[1], 12.0)]),
                       ("NaN time", [(c0[0], float("nan")), (c0[1], 12.0)]),
                       ("small molecule standard", [(smallmol.library_compound("Caffeine"), 5.0), (c0[1], 12.0)])):
        try:
            peptides.calibrate(obs, method, cond)
            st.fail(f"calibrate accepted invalid input ({label}) instead of raising ValueError")
        except ValueError:
            pass
    st.note("calibrate: exact-data round trip, noisy fit, cal ignored for small molecules, 5 invalid-input cases rejected")


# =========================================================================== #
# Stage: physics / cross-module invariants
# =========================================================================== #
def stage_physics(st: Stage) -> None:
    R = STATE["matrix"]
    # 1. homologous series keep their order under every condition (HARD)
    lad_label = "Alkylphenone ladder"
    names_ladder = smallmol.MIXES[lad_label]
    n_checked = 0
    for (mix, lig, org, add), rec in R.items():
        if mix != lad_label:
            continue
        tR = np.asarray(rec["tR"])
        n_checked += 1
        if not np.all(np.diff(tR) > -1e-9):
            st.fail("alkylphenone ladder elution order is not monotonic with carbon number",
                    f"{lig}|{org}|{add}: tR={np.round(tR, 2).tolist()}")
    st.note(f"{n_checked} alkylphenone-ladder conditions checked for order")
    # 2. ladder evenly spaced in log k0 at a fixed composition (WARN if spacing varies > 25 % at 30 C)
    ok = R[(lad_label, "C18", "ACN", "FA_0.1")]
    d = np.diff(ok["log_kw"] - 0.0)
    steps = np.diff(np.log10(ok["k0"]))
    if steps.size and (steps.max() / max(steps.min(), 1e-9) > 1.25):
        st.warn("alkylphenone ladder: log k0 steps per CH2 vary by more than 25 % "
                f"({np.round(steps, 3).tolist()})")
    # 3. organic strength: MeOH needs a higher %B than ACN, IPA a lower one (for the same sample, ligand, additive)
    viol = {"MeOH<ACN": 0, "IPA>ACN": 0}
    total = 0
    for (mix, lig, org, add), rec in R.items():
        if org != "ACN":
            continue
        mrec, irec = R.get((mix, lig, "MeOH", add)), R.get((mix, lig, "IPA", add))
        sel = rec["eluted"]
        if mrec is None or irec is None or not sel.any():
            continue
        total += 1
        a = float(np.mean(rec["pct"][sel]))
        if np.mean(mrec["pct"][sel]) < a - 0.5:
            viol["MeOH<ACN"] += 1
        if np.mean(irec["pct"][sel]) > a + 0.5:
            viol["IPA>ACN"] += 1
    for k, v in viol.items():
        if v:
            st.warn(f"organic strength order violated ({k}) in {v}/{total} conditions")
    # 4. ligand strength on ONE fixed column geometry (only Conditions.ligand changes): C8 / C4 / PHENYL / POLYMER
    #    should elute peptides and proteins at lower %B than C18 on average (rel_retention < 1), small molecules too
    fixed = {"peptide": "C18WP_4.6x250_5um_300A", "protein": "C18WP_4.6x250_5um_300A", "small": "C18_4.6x150_5um_100A"}
    for mix in all_mixes():
        kind = mix["kind"]
        base = build_case(mix, "C18", "ACN", "FA_0.1" if kind == "small" else "TFA_0.1", fixed[kind])
        nv = non_void_indices(base["analytes"])
        for lig in ("C8", "C4", "PHENYL", "POLYMER"):
            other = build_case(mix, lig, "ACN", "FA_0.1" if kind == "small" else "TFA_0.1", fixed[kind])
            sel = [i for i in nv if base["sim"].eluted[i] and other["sim"].eluted[i]]
            if not sel:
                continue
            d = float(np.mean(other["sim"].pct_b_e[sel] - base["sim"].pct_b_e[sel]))
            if lig in ("C8", "C4") and d > 0.25:
                st.warn(f"{lig} elutes at HIGHER mean %B than C18 on the same column ({d:+.1f} %B)", mix["label"][:34])
            if mix["label"] in (list(peptides.STARTER_MIXES)[0], "Protein test mix", "Neutral test mix"):
                st.note(f"ligand shift vs C18 (same column, mean elution %B): {mix['label'][:30]:<30s} {lig:<7s} {d:+5.1f} %B")
    # 5. additive effect on basic peptides: HFBA > TFA >= FA in elution %B (ion pairing strength)
    lab = "Basic peptides (ion-pairing demo: try TFA vs FA vs HFBA)"
    if lab in peptides.STARTER_MIXES:
        r = {add: R[(lab, "C18", "ACN", add)] for add in ("FA_0.1", "TFA_0.1", "HFBA_0.1")}
        m = {k: float(np.mean(v["pct"][v["eluted"]])) if v["eluted"].any() else float("nan") for k, v in r.items()}
        if not (m["HFBA_0.1"] > m["TFA_0.1"] > m["FA_0.1"]):
            st.warn(f"basic peptides: mean elution %B not ordered HFBA > TFA > FA: {m}")
        st.note("basic peptides mean %B at elution (C18/ACN): " + ", ".join(f"{k}={v:.1f}" for k, v in m.items()))
    # 6. temperature: higher T always earlier (HARD, same method and analytes otherwise)
    sample = STATE["sample"]
    for case in sample[:12]:
        lo = build_case(case["mix"], case["ligand"], case["organic"], case["additive"], case["column_key"],
                        detect_nm=case["detect"], temp_C=30.0, compounds=case["comps"])
        hi = build_case(case["mix"], case["ligand"], case["organic"], case["additive"], case["column_key"],
                        detect_nm=case["detect"], temp_C=50.0, compounds=case["comps"])
        nv = non_void_indices(lo["analytes"])
        dt = hi["sim"].t_R[nv] - lo["sim"].t_R[nv]
        if np.any(dt > 1e-6):
            st.fail("raising the temperature 30 -> 50 degC delayed an analyte", case["id"])
        # temperature must not change t0 (volume of the column) and pressure must fall
        st.check(abs(hi["sim"].t0 - lo["sim"].t0) < 1e-9, "t0 depends on temperature", case["id"])
        st.check(phases.max_pressure_estimate_bar(hi["method"]) < phases.max_pressure_estimate_bar(lo["method"]),
                 "back-pressure did not fall with temperature", case["id"])
    # 7. longer gradient -> later tR and higher peak capacity (HARD) at fixed start/end
    for case in sample[:12]:
        kd = KIND_DEFAULTS[case["kind"]]
        sims = []
        for tg in (kd["tg"] / 2, kd["tg"], kd["tg"] * 2):
            g = engine.Gradient.linear(kd["b0"], kd["b1"], tg)
            sims.append(engine.simulate(case["method"].replace(gradient=g, run_time_min=None), case["analytes"]))
        nv = non_void_indices(case["analytes"])
        if not (np.all(sims[1].t_R[nv] >= sims[0].t_R[nv] - 1e-9) and np.all(sims[2].t_R[nv] >= sims[1].t_R[nv] - 1e-9)):
            st.fail("a longer gradient made an analyte elute earlier", case["id"])
        if not (sims[0].peak_capacity < sims[1].peak_capacity < sims[2].peak_capacity):
            st.fail("peak capacity does not increase with gradient time", case["id"])
        pct = [s.pct_b_e[nv] for s in sims]
        if not (np.all(pct[1] <= pct[0] + 1e-6) and np.all(pct[2] <= pct[1] + 1e-6)):
            st.fail("elution %B does not fall with gradient time (shallower gradient)", case["id"])
    # 8. a pH change must move acids and bases in opposite directions (small molecules)
    sm = {m["label"]: m for m in all_mixes()}["Acids & bases (pH demo)"]
    lo = build_case(sm, "C18", "ACN", "FA_0.1", "C18_4.6x150_5um_100A", detect_nm=254.0)
    hi = build_case(sm, "C18", "ACN", "NH4HCO3_10mM_pH10", "C18_4.6x150_5um_100A", detect_nm=254.0)
    idx = {a.name: i for i, a in enumerate(lo["analytes"])}
    for n in ("Benzoic acid", "Ketoprofen", "Ibuprofen"):
        st.check(hi["sim"].t_R[idx[n]] < lo["sim"].t_R[idx[n]], f"acid {n} not less retained at pH 10 than at pH 2.7")
    for n in ("Lidocaine", "Propranolol", "Amitriptyline"):
        st.check(hi["sim"].t_R[idx[n]] > lo["sim"].t_R[idx[n]], f"base {n} not more retained at pH 10 than at pH 2.7")
    st.check(abs(hi["sim"].t_R[idx["Naphthalene"]] - lo["sim"].t_R[idx["Naphthalene"]]) < 1e-6,
             "neutral naphthalene moved with pH")
    # 9. peptide length / hydrophobicity sanity: hydrophobicity_index is a fraction in 0..1
    for n, rec in list(peptides.LIBRARY_PEPTIDES.items()) + list(peptides.LIBRARY_PROTEINS.items()):
        c = peptides.library_compound(n)
        p = peptides.predicted_elution(c, "TFA_0.1")
        st.check(0.0 < p < 1.0, f"predicted_elution({n}) = {p} outside 0..1")
    # 9b. pore size: proteins on a 60 A pore should not behave like on a 300 A pore
    pm = {m["label"]: m for m in all_mixes()}["Protein test mix"]
    wp = build_case(pm, "C4", "ACN", "TFA_0.1", "C4WP_4.6x250_5um_300A")
    narrow = rebuild(wp, column=dataclasses.replace(wp["method"].column, pore_A=60.0))
    if np.allclose(wp["sim"].t_R, narrow["sim"].t_R) and np.allclose(wp["sim"].sigma_t, narrow["sim"].sigma_t):
        st.warn("Column.pore_A (300 -> 60 A) changes neither retention nor peak width of proteins in the engine; only "
                "learn.advise reacts (size exclusion / restricted diffusion is not modelled)")
    # 9c. temperature sensitivity must not vanish for the largest proteins (van't Hoff term vs S temperature term)
    shifts = {}
    for t in (30.0, 60.0):
        c = build_case(pm, "C4", "ACN", "TFA_0.1", "C4WP_4.6x250_5um_300A", temp_C=t)
        shifts[t] = c["sim"].pct_b_e.copy()
    d = shifts[30.0] - shifts[60.0]
    if d.min() < 0.5:
        st.warn(f"30 -> 60 degC lowers protein elution by only {d.min():.2f}..{d.max():.2f} %B (smallest for the largest "
                "protein); the size-independent S(T) term cancels most of the van't Hoff term for large S")
    # 10. models must reject nonsense cleanly instead of returning NaN
    for bad in (dict(temp_C=-300.0), dict(flow_mL_min=0.0)):
        try:
            phases.make_method("C18_4.6x150_5um_100A", "HPLC", **bad)
            st.fail(f"phases.make_method accepted {bad}")
        except ValueError:
            pass


# =========================================================================== #
# Stage: realism table
# =========================================================================== #
def realism_scenarios() -> List[Dict[str, Any]]:
    mixes = {m["label"]: m for m in all_mixes()}
    pep = mixes[list(peptides.STARTER_MIXES)[0]]
    prot = mixes["Protein test mix"]
    lad = mixes["Alkylphenone ladder"]
    ab = mixes["Acids & bases (pH demo)"]
    seen = set(lad["names"])
    both_names = list(lad["names"]) + [n for n in ab["names"] if n not in seen]
    both = dict(label="Alkylphenones + acids/bases", kind="small", names=both_names, lib=smallmol.library_compound)
    wp, c4, uh, c18 = "C18WP_4.6x250_5um_300A", "C4WP_4.6x250_5um_300A", "C18_2.1x100_1.7um_UHPLC", "C18_4.6x150_5um_100A"
    return [
        dict(tag="(a) peptides, C18 wide-pore 4.6x250, HPLC, 0.1% TFA/ACN, 5-65%B/30 min, 1 mL/min, 40C", mix=pep,
             col=wp, inst="HPLC", add="TFA_0.1", T=40.0, g=(5, 65, 30), F=1.0, kind="peptide"),
        dict(tag="(b) peptides, C18 UHPLC 2.1x100 1.7um, 0.1% TFA/ACN, 5-65%B/15 min, 0.4 mL/min, 40C", mix=pep,
             col=uh, inst="UHPLC", add="TFA_0.1", T=40.0, g=(5, 65, 15), F=0.4, kind="peptide"),
        dict(tag="(c1) proteins, C4 wide-pore 4.6x250, 0.1% TFA/ACN, 5-95%B/30 min, 1 mL/min, 60C", mix=prot,
             col=c4, inst="HPLC", add="TFA_0.1", T=60.0, g=(5, 95, 30), F=1.0, kind="protein"),
        dict(tag="(c2) proteins, C4 wide-pore 4.6x250, 0.1% TFA/ACN, 5-95%B/30 min, 1 mL/min, 30C", mix=prot,
             col=c4, inst="HPLC", add="TFA_0.1", T=30.0, g=(5, 95, 30), F=1.0, kind="protein"),
        dict(tag="(d1) small molecules, C18 4.6x150, 0.1% FA (pH 2.7), 5-95%B/20 min, 1 mL/min, 30C", mix=both,
             col=c18, inst="HPLC", add="FA_0.1", T=30.0, g=(5, 95, 20), F=1.0, kind="small"),
        dict(tag="(d2) small molecules, C18 4.6x150, 10 mM NH4HCO3 pH 10, 5-95%B/20 min, 1 mL/min, 30C", mix=both,
             col=c18, inst="HPLC", add="NH4HCO3_10mM_pH10", T=30.0, g=(5, 95, 20), F=1.0, kind="small"),
        dict(tag="(d3) small molecules, C18 4.6x150, 0.1% TFA (pH 2.0), 5-95%B/20 min, 1 mL/min, 30C", mix=both,
             col=c18, inst="HPLC", add="TFA_0.1", T=30.0, g=(5, 95, 20), F=1.0, kind="small"),
    ]


def realism_rows() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(rows, scenario_summaries).  Row: scenario tag, analyte, tR, %B at elution, sigma (s), k at elution, Rs next."""
    rows, summ = [], []
    for sc in realism_scenarios():
        b0, b1, tg = sc["g"]
        mix = dict(sc["mix"])
        case = build_case(mix, phases.COLUMNS[sc["col"]]["column"]["ligand"], "ACN", sc["add"], sc["col"],
                          detect_nm=214.0 if sc["kind"] != "small" else 254.0, temp_C=sc["T"],
                          gradient=engine.Gradient.linear(b0, b1, tg), instrument_key=sc["inst"], flow=sc["F"])
        sim = case["sim"]
        df = sim.to_dataframe()
        order = list(sim.order)
        for rank, i in enumerate(order):
            a = case["analytes"][i]
            rows.append(dict(tag=sc["tag"].split(")")[0] + ")", analyte=a.name, kind=a.kind, tR=float(sim.t_R[i]),
                             pctB=float(sim.pct_b_e[i]), sigma_s=float(sim.sigma_t[i] * 60.0),
                             k_e=float(sim.k_e[i]), rs=float(sim.rs_next[i]), void=bool((a.meta or {}).get("void_marker")),
                             k0=float(sim.k0[i]), eluted=bool(sim.eluted[i]), w4_s=float(sim.w4[i] * 60.0),
                             S=a.S, log_kw=a.log_kw, height_mAU=float(sim.height_mAU[i])))
        summ.append(dict(tag=sc["tag"], t0=sim.t0, dwell=sim.t_dwell, p_bar=phases.max_pressure_estimate_bar(case["method"]),
                         peak_capacity=sim.peak_capacity, case=case, df=df))
    return rows, summ


def stage_realism(st: Stage) -> None:
    rows, summ = realism_rows()
    STATE["realism_rows"], STATE["realism_summ"] = rows, summ
    out = io.StringIO()
    cur = None
    for r in rows:
        if r["tag"] != cur:
            cur = r["tag"]
            s = next(x for x in summ if x["tag"].startswith(cur))
            out.write(f"\n  {s['tag']}\n    t0 = {s['t0']:.2f} min, dwell = {s['dwell']:.2f} min, max column pressure = "
                      f"{s['p_bar']:.0f} bar, peak capacity = {s['peak_capacity']:.0f}\n")
            out.write(f"    {'analyte':<30s}{'tR/min':>8s}{'%B_e':>7s}{'sigma/s':>9s}{'k_e':>8s}{'Rs next':>9s}\n")
        rs = "-" if not np.isfinite(r["rs"]) else f"{r['rs']:.2f}"
        flag = "  (void marker)" if r["void"] else ("" if r["eluted"] else "  (not eluted)")
        out.write(f"    {r['analyte']:<30s}{r['tR']:8.2f}{r['pctB']:7.1f}{r['sigma_s']:9.2f}{r['k_e']:8.3f}{rs:>9s}{flag}\n")
    print("\nREALISM TABLE (model output; tR in min, %B_e = %B in the eluent reaching the column inlet at elution)" + out.getvalue())
    for r in rows:
        st.finite([r["tR"], r["pctB"], r["sigma_s"], r["k_e"], r["k0"]], "realism row", f"{r['tag']} {r['analyte']}")
    # ---- plausibility notes (WARN only) -------------------------------------------------------------------- #
    by = {}
    for r in rows:
        by.setdefault(r["tag"], []).append(r)
    for r in by["(a)"] + by["(b)"]:
        if not (10 <= r["pctB"] <= 50):
            st.warn(f"peptide elutes at {r['pctB']:.0f} %B (typical 15-45 % ACN with TFA)", f"{r['tag']} {r['analyte']}")
        if not (0.4 <= r["sigma_s"] / 2.355 * 2.355 <= 6.0):
            st.warn(f"peptide sigma = {r['sigma_s']:.1f} s", f"{r['tag']} {r['analyte']}")
    for tag in ("(c1)", "(c2)"):
        for r in by[tag]:
            if not (25 <= r["pctB"] <= 60):
                st.warn(f"protein elutes at {r['pctB']:.1f} %B (contract: plausible 25-60 % ACN window)",
                        f"{tag} {r['analyte']}")
    # temperature effect on proteins: lower T -> later elution and broader peaks
    c1, c2 = {r["analyte"]: r for r in by["(c1)"]}, {r["analyte"]: r for r in by["(c2)"]}
    for n in c1:
        if not (c2[n]["tR"] >= c1[n]["tR"] - 1e-9):
            st.fail("protein elutes earlier at 30 C than at 60 C", n)
        if not (c2[n]["sigma_s"] > c1[n]["sigma_s"]):
            st.warn("protein peak not broader at 30 C than at 60 C", n)
    shifts = [c2[n]["pctB"] - c1[n]["pctB"] for n in c1]
    if max(shifts) < 1.0:
        st.warn(f"60 -> 30 C shifts protein elution by only {min(shifts):.2f}..{max(shifts):.2f} %B (real proteins: ~2-8 %B)")
    ladder = [r for r in by["(d1)"] if "phenone" in r["analyte"]]
    gaps = np.diff([r["tR"] for r in ladder])
    if not np.all(gaps > 0) or not np.all(np.diff(gaps) < 0):
        st.warn("alkylphenone ladder tR spacing is not monotonically decreasing in a linear gradient", str(np.round(gaps, 2)))
    # --- more plausibility remarks (WARN only) ---------------------------------------------------------------- #
    tall = sorted(((r["tag"], r["analyte"], r["height_mAU"]) for r in rows if r["height_mAU"] > 2000.0),
                  key=lambda x: -x[2])
    if tall:
        st.warn(f"{len(tall)} peak(s) taller than 2000 mAU at the default 1 nmol (max {tall[0][2]:.0f} mAU = {tall[0][1]} in "
                f"{tall[0][0]}): beyond a real detector's linear range and nothing in viz/learn flags saturation")
    prot = [r for r in by["(c1)"]]
    if prot:
        sig = np.array([r["sigma_s"] for r in prot])
        mw = np.array([next(a.mw for a in summ[2]["case"]["analytes"] if a.name == r["analyte"]) for r in prot])
        if sig.max() / sig.min() < 1.10 and mw.max() / mw.min() > 3.0:
            st.warn(f"protein peak sigma is almost independent of size ({sig.min():.2f}-{sig.max():.2f} s for MW "
                    f"{mw.min() / 1000:.0f}-{mw.max() / 1000:.0f} kDa); larger proteins normally give broader peaks")
        pc = summ[2]["peak_capacity"]
        if pc > 250:
            st.warn(f"protein peak capacity {pc:.0f} (30 min, 4.6x250 mm, 5 um, 60 C) is high; w4 = "
                    f"{np.mean([r['w4_s'] for r in prot]):.1f} s (protein peaks on 5 um / 300 A columns are commonly reported to be wider; not benchmarked here)")
    big_k0 = [r for r in rows if r["k0"] > 1e6 and not r["void"]]
    if big_k0:
        st.warn(f"'k at start' of {max(r['k0'] for r in big_k0):.1e} (and {len(big_k0)} rows > 1e6) is shown for proteins: "
                "LSS extrapolation to the initial %B, meaningless as a number")
    ph_ = [r for r in by["(d1)"] if "phenone" in r["analyte"]]
    an_ = {a.name: a for a in summ[4]["case"]["analytes"]}
    lad_names = [r["analyte"] for r in sorted(ph_, key=lambda r: r["tR"])]
    k50 = [float(an_[n].k_at(0.5)) for n in lad_names]
    alphas = np.array(k50[1:]) / np.array(k50[:-1])
    if alphas.size and (alphas.mean() > 1.8 or alphas.max() / alphas.min() > 1.08):
        st.warn(f"alkylphenone CH2 selectivity at 50 % ACN: alpha = {np.round(alphas, 2).tolist()} (mean {alphas.mean():.2f}); "
                "ACN/water on C18 typically gives ~1.5-1.7, and a homologous series should step evenly")
    st.note("see the REALISM TABLE above; WARN lines are plausibility remarks, not failures")


# =========================================================================== #
# Stage: edge cases the app can produce (non-linear gradients, eluent A/B composition, tailing, geometry overrides ...)
# =========================================================================== #
def rebuild(case: Dict[str, Any], comps: Optional[list] = None, cond: Optional[Conditions] = None,
            **method_changes: Any) -> Dict[str, Any]:
    """Copy of ``case`` with modified Method fields (and optionally other compounds / conditions), re-simulated."""
    out = dict(case)
    if comps is not None:
        out["comps"] = comps
    if cond is not None:
        out["cond"] = cond
    out["builder"] = cmp.make_builder(out["comps"], out["cond"], out["detect"])
    out["method"] = case["method"].replace(**method_changes)
    out["analytes"] = out["builder"](out["method"])
    out["sim"] = engine.simulate(out["method"], out["analytes"])
    return out


def method_dev_light(st: Stage, case: Dict[str, Any], linear: bool) -> None:
    """The method_dev calls that make sense for any method (non-linear gradients, holds, eluent A/B ...)."""
    sim, method, analytes, builder, ctx = case["sim"], case["method"], case["analytes"], case["builder"], case["id"]

    def soft(label: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except ValueError as exc:                                   # documented input rejection: app must catch
            st.warn(f"method_dev.{label} raises ValueError: {str(exc)[:90]}", ctx)
            return None

    sc = soft("scouting_runs", lambda: method_dev.scouting_runs(method, analytes, (10, 30)))
    if sc is not None:
        st.finite(sc["tR"], "scouting_runs tR", ctx)
        fit = soft("fit_lss", lambda: method_dev.fit_lss(sc, None, method))
        if fit is not None:
            for i, a in enumerate(analytes):
                if fit["status"][i] == "ok" and not (a.meta or {}).get("void_marker"):
                    e = abs(fit["log_kw"][i] - a.log_kw) / (1 + abs(a.log_kw))
                    st.check(e < 2e-3, f"fit_lss recovery off by {e:.1e} (edge case)", f"{ctx}; {a.name}")
    sw = soft("sweep_2d[temp x flow]", lambda: method_dev.sweep_2d(
        builder, method, dict(name="temp_C", values=[30.0, 50.0]),
        dict(name="flow", values=[0.5 * method.flow_mL_min, method.flow_mL_min]), metric="pressure_max"))
    if sw is not None:
        st.finite(sw["Z"], "sweep_2d pressure_max", ctx)
    if linear:
        opt = soft("optimize_gradient", lambda: method_dev.optimize_gradient(
            builder, method.replace(run_time_min=None), max_evals=60, free=("t_gradient", "b_start", "b_end")))
        if opt is not None:
            st.check(isinstance(opt["best_method"], engine.Method), "optimize_gradient best_method", ctx)
    opt2 = soft("optimize_gradient[temp,flow]", lambda: method_dev.optimize_gradient(
        builder, method.replace(run_time_min=None), max_evals=40, free=("temp_C", "flow")))
    if opt2 is not None:
        st.check(isinstance(opt2["best_method"], engine.Method), "optimize_gradient[temp,flow] best_method", ctx)
    nv = [i for i in non_void_indices(analytes) if sim.eluted[i]]
    if nv:
        g = soft("focused_gradient", lambda: method_dev.focused_gradient(sim, nv[len(nv) // 2]))
        if g is not None:
            st.finite(np.asarray(g.points, dtype=float), "focused_gradient points", ctx)
    su = soft("scale_up", lambda: method_dev.scale_up(method, prep_id_mm=max(21.2, 2 * method.column.id_mm)))
    if su is not None:
        check_simulation(st, engine.simulate(su["method"], analytes), ctx + " (scaled up)")
    soft("resolution_summary", lambda: method_dev.resolution_summary(sim))
    soft("snyder_steepness", lambda: method_dev.snyder_steepness(method, analytes))


def stage_edge(st: Stage) -> None:
    mixes = {m["label"]: m for m in all_mixes()}
    pep = mixes[list(peptides.STARTER_MIXES)[0]]
    prot = mixes["Protein test mix"]
    small = mixes["Acids & bases (pH demo)"]
    base = build_case(pep, "C18", "ACN", "TFA_0.1", "C18WP_4.6x250_5um_300A")
    sbase = build_case(small, "C18", "ACN", "FA_0.1", "C18_4.6x150_5um_100A")
    cases: List[Tuple[str, Dict[str, Any], bool, bool]] = []          # (id, case, gradient_sweeps_ok, linear)

    def add(tag: str, case: Dict[str, Any], gsweeps: bool = False, linear: bool = False) -> None:
        case["id"] = "edge: " + tag
        cases.append((tag, case, gsweeps, linear))

    add("multi-step gradient with wash and re-equilibration",
        rebuild(base, gradient=engine.Gradient([(0, 5), (2, 5), (25, 60), (26, 95), (30, 95), (31, 5), (40, 5)])))
    add("isocratic 30 %B, 40 min", rebuild(base, gradient=engine.Gradient.isocratic(30.0, 40.0), run_time_min=40.0))
    add("step gradient (duplicate times)", rebuild(base, gradient=engine.Gradient([(0, 10), (10, 10), (10, 40), (30, 40)])))
    add("descending gradient 65 -> 5 %B", rebuild(base, gradient=engine.Gradient.linear(65.0, 5.0, 30.0)))
    add("flat 'gradient' 20 -> 20 %B", rebuild(base, gradient=engine.Gradient.linear(20.0, 20.0, 30.0)))
    add("eluent A 5 % / B 90 % organic, 50 % organic sample solvent, 200 uL, run time 45 min",
        rebuild(base, phi_A=0.05, phi_B=0.9, sample_phi=0.5, inj_uL=200.0, run_time_min=45.0),
        gsweeps=False, linear=True)
    add("very long ramp 400 min", rebuild(base, gradient=engine.Gradient.linear(5.0, 65.0, 400.0)))
    add("very short ramp 0.5 min + zero dwell", rebuild(base, gradient=engine.Gradient.linear(5.0, 95.0, 0.5), dwell_mL=0.0))
    add("initial hold 60 min and final hold 60 min", rebuild(base, gradient=engine.Gradient.linear(5.0, 65.0, 30.0, 60.0, 60.0)))
    tail = [dataclasses.replace(c, tailing_s=4.0, color=None) for c in base["comps"]]
    add("exponential tailing 4 s on every compound", rebuild(base, comps=tail), gsweeps=True, linear=True)
    huge = [dataclasses.replace(c, amount_nmol=1e5, color=None) for c in base["comps"]]
    add("1e5 nmol of every compound", rebuild(base, comps=huge), gsweeps=True, linear=True)
    tiny = [dataclasses.replace(c, amount_nmol=1e-3, color=None) for c in base["comps"]]
    add("1e-3 nmol of every compound", rebuild(base, comps=tiny), gsweeps=True, linear=True)
    void_only = [smallmol.library_compound("Uracil")]
    add("only the void marker", rebuild(sbase, comps=void_only), gsweeps=False, linear=False)
    two = [smallmol.library_compound("Uracil"), smallmol.library_compound("Caffeine")]
    add("void marker + one analyte", rebuild(sbase, comps=two), gsweeps=True, linear=True)
    allsm = [smallmol.library_compound(n) for n in smallmol.LIBRARY_SMALL]
    add(f"all {len(allsm)} library small molecules in one run", rebuild(sbase, comps=allsm), gsweeps=True, linear=True)
    allp = [peptides.library_compound(n) for n in list(peptides.LIBRARY_PEPTIDES) + list(peptides.LIBRARY_PROTEINS)]
    pcase = build_case(dict(pep, kind="peptide"), "C18", "ACN", "TFA_0.1", "C18WP_4.6x250_5um_300A", compounds=allp)
    add(f"all {len(allp)} library peptides + proteins in one run", pcase, gsweeps=True, linear=True)
    dup = [smallmol.library_compound("Caffeine"), dataclasses.replace(smallmol.library_compound("Caffeine"), name="Caffeine copy")]
    add("two identical co-eluting compounds", rebuild(sbase, comps=dup), gsweeps=True, linear=True)
    # user-pasted sequences (ui/sidebar path): FASTA, 'name,SEQ', bare, with terminal groups, long protein
    rng = np.random.default_rng(11)
    long_seq = "".join(rng.choice(list(peptides.AMINO_ACIDS), 300))
    fasta = f">pasted_peptide\nACDEFGHIKLMNPQRSTVWY\n>pasted_protein\n{long_seq}\n>poly_K\nKKKKKKKK"
    lines = "my_pep,Ac-GGKLLAAFR-NH2\nWWWWWWWW\nGGGGSGGGGS\nlinker GGGGSGGGGSGGGGS"
    parsed = peptides.parse_sequences_detailed(fasta) + peptides.parse_sequences_detailed(lines)
    st.check(len(parsed) == 7, f"parse_sequences_detailed returned {len(parsed)} of 7 pasted records")
    st.check(any(p_.nterm_acetyl and p_.cterm_amide for p_ in parsed), "Ac-/-NH2 notation lost by parse_sequences_detailed")
    try:                                   # ui/sidebar calls parse_sequences(): terminal notation is rejected there
        peptides.parse_sequences(lines)
        st.fail("parse_sequences silently dropped Ac-/-NH2 terminal groups")
    except ValueError:
        st.warn("ui/sidebar parses pasted text with peptides.parse_sequences(), which rejects 'Ac-'/'-NH2' notation; "
                "parse_sequences_detailed() + the nterm_acetyl/cterm_amide flags would accept it")
    custom = []
    for e in parsed:
        if len(e.sequence) > 80:
            custom.append(peptides.protein_compound(e.sequence, e.name, nterm_acetyl=e.nterm_acetyl))
        else:
            custom.append(peptides.peptide_compound(e.sequence, e.name, nterm_acetyl=e.nterm_acetyl,
                                                    cterm_amide=e.cterm_amide))
    add("user-pasted sequences (FASTA / name,SEQ / bare / 300-mer / poly-K / poly-W)", rebuild(base, comps=custom),
        gsweeps=True, linear=True)
    cs = [smallmol.small_molecule_compound("extreme hydrophobe", logP=9.0, mw=1500.0),
          smallmol.small_molecule_compound("extreme hydrophile", logP=-3.0, mw=50.0),
          smallmol.small_molecule_compound("zwitterion", logP=0.5, mw=300.0, pKa_acid=3.0, pKa_base=9.5),
          smallmol.small_molecule_compound("strong acid", logP=2.0, mw=200.0, pKa_acid=0.2),
          smallmol.small_molecule_compound("strong base", logP=2.0, mw=200.0, pKa_base=13.9)]
    add("custom small molecules with extreme logP / MW / pKa", rebuild(sbase, comps=cs), gsweeps=True, linear=True)
    # sidebar 'Advanced column geometry' overrides: the extremes of the allowed ranges
    for ovr in (dict(length_mm=10.0, id_mm=0.075, dp_um=1.0, pore_A=60.0), dict(length_mm=500.0, id_mm=50.0, dp_um=50.0, pore_A=4000.0),
                dict(length_mm=500.0, id_mm=0.075, dp_um=1.0, pore_A=100.0)):
        col = dataclasses.replace(base["method"].column, **ovr)
        add(f"column geometry override {ovr}", rebuild(base, column=col, flow_mL_min=base["method"].flow_mL_min),
            gsweeps=True, linear=True)
    n = 0
    for tag, case, gsweeps, linear in cases:
        ctx = case["id"]
        t_case = time.perf_counter()
        for part, fn in (("analytes", lambda: check_analytes(st, case["analytes"], case["comps"], ctx)),
                         ("simulation", lambda: check_simulation(st, case["sim"], ctx)),
                         ("advise", lambda: check_advisories(st, learn.advise(
                             case["method"], case["sim"], case["cond"], case["comps"], case["detect"],
                             column_key=case["column_key"], instrument_key=case["instrument_key"]), ctx)),
                         ("viz", lambda: check_viz_case(st, case, sweeps=True, gradient_sweeps=gsweeps)),
                         ("method_dev", lambda: method_dev_light(st, case, linear))):
            try:                      # one failing part must not hide the others
                fn()
            except Exception as exc:  # noqa: BLE001
                tb = traceback.extract_tb(exc.__traceback__)
                where = " <- ".join(f"{os.path.basename(f.filename)}:{f.lineno}({f.name})" for f in tb[-3:][::-1])
                st.fail(f"EXCEPTION in {part}: {type(exc).__name__}: {exc}", f"{ctx}; {where}")
        n += 1
        STATE.setdefault("edge_times", []).append((time.perf_counter() - t_case, tag))
    slow = sorted(STATE.get("edge_times", []), reverse=True)[:2]
    st.note(f"{n} edge cases through simulate + advise + viz + method_dev (slowest: "
            + "; ".join(f"{t:.1f} s {tag[:40]}" for t, tag in slow) + ")")


# =========================================================================== #
# Stage: the app's own build path (ui.build.build_ctx) over randomised sidebar settings
# =========================================================================== #
def stage_fuzz(st: Stage, max_seconds: float = 8.0, n_draws: int = 60) -> None:
    from ui import build as ui_build
    from ui.sidebar import Settings
    _quiet_streamlit()
    rng = np.random.default_rng(20240607)
    cols = list(phases.COLUMNS)
    t_start = time.perf_counter()
    done = 0
    for i in range(n_draws):
        if time.perf_counter() - t_start > max_seconds:
            break
        kind = str(rng.choice(KINDS))
        lib, mk = ((peptides.LIBRARY_PEPTIDES, peptides.library_compound) if kind == "peptide" else
                   (peptides.LIBRARY_PROTEINS, peptides.library_compound) if kind == "protein" else
                   (smallmol.LIBRARY_SMALL, smallmol.library_compound))
        names = list(rng.choice(list(lib), int(rng.integers(1, min(14, len(lib)) + 1)), replace=False))
        comps = [mk(x) for x in names]
        if kind != "small" and rng.random() < 0.5:
            L = int(rng.integers(2, 600))
            seq = "".join(rng.choice(list(peptides.AMINO_ACIDS), L))
            comps.append(peptides.peptide_compound(seq, "custom") if (L <= 50 and kind == "peptide")
                         else peptides.protein_compound(seq, "custom"))
        if kind == "small" and rng.random() < 0.6:
            comps.append(smallmol.small_molecule_compound(
                "custom", logP=float(rng.uniform(-3, 9)), mw=float(rng.uniform(50, 1500)),
                pKa_acid=float(rng.uniform(0.1, 14)) if rng.random() < 0.4 else None,
                pKa_base=float(rng.uniform(0.1, 14)) if rng.random() < 0.4 else None))
        for c in comps:
            c.amount_nmol = float(10 ** rng.uniform(-3, 5))
        ck = str(rng.choice(cols))
        lo, hi = phases.COLUMNS[ck]["flow_range"]
        ov: Dict[str, float] = {}
        if rng.random() < 0.4:
            cand = dict(length_mm=float(rng.uniform(10, 500)), id_mm=float(10 ** rng.uniform(math.log10(0.075), math.log10(50))),
                        dp_um=float(rng.uniform(1, 50)), pore_A=float(rng.uniform(60, 4000)))
            ov = {k: v for k, v in cand.items() if rng.random() < 0.6}
        mode = str(rng.choice(["Linear", "Multi-step table", "Isocratic"]))
        run_time = None
        if mode == "Linear":
            g = engine.Gradient.linear(float(rng.uniform(0, 100)), float(rng.uniform(0, 100)),
                                       float(10 ** rng.uniform(math.log10(0.5), math.log10(400))),
                                       initial_hold=float(rng.choice([0.0, rng.uniform(0, 60)])),
                                       final_hold=float(rng.choice([0.0, rng.uniform(0, 60)])))
        elif mode == "Multi-step table":
            k = int(rng.integers(1, 7))
            g = engine.Gradient([(float(t), float(rng.uniform(0, 100))) for t in np.sort(rng.uniform(0, 100, k))])
        else:
            g = engine.Gradient.isocratic(float(rng.uniform(0, 100)), float(rng.uniform(1, 400)))
            run_time = float(g.t_end)
        if rng.random() < 0.3:
            run_time = float(rng.uniform(1, 1000))
        s = Settings(
            sample_kind=kind, compounds=comps, column_key=ck, instrument_key=str(rng.choice(list(phases.INSTRUMENTS))),
            temp_C=float(rng.uniform(15, 90)), flow_mL_min=float(rng.uniform(lo, hi)),
            organic=str(rng.choice(list(phases.ORGANICS))), additive=str(rng.choice(list(phases.ADDITIVES))),
            gradient=g, phi_A=float(rng.choice([0.0, rng.uniform(0, 0.5)])), phi_B=float(rng.choice([1.0, rng.uniform(0.5, 1.0)])),
            dwell_mL=float(rng.uniform(0, 10)), inj_uL=float(10 ** rng.uniform(-1, math.log10(5000))),
            sample_phi=None if rng.random() < 0.5 else float(rng.uniform(0, 1)),
            detect_nm=float(rng.choice([210, 214, 220, 254, 280])), column_overrides=ov, run_time_min=run_time,
            noise=bool(rng.random() < 0.3), gradient_mode=mode)
        tag = f"fuzz #{i} {kind}|{ck[:14]}|{mode}|{s.organic}|{s.additive}"
        ctx = ui_build.build_ctx(s)
        check_simulation(st, ctx.sim, tag)
        check_analytes(st, ctx.analytes, ctx.compounds, tag)
        if "advisor_error" in ctx.notes:
            st.fail(f"build_ctx: learn.advise raised: {ctx.notes['advisor_error'][:100]}", tag)
        check_advisories(st, ctx.advisories, tag)
        sim = ctx.sim
        for label, fn in (("fig_chromatogram", viz.fig_chromatogram), ("fig_gradient_program", viz.fig_gradient_program),
                          ("fig_lss_lines", viz.fig_lss_lines), ("fig_peak_width_budget", viz.fig_peak_width_budget),
                          ("fig_compression", viz.fig_compression), ("fig_pressure", viz.fig_pressure)):
            check_figure(st, fn(sim), label, tag)
        check_figure(st, viz.fig_van_deemter(ctx.method, ctx.analytes), "fig_van_deemter", tag)
        check_studio_html(st, viz.column_studio_html(sim), tag)
        check_svg(st, viz.svg_system_flow(ctx.method), "svg_system_flow", tag)
        done += 1
    st.note(f"{done} randomised Settings -> ui.build.build_ctx -> viz/advise (seeded; time-capped at {max_seconds:.0f} s)")
    st.check(done >= 20, f"only {done} fuzz draws completed in the time cap")


# =========================================================================== #
# Driver
# =========================================================================== #
def stage_budget(st: Stage) -> None:
    total = time.perf_counter() - STATE["t_start"]
    st.note(f"total wall time so far: {total:.1f} s (budget {TIME_BUDGET_S:.0f} s)")
    st.check(total < TIME_BUDGET_S, f"smoke run took {total:.1f} s, budget is {TIME_BUDGET_S:.0f} s")


STAGES: List[Tuple[str, Callable[[Stage], None], Tuple[str, ...]]] = [
    ("contract", stage_contract, ()),
    ("catalogue", stage_catalogue, ()),
    ("matrix", stage_matrix, ()),
    ("columns", stage_columns, ()),
    ("sample", stage_sample, ()),
    ("viz", stage_viz, ("sample",)),
    ("advise", stage_advise, ("sample",)),
    ("method_dev", stage_method_dev, ("sample",)),
    ("calibrate", stage_calibrate, ()),
    ("edge", stage_edge, ("sample",)),
    ("fuzz", stage_fuzz, ()),
    ("physics", stage_physics, ("matrix", "sample")),
    ("realism", stage_realism, ()),
]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--strict", action="store_true", help="treat WARN findings (plausibility, python warnings) as failures")
    ap.add_argument("--quick", action="store_true", help="matrix over the first mix of each kind only (debugging)")
    ap.add_argument("--only", default="", help="comma-separated stage names (dependencies are run implicitly)")
    args = ap.parse_args(argv)
    STATE["t_start"] = time.perf_counter()
    wanted = {s.strip() for s in args.only.split(",") if s.strip()}
    if wanted:
        need = set(wanted)
        for name, _, deps in STAGES:
            if name in wanted:
                need |= set(deps)
                for d in deps:
                    need |= set(next(x[2] for x in STAGES if x[0] == d))
    else:
        need = {n for n, _, _ in STAGES}
    if args.quick:
        global all_mixes
        _orig = all_mixes

        def all_mixes() -> List[Dict[str, Any]]:  # noqa: F811 - deliberate narrowing for --quick
            seen, out = set(), []
            for m in _orig():
                if m["kind"] not in seen:
                    seen.add(m["kind"])
                    out.append(m)
            return out

    print(f"RP-HPLC Studio module smoke test  (python {sys.version.split()[0]}, numpy {np.__version__})")
    for name, fn, _ in STAGES:
        if name in need:
            run_stage(name, fn, args.strict)
    if not wanted or "budget" in wanted:
        run_stage("budget", stage_budget, args.strict)
    failed = [s.name for s in RESULTS if s.failed]
    total = time.perf_counter() - STATE["t_start"]
    n_warn = sum(len(s.warns) for s in RESULTS)
    print(f"\n{'FAIL' if failed else 'PASS'}: {len(RESULTS) - len(failed)}/{len(RESULTS)} stages passed, "
          f"{n_warn} warning type(s), {total:.1f} s" + (f"; failed: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
