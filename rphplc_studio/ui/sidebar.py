"""Sidebar: sample, column/instrument, mobile phase, gradient, detection -> :class:`Settings`."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from rplc import engine, phases
from rplc.compounds import Compound

KINDS = {"Peptides": "peptide", "Proteins": "protein", "Small molecules": "small"}
KIND_LABEL = {v: k for k, v in KINDS.items()}
DETECT_CHOICES = [210, 214, 220, 254, 280]


@dataclass
class Settings:
    sample_kind: str
    compounds: List[Compound]
    column_key: str
    instrument_key: str
    temp_C: float
    flow_mL_min: float
    organic: str
    additive: str
    gradient: engine.Gradient
    phi_A: float
    phi_B: float
    dwell_mL: float
    inj_uL: float
    sample_phi: Optional[float]
    detect_nm: float
    column_overrides: Dict[str, float]
    run_time_min: Optional[float]
    noise: bool
    gradient_mode: str = "Linear"
    autoscale: bool = True


# --------------------------------------------------------------------------- #
# Defaults per sample kind
# --------------------------------------------------------------------------- #
def _pick_column(kind: str) -> str:
    cols = phases.COLUMNS
    cands = [k for k, v in cols.items() if kind in v.get("sample_kinds", [])] or list(cols)

    def score(k):
        c = cols[k]["column"]
        s = 0
        pore, lig, inst = c.get("pore_A", 100), c.get("ligand", "C18"), cols[k].get("instrument", "HPLC")
        if kind == "peptide":
            s += (pore >= 300) * 3 + (lig == "C18") * 2 + (inst == "HPLC") * 2 + (c.get("length_mm", 0) >= 150)
        elif kind == "protein":
            s += (pore >= 300) * 3 + (lig == "C4") * 3 + (inst == "HPLC") * 2
        else:
            s += (pore <= 130) * 2 + (lig == "C18") * 3 + (inst == "HPLC") * 2 + (c.get("length_mm", 0) == 150) * 2
        return s

    return max(cands, key=score)


KIND_DEFAULTS = {
    "peptide": dict(temp=40.0, additive="TFA_0.1", b0=5.0, b1=65.0, tg=30.0, nm=214),
    "protein": dict(temp=60.0, additive="TFA_0.1", b0=5.0, b1=95.0, tg=30.0, nm=214),
    "small": dict(temp=30.0, additive="FA_0.1", b0=5.0, b1=95.0, tg=20.0, nm=254),    # aromatic chromophores; peptide bond at 214
}


def _apply_kind_defaults(kind: str):
    d = KIND_DEFAULTS[kind]
    ck = _pick_column(kind)
    ss = st.session_state
    ss["column_key"] = ck
    ss["temp_C"] = d["temp"]
    ss["additive"] = d["additive"] if d["additive"] in phases.ADDITIVES else next(iter(phases.ADDITIVES))
    ss["organic"] = "ACN"
    ss["b0"], ss["b1"], ss["tg"] = d["b0"], d["b1"], d["tg"]
    ss["detect_nm"] = d["nm"]
    ss["hold0"], ss["hold1"] = 0.0, 3.0
    _apply_column_defaults()


def _apply_column_defaults():
    ss = st.session_state
    spec = phases.COLUMNS[ss["column_key"]]
    ss["instrument_key"] = spec.get("instrument", "HPLC")
    lo, hi = spec.get("flow_range", (0.1, 2.0))
    ss["flow"] = float(min(max(spec.get("default_flow_mL_min", 1.0), lo), hi))
    inst = phases.INSTRUMENTS.get(ss["instrument_key"], {})
    ss["inj_uL"] = float(inst.get("inj_uL_default", 10.0))
    ss["dwell_mL"] = float(inst.get("dwell_mL", 0.6))


def _libs(kind: str):
    from rplc import peptides, smallmol
    if kind == "peptide":
        lib = peptides.LIBRARY_PEPTIDES
        mixes = {k: v for k, v in peptides.STARTER_MIXES.items() if all(n in lib for n in v)}
        return lib, mixes, peptides.library_compound
    if kind == "protein":
        lib = peptides.LIBRARY_PROTEINS
        mixes = {k: v for k, v in peptides.STARTER_MIXES.items() if all(n in lib for n in v)}
        return lib, mixes, peptides.library_compound
    return smallmol.LIBRARY_SMALL, smallmol.MIXES, smallmol.library_compound


def _on_mix(kind: str):
    _, mixes, _ = _libs(kind)
    st.session_state[f"sel_{kind}"] = list(mixes[st.session_state[f"mix_{kind}"]])


def _on_kind():
    _apply_kind_defaults(KINDS[st.session_state["kind_label"]])


# --------------------------------------------------------------------------- #
def _sample_block(kind: str) -> List[Compound]:
    lib, mixes, make = _libs(kind)
    if not mixes:
        mixes = {"All": list(lib)}
    if f"sel_{kind}" not in st.session_state:
        st.session_state[f"sel_{kind}"] = list(next(iter(mixes.values())))
    st.selectbox("Starter mix", list(mixes), key=f"mix_{kind}", on_change=_on_mix, args=(kind,),
                 help="Loads a ready-made set of compounds; edit the list below freely.")
    st.multiselect("Compounds in the run", list(lib), key=f"sel_{kind}")
    names = [n for n in st.session_state[f"sel_{kind}"] if n in lib]
    comps = [make(n) for n in names]

    custom: List[Compound] = []
    with st.expander("Add your own compounds"):
        if kind in ("peptide", "protein"):
            from rplc import peptides
            txt = st.text_area("Sequences (FASTA, or one 'name,SEQUENCE' per line)", key=f"custom_seq_{kind}", height=110,
                               placeholder=">my_peptide\nACDEFGHIK\n\nbinder_1,MKTAYIAKQR...")
            if txt.strip():
                try:
                    for ps in peptides.parse_sequences_detailed(txt):
                        if kind == "peptide":
                            c = peptides.peptide_compound(ps.sequence, ps.name, nterm_acetyl=ps.nterm_acetyl, cterm_amide=ps.cterm_amide)
                        else:
                            c = peptides.protein_compound(ps.sequence, ps.name, nterm_acetyl=ps.nterm_acetyl)
                        custom.append(c)
                    st.caption(f"Parsed {len(custom)} sequence(s). 'Ac-' / '-NH2' end notation is understood.")
                except Exception as exc:  # noqa: BLE001 - show parse problems to the user
                    st.error(f"Could not parse sequences: {exc}")
        else:
            from rplc import smallmol
            sm = st.session_state.setdefault("custom_small", [])
            with st.form("add_small", clear_on_submit=True):
                c1, c2 = st.columns(2)
                nm = c1.text_input("Name")
                logp = c2.number_input("logP (neutral form)", -3.0, 9.0, 2.0, 0.1)
                mw = c1.number_input("MW (Da)", 50.0, 1500.0, 250.0, 1.0)
                pka_a = c2.number_input("Acid pKa (0 = none)", 0.0, 14.0, 0.0, 0.1)
                pka_b = c1.number_input("Base pKa (0 = none)", 0.0, 14.0, 0.0, 0.1)
                if st.form_submit_button("Add compound") and nm.strip():
                    sm.append(dict(name=nm.strip(), logP=logp, mw=mw, pKa_acid=pka_a or None, pKa_base=pka_b or None))
            for d in sm:
                custom.append(smallmol.small_molecule_compound(d["name"], logP=d["logP"], mw=d["mw"],
                                                               pKa_acid=d["pKa_acid"], pKa_base=d["pKa_base"]))
            if sm and st.button("Clear custom compounds"):
                st.session_state["custom_small"] = []
                st.rerun()
    comps += custom

    seen: Dict[str, int] = {}
    for c in comps:                       # unique names
        seen[c.name] = seen.get(c.name, 0) + 1
        if seen[c.name] > 1:
            c.name = f"{c.name} ({seen[c.name]})"

    with st.expander("Amounts (nmol injected)"):
        st.checkbox("Auto-scale to avoid detector saturation", value=True, key="autoscale",
                    help="Scales all amounts by one factor so the tallest peak is ~0.4 AU (UV detectors are linear only up to ~1-2 AU). "
                         "The table then sets only the RELATIVE amounts. Untick to use the absolute values entered here.")
        df = pd.DataFrame({"Compound": [c.name for c in comps], "nmol": [float(c.amount_nmol) for c in comps]})
        edited = st.data_editor(df, key=f"amt_{kind}", hide_index=True, disabled=["Compound"], width="stretch",
                                column_config={"nmol": st.column_config.NumberColumn(min_value=0.001, max_value=1e5, format="%.3f")})
        for c, v in zip(comps, edited["nmol"].tolist()):
            if v and v > 0:
                c.amount_nmol = float(v)
    return comps


def _gradient_block(kind: str):
    ss = st.session_state
    mode = st.radio("Program", ["Linear", "Multi-step table", "Isocratic"], horizontal=True, key="grad_mode")
    run_time = None
    if mode == "Linear":
        c1, c2 = st.columns(2)
        b0 = c1.number_input("Start %B", 0.0, 100.0, key="b0", step=1.0)
        b1 = c2.number_input("End %B", 0.0, 100.0, key="b1", step=1.0)
        tg = c1.number_input("Gradient time (min)", 0.5, 400.0, key="tg", step=1.0)
        h0 = c2.number_input("Initial hold (min)", 0.0, 60.0, key="hold0", step=0.5)
        h1 = c1.number_input("Final hold / wash (min)", 0.0, 60.0, key="hold1", step=0.5)
        grad = engine.Gradient.linear(b0, b1, tg, initial_hold=h0, final_hold=h1)
        if b1 <= b0:
            st.caption("Note: the Method-development tools need an increasing gradient (start %B < end %B).")
    elif mode == "Multi-step table":
        if "grad_table" not in ss:
            ss["grad_table"] = pd.DataFrame({"time_min": [0.0, 30.0, 32.0, 36.0], "pct_B": [5.0, 65.0, 95.0, 95.0]})
        st.caption("Breakpoints are joined by straight lines; repeat a time to make a step.")
        tab = st.data_editor(ss["grad_table"], num_rows="dynamic", key="grad_editor", hide_index=True, width="stretch")
        pts = [(float(t), float(b)) for t, b in zip(tab["time_min"], tab["pct_B"]) if pd.notna(t) and pd.notna(b)]
        try:
            grad = engine.Gradient(pts)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Invalid gradient table ({exc}); using a default.")
            grad = engine.Gradient.linear(5, 65, 30)
    else:
        b0 = st.number_input("%B", 0.0, 100.0, 30.0, 1.0, key="iso_b")
        dur = st.number_input("Run time (min)", 1.0, 400.0, 30.0, 1.0, key="iso_t")
        grad = engine.Gradient.isocratic(b0, dur)
        run_time = dur
    return mode, grad, run_time


def apply_pending() -> None:
    """Apply settings requested by a tab ("Apply to sidebar" buttons).

    Streamlit forbids changing a widget's session_state value after the widget was created in the same run, so tabs
    do ``st.session_state["_pending"] = {"b0": 5, "b1": 60, "tg": 25, "grad_mode": "Linear"}; st.rerun()`` and this
    function (called at the very top of :func:`render_sidebar`, before any widget exists) applies the values.
    Valid keys: kind_label, column_key, instrument_key, flow, temp_C, organic, additive, grad_mode, b0, b1, tg,
    hold0, hold1, inj_uL, dwell_mL, detect_nm, sample_org, and grad_table (a pandas DataFrame with columns time_min and
    pct_B, used together with grad_mode="Multi-step table").
    """
    pend = st.session_state.pop("_pending", None)
    if pend:
        for k, v in pend.items():
            st.session_state[k] = v


def render_sidebar() -> Settings:
    apply_pending()
    ss = st.session_state
    if "kind_label" not in ss:
        ss["kind_label"] = "Peptides"
        _apply_kind_defaults("peptide")

    with st.sidebar:
        st.markdown("### 1 · Sample")
        st.radio("Sample type", list(KINDS), key="kind_label", on_change=_on_kind, horizontal=True)
        kind = KINDS[ss["kind_label"]]
        comps = _sample_block(kind)

        st.markdown("### 2 · Column & instrument")
        order = sorted(phases.COLUMNS, key=lambda k: (kind not in phases.COLUMNS[k].get("sample_kinds", []), k))
        st.selectbox("Column", order, key="column_key", on_change=_apply_column_defaults,
                     format_func=lambda k: ("★ " if kind in phases.COLUMNS[k].get("sample_kinds", []) else "") + phases.COLUMNS[k]["label"],
                     help="★ = designed for this sample type. Generic column classes, not vendor specifications.")
        spec = phases.COLUMNS[ss["column_key"]]
        lo, hi = spec.get("flow_range", (0.05, 3.0))
        inst_keys = list(phases.INSTRUMENTS)
        st.selectbox("Instrument", inst_keys, key="instrument_key",
                     format_func=lambda k: phases.INSTRUMENTS[k]["label"],
                     help="Sets dwell volume, extra-column dispersion, detector response and pressure limit.")
        c1, c2 = st.columns(2)
        ss["flow"] = float(min(max(ss.get("flow", 1.0), lo), hi))
        c1.number_input("Flow (mL/min)", float(lo), float(hi), key="flow", step=float(max((hi - lo) / 40, 0.01)), format="%.3f")
        c2.number_input("Temperature (°C)", 15.0, 90.0, key="temp_C", step=5.0)
        overrides: Dict[str, float] = {}
        with st.expander("Advanced column geometry"):
            base = spec["column"]
            L = st.number_input("Length (mm)", 10.0, 500.0, float(base.get("length_mm", 150)), 5.0, key=f"L_{ss['column_key']}")
            ID = st.number_input("Inner diameter (mm)", 0.075, 50.0, float(base.get("id_mm", 4.6)), 0.1, key=f"ID_{ss['column_key']}")
            DP = st.number_input("Particle size (µm)", 1.0, 50.0, float(base.get("dp_um", 5.0)), 0.1, key=f"DP_{ss['column_key']}")
            PORE = st.number_input("Pore size (Å)", 60.0, 4000.0, float(base.get("pore_A", 100)), 10.0, key=f"PORE_{ss['column_key']}")
            for k, v, b in (("length_mm", L, base.get("length_mm", 150)), ("id_mm", ID, base.get("id_mm", 4.6)),
                            ("dp_um", DP, base.get("dp_um", 5.0)), ("pore_A", PORE, base.get("pore_A", 100))):
                if abs(v - float(b)) > 1e-9:
                    overrides[k] = float(v)

        st.markdown("### 3 · Mobile phase")
        c1, c2 = st.columns(2)
        c1.selectbox("Organic (B)", list(phases.ORGANICS), key="organic",
                     format_func=lambda k: phases.ORGANICS[k]["label"])
        c2.selectbox("Additive", list(phases.ADDITIVES), key="additive",
                     format_func=lambda k: phases.ADDITIVES[k]["label"])
        with st.expander("Eluent composition"):
            phi_A = st.number_input("Organic in eluent A (%)", 0.0, 50.0, 0.0, 1.0, key="phiA") / 100.0
            phi_B = st.number_input("Organic in eluent B (%)", 50.0, 100.0, 100.0, 1.0, key="phiB") / 100.0
        cond_txt = phases.mobile_phase_text(phases.Conditions(ligand=spec["column"].get("ligand", "C18"),
                                                              organic=ss["organic"], additive=ss["additive"], temp_C=ss["temp_C"]), phi_B)
        st.caption(cond_txt)

        st.markdown("### 4 · Gradient & injection")
        mode, grad, run_time = _gradient_block(kind)
        with st.expander("Injection, dwell volume, detector"):
            inj = st.number_input("Injection volume (µL)", 0.1, 5000.0, key="inj_uL", step=1.0)
            sample_org = st.number_input("Organic in sample solvent (%) — −1 = same as start", -1.0, 100.0, -1.0, 1.0, key="sample_org",
                                         help="Injecting in a stronger solvent than the starting mobile phase broadens early peaks (strong-solvent effect).")
            dwell = st.number_input("Dwell volume (mL)", 0.0, 10.0, key="dwell_mL", step=0.05)
            det = st.selectbox("Detection wavelength (nm)", DETECT_CHOICES, index=DETECT_CHOICES.index(214), key="detect_nm")
            noise = st.checkbox("Add detector noise to the trace", value=False, key="noise_on")
            rt_txt = st.number_input("Run time (min, 0 = automatic)", 0.0, 1000.0, 0.0, 1.0, key="runtime_override")
            if mode != "Isocratic" and rt_txt > 0:
                run_time = rt_txt
        if st.button("Reset all settings", width="stretch"):
            for k in list(ss.keys()):
                if not k.startswith("_"):
                    del ss[k]
            st.rerun()

    sample_phi = None if sample_org < 0 else sample_org / 100.0
    return Settings(
        sample_kind=kind, compounds=comps, column_key=ss["column_key"], instrument_key=ss["instrument_key"],
        temp_C=float(ss["temp_C"]), flow_mL_min=float(ss["flow"]), organic=ss["organic"], additive=ss["additive"],
        gradient=grad, phi_A=phi_A, phi_B=phi_B, dwell_mL=float(dwell), inj_uL=float(inj), sample_phi=sample_phi,
        detect_nm=float(det), column_overrides=overrides, run_time_min=run_time, noise=bool(noise), gradient_mode=mode,
        autoscale=bool(ss.get("autoscale", True)),
    )
