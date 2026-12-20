"""Tab 7 - Validation & scope: what was checked (and how), what was NOT, and how to calibrate."""
from __future__ import annotations

import json
import os

import pandas as pd
import streamlit as st

from ui import callout, section_title

_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "engine_validation.json")


@st.cache_data(show_spinner=False)
def _load_validation() -> dict | None:
    try:
        with open(_DATA, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


@st.cache_data(show_spinner="Simulating the reference gradient for every library entry ...")
def _self_test() -> dict:
    from rplc import peptides
    return peptides.reference_self_test()


def _sci(x: float) -> str:
    return f"{x:.1e}"


def render(ctx) -> None:
    st.markdown(section_title("Read this first"), unsafe_allow_html=True)
    st.markdown(callout(
        "warn", "Teaching-grade estimates, not measurements",
        "The <b>gradient physics</b> in this app is exact for its model and was verified numerically (below). "
        "The <b>retention parameters</b> that feed it (how strongly each peptide, protein or small molecule sticks) come from "
        "published additive models and rules of thumb that have <b>not been benchmarked against measured retention times in this "
        "project</b>. Use the app to understand trends and to plan experiments, and calibrate against standards on your own column "
        "(Method development tab) before trusting absolute retention times.",
    ), unsafe_allow_html=True)

    # ------------------------------------------------------------------ scope table
    st.markdown(section_title("What each component is, and how far to trust it"), unsafe_allow_html=True)
    rows = [
        ("Gradient migration (LSS)", "Exact solution of log k = log k<sub>w</sub> − Sφ under any piecewise-linear gradient incl. dwell volume",
         "Closed form, RK4 integration (below)", "Exact for the model. The model itself (log-linear k vs φ) is an approximation, best between k≈0.5 and 20."),
        ("Peak width & band compression", "First-order dispersion theory + Knox-type plate height; gradient compression emerges from the integral",
         "Monte-Carlo random walk, Snyder closed form (below)", "Right physics; absolute widths depend on the assumed plate-height constants (teaching values)."),
        ("Peptide retention", "Additive residue coefficients (Guo et al. 1986, TFA/C18) → organic % at elution → LSS parameters",
         "Constants copied from and tested against pyteomics; internal self-consistency test",
         "Not benchmarked vs experiment. Expect errors of several % ACN; larger for long, hydrophobic or structured peptides."),
        ("Protein retention", "Coarse: mean residue hydrophobicity + size only", "Sanity/ordering tests only",
         "About ±10 % ACN or worse. Tertiary structure, hydrophobic footprint and aggregation are ignored."),
        ("Small-molecule retention", "log k<sub>w</sub> ≈ a·logD(pH) + b; S from molecular weight", "Library MW checked with RDKit; trend tests",
         "Qualitative (trends, pH switching, homologue spacing). Polar/H-bonding compounds deviate from a logP-only model."),
        ("Column/instrument presets", "Generic classes, not vendor specifications", "Pressure bands checked against typical operating ranges",
         "Pressure ±30 %; dwell/extra-column values are typical, not measured on your system."),
        ("UV response", "ε at 280 nm from Pace 1995 (tested vs Biopython); 214 nm additive estimate", "280 nm tested; 214 nm approximate",
         "Use for relative peak heights only."),
    ]
    body = "".join(f"<tr><td><b>{a}</b></td><td>{b}</td><td>{c}</td><td>{d}</td></tr>" for a, b, c, d in rows)
    st.markdown(f'<table class="simple"><tr><th>Component</th><th>Model</th><th>Checked how</th><th>Trust</th></tr>{body}</table>',
                unsafe_allow_html=True)

    # ------------------------------------------------------------------ engine validation
    st.markdown(section_title("Gradient-engine verification (computed by scripts/validate_engine.py)"), unsafe_allow_html=True)
    val = _load_validation()
    if not val:
        st.info("data/engine_validation.json not found - run `python scripts/validate_engine.py` to regenerate it.")
    else:
        st.caption(f"Generated {val.get('generated', '?')} · NumPy {val.get('numpy', '?')}. Every number below is the output of that script, "
                   "which re-runs the same reference implementations used by `tests/test_engine.py`.")
        cf = val["closed_form"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Closed form (textbook equation)", _sci(cf["max_rel_error"]), help="Max relative error in tR over random linear gradients, with dwell volume.")
        c1.caption(f"{cf['n_cases']:,} random methods: flow, gradient time, S, k_w, dwell")
        rk = val["rk4"]
        c2.metric("Brute-force RK4 integration", _sci(max(r["rel_error"] for r in rk)), help="Worst case of the programs listed below.")
        c2.caption("Step, multi-ramp, hold, reverse and protein-like programs")
        sn = val["snyder_G"]
        c3.metric("Snyder compression factor", _sci(max(r["rel_diff"] for r in sn)), help="Engine vs G² = 1 − q + q²/3 with q = 2.3·b·k_e/(1+k_e)")
        c3.caption("Gradient band-compression factor G")

        with st.expander("Retention time vs RK4: every program", expanded=False):
            df = pd.DataFrame(rk).rename(columns={"case": "Program", "tR_exact_min": "tR exact (min)", "tR_rk4_min": "tR RK4 (min)", "rel_error": "Relative difference"})
            st.dataframe(df, hide_index=True, width="stretch",
                         column_config={"tR exact (min)": st.column_config.NumberColumn(format="%.4f"), "tR RK4 (min)": st.column_config.NumberColumn(format="%.4f"),
                                        "Relative difference": st.column_config.NumberColumn(format="%.1e")})
            st.caption("RK4 integrates dx/dt = 1/(t₀(1+k)) with the mobile-phase composition at the band's own position. The residual in the step program is the "
                       "RK4 step crossing the discontinuity; the exact solution has none.")
        with st.expander("Peak width vs an independent Monte-Carlo random walk", expanded=True):
            df = pd.DataFrame(val["monte_carlo"]).rename(columns={
                "case": "Regime", "sigma_theory_s": "σ theory (s)", "sigma_montecarlo_s": "σ Monte-Carlo (s)", "ratio": "Theory / MC",
                "compression_G": "Compression G (σ gradient / σ isocratic-equivalent)", "n_molecules": "Molecules"})
            st.dataframe(df, hide_index=True, width="stretch")
            st.caption("The Monte-Carlo simulation moves individual molecules with random displacements and measures the spread of their elution "
                       "times; it shares no code path with the analytic width integral. Agreement within 2.5 % (ratios 0.996-1.024; sampling error ~1-2 %) in all three "
                       "regimes confirms the width theory, including the strong band compression of a steep protein gradient (G≈0.58, the known limit 1/√3).")
        with st.expander("Gradient compression factor vs Snyder's closed form"):
            df = pd.DataFrame(sn).rename(columns={"G_engine": "G engine", "G_closed_form": "G closed form", "rel_diff": "Relative difference"})
            st.dataframe(df, hide_index=True, width="stretch")
            st.caption("With plate height held constant, the engine's compression factor equals G² = 1 − q + q²/3 (q = 2.3·b·k_e/(1+k_e)), "
                       "which is the textbook gradient-compression factor written in a different parametrisation. It was derived independently "
                       "from the LSS integral and agrees to numerical precision.")

    # ------------------------------------------------------------------ peptide self-consistency
    st.markdown(section_title("Peptide model: internal self-consistency (not accuracy)"), unsafe_allow_html=True)
    st.markdown(
        "The peptide model first predicts *at what % acetonitrile a peptide elutes in a reference gradient*, then converts that into LSS "
        "parameters. This check re-simulates the reference gradient with the engine and confirms the engine returns the intended elution "
        "composition for every library peptide and protein. **It proves the conversion is consistent, not that the prediction is right.**")
    if st.button("Run self-test on all library entries", key="val_selftest"):
        res = _self_test()
        st.markdown(callout("ok" if res["ok"] else "error", f"max |Δφ| = {res['max_abs_dphi']:.2e}",
                            "Simulated elution composition equals the intended value for all entries." if res["ok"] else "Mismatch - please report."),
                    unsafe_allow_html=True)
        df = pd.DataFrame(res["rows"], columns=["Compound", "φ intended", "φ simulated", "tR in reference gradient (min)"])
        df["Δφ"] = (df["φ simulated"] - df["φ intended"]).abs()
        st.dataframe(df, hide_index=True, width="stretch", height=320)

    # ------------------------------------------------------------------ explicit limits
    st.markdown(section_title("What has not been validated"), unsafe_allow_html=True)
    try:
        from rplc import peptides
        stated = f"<p><b>Peptide/protein model, as stated by the module:</b> {peptides.ACCURACY_STATEMENT}</p><p>{peptides.PROTEIN_CAVEAT}</p>"
    except Exception:  # noqa: BLE001
        stated = ""
    st.markdown(callout("info", "", stated + (
        "<ul><li>No retention-time benchmark against measured data has been run for peptides, proteins or small molecules.</li>"
        "<li>Absolute <b>peak widths and peak capacities are probably optimistic</b>, especially for proteins (an independent review of the model output "
        "estimated by recollection, not by measurement, that real peak capacities may be 1.5-2x lower). The plate-height constants are teaching values.</li>"
        "<li>Pore size acts on <b>efficiency only</b> (restricted diffusion of large solutes in narrow pores, Renkin hindrance); the loss of accessible "
        "surface - i.e. lower retention and recovery of proteins on 100 &Aring; packings - is not modelled.</li>"
        "<li>Retention factors of proteins at the starting composition are extrapolations of log k &minus; S&phi; and can be astronomically large "
        "(shown as '&gt; 10<sup>6</sup>'); only the region near elution is meaningful.</li>"
        "<li>Peak tailing (silanol/metal interactions, overload) is not predicted unless you add a tail by hand; real peaks of basic peptides in formic acid, "
        "or of proteins at low temperature, are broader than modelled.</li>"
        "<li>Non-LSS behaviour (curved log k vs φ, on/off protein behaviour, conformational changes on the column), adsorption losses, "
        "carry-over, secondary retention, and column ageing are not modelled.</li>"
        "<li>Mobile-phase pH is the aqueous eluent pH; apparent pH and pKa shift in acetonitrile/water and are ignored.</li>"
        "<li>The 'advisor' alerts are rules of thumb with documented thresholds, not guarantees.</li></ul>")), unsafe_allow_html=True)

    st.markdown(section_title("Making the predictions yours"), unsafe_allow_html=True)
    st.markdown(
        "1. **Calibrate** the peptide model with two or more standards you actually injected (Method development ▸ Calibrate to my column). "
        "It fits an offset/scale of the predicted elution composition so simulated retention times match yours.\n"
        "2. **Fit LSS parameters from two scouting gradients** (Method development ▸ Scouting & LSS fit). With measured retention times from runs of "
        "different gradient time, the engine's exact equations recover each analyte's *own* log k<sub>w</sub> and S and then predict any other gradient "
        "- this is the physically best-founded way to use the engine on real samples.\n"
        "3. Treat everything else as a way to *see trends* - how gradient time, temperature, additive and column choice move peaks - not as a retention-time oracle.",
        unsafe_allow_html=True)

    st.markdown(section_title("Sources named in the model code (see module docstrings for full provenance)"), unsafe_allow_html=True)
    st.markdown(
        "- Guo D., Mant C.T., Taneja A.K., Parker J.M.R., Hodges R.S. (1986) *J. Chromatogr.* 359, 499-518: residue retention coefficients (pH 2.0, TFA, C18).\n"
        "- Dwivedi R.C. et al. (2008) *Anal. Chem.* 80(18), 7036-7042: TFA and formic-acid residue coefficient sets (as distributed in pyteomics); only their *difference* is used, to model weaker ion pairing.\n"
        "- Snyder L.R., Dolan J.W. (2007) *High-Performance Gradient Elution*, Wiley: LSS model, gradient steepness *b*, compression factor.\n"
        "- Pace C.N., Vajdos F., Fee L., Grimsley G., Gray T. (1995) *Protein Sci.* 4, 2411-2423: ε<sub>280</sub> from Trp/Tyr/cystine.\n"
        "- Kuipers B.J.H., Gruppen H. (2007) *J. Agric. Food Chem.* 55, 5445: ε<sub>214</sub> of peptides/proteins (additive estimate used here is approximate).\n"
        "- Young M.E., Carroad P.A., Bell R.L. (1980) *Biotechnol. Bioeng.* 22, 947: diffusion coefficients of globular proteins.\n"
        "- Wilke C.R., Chang P. (1955) *AIChE J.* 1, 264: diffusion of small solutes. Knox J.H. (1977) *J. Chromatogr. Sci.* 15, 352: reduced plate-height equation.",
        unsafe_allow_html=True)
