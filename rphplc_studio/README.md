# RP-HPLC Studio 📈

### Reversed-phase HPLC simulator, method-development lab and teaching workbench — peptides, proteins, small molecules

**RP-HPLC Studio** is an offline Python/Streamlit app, a companion to [ProPurify Studio](../README.md), for *understanding* reversed-phase HPLC. Give it a sample (library compounds, pasted peptide/protein sequences, or logP/pKa for small molecules), a column and a gradient; it simulates the run, lets you watch the bands move through the column, and walks through the theory and the method-development workflow with your own sample as the example.

> **Teaching-grade estimates, not measurements.** The gradient physics is exact for its model and verified numerically (below). The *retention parameters* that feed it come from published additive models and rules of thumb that have **not been benchmarked against measured retention times in this project**. Use the app to see trends and to plan experiments; calibrate with your own standards before trusting absolute retention times. The app states this in the UI (tab **Validation & scope**).

---

## Run it

```bash
cd rphplc_studio
pip install -r requirements.txt        # streamlit, plotly, pandas, numpy, scipy
streamlit run app.py                   # http://localhost:8501
```

No network access, GPU or database is needed at run time. Developed and tested on Streamlit 1.68 (`requirements.txt` asks for ≥ 1.51; older versions were not tested).

## What you can do (seven tabs)

| Tab | What it gives you |
|---|---|
| **Chromatogram** | Simulated detector trace with gradient and composition overlays, peak table (tR, %B at elution, k, σ, Rs, height), per-peak "why does it elute here?" cards (residue contributions for peptides, logD/pH for small molecules), peak-width budget, band compression, pressure trace, resolution advice, CSV export. |
| **Inside the column** | Interactive cutaway: the mobile-phase composition sweeps through the column, each analyte is a band at its true position with its true spatial width, and the chromatogram builds up underneath. Four live "what-if" experiments with *Apply* buttons. |
| **How RP-HPLC works** | Eight small experiments on *your* sample: retention mechanism, k vs %B (why large molecules elute in a narrow %B window), gradient vs isocratic, gradient steepness *b*, ion-pairing additives (TFA / FA / DFA / HFBA / buffers), pH and ionisation, organic modifier / temperature / stationary phase, sample solvent and injection volume. |
| **Method development** | Two-run scouting → per-analyte LSS fit (from simulated *or your own* retention times), resolution maps, constrained auto-optimisation, focused gradients for peptide purification, scale-up to prep columns, and **calibration of the peptide model to your standards**. |
| **Column & hardware** | van Deemter curves, particle size vs pressure, dwell and extra-column volume, pore-size hindrance, viscosity and pressure, what-if removal of each peak-broadening source. |
| **Learn & troubleshoot** | 31 concept cards with equations, an 82-term glossary, a 26-question quiz, 36 troubleshooting entries, and the full rule-based method advisor. |
| **Validation & scope** | The verification numbers (computed by `scripts/validate_engine.py`), a component-by-component statement of what each model can and cannot do, and a live self-consistency test. |

The sidebar holds the sample (23 peptides, 13 proteins, 40 small molecules, 13 starter mixes, or your own), 15 generic column presets, 3 instrument classes (HPLC / UHPLC / semi-prep), 3 organic modifiers, 9 mobile-phase additives, and the gradient. A rule-based **method advisor** flags problems (pressure, pH vs column stability, protein on a small-pore column, strong sample solvent, TFA with MS, missing re-equilibration, peaks cut off at the end of the run, …).

## How it works

* **Gradient migration (exact for the LSS model).** Retention follows `log₁₀ k = log k_w − S·φ`. A band at column position *x* sees the mobile phase that entered the column at inlet-time `s = t − t₀·x`, and in that frame `dx/ds = 1/(t₀·k(φ_in(s)))` — so for piecewise-linear gradients (any number of ramps, holds, steps, plus dwell volume) elution times are analytic, with **no time-stepping error**.
* **Peak widths.** First-order dispersion theory gives `σ_col² = t₀²·k_e²·∫₀¹ (H/L)·((1+k)/k)² dx`. It reduces to the textbook isocratic `t₀²(1+k)²/N` and contains **gradient band compression** automatically. Plate height is a Knox-type equation with solute-size- and retention-dependent mass-transfer terms, diffusion from Wilke–Chang / Young et al., and Renkin-hindered diffusion in the pores (why proteins need wide pores). Injection (with an illustrative strong-solvent heuristic), extra-column volume, detector time constant and optional tailing are added in quadrature.
* **Peptide retention.** Guo et al. (1986) residue coefficients (verified against `pyteomics`), terminus/modification terms, a length correction and an additive (TFA vs FA …) shift model → organic % at elution in the reference gradient → exact conversion to `(log k_w, S)`. **Proteins** use a coarse mean-hydrophobicity/size model (expect ±10 % ACN or worse).
* **Small molecules.** `log k_w ≈ 0.85·logD(pH)`, S from molecular weight and hydrophobicity; ionised forms partition ~2–4 log units lower, giving the classic pH switching of acids and bases.
* **Conditions.** Stationary phase, organic modifier and temperature scale the reference parameters (generic classes, van't Hoff-type temperature terms).

## Verification

Computed by `python scripts/validate_engine.py` (results in `data/engine_validation.json`, shown in the app):

| Check | Result |
|---|---|
| Retention time vs the textbook closed form (2,000 random linear gradients, with dwell) | max relative error 7×10⁻¹⁶ |
| Retention time vs brute-force RK4 integration (step, multi-ramp, reverse, protein-like programs) | worst 1.1×10⁻⁵ |
| Peak width vs an independent Monte-Carlo random walk (peptide, steep protein, small molecule) | theory/MC = 0.995 – 1.024 |
| Gradient compression factor vs Snyder's closed form `G² = 1 − q + q²/3` | max difference 7×10⁻⁸ |

The full suite (`python -m pytest tests -q`, 430+ tests, ~3 min) also covers the catalogue, retention models (constants checked against `pyteomics`, `Biopython`, `RDKit`), the advisor rules, every figure builder (including headless-browser layout checks) and every tab (headless `AppTest` runs for peptides, proteins and small molecules). `scripts/smoke_modules.py` exercises the whole library chain.

## Known limitations (also stated in the app)

* **Retention models are not benchmarked** against measured data (peptides: several % ACN uncertainty, more for long/structured sequences; proteins: ±10 % ACN or worse; small molecules: logP-only, polar and H-bonding compounds deviate).
* **Absolute peak widths and peak capacities are probably optimistic**, especially for proteins; the plate-height constants are teaching values.
* **Pore size acts on efficiency only.** The retention and recovery loss of proteins in small pores is not modelled.
* Tailing is not predicted (silanol/metal interactions, overload); non-LSS behaviour, on-column conformational changes, adsorption losses, carry-over and column ageing are not modelled.
* pH is the aqueous eluent pH; apparent pH/pKa shifts in acetonitrile are ignored. Phenyl π–π selectivity and organic-solvent selectivity differences are not modelled.
* Column and instrument presets are generic classes, **not vendor specifications**; pressures are ±30 %.

## Layout

```
app.py                 Streamlit shell (sidebar, KPI strip, alerts, tabs)
ui/                    sidebar, settings → simulation context, CSS/HTML helpers
tabs/                  one module per tab (+ lazily rendered sections for the two big tabs)
rplc/
  engine.py physics.py exact LSS gradient simulation, band widths, hydraulics, plate height
  phases.py            column / ligand / organic / additive / instrument catalogue and condition modifiers
  peptides.py          peptide & protein retention, sequence utilities, UV response, calibration
  smallmol.py          logD/pKa retention, pH scans, small-molecule library
  method_dev.py        scouting, LSS fit, sweeps, optimiser, focused gradients, scale-up
  viz.py _studio_js.py plotly figures, SVG schematics, the inside-the-column studio (self-contained HTML/JS)
  learn.py             concepts, glossary, quiz, troubleshooting, rule-based advisor
  compounds.py         Compound → effective LSS parameters under given conditions
tests/ scripts/ data/  regression suite, validation scripts, validation results
docs/MODULE_CONTRACT.md design-time module contract
```

## Sources named in the model code

Guo, Mant, Taneja, Parker & Hodges (1986) *J. Chromatogr.* 359, 499–518 (residue coefficients); Dwivedi et al. (2008) *Anal. Chem.* 80, 7036 (TFA/FA coefficient sets, as distributed in `pyteomics`); Snyder & Dolan (2007) *High-Performance Gradient Elution* (LSS, steepness, compression); Pace et al. (1995) *Protein Sci.* 4, 2411 (ε₂₈₀); Kuipers & Gruppen (2007) *J. Agric. Food Chem.* 55, 5445 (ε₂₁₄); Young, Carroad & Bell (1980) *Biotechnol. Bioeng.* 22, 947 (protein diffusion); Wilke & Chang (1955) *AIChE J.* 1, 264; Knox (1977) *J. Chromatogr. Sci.* 15, 352. See the module docstrings for provenance and which values are verified versus approximate.
