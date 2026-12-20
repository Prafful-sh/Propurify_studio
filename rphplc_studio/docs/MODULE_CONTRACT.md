> **Design-time contract.** This is the interface specification the library modules were built against. The code is authoritative: several modules go beyond it (extra helpers, richer dict schemas) and `phases.py` is no longer a stub. Paths below are relative to `rphplc_studio/`.

# RP-HPLC Studio - architecture & module contract

Sibling of ProPurify Studio (repo root). Streamlit app, **offline at runtime**, pure Python/NumPy/SciPy/Plotly.
Audience: bench scientists (peptide / protein / small-molecule purification & analysis) and learners.
Package: `rphplc_studio/rplc/`  (run python from `rphplc_studio/`).

Python for all dev work (has streamlit, plotly, scipy, pandas, pytest, pyteomics, biopython, rdkit):
`/tmp/claude-0/s/680819864923/scratchpad/venv/bin/python`

`pyteomics`, `biopython`, `rdkit` are **verification-only** tools: use them in tests/one-off checks to
validate constants, masses and sequences. They must NOT be imported by app code (`rplc/`, `app.py`, `tabs/`).

## 0. Scientific-integrity rules (apply to every module)
1. Never invent a citation, a literature value or a benchmark number. A constant is either (a) verified against
   an installed reference library / a calculation you ran, or (b) clearly flagged approximate/illustrative
   in a docstring **and** in user-visible text (`"confidence": "approx"|"illustrative"` keys where a dict is used).
2. Explanatory text shown to users must be correct *and* hedged where the model is an approximation. Prefer
   "typically", "in the model", "approximately". No marketing language. Do not name commercial products as if
   our numbers were their specifications - describe generic column classes ("C18, 100 Å, 5 µm, fully porous").
3. All quantities carry units in names/docstrings. Time = min, flow = mL/min, length = mm, volume fraction phi in 0..1,
   %B in 0..100, pressure = bar, viscosity = cP, temperature = degC.
4. Model outputs are teaching-grade estimates. Every user-facing prediction function documents its expected
   accuracy honestly (e.g. "+/- 3 % ACN at elution for tryptic-size peptides" ONLY if you measured it; otherwise say
   "not benchmarked").
5. No network access at runtime. No new third-party dependencies beyond: numpy, scipy, pandas, plotly, streamlit.
6. Don't edit files you don't own. If you need a signature change in someone else's module, report it instead.
7. Each module ships `tests/test_<module>.py` (plain `assert`s, pytest-compatible, also runnable as
   `python tests/test_<module>.py`). Tests must be fast (< 20 s) and deterministic.

## 1. Existing, validated core (owner: architect - DO NOT EDIT)
* `rplc/physics.py`  viscosity_cP(phi,T,org), diffusion_cm2_s(mw,kind,phi,T,org), void_volume_mL, pressure_drop_bar,
  reduced_plate_height(nu,k,kind) (Knox).
* `rplc/engine.py`   Column, Gradient, Detector, Method, Analyte, Simulation, simulate(method, analytes),
  retention_times(method, log_kw, S) (fast exact path), analytic_linear_tR, isocratic_k.
  Exact LSS gradient migration (log10 k = log_kw - S*phi, phi organic fraction), band widths incl. gradient
  compression (verified against RK4 and Monte-Carlo), chromatogram synthesis, resolution, peak capacity,
  `Simulation.trajectory/band_positions/band_profile/pressure_trace/chromatogram/to_dataframe`.
  READ engine.py before using it.  `Method.replace(**kw)` creates modified copies.
* `rplc/compounds.py` Compound dataclass + dispatch: `ref_params`, `epsilon_at`, `to_analyte`, `build_analytes`,
  `make_builder`, `assign_colors`, `PALETTE`.
* `rplc/theme.py`    colours + `plotly_layout()`.
* `rplc/phases.py`   **STUB now** -> replaced by the `phases` owner (see section 2.1).

Data flow:  `Compound` --(`peptides|smallmol.ref_params(c, cond)` -> log_kw_ref, S_ref on the REFERENCE system:
fully-porous C18, ACN/water, 25 degC, additive/pH taken from `cond`)--> `phases.condition_modifiers(cond, kind)`
(-> d_logkw, S_scale for ligand, organic, temperature) --> `engine.Analyte` --> `engine.simulate(method, analytes)`.

## 2. Modules to build

### 2.1 `rplc/phases.py`  (owner: PHASES)   tests: `tests/test_phases.py`
Keep exactly these names (add more freely):
```python
REF_TEMP_C = 25.0
@dataclass(frozen=True) class Conditions: ligand:str='C18'; organic:str='ACN'; additive:str='TFA_0.1'; temp_C:float=30.0; cal:Tuple[float,float]=(1.0,0.0)
LIGANDS   : Dict[str,dict]   # keys EXACTLY: 'C18','C8','C4','PHENYL','POLYMER'
ORGANICS  : Dict[str,dict]   # keys EXACTLY: 'ACN','MeOH','IPA'
ADDITIVES : Dict[str,dict]   # keys EXACTLY: 'TFA_0.1','TFA_0.05','FA_0.1','DFA_0.1','HFBA_0.1','H3PO4_20mM',
                             #               'NH4FA_10mM_pH3.5','NH4OAc_10mM_pH6.8','NH4HCO3_10mM_pH10'
COLUMNS   : Dict[str,dict]   # >= 10 generic presets (see below)
INSTRUMENTS: Dict[str,dict]  # keys EXACTLY: 'HPLC','UHPLC','SEMIPREP'
def condition_modifiers(cond: Conditions, kind: str) -> Tuple[float,float]   # (d_log_kw, S_scale); kind in peptide|protein|small
def make_column(key: str) -> engine.Column
def make_method(column_key, instrument_key='HPLC', *, gradient=None, flow_mL_min=None, temp_C=None, organic='ACN',
                additive='TFA_0.1', detect_nm=214.0, inj_uL=None, sample_phi=None, phi_B=None, run_time_min=None) -> engine.Method
def mobile_phase_text(cond: Conditions, phi_B: float=1.0) -> str     # "A: water + 0.1 % (v/v) TFA   B: acetonitrile + 0.1 % TFA"
def baseline_drift_mAU_per_phi(additive_key: str, wavelength_nm: float, organic: str='ACN') -> float  # illustrative
def column_volumes(method) -> float   # V0 in mL (convenience)
def equilibration_time_min(method, n_column_volumes: float = 10) -> float
```
Dict schemas (all values documented; use `.get` defensively elsewhere):
* LIGANDS[k]: `label, carbon_load_pct (approx|None), ph_min, ph_max, max_temp_C, rel_retention: {'small','peptide','protein'}`
  (k relative to C18 = 1.0, e.g. C8 small ~0.5-0.7; used as `d_logkw = log10(rel)`), `S_scale: {'small','peptide','protein'}` (optional),
  `selectivity: str`, `best_for: str`, `pitfalls: str`, `confidence: 'approx'`.
* ORGANICS[k]: `label, phi_scale` (phi_ACN-equivalent = phi_org / phi_scale; ACN 1.0; MeOH ~1.2-1.4; IPA ~0.6-0.8 - justify),
  `uv_cutoff_nm, ms_ok: bool, high_pressure: bool, notes: str, best_for: str`.
* ADDITIVES[k]: `label, conc_text, ph (float, of the aqueous eluent), kind ('ion_pair_acid'|'acid'|'buffer'|'base_buffer'),
  uv_cutoff_nm, ms_suppression (0..3), ion_pair_strength (0..3), volatile: bool, notes: str, confidence`.
* COLUMNS[k]: `label, column: dict (kwargs for engine.Column incl. name, ligand key matching LIGANDS, pore_A, dp_um, eps_t,
  flow_resistance), sample_kinds: list[str], default_flow_mL_min, flow_range:(lo,hi), max_pressure_bar, ph_min, ph_max, max_temp_C,
  instrument: 'HPLC'|'UHPLC'|'SEMIPREP', notes`. Presets must include: classic small-molecule C18 4.6x150 5 µm 100 Å; UHPLC C18
  2.1x100 1.7 µm; wide-pore (300 Å) C18 4.6x250 5 µm and 2.1x150 core-shell; wide-pore C4 4.6x250 and 2.1x100; C8; phenyl; polymeric
  1000 Å for proteins; semi-prep C18 21.2x250 10 µm wide-pore.
* INSTRUMENTS[k]: `label, dwell_mL, sigma_ec_uL, detector_tau_s, max_pressure_bar, inj_uL_default, flow_range, notes`.
Physics notes: temperature enters `condition_modifiers` as van't Hoff-like d_logkw (approx -0.5..-1.5 % k per degC for small,
more for peptides/proteins; justify) relative to `REF_TEMP_C`; `S_scale` combines organic phi_scale (S_eff = S/phi_scale),
ligand and a small temperature term. Pressure-related `flow_resistance` per column class must give plausible operating pressures
(check: 4.6x150 5 µm ~ 60-100 bar at 1 mL/min 50 % ACN; 2.1x100 1.7 µm ~ 350-550 bar at 0.4 mL/min) - verify via
`engine.simulate(...).pressure_trace()`.

### 2.2 `rplc/peptides.py`  (owner: PEPTIDES)   tests: `tests/test_peptides.py`
Peptides AND proteins. Retention model (document it in the module docstring with equations):
* Additive residue-coefficient (Guo et al. 1986, 0.1 % TFA, C18, 1 %B/min; table available as `pyteomics.achrom.RCs_guo_ph2_0`
  - copy the 20 numbers into the module and verify equality against pyteomics in tests) + terminal corrections + a modest length
  term you justify. Krokhin et al. (TFA and FA sets also in pyteomics.achrom) give an *additive-dependent* shift: use
  `RC_FA - RC_TFA` per residue (scaled; document) to model TFA -> FA (and DFA/HFBA/phosphate/buffers heuristically: basic residues
  more hydrophilic when the ion-pairing agent is weaker; HFBA stronger ion pairing = longer retention of basic peptides).
* The additive-model retention time maps to the organic fraction at elution under the Guo reference gradient
  (1 %B/min, 0 % start, column 250x4.1 mm 1 mL/min -> t0 ~ 2.1 min, dwell ~ 0.3 min; state your assumptions) and from there to
  `log_kw` analytically (single linear ramp, see engine.analytic_linear_tR derivation:  k0 = (10^(S (phi_e-phi0)) - 1)/(2.303 b) + t_D/t0,
  b = S*m*t0, m = d phi/dt; log_kw = log10(k0) + S*phi0). Provide a numerical self-test that simulating the reference
  gradient with engine.simulate returns the intended elution composition.
* S from molecular size: peptides/proteins S ~ 0.48*M^0.44 (Snyder-type empirical rule; cite as approximate, make overridable via meta).
* Proteins: coarse (state "+/- 10 % ACN, tertiary structure & hydrophobic footprint ignored"). Derive from mean residue hydrophobicity
  and size; must still give sensible ordering and a plausible 25-60 % ACN window with TFA on wide-pore C4/C18.
* Calibration: `calibrate(observed: Sequence[Tuple[Compound,float]], method, cond, detect_nm=214.0) -> Calibration` fits the
  2-parameter affine map of the predicted reference elution composition (alpha, beta) so simulated tR match user-measured tR
  (scipy least_squares + engine.retention_times); `Conditions.cal=(alpha,beta)` is then applied inside `ref_params`.
  Needs >= 2 standards; returns rmse and refuses degenerate input with a clear ValueError.
Public API:
```python
def clean_sequence(s) -> str; def parse_sequences(text) -> List[Tuple[str,str]]   # FASTA | "name,SEQ" | "name SEQ" | bare SEQ lines
def sequence_mass(seq, monoisotopic=False, n_disulfide=0, nterm_acetyl=False, cterm_amide=False) -> float   # verify with Biopython in tests
def peptide_compound(sequence, name=None, *, amount_nmol=1.0, n_disulfide=0, nterm_acetyl=False, cterm_amide=False, **meta) -> Compound
def protein_compound(sequence, name=None, *, mw=None, cofactor_mass=0.0, n_disulfide=0, amount_nmol=1.0, **meta) -> Compound
def ref_params(c, cond) -> (log_kw_ref, S_ref)         # REQUIRED by compounds.py
def epsilon_at(c, detect_nm) -> float                  # REQUIRED; Pace 1995 at 280 (verify vs Biopython molar_extinction_coefficient); 214 nm: peptide-bond + side-chain additive (Kuipers & Gruppen 2007) flagged approximate; 254: rough
def hydrophobicity_index(seq, additive_key='TFA_0.1') -> float      # organic fraction at elution under reference gradient
def residue_contributions(seq, additive_key) -> pandas.DataFrame      # per-residue contribution table for teaching plots
LIBRARY_PEPTIDES: Dict[str,dict]  # >= 12 well-known peptides (sequence, mods, description); verify masses against literature average MW within 1 Da (state the literature value in the dict) 
LIBRARY_PROTEINS: Dict[str,dict]  # >= 8 well-known proteins with UniProt accession in dict; cross-check sequences against ../data or ../modules/sequence_parser.py CLASSROOM_PRESET_PROTEINS where they overlap
def library_compound(name) -> Compound
STARTER_MIXES: Dict[str, List[str]]   # e.g. 'Peptide standards (angiotensin II, bradykinin, ...)', 'Insulin chains + glucagon + GLP-1', 'Protein test mix'
```

### 2.3 `rplc/smallmol.py`  (owner: SMALLMOL)   tests: `tests/test_smallmol.py`
Small molecules: logP/pKa -> retention incl. mobile-phase pH ionisation (the classic RP-HPLC pH lesson).
```python
def logD(logP, pKa_acid, pKa_base, pH) -> float          # neutral+ion partitioning; ionised species ~3-4 log below neutral (documented assumption)
def small_molecule_compound(name, *, logP, mw, pKa_acid=None, pKa_base=None, epsilon_254=None, amount_nmol=1.0, void_marker=False, **meta) -> Compound
def ref_params(c, cond) -> (log_kw_ref, S_ref)   # log_kw = a*logD_eff + b (state a,b and the evidence; start from log kw ~ 0.85 logP for neutral aromatics), S ~ 0.25*sqrt(M) (Snyder) overridable via meta; mobile-phase pH from phases.ADDITIVES[cond.additive]['ph'] (note: apparent pH shifts in ACN; ignore, flag)
def epsilon_at(c, detect_nm) -> float            # illustrative
def ph_scan(c, cond, pH_values, pct_b=...) -> dict(pH=..., logk=...)  # for the teaching plot
LIBRARY_SMALL: Dict[str,dict]    # >= 25: void marker (uracil), neutral aromatics (benzene..butylbenzene / alkylphenone ladder), caffeine, theophylline, paracetamol, phenol,
                                 # acids (ibuprofen, naproxen, ketoprofen, benzoic acid), bases (propranolol, amitriptyline, nortriptyline, lidocaine...) with logP (experimental, give source type), pKa, MW
                                 # MW must equal RDKit-computed average MW from the SMILES you record (test it). 
MIXES: Dict[str, List[str]]      # 'Neutral test mix', 'Alkylphenone ladder', 'Acids & bases (pH demo)', 'Drug-like mix'
def library_compound(name) -> Compound
```
Void marker: `meta['void_marker']=True` -> log_kw ~ -4 (k ~ 0, elutes at t0), not shown as a normal peak label.

### 2.4 `rplc/method_dev.py`  (owner: METHODDEV)   tests: `tests/test_method_dev.py`   (depends ONLY on engine + compounds)
All functions take a `builder: Callable[[engine.Method], List[engine.Analyte]]` where retention depends on method temperature/organic.
```python
def scouting_runs(method, analytes, gradient_times_min=(10,30), b_start=None, b_end=None) -> dict   # tR matrix (runs x analytes) with exact engine times; flags not-eluted
def fit_lss(tR_runs, gradient_times_min, method_template, b_start, b_end) -> dict   # per analyte log_kw, S, residual, status ('ok'|'extrapolated'|'degenerate'); two- or multi-run, robust (brentq/least_squares), returns warnings
def predict_from_fit(fit, method) -> List[engine.Analyte]          # analytes with fitted LSS params (kind/mw/amount copied from template analytes)
def sweep_2d(builder, method, x: dict(name,values), y: dict(name,values), metric='min_rs') -> dict(X,Y,Z,labels)   # names in {'t_gradient','temp_C','b_start','b_end','flow','organic'...}; metrics min_rs|peak_capacity|run_time|pressure_max|n_resolved
def optimize_gradient(builder, method, *, target_rs=1.5, max_run_time=None, max_pressure=None, free=('t_gradient','b_start','b_end','temp_C'), bounds=...) -> dict(best_method, best_value, history, landscape_hint)
def focused_gradient(sim, target_index, *, window_pct=3.0, steepness_factor=0.25, wash_to=95) -> engine.Gradient   # shallow segment around the target's elution %B for prep purification
def scale_up(method, *, prep_id_mm, prep_length_mm=None, prep_dp_um=None, loading_factor=None) -> dict   # flow ~ d^2 (same linear velocity), keep t_G*F/V0 (column volumes) constant, injection volume/mass scaling; returns warnings
def gradient_slope_in_column_volumes(method) -> float   # %B change per column volume (Snyder "b-like" steepness)
def resolution_summary(sim) -> dict   # critical pair, Rs list, recommended actions (text) 
```
Include the standard "rule-of-thumb" check: gradient steepness b = S*dphi*t0/tG and the 'k* ~ 2-5 optimum' statement derived from engine results.

### 2.5 `rplc/viz.py`  (owner: VIZ)   tests: `tests/test_viz.py`   (depends on engine, theme, physics, compounds)
Plotly `go.Figure` builders (use `theme.plotly_layout`), all return a figure and never call `st.*`:
```python
fig_chromatogram(sim, *, show_gradient=True, label_peaks=True, noise=False, highlight=None, x_range=None, show_void=True, overlay_components=False)
fig_gradient_program(sim)                      # pump %B vs time + column-inlet and detector composition (shows dwell & t0 delays)
fig_lss_lines(sim)                             # log k (or k) vs %B for each analyte, gradient window shaded, elution marker
fig_peak_width_budget(sim)                     # stacked variance contributions per analyte (column/injection/extra-column/detector/tail)
fig_compression(sim)                           # isocratic-equivalent width vs actual gradient width (band compression)
fig_van_deemter(method, analytes, *, flow_range=None)   # H (or h) vs flow for the analytes' kinds, current flow marked, optimum shown
fig_pressure(sim)                              # pressure trace + limit line (viscosity maximum visible)
fig_heatmap(X, Y, Z, *, x_label, y_label, z_label, contour_levels=None, marker=None, colorscale=None)   # resolution maps (Rs=1.5 contour highlighted)
fig_tR_vs_tG(runs)                             # scouting-run retention vs gradient time
fig_residue_contributions(df)                  # bar chart for peptides.residue_contributions output
fig_ph_scan(scan)                              # log k vs pH for acids/bases (smallmol.ph_scan output)
column_studio_html(sim, *, height=640, initial_time_fraction=0.0) -> str    # SELF-CONTAINED HTML/JS/canvas, no CDN (see below)
svg_system_flow(method)  svg_retention_mechanism()  svg_ion_pairing()  svg_gradient_focusing()  svg_solvent_strength()  -> str  # XML-valid inline SVG strings
```
`column_studio_html`: interactive "inside the column" cutaway. Embeds JSON of `sim` (positions via `sim.band_positions`, widths via
`sim.band_profile`, gradient, chromatogram) into a single HTML page rendered by `streamlit.components.v1.html`. Features: column
drawing with C18-brush pores texture; mobile-phase composition colour-map along the column that moves with the gradient front
(`phi_inlet(t - t0*x)`); each analyte as a coloured Gaussian band at x_i(t) with width sigma_x; play/pause/speed slider/scrub bar;
live chromatogram trace building under the column with cursor; hover/legend showing k(t) and %B at the band; works offline; must
degrade gracefully (analytes that never elute); no external requests; responsive to width; keyboard accessible controls.

### 2.6 `rplc/learn.py`  (owner: LEARN)   tests: `tests/test_learn.py`   (depends on engine, phases interface, compounds)
Educational content + rule-based method advisor.
```python
CONCEPTS: List[dict]     # >= 14 concept cards: id, title, summary (<=2 sentences), body (markdown, correct & hedged), formula (LaTeX or None), try_this (what to change in the app), level ('basics'|'intermediate'|'advanced')
GLOSSARY: Dict[str,str]  # >= 40 terms (k, t0, tR, dwell volume, LSS, S, kw, b, band compression, peak capacity, Rs, ion pairing, silanol, pH, ...)
QUIZ: List[dict]         # >= 15 bench-style scenario questions: question, options (4), answer_index, explanation, topic
TROUBLESHOOTING: List[dict]  # >= 20 entries: symptom, category ('pressure'|'retention'|'peak shape'|'baseline'|'sensitivity'|'carryover'|'peptide'|'protein'|'prep'), likely_causes (list), checks (list), fixes (list)
@dataclass class Advisory: level: str ('error'|'warn'|'info'|'ok'); title: str; detail: str; topic: Optional[str]
def advise(method, sim, cond, compounds, detect_nm=214.0, column_key=None, instrument_key=None) -> List[Advisory]
```
`advise` rules (each unit-tested with a triggering and a non-triggering case): pressure vs limit (use phases.COLUMNS/INSTRUMENTS if keys given, else
sensible defaults); pH vs ligand pH range; temperature vs ligand limit; protein on small-pore (< 200 Å) column; peptides >5 kDa on C18 vs C4 hint;
wide-pore vs MS; TFA + MS suppression; FA at <= 220 nm baseline; MeOH + high pressure; strong sample solvent (sample_phi > initial phi); gradient
that ends before analytes elute / analytes eluting in the void (k0 < 1) / not eluted; dwell volume large vs t_G; too-steep gradient (tG/t0 small) and
too-shallow; missing re-equilibration (recommend >= 10 column volumes, give minutes); flow vs van Deemter optimum for the analyte class;
baseline drift with TFA at 214 nm; heat recommendations for proteins; hydrolysis risk (pH < 2 with T > 40 degC) ; carry-over for hydrophobic peptides.

## 3. App layer (written after modules exist; do not build now)
`app.py` shell + `tabs/*.py`, each tab exposing `render(ctx)`; `ctx` carries compounds, cond, method, detect_nm, analytes, sim, column_key, instrument_key.

## 4. Conventions
* Type hints, docstrings with units, no global mutable state, deterministic (seeded RNG).
* Modules import only what the dependency list allows. `from . import engine` style relative imports.
* Keep each module < ~1500 lines; split helpers if needed inside your own files.
* Every dict-of-content item has plain ASCII or standard Unicode; no emoji in data modules (the app adds icons).
