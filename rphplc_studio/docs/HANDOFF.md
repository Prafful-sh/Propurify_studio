# RP-HPLC Studio - handoff

State at handoff: PR #1 (`claude/clever-rubin-9ggtnz` -> `main`) is open. 436 tests pass in a fully provisioned
environment; the app was checked end to end in a headless browser for peptides, proteins and small molecules.

## 1. Get running (5 minutes)

```bash
git clone https://github.com/Prafful-sh/Propurify_studio.git
cd Propurify_studio
git checkout claude/clever-rubin-9ggtnz          # or main once PR #1 is merged
cd rphplc_studio
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt                      # runtime deps + verification-only libs + pytest
streamlit run app.py                                     # http://localhost:8501
python -m pytest tests -q                                # ~3 min (the tab tests drive the whole app with AppTest)
```

Developed on Python 3.13 and Streamlit 1.68. `requirements.txt` asks for Streamlit >= 1.51 and the code should run on
Python >= 3.10, but **older versions were not tested**.

Faster loops: `pytest tests/test_engine.py -q` (< 5 s), `tests/test_phases.py`, `tests/test_smallmol.py`,
`tests/test_peptides.py`. Without `pyteomics`/`biopython`/`rdkit`/`playwright` the tests that need them **skip with a
message** (they verify constants/masses against reference libraries; the app never imports them). For the two
headless-browser layout tests: `playwright install chromium`, or set `RPLC_CHROMIUM` to any Chromium/Chrome executable.

Other scripts: `python scripts/validate_engine.py` (re-computes `data/engine_validation.json` shown in the app),
`python scripts/smoke_modules.py` (full library chain, ~1 min).

## 2. Mental model

```
Compound (what it is)  --ref_params(cond)-->  (log kw, S) on the REFERENCE system (C18, ACN/water, 25 C, additive/pH of cond)
   --phases.condition_modifiers(cond, kind)-->  effective (log kw, S)  =  engine.Analyte
   --engine.simulate(Method, analytes)-->  Simulation  (tR, widths, Rs, trajectories, chromatogram, pressure)
```

| Change this | Where |
|---|---|
| Gradient physics, peak widths, plate height | `rplc/engine.py`, `rplc/physics.py` (exact LSS in the inlet-time frame; see module docstring) |
| Columns, ligands, additives, instruments, temperature/organic scaling | `rplc/phases.py` |
| Peptide/protein retention, sequence parsing, UV response, calibration, library | `rplc/peptides.py` |
| Small-molecule retention, pH/ionisation, library | `rplc/smallmol.py` |
| Scouting, LSS fit, optimiser, focused gradient, scale-up | `rplc/method_dev.py` |
| Figures, SVG schematics, the inside-the-column studio (HTML/JS) | `rplc/viz.py`, `rplc/_studio_js.py` |
| Concepts, glossary, quiz, troubleshooting, advisor rules | `rplc/learn.py` |
| Sidebar -> settings -> simulation | `ui/sidebar.py`, `ui/build.py` |
| A tab | `tabs/<name>.py` (`render(ctx)`); big tabs are lazily rendered sections (`tabs/_principles_*.py`, `tabs/_develop_*.py`) |

`docs/MODULE_CONTRACT.md` is the design-time interface spec (the code is authoritative).

## 3. Conventions and gotchas that are easy to break

* **Scientific integrity.** No invented citations or benchmark numbers. A constant is verified (reference library or a
  calculation you ran) or flagged `approx`/`illustrative` in code *and* in user-visible text. Every prediction states
  its accuracy honestly ("not benchmarked" is a valid statement).
* **Offline at runtime**, no new runtime dependencies beyond numpy/scipy/pandas/plotly/streamlit. `pyteomics`,
  `biopython`, `rdkit`, `playwright` are verification-only.
* **Units:** min, mL, mL/min, mm, bar, cP, degC; `phi` is a 0..1 organic fraction, `%B` is 0..100 (eluent B can be < 100 % organic).
* **HTML safety:** `ui.style.callout(kind, title, body_html)` escapes the *title* itself - pass a plain title (escaping it
  too double-escapes); the *body* is trusted HTML, so escape any user-derived text (compound names!) yourself.
  `tests/test_app_security.py` sends hostile names through the whole app; keep it green.
* **Streamlit:** use `width="stretch"` (`use_container_width` is removed). All tabs run on every rerun, so keep sections
  lazy (radio-selected), wrap interactive blocks in `@st.fragment`, cache with explicit string keys. Never assign a
  sidebar widget key directly: set `st.session_state["_pending"] = {...}` and `st.rerun()` (see `ui/sidebar.apply_pending`).
* **Amounts are auto-scaled** in `ui/build.py` so the tallest peak is ~0.4 AU; this rescales `Compound.amount_nmol` each run.
* **One plate-height model:** `engine._plate_height_tilde` (includes Renkin pore hindrance). `viz` delegates to it; do not
  re-implement it elsewhere.
* **Quoted numbers live in docstrings *and* tests** (notably `smallmol.py`: S_HYD, ladder alpha, k values). If you retune a
  constant, recompute and update both.
* `plotly_layout()` pins the plotly template; importing streamlit otherwise changes figure layout.

## 4. What is not done (prioritised)

**Science (the big one)**
1. **Benchmark the retention models against measured data.** Nothing here has been compared with real retention times.
   Use the in-app calibration (Method development) with 2-3 peptide standards on your column first, then consider fitting
   `S = 0.48 M^0.44`, the peptide length factor, the protein elution model and the Knox constants to real runs.
2. Peak widths / peak capacities are probably optimistic, especially for proteins (plate-height constants are teaching values).
3. Pore size acts on efficiency only; retention/recovery loss of proteins in small pores is not modelled.
4. Not modelled: tailing (silanols, metals, overload), phenyl pi-pi and organic-solvent selectivity differences, non-LSS /
   on-column conformational behaviour, apparent pH shifts in ACN/water.
5. `method_dev.fit_lss` reports "degenerate" for very large-S proteins whose log kw exceeds the solver bound (16); a
   reparametrisation (log k at a reference phi) would fix it.

**Engineering**
6. The **tab layer has not had the independent adversarial review** the library modules got.
7. **No CI** (the repo has no workflows). A GitHub Actions job running `pytest tests -q` would help; slow AppTest-heavy files could be trimmed.
8. Untested: Streamlit 1.51 floor, Python < 3.13.
9. `tabs/_develop_a.py` is at its size limit - split before adding features. "Reset all settings" also clears calibration.
10. Cosmetic (`viz`): peak-name annotations in `fig_gradient_program` can overlap tick labels; chromatogram legend height is
    estimated for ~640 px plots; `tabs/chromatogram.py` uses private `viz._legend_rows/_LEGEND_ROW_PX` - make them public.

**Feature ideas (not requested, just candidates):** overlay your own exported chromatogram CSV on the simulation; export a
method report; import a gradient table; calibration from a CSV of standards.

## 5. Paste-ready kickoff prompt for an agent

> You are continuing work on **RP-HPLC Studio** in `rphplc_studio/` of this repository (branch
> `claude/clever-rubin-9ggtnz`, PR #1). Read `rphplc_studio/docs/HANDOFF.md` and `rphplc_studio/README.md` first, then run
> the setup in HANDOFF section 1 and confirm `python -m pytest tests -q` passes before changing anything. Follow the
> conventions in HANDOFF section 3 (scientific integrity, HTML escaping, Streamlit rules). Work in small commits on the
> branch; after each change run the relevant tests plus `tests/test_app_security.py`. Start with: <PICK ONE: item 1, 6, 7
> or 5 from HANDOFF section 4>. Do not present model output as measured data.

## 6. If an AI session is also watching PR #1

The Claude Code session that created the PR is subscribed to its GitHub events and has a periodic check-in. Pushing from
two places to the same branch risks divergent histories: tell that session to stop watching, or work on a separate branch.
