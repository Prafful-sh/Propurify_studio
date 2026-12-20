"""Tab 6 - Learn & troubleshoot: five lazily rendered sections over the in-repo teaching content (rplc.learn).

Sections (only the selected one runs)
    Concepts         the concept cards, filterable by level and text, basics first
    Glossary         alphabetical, searchable; terms behind the current sample/method are marked
    Quiz             one question at a time, stable shuffle seed, Check -> explanation, running score
    Troubleshooting  symptom -> likely causes / checks / fixes, plus "diagnose from my current run"
    Method advisor   every advisory of the current method by level, linked to its concept card

The content (CONCEPTS, GLOSSARY, QUIZ, TROUBLESHOOTING, Advisory) is written in-repo and trusted, but everything is
HTML-escaped before it goes into an HTML string anyway, and compound names (which reach this tab inside advisory
messages) are never trusted.  Interactive blocks are ``st.fragment`` s, so typing in a search box or answering a quiz
question does not re-run the simulation.  All quiz state lives under ``learn_quiz_*`` keys of ``st.session_state``.

The "diagnose from my current run" box links an advisor rule to bench symptoms through the explicit, hand-written
table ``RULE_SYMPTOMS`` below (an advisory describes a *condition* of the method, a troubleshooting entry describes a
*symptom*); rules without a defensible link are simply not listed, and tests/test_tab_learn.py checks that every
listed symptom still resolves to exactly one troubleshooting entry.
"""
from __future__ import annotations

import html
import random
import re
import traceback
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import streamlit as st

from rplc import learn
from ui import callout, kpi_grid, pill, pills, section_title

SECTIONS = ["Concepts", "Glossary", "Quiz", "Troubleshooting", "Method advisor"]

LEVELS = ["basics", "intermediate", "advanced"]
LEVEL_LABEL = {"basics": "Basics", "intermediate": "Intermediate", "advanced": "Advanced"}
LEVEL_COLOUR = {"basics": "green", "intermediate": "indigo", "advanced": "amber"}
LEVEL_BLURB = {
    "basics": "The vocabulary and the picture you need to read any chromatogram.",
    "intermediate": "How the knobs of a method work: gradient steepness, additives, pH, temperature, columns, peptides.",
    "advanced": "Exact gradient equations, protein behaviour and the scouting workflow behind method development.",
}

# Widget keys that must survive a switch to another section (Streamlit drops the state of widgets that are not
# rendered in a run; re-assigning the value turns it into plain session state, which is kept).
_PERSIST_KEYS = (
    "learn_concept_levels", "learn_concept_search", "learn_gloss_search", "learn_gloss_relevant",
    "learn_quiz_topics", "learn_quiz_shuffle", "learn_ts_cats", "learn_ts_search",
)

# --------------------------------------------------------------------------- #
# Advisor level meaning (wording follows the thresholds documented in rplc/learn.py)
# --------------------------------------------------------------------------- #
ADV_LEVELS: List[Tuple[str, str, str, str, str]] = [
    # (level, label, pill colour, what it means, what to do)
    ("error", "Error", "red",
     "A stated limit is exceeded (pressure, column temperature or pH rating, protein too large for the pore) or an analyte is predicted never to elute.",
     "Fix before spending sample or instrument time."),
    ("warn", "Warning", "amber",
     "Close to a limit, or likely to cost resolution, sensitivity or reproducibility (for example a barely retained analyte, a UV background problem).",
     "Worth fixing; run anyway only if you know why."),
    ("info", "Note", "indigo",
     "Context-dependent hints and rules of thumb (MS coupling, baseline drift, re-equilibration, flow, protein temperature). Not a fault.",
     "Read it against your goal; act if it applies."),
    ("ok", "Passed", "green",
     "The summary line: the automatic checks found no error or warning.",
     "A screening result on a simplified model, not a validation. Confirm with a real injection."),
]

# --------------------------------------------------------------------------- #
# Advisor rule -> bench symptoms (explicit and conservative; matched by symptom prefix)
# --------------------------------------------------------------------------- #
_S_PRESS_RISE = "Back-pressure rises steadily"
_S_PRESS_MEOH = "Back-pressure peaks in the middle of a methanol"
_S_DRIFT = "Retention times drift in one direction"
_S_FIRST_INJ = "The first injection after a break"
_S_BASE_RISE = "Baseline rises (or falls) steadily"
_S_MS_TFA = "Weak MS signal when TFA"
_S_LATE = "A very hydrophobic peptide elutes very late"
_S_VOID = "A very polar peptide elutes at or near the void"
_S_PROT_BROAD = "Broad peaks for a large peptide or protein on a 100"
_S_PROT_RECOV = "Low recovery of protein from the column"
_S_PROT_MULTI = "A single protein elutes as several peaks"

RULE_SYMPTOMS: Dict[str, Tuple[str, ...]] = {
    "pressure": (_S_PRESS_RISE, _S_PRESS_MEOH),
    "methanol_pressure": (_S_PRESS_MEOH,),
    "strong_sample_solvent": ("Early peaks front or split when the sample is dissolved",),
    "protein_small_pore": (_S_PROT_BROAD, _S_PROT_RECOV),
    "large_peptide_ligand": (_S_LATE,),
    "tfa_ms": (_S_MS_TFA,),
    "nonvolatile_ms": (_S_MS_TFA,),
    "uv_cutoff": (_S_BASE_RISE,),
    "baseline_drift_tfa": (_S_BASE_RISE,),
    "baseline_drift_formic": (_S_BASE_RISE,),
    "not_eluted": (_S_LATE,),
    "elutes_after_gradient": (_S_LATE,),
    "unretained": (_S_VOID,),
    "dwell_volume": ("The same method gives different retention and selectivity on another instrument",),
    "reequilibration": (_S_DRIFT, _S_FIRST_INJ),
    "protein_heat": (_S_PROT_MULTI, _S_PROT_BROAD),
    "acid_hydrolysis": (_S_DRIFT,),
    "ph_range": (_S_DRIFT,),
    "alkaline_temperature": (_S_DRIFT,),
    "temperature_limit": (_S_DRIFT,),
    "carryover": ("A peak at the analyte's retention time appears in a blank", "A protein appears in every following blank"),
    "ionisable_ph_pka": ("Peptide retention changes after preparing fresh mobile phase",),
    "weak_ion_pairing": ("Basic peptides or amines tail",),
    "low_uv_response": ("No peak for a peptide at 280 nm",),
}

TS_CATEGORY_LABEL = {
    "pressure": "Pressure", "retention": "Retention", "peak shape": "Peak shape", "baseline": "Baseline",
    "sensitivity": "Sensitivity", "carryover": "Carry-over", "peptide": "Peptides", "protein": "Proteins",
    "prep": "Prep & scale-up",
}

# Quiz topic -> concept cards worth re-reading after a wrong answer (all ids are checked by the tests)
QUIZ_TOPIC_CONCEPTS: Dict[str, Tuple[str, ...]] = {
    "retention": ("k_and_t0",), "lss": ("lss_model",), "gradient": ("gradient_steepness",),
    "proteins": ("s_and_size", "protein_rphplc"), "sample solvent": ("sample_solvent",),
    "pressure": ("backpressure",), "ion pairing": ("ion_pairing",), "pH": ("ph_ionisation",),
    "columns": ("stationary_phase_choice", "pore_size"), "equilibration": ("equilibration",),
    "resolution": ("resolution", "selectivity"), "dwell": ("dwell_volume",), "detection": ("detection_uv",),
    "artefacts": ("artefacts",), "baseline": ("artefacts", "detection_uv"), "scale-up": ("peptide_playbook",),
    "peptide playbook": ("peptide_playbook",), "peptides": ("peptide_playbook",), "carry-over": ("artefacts",),
    "lc-ms": ("lcms_compat",),
}
QUIZ_TOPIC_LABEL = {"lss": "LSS model", "lc-ms": "LC-MS", "pH": "pH", "scale-up": "Scale-up", "carry-over": "Carry-over"}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _esc(x) -> str:
    return html.escape(str(x))


def _lead(text_html: str) -> None:
    st.markdown(f'<div class="caption-note" style="font-size:14px;margin:2px 0 10px">{text_html}</div>', unsafe_allow_html=True)


def _keep_widget_state() -> None:
    ss = st.session_state
    for key in _PERSIST_KEYS:
        if key in ss:
            ss[key] = ss[key]


def _match(query: str, hay: str) -> bool:
    """Case-insensitive AND-match of the whitespace-separated words of ``query`` in ``hay``."""
    toks = [t for t in re.split(r"\s+", (query or "").strip().lower()) if t]
    if not toks:
        return True
    h = hay.lower()
    return all(t in h for t in toks)


def _ts_label(cat: str) -> str:
    return TS_CATEGORY_LABEL.get(cat, cat[:1].upper() + cat[1:])


def _quiz_label(topic: str) -> str:
    return QUIZ_TOPIC_LABEL.get(topic, topic[:1].upper() + topic[1:])


def _concept_ref_html(concept_id: str) -> str:
    c = learn.concept_by_id(concept_id)
    if not c:
        return ""
    return f"<b>{_esc(c['title'])}</b> ({LEVEL_LABEL.get(c['level'], _esc(c['level']))})"


def _entries_for_rule(rule: Optional[str]) -> List[dict]:
    """Troubleshooting entries linked to an advisor rule (symptom-prefix match; unknown rules -> [])."""
    out: List[dict] = []
    for prefix in RULE_SYMPTOMS.get(rule or "", ()):
        for t in learn.TROUBLESHOOTING:
            if t["symptom"].startswith(prefix):
                out.append(t)
                break
    return out


def _adv_label(level: str) -> str:
    return {lv: lab for lv, lab, *_ in ADV_LEVELS}.get(level, level)


def _active_advisories(ctx) -> List:
    return [a for a in (getattr(ctx, "advisories", None) or []) if getattr(a, "level", "") in ("error", "warn", "info")]


# --------------------------------------------------------------------------- #
# Section 1 - Concepts
# --------------------------------------------------------------------------- #
def _sorted_concepts() -> List[dict]:
    order = {lv: i for i, lv in enumerate(LEVELS)}
    return sorted(learn.CONCEPTS, key=lambda c: order.get(c["level"], len(LEVELS)))      # stable: authored order inside a level


def _concept_hay(c: dict) -> str:
    return " ".join([c["title"], c["summary"], c["body"], c.get("try_this") or "", c.get("formula") or "", c["id"].replace("_", " ")])


def _render_concept(c: dict, linked_alerts: Sequence) -> None:
    st.markdown(f'<p style="font-size:14.5px;font-weight:600;color:var(--ink-h);line-height:1.5;margin:0 0 .6rem">{_esc(c["summary"])}</p>',
                unsafe_allow_html=True)
    st.markdown(c["body"])
    if c.get("formula"):
        st.caption("Key relation")
        st.latex(c["formula"])
    if c.get("try_this"):
        st.markdown(callout("tip", "Try this", _esc(c["try_this"])), unsafe_allow_html=True)
    if linked_alerts:
        items = "; ".join(f"<b>{_esc(a.title)}</b> ({_adv_label(a.level).lower()})" for a in linked_alerts)
        st.markdown(f'<div class="caption-note">Linked to an advisor message for your current method: {items}. '
                    'See the Method advisor section.</div>', unsafe_allow_html=True)


@st.fragment
def _concepts_fragment(ctx) -> None:
    ss = st.session_state
    cards = _sorted_concepts()
    counts = Counter(c["level"] for c in cards)

    c1, c2 = st.columns([3, 2])
    with c1:
        sel = st.pills("Level (none selected = all)", LEVELS, selection_mode="multi", key="learn_concept_levels",
                       format_func=lambda lv: LEVEL_LABEL[lv])
    with c2:
        query = st.text_input("Search concepts", key="learn_concept_search", placeholder="e.g. dwell, TFA, pore size, S")

    shown = [c for c in cards if (not sel or c["level"] in sel) and _match(query, _concept_hay(c))]
    st.markdown(pills([(f"{len(cards)} concepts", "teal")] +
                      [(f"{counts.get(lv, 0)} {LEVEL_LABEL[lv].lower()}", LEVEL_COLOUR[lv]) for lv in LEVELS] +
                      [(f"showing {len(shown)}", "")]), unsafe_allow_html=True)
    if not shown:
        st.info("No concept matches this filter. Clear the search box or change the level selection (none selected shows every level).")
        return

    by_topic: Dict[str, List] = {}
    for a in _active_advisories(ctx):
        if getattr(a, "topic", None):
            by_topic.setdefault(a.topic, []).append(a)

    open_all = bool(query.strip()) and len(shown) <= 3
    for lv in LEVELS:
        group = [c for c in shown if c["level"] == lv]
        if not group:
            continue
        st.markdown(section_title(f"{LEVEL_LABEL[lv]} · {len(group)} of {counts.get(lv, 0)}"), unsafe_allow_html=True)
        st.caption(LEVEL_BLURB[lv])
        for i, c in enumerate(group):
            with st.expander(c["title"], expanded=(i == 0 or open_all)):
                _render_concept(c, by_topic.get(c["id"], ()))


def concepts(ctx) -> None:
    _lead("<b>What to notice:</b> every card ends with a <b>Try this</b> that names something to change in the sidebar or to open in another tab. "
          "Equations are the textbook relations behind the model (the engine itself integrates the gradient exactly); numbers quoted in the text are "
          "rules of thumb or model output, never measurements.")
    _concepts_fragment(ctx)


# --------------------------------------------------------------------------- #
# Section 2 - Glossary
# --------------------------------------------------------------------------- #
_GREEK = {"α": "alpha", "φ": "phi", "ν": "nu"}

_ALWAYS_TERMS = ("t0 (dead time)", "V0 (void volume)", "Dwell volume", "Peak capacity (nc)", "Rs (resolution)", "Back-pressure",
                 "%B", "Gradient elution", "b (gradient steepness)", "tG (gradient time)", "Stationary phase (ligand)")
_KIND_TERMS = {
    "peptide": ("LSS (linear solvent strength)", "S", "kw", "Ion pairing", "Band compression (gradient focusing)", "Net peptide content"),
    "protein": ("On/off behaviour", "Hydrophobic footprint", "Pore size", "On-column denaturation", "S",
                "Band compression (gradient focusing)", "Carry-over"),
    "small": ("logP / logD", "pKa", "pH", "Silanol", "Strong-solvent effect", "kw"),
}
_LIGAND_TERMS = {"C18": ("C18 (octadecyl)",), "C4": ("C4 (butyl)",), "PHENYL": ("Phenyl phase",), "POLYMER": ("Polymeric phase",)}
_INSTRUMENT_TERMS = {
    "UHPLC": ("Extra-column volume", "Detector time constant"),
    "SEMIPREP": ("Scale-up", "Focused gradient", "Mass overload", "Volume overload", "Fraction collection delay"),
}


def _additive_terms(key: Optional[str]) -> Tuple[str, ...]:
    k = key or ""
    if k.startswith("TFA"):
        return ("TFA (trifluoroacetic acid)", "Ion pairing", "UV cutoff", "Baseline drift", "Ion suppression")
    if k.startswith("DFA"):
        return ("DFA (difluoroacetic acid)", "Ion pairing", "Volatile additive")
    if k.startswith("HFBA"):
        return ("HFBA (heptafluorobutyric acid)", "Ion pairing", "Volatile additive")
    if k.startswith("FA"):
        return ("FA (formic acid)", "Volatile additive", "UV cutoff")
    return ("Buffer", "pH", "Volatile additive")


def relevant_terms(ctx) -> List[str]:
    """Glossary keys behind the current sample and method (used to mark terms; only keys that exist are returned)."""
    terms: List[str] = list(_ALWAYS_TERMS)
    terms += _KIND_TERMS.get(getattr(ctx, "sample_kind", ""), ())
    cond = getattr(ctx, "cond", None)
    terms += _additive_terms(getattr(cond, "additive", None))
    terms += _LIGAND_TERMS.get(str(getattr(cond, "ligand", "")).upper(), ())
    terms += _INSTRUMENT_TERMS.get(getattr(ctx, "instrument_key", ""), ())
    terms.append("Core-shell (superficially porous)" if "_CS_" in str(getattr(ctx, "column_key", "")) else "Fully porous particle")
    return [t for t in dict.fromkeys(terms) if t in learn.GLOSSARY]


def _gloss_sort_key(term: str) -> str:
    t = term.casefold()
    for g, name in _GREEK.items():
        t = t.replace(g, name)
    return re.sub(r"^[^a-z0-9]+", "", t) or t


def _gloss_letter(term: str) -> str:
    c = _gloss_sort_key(term)[:1].upper()
    return c if c.isalpha() else "#"


@st.fragment
def _glossary_fragment(ctx) -> None:
    c1, c2 = st.columns([3, 2])
    with c1:
        query = st.text_input("Search terms or definitions", key="learn_gloss_search", placeholder="e.g. dead time, silanol, TFA")
    with c2:
        st.markdown('<div style="height:1.9rem"></div>', unsafe_allow_html=True)
        only = st.toggle("Only terms behind my current run", key="learn_gloss_relevant",
                         help="Sample type, additive, ligand, instrument and the quantities in the KPI row above the tabs.")
    rel = set(relevant_terms(ctx))
    items = sorted(learn.GLOSSARY.items(), key=lambda kv: _gloss_sort_key(kv[0]))
    shown = [(t, d) for t, d in items if (not only or t in rel) and _match(query, f"{t} {d}")]
    st.markdown(pills([(f"{len(items)} terms", "teal"), (f"{len(rel)} linked to your run", "indigo"), (f"showing {len(shown)}", "")]) +
                f'<span class="caption-note">&nbsp; {pill("in your run", "teal")} marks a term behind your current sample or method.</span>',
                unsafe_allow_html=True)
    if not shown:
        st.info("No glossary term matches. Try a shorter search word.")
        return
    letters: Dict[str, List[Tuple[str, str]]] = {}
    for t, d in shown:
        letters.setdefault(_gloss_letter(t), []).append((t, d))
    st.markdown(f'<div class="caption-note" style="margin:6px 0 2px">{" · ".join(f"<b>{_esc(l)}</b>" for l in letters)}</div>', unsafe_allow_html=True)
    for letter, group in letters.items():
        rows = "".join(
            f'<tr><td style="width:30%;vertical-align:top"><b>{_esc(t)}</b>{" " + pill("in your run", "teal") if t in rel else ""}</td>'
            f'<td style="font-variant-numeric:normal">{_esc(d)}</td></tr>' for t, d in group)
        st.markdown(section_title(letter), unsafe_allow_html=True)
        st.markdown(f'<table class="simple">{rows}</table>', unsafe_allow_html=True)


def glossary(ctx) -> None:
    _lead("<b>What to notice:</b> terms marked <b>in your run</b> are the ones behind the sample, additive, column and instrument you have set "
          "in the sidebar and behind the numbers in the KPI row. Symbols (α, φ, ν) are sorted by their Latin names.")
    _glossary_fragment(ctx)


# --------------------------------------------------------------------------- #
# Section 3 - Quiz (state: learn_quiz_seed / _sig / _order / _pos / _answers, widgets learn_quiz_topics / _shuffle / _opt_<i>)
# --------------------------------------------------------------------------- #
def _quiz_order(topics: Iterable[str], shuffle: bool, seed: int) -> List[int]:
    topics = set(topics)
    idx = [i for i, q in enumerate(learn.QUIZ) if not topics or q["topic"] in topics]
    if shuffle:
        random.Random(seed).shuffle(idx)
    return idx


def _quiz_restart() -> None:
    ss = st.session_state
    ss["learn_quiz_seed"] = random.SystemRandom().randrange(1, 10 ** 6)
    for k in [k for k in ss.keys() if isinstance(k, str) and k.startswith("learn_quiz_opt_")]:
        del ss[k]


def _quiz_check(qi: int) -> None:
    ss = st.session_state
    opts = learn.QUIZ[qi]["options"]
    choice = ss.get(f"learn_quiz_opt_{qi}")
    if choice in opts:
        ss["learn_quiz_answers"][qi] = opts.index(choice)


def _quiz_next() -> None:
    st.session_state["learn_quiz_pos"] = int(st.session_state.get("learn_quiz_pos", 0)) + 1


def _quiz_options_html(q: dict, chosen: int) -> str:
    rows = []
    for i, opt in enumerate(q["options"]):
        if i == q["answer_index"]:
            style, tag = "background:var(--green-tint);border:1px solid #B7DDC0;", "correct answer"
        elif i == chosen:
            style, tag = "background:var(--red-tint);border:1px solid #F4B7B2;", "your answer"
        else:
            style, tag = "background:var(--surface);border:1px solid var(--border);", ""
        if i == q["answer_index"] and i == chosen:
            tag = "your answer, correct"
        tag_html = f' <span class="pill {"green" if i == q["answer_index"] else "red"}">{tag}</span>' if tag else ""
        rows.append(f'<div style="{style}border-radius:5px;padding:7px 11px;margin:5px 0;font-size:14px;color:var(--ink-b)">{_esc(opt)}{tag_html}</div>')
    return "".join(rows)


def _quiz_results(order: List[int], answers: Dict[int, int]) -> None:
    qs = learn.QUIZ
    n = len(order)
    missed = [qi for qi in order if answers.get(qi) != qs[qi]["answer_index"]]
    n_ok = n - len(missed)
    pct = 100.0 * n_ok / max(n, 1)
    colour = "green" if pct >= 80 else ("amber" if pct >= 50 else "red")
    st.markdown(kpi_grid([
        ("Score", f"{n_ok} / {n}", "", "questions answered correctly at the first attempt", colour),
        ("Correct", f"{pct:.0f}", "%", "of the questions in this round", colour),
        ("To review", str(len(missed)), "", "explanations below" if missed else "nothing to review", "indigo" if missed else "green"),
    ]), unsafe_allow_html=True)
    if not missed:
        st.markdown(callout("ok", "All correct", "Restart for a new shuffle, or pick other topics."), unsafe_allow_html=True)
        return
    st.markdown(section_title("Review the ones you missed"), unsafe_allow_html=True)
    for qi in missed:
        q = qs[qi]
        label = q["question"] if len(q["question"]) <= 110 else q["question"][:107].rstrip() + "..."
        with st.expander(f"{_quiz_label(q['topic'])}: {label}"):
            st.markdown(q["question"])
            st.markdown(_quiz_options_html(q, answers.get(qi, -1)), unsafe_allow_html=True)
            st.markdown(callout("info", "Why", _esc(q["explanation"])), unsafe_allow_html=True)
    ids: List[str] = []
    for qi in missed:
        for cid in QUIZ_TOPIC_CONCEPTS.get(qs[qi]["topic"], ()):
            if cid not in ids:
                ids.append(cid)
    refs = [r for r in (_concept_ref_html(cid) for cid in ids) if r]
    if refs:
        st.markdown(f'<div class="caption-note">Concepts to revisit (Concepts section): {" · ".join(refs)}</div>', unsafe_allow_html=True)


def _quiz_body() -> None:
    ss = st.session_state
    qs = learn.QUIZ
    topics_all = sorted({q["topic"] for q in qs}, key=str.casefold)
    n_by_topic = Counter(q["topic"] for q in qs)
    ss.setdefault("learn_quiz_topics", [])
    ss.setdefault("learn_quiz_shuffle", True)
    ss.setdefault("learn_quiz_seed", random.SystemRandom().randrange(1, 10 ** 6))
    ss.setdefault("learn_quiz_answers", {})
    ss.setdefault("learn_quiz_pos", 0)

    c1, c2, c3 = st.columns([5, 2, 2])
    with c1:
        sel = st.multiselect("Topics (none selected = all topics)", topics_all, key="learn_quiz_topics",
                             format_func=lambda t: f"{_quiz_label(t)} ({n_by_topic[t]})")
    with c2:
        st.markdown('<div style="height:1.9rem"></div>', unsafe_allow_html=True)
        shuffle = st.toggle("Shuffle questions", key="learn_quiz_shuffle")
    with c3:
        st.markdown('<div style="height:1.7rem"></div>', unsafe_allow_html=True)
        st.button("Restart quiz", key="learn_quiz_restart", on_click=_quiz_restart, width="stretch")

    sig = (tuple(sorted(sel)), bool(shuffle), int(ss["learn_quiz_seed"]))
    if ss.get("learn_quiz_sig") != sig:                       # topic filter, shuffle or seed changed: start a fresh round
        ss["learn_quiz_sig"] = sig
        ss["learn_quiz_order"] = _quiz_order(sel, shuffle, int(ss["learn_quiz_seed"]))
        ss["learn_quiz_pos"] = 0
        ss["learn_quiz_answers"] = {}
    order: List[int] = ss["learn_quiz_order"]
    answers: Dict[int, int] = ss["learn_quiz_answers"]
    pos = int(ss["learn_quiz_pos"])
    n = len(order)
    if n == 0:
        st.info("No questions for this selection.")
        return

    n_done = len(answers)
    n_ok = sum(1 for qi, ch in answers.items() if ch == qs[qi]["answer_index"])
    st.markdown(pills([(f"Score {n_ok} / {n_done} answered", "green" if n_done and n_ok == n_done else ("amber" if n_done else "")),
                       (f"{n} questions in this round", "teal"),
                       (f"seed {ss['learn_quiz_seed']}", "")]), unsafe_allow_html=True)
    st.progress(min(n_done / n, 1.0))

    if pos >= n:
        _quiz_results(order, answers)
        return

    qi = order[pos]
    q = qs[qi]
    st.markdown(section_title(f"Question {pos + 1} of {n} · {_quiz_label(q['topic'])}"), unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:15.5px;font-weight:600;color:var(--ink-h);line-height:1.5;margin:2px 0 8px">{_esc(q["question"])}</div>',
                unsafe_allow_html=True)
    if qi in answers:
        chosen = answers[qi]
        right = chosen == q["answer_index"]
        st.markdown(_quiz_options_html(q, chosen), unsafe_allow_html=True)
        st.markdown(callout("ok" if right else "error", "Correct" if right else "Not quite", _esc(q["explanation"])), unsafe_allow_html=True)
        st.button("Next question" if pos + 1 < n else "See results", key="learn_quiz_next", type="primary", on_click=_quiz_next)
    else:
        choice = st.radio("Your answer", q["options"], index=None, key=f"learn_quiz_opt_{qi}", label_visibility="collapsed")
        st.button("Check answer", key="learn_quiz_check", type="primary", disabled=choice is None, on_click=_quiz_check, args=(qi,))
    st.caption("Model note: the questions are generic bench-style scenarios with worked numbers; they are not predictions for your sample.")


@st.fragment
def _quiz_fragment() -> None:
    try:
        _quiz_body()
    except Exception as exc:  # noqa: BLE001 - a fragment re-run is not covered by the tab-level handler
        st.error(f"The quiz hit an unexpected error: {exc}")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())


def quiz(ctx) -> None:
    _lead("<b>What to notice:</b> each question has one best answer; <b>Check answer</b> shows the worked reasoning. "
          "Your progress is kept while you visit other sections.")
    _quiz_fragment()


# --------------------------------------------------------------------------- #
# Section 4 - Troubleshooting
# --------------------------------------------------------------------------- #
def _render_entry_lists(t: dict) -> None:
    cols = st.columns(3)
    for col, title, key in zip(cols, ("Likely causes", "Checks", "Fixes"), ("likely_causes", "checks", "fixes")):
        with col:
            st.markdown(section_title(title), unsafe_allow_html=True)
            st.markdown("\n".join(f"- {x}" for x in t[key]))


def _diagnose_box(ctx) -> None:
    linked = [(a, _entries_for_rule(getattr(a, "rule", None))) for a in _active_advisories(ctx)]
    linked = [(a, e) for a, e in linked if e]
    with st.container(border=True):
        st.markdown(section_title("Diagnose from my current run"), unsafe_allow_html=True)
        if not linked:
            st.markdown('<div class="caption-note" style="font-size:14px">None of the advisor messages for the current method maps to a bench '
                        'symptom below, so there is nothing to diagnose. The <b>Method advisor</b> section lists all checks, '
                        'including the ones that passed.</div>', unsafe_allow_html=True)
            return
        st.markdown('<div class="caption-note" style="font-size:14px;margin-bottom:10px">The method advisor flagged these <b>conditions of the modelled method</b>. '
                    'Under each one are the bench symptoms it can produce, with checks and fixes. This is a prediction from rules of thumb on a '
                    'simplified model, not a diagnosis of a real run.</div>', unsafe_allow_html=True)
        for a, entries in linked:
            with st.expander(f"{_adv_label(a.level).upper()} · {a.title}", expanded=a.level in ("error", "warn")):
                st.markdown(callout(a.level, "", _esc(a.detail)), unsafe_allow_html=True)
                for t in entries:
                    st.markdown(f'<div style="font-weight:700;color:var(--ink-h);margin-top:6px">Possible symptom: {_esc(t["symptom"])}</div>',
                                unsafe_allow_html=True)
                    _render_entry_lists(t)


@st.fragment
def _ts_fragment() -> None:
    entries = learn.TROUBLESHOOTING
    cats = list(dict.fromkeys(t["category"] for t in entries))
    n_by_cat = Counter(t["category"] for t in entries)
    sel = st.pills("Category (none selected = all)", cats, selection_mode="multi", key="learn_ts_cats",
                   format_func=lambda c: f"{_ts_label(c)} ({n_by_cat[c]})")
    query = st.text_input("Search symptoms, causes, checks and fixes", key="learn_ts_search",
                          placeholder="e.g. tailing, ghost, split, pressure, TFA")
    shown = [t for t in entries if (not sel or t["category"] in sel) and
             _match(query, " ".join([t["symptom"], t["category"], *t["likely_causes"], *t["checks"], *t["fixes"]]))]
    st.markdown(pills([(f"{len(entries)} symptoms", "teal"), (f"showing {len(shown)}", "")]), unsafe_allow_html=True)
    if not shown:
        st.info("No symptom matches. Clear the search box or select more categories (none selected = all).")
        return
    for t in shown:
        with st.expander(t["symptom"], expanded=len(shown) <= 2):
            st.markdown(pills([(_ts_label(t["category"]), "indigo")]), unsafe_allow_html=True)
            _render_entry_lists(t)
    st.caption("Model note: causes are the common ones, not a complete differential. Work through the checks before changing the method; "
               "change one thing at a time.")


def troubleshooting(ctx) -> None:
    _lead("<b>What to notice:</b> start from the symptom you see. Each entry lists likely causes, quick checks and fixes; "
          "run the checks before you change the method, and change one thing at a time.")
    _diagnose_box(ctx)
    st.markdown(section_title("All symptoms"), unsafe_allow_html=True)
    _ts_fragment()


# --------------------------------------------------------------------------- #
# Section 5 - Method advisor
# --------------------------------------------------------------------------- #
def _advisory_html(a) -> str:
    refs: List[str] = []
    topic = getattr(a, "topic", None)
    if topic:
        ref = _concept_ref_html(topic)
        if ref:
            refs.append(f"Concept: {ref}")
    syms = [t["symptom"] for t in _entries_for_rule(getattr(a, "rule", None))]
    if syms:
        refs.append("At the bench: " + "; ".join(_esc(s) for s in syms))
    rule = getattr(a, "rule", None)
    if rule and rule != "ok":
        refs.append(f"rule <code>{_esc(rule)}</code>")
    foot = f'<div class="caption-note" style="margin-top:6px">{" · ".join(refs)}</div>' if refs else ""
    return callout(getattr(a, "level", "info"), getattr(a, "title", ""), _esc(getattr(a, "detail", "")) + foot)


def advisor(ctx) -> None:
    advs = list(getattr(ctx, "advisories", None) or [])
    _lead("<b>What to notice:</b> these are the same rule-based checks that raise the alert banner above the tabs, here with every level shown, "
          "explained and linked to the concept card behind it. They re-run whenever you change the sidebar.")
    if ctx.notes.get("advisor_error"):
        st.warning(f"The advisor could not run for this method ({ctx.notes['advisor_error']}). The remaining tabs are unaffected.")
    if not advs:
        st.info("The advisor returned no messages for this method.")
        return

    by_level: Dict[str, List] = {lv: [] for lv, *_ in ADV_LEVELS}
    for a in advs:
        by_level.setdefault(getattr(a, "level", "info"), []).append(a)
    st.markdown(kpi_grid([
        ("Errors", str(len(by_level["error"])), "", "fix before running", "red" if by_level["error"] else "slate"),
        ("Warnings", str(len(by_level["warn"])), "", "worth fixing", "amber" if by_level["warn"] else "slate"),
        ("Notes", str(len(by_level["info"])), "", "context and rules of thumb", "indigo" if by_level["info"] else "slate"),
        ("Rules checked", str(len(learn.RULES)), "", "screening rules, not a validation", "teal"),
    ]), unsafe_allow_html=True)

    st.markdown(section_title("What the levels mean"), unsafe_allow_html=True)
    rows = "".join(f"<tr><td style='white-space:nowrap'>{pill(label, colour)}</td><td>{_esc(means)}</td><td>{_esc(todo)}</td></tr>"
                   for _lv, label, colour, means, todo in ADV_LEVELS)
    st.markdown(f'<table class="simple"><tr><th>Level</th><th>Meaning</th><th>What to do</th></tr>{rows}</table>', unsafe_allow_html=True)

    for lv, label, _colour, _means, _todo in ADV_LEVELS:
        group = by_level.get(lv, [])
        if not group:
            continue
        st.markdown(section_title(f"{label} · {len(group)}"), unsafe_allow_html=True)
        for a in group:
            st.markdown(_advisory_html(a), unsafe_allow_html=True)
    known = {lv for lv, *_ in ADV_LEVELS}
    for lv, group in by_level.items():                        # defensive: an unexpected level is still shown
        if lv not in known and group:
            st.markdown(section_title(f"{lv} · {len(group)}"), unsafe_allow_html=True)
            for a in group:
                st.markdown(_advisory_html(a), unsafe_allow_html=True)

    st.markdown(callout(
        "tip", "Try this",
        "In the sidebar (3 · Mobile phase) switch <b>Additive</b> from 0.1 % TFA to 0.1 % formic acid on the default peptide mix: the "
        "<i>Ion-pairing additive suppresses electrospray MS signal</i> note disappears and <i>Weak ion pairing for peptides/proteins</i> appears. "
        "Switch back and the pair reverses."), unsafe_allow_html=True)
    st.caption("Model note: thresholds are screening rules of thumb collected as constants in rplc/learn.py; numbers inside the messages "
               "(pressure, plate height, k*) are model estimates, not measurements.")


# --------------------------------------------------------------------------- #
# Tab entry point
# --------------------------------------------------------------------------- #
_DISPATCH = {"Concepts": concepts, "Glossary": glossary, "Quiz": quiz, "Troubleshooting": troubleshooting, "Method advisor": advisor}


def render(ctx) -> None:
    _keep_widget_state()
    st.markdown(callout(
        "info", "",
        "<b>New to RP-HPLC?</b> Start with <b>Concepts</b> (Basics level), check yourself in the <b>Quiz</b>, then read the <b>Method advisor</b> "
        "to see what the model says about the method set in the sidebar.<br>"
        "<b>Already running separations?</b> Go to <b>Troubleshooting</b> (symptom, causes, checks, fixes, plus a diagnosis of your current "
        "method) or filter Concepts to <b>Advanced</b> for the gradient equations and the protein and scouting workflows."),
        unsafe_allow_html=True)
    choice = st.radio("Section", SECTIONS, horizontal=True, key="learn_section", label_visibility="collapsed")
    try:
        _DISPATCH[choice](ctx)
    except Exception as exc:  # noqa: BLE001 - one broken section must not take the app down
        st.error(f"This section hit an unexpected error: {exc}")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())
