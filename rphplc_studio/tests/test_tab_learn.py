"""
Tests for tabs/learn_tab.py ("Learn & troubleshoot").

Run:  cd rphplc_studio && PYTHONPATH=. python -m pytest tests/test_tab_learn.py -q

* Pure checks (no Streamlit): every hand-written link table in the tab (advisor rule -> bench symptom, quiz topic ->
  concept, glossary terms marked "in your run") still points at content that exists, HTML escaping of advisor text.
* AppTest runs of the whole app (peptides, proteins, small molecules) with every section of the tab selected, the
  concept/glossary/troubleshooting filters, the complete quiz flow (answer, check, next, results, restart, state kept
  while visiting another section) and the advisor with synthetic contexts (no advisories, unknown level).
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from streamlit.testing.v1 import AppTest  # noqa: E402

from rplc import learn  # noqa: E402
from tabs import learn_tab as lt  # noqa: E402

APP = os.path.join(ROOT, "app.py")
SECTIONS = lt.SECTIONS


def _app(kind: str | None = None, section: str | None = None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    if kind:
        at.radio(key="kind_label").set_value(kind).run()
    if section:
        at.radio(key="learn_section").set_value(section).run()
    return at


def _md(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def _labels(at: AppTest) -> list[str]:
    return [e.label for e in at.expander]


def _concept_labels(at: AppTest) -> list[str]:
    titles = {c["title"] for c in learn.CONCEPTS}
    return [l for l in _labels(at) if l in titles]


def _check_clean(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    bad = [e.value for e in at.error if "unexpected error" in e.value or "Technical" in e.value]
    assert not bad, bad


# --------------------------------------------------------------------------- #
# 1. Pure content checks
# --------------------------------------------------------------------------- #
def test_rule_symptom_links_resolve_to_exactly_one_entry():
    rules = {rid for rid, _ in learn.RULES}
    for rule, prefixes in lt.RULE_SYMPTOMS.items():
        assert rule in rules, f"unknown advisor rule {rule}"
        assert prefixes
        for p in prefixes:
            hits = [t for t in learn.TROUBLESHOOTING if t["symptom"].startswith(p)]
            assert len(hits) == 1, f"{rule}: prefix {p!r} matches {len(hits)} entries"
        assert len(lt._entries_for_rule(rule)) == len(prefixes)
    assert lt._entries_for_rule("conditions_mismatch") == []
    assert lt._entries_for_rule(None) == []


def test_quiz_topic_concept_table_complete():
    topics = {q["topic"] for q in learn.QUIZ}
    assert topics <= set(lt.QUIZ_TOPIC_CONCEPTS), topics - set(lt.QUIZ_TOPIC_CONCEPTS)
    for ids in lt.QUIZ_TOPIC_CONCEPTS.values():
        for cid in ids:
            assert learn.concept_by_id(cid), cid
    # advisory topics (concept ids) used by the library all exist, so every reference line can be built
    for a in (lt._concept_ref_html(c["id"]) for c in learn.CONCEPTS):
        assert a


def test_relevant_glossary_terms_exist_and_depend_on_context():
    keys = set(lt._ALWAYS_TERMS)
    for group in (lt._KIND_TERMS, lt._LIGAND_TERMS, lt._INSTRUMENT_TERMS):
        for v in group.values():
            keys |= set(v)
    for add in ("TFA_0.1", "DFA_0.1", "HFBA_0.1", "FA_0.1", "NH4OAc_10mM_pH6.8", None):
        keys |= set(lt._additive_terms(add))
    keys |= {"Core-shell (superficially porous)", "Fully porous particle"}
    missing = keys - set(learn.GLOSSARY)
    assert not missing, missing

    def ctx(kind, add, lig, inst, col):
        return SimpleNamespace(sample_kind=kind, cond=SimpleNamespace(additive=add, ligand=lig), instrument_key=inst, column_key=col)

    pep = set(lt.relevant_terms(ctx("peptide", "TFA_0.1", "C18", "HPLC", "C18WP_4.6x250_5um_300A")))
    prot = set(lt.relevant_terms(ctx("protein", "FA_0.1", "C4", "UHPLC", "C18WP_CS_2.1x150_2.7um_300A")))
    assert "TFA (trifluoroacetic acid)" in pep and "FA (formic acid)" not in pep
    assert "On/off behaviour" in prot and "Extra-column volume" in prot and "Core-shell (superficially porous)" in prot
    assert "C4 (butyl)" in prot and "C4 (butyl)" not in pep


def test_quiz_order_is_stable_and_filtered():
    a = lt._quiz_order([], True, 7)
    assert a == lt._quiz_order([], True, 7) and sorted(a) == list(range(len(learn.QUIZ)))
    assert a != lt._quiz_order([], True, 8)
    assert lt._quiz_order([], False, 7) == list(range(len(learn.QUIZ)))
    only = lt._quiz_order(["lss"], True, 1)
    assert only and all(learn.QUIZ[i]["topic"] == "lss" for i in only)
    for q in learn.QUIZ:                                          # option texts are used as radio options: they must be unique
        assert len(set(q["options"])) == len(q["options"])


def test_glossary_sorting_and_search_helpers():
    keys = sorted(learn.GLOSSARY, key=lt._gloss_sort_key)
    assert keys.index("α (selectivity)") < keys.index("b (gradient steepness)")      # Greek letters sort by Latin name
    assert lt._gloss_letter("%B") == "B" and lt._gloss_letter("φ (organic fraction)") == "P"
    assert lt._match("dead time", "t0 (dead time) is the time") and not lt._match("dead time xyz", "t0 (dead time)")
    assert lt._match("", "anything") and lt._match("  ", "anything")


def test_advisory_text_is_escaped():
    a = learn.Advisory("warn", "Peak <b>x</b>", "Compound <script>alert(1)</script> & co elutes late", "k_and_t0", "pressure")
    out = lt._advisory_html(a)
    assert "<script>" not in out and "&lt;script&gt;" in out and "&amp; co" in out
    assert "<b>x</b>" not in out                                    # the title goes through ui.style.callout (escaped)
    assert "Retention factor k and column dead time t0" in out      # concept reference line
    assert "Back-pressure rises steadily" in out                    # linked bench symptom for rule 'pressure'
    # unknown topic / rule / level must not break the builder
    out2 = lt._advisory_html(learn.Advisory("weird", "T", "D", "no_such_concept", "no_such_rule"))
    assert "no_such_concept" not in out2 and "<code>no_such_rule</code>" in out2       # no concept line for an unknown id


# --------------------------------------------------------------------------- #
# 2. Whole-app runs
# --------------------------------------------------------------------------- #
def test_peptides_every_section_renders():
    at = _app()
    assert at.radio(key="learn_section").options == SECTIONS
    seen = {}
    for sec in SECTIONS:
        at.radio(key="learn_section").set_value(sec).run()
        _check_clean(at)
        seen[sec] = _md(at)
    # Concepts: all 31 cards, basics first, formulas rendered, orientation shown
    at.radio(key="learn_section").set_value("Concepts").run()
    labels = _concept_labels(at)
    assert len(labels) == len(learn.CONCEPTS) == 31
    levels = [learn.CONCEPTS[[c["title"] for c in learn.CONCEPTS].index(t)]["level"] for t in labels]
    assert levels == sorted(levels, key=lambda l: lt.LEVELS.index(l))
    assert len(at.latex) >= sum(1 for c in learn.CONCEPTS if c.get("formula"))
    assert "New to RP-HPLC?" in seen["Concepts"] and "Already running separations?" in seen["Concepts"]
    assert "31 concepts" in seen["Concepts"] and "8 basics" in seen["Concepts"]
    # Glossary table and letters
    assert "Silanol" in seen["Glossary"] and "82 terms" in seen["Glossary"]
    # Troubleshooting: diagnose box + every symptom
    assert "Diagnose from my current run" in seen["Troubleshooting"]
    assert "Weak MS signal when TFA" in seen["Troubleshooting"]        # linked to the default method's tfa_ms advisory
    tl = _labels(at.radio(key="learn_section").set_value("Troubleshooting").run())
    assert all(t["symptom"] in tl for t in learn.TROUBLESHOOTING)
    # Advisor: default peptide method has info notes and the 'ok' summary
    adv = seen["Method advisor"]
    for needle in ("What the levels mean", "Ion-pairing additive suppresses electrospray MS signal",
                   "No problems found by the automatic checks", "LC-MS compatibility of mobile phases", "Rules checked"):
        assert needle in adv, needle


def test_concepts_filters():
    at = _app(section="Concepts")
    at.pills(key="learn_concept_levels").set_value(["advanced"]).run()
    _check_clean(at)
    adv_titles = {c["title"] for c in learn.CONCEPTS if c["level"] == "advanced"}
    assert set(_concept_labels(at)) == adv_titles and len(adv_titles) == 4
    at.pills(key="learn_concept_levels").set_value([]).run()                 # nothing selected = all levels
    assert len(_concept_labels(at)) == 31
    at.text_input(key="learn_concept_search").set_value("dwell").run()
    _check_clean(at)
    got = _concept_labels(at)
    assert "Dwell volume and gradient delay" in got and 0 < len(got) < 31
    at.text_input(key="learn_concept_search").set_value("zzzqqq-no-such-thing").run()
    assert _concept_labels(at) == [] and any("No concept matches" in i.value for i in at.info)
    # the filter survives a visit to another section
    at.text_input(key="learn_concept_search").set_value("pore").run()
    at.radio(key="learn_section").set_value("Glossary").run()
    at.radio(key="learn_section").set_value("Concepts").run()
    assert at.text_input(key="learn_concept_search").value == "pore"
    assert "Pore size: 100 Å, 300 Å and beyond" in _concept_labels(at)


def test_glossary_search_and_relevance_toggle():
    at = _app(section="Glossary")
    at.text_input(key="learn_gloss_search").set_value("dead time").run()
    _check_clean(at)
    md = _md(at)
    assert "t0 (dead time)" in md and "Silanol" not in md
    at.text_input(key="learn_gloss_search").set_value("").run()
    at.toggle(key="learn_gloss_relevant").set_value(True).run()
    md = _md(at)
    assert "in your run" in md and "TFA (trifluoroacetic acid)" in md and "Silanol" not in md      # default sample is peptides + TFA
    at.text_input(key="learn_gloss_search").set_value("qqqzzz").run()
    assert any("No glossary term matches" in i.value for i in at.info)


def test_quiz_full_flow_and_state_kept():
    at = _app(section="Quiz")
    at.multiselect(key="learn_quiz_topics").set_value(["lss"]).run()
    _check_clean(at)
    ss = at.session_state
    order = list(ss["learn_quiz_order"])
    assert len(order) == 2 and all(learn.QUIZ[i]["topic"] == "lss" for i in order)
    assert at.button(key="learn_quiz_check").disabled                              # nothing chosen yet
    assert "Question 1 of 2" in _md(at) and "Score 0 / 0 answered" in _md(at)

    # question 1: answer correctly
    q1 = learn.QUIZ[order[0]]
    at.radio(key=f"learn_quiz_opt_{order[0]}").set_value(q1["options"][q1["answer_index"]]).run()
    assert not at.button(key="learn_quiz_check").disabled
    at.button(key="learn_quiz_check").click().run()
    _check_clean(at)
    md = _md(at)
    assert "Correct" in md and "Score 1 / 1 answered" in md and "your answer, correct" in md
    assert q1["explanation"].split(" ")[0] in md
    # the quiz state survives a visit to another section
    at.radio(key="learn_section").set_value("Concepts").run()
    at.radio(key="learn_section").set_value("Quiz").run()
    assert at.session_state["learn_quiz_answers"] == {order[0]: q1["answer_index"]}
    assert at.multiselect(key="learn_quiz_topics").value == ["lss"]
    assert "Score 1 / 1 answered" in _md(at)

    at.button(key="learn_quiz_next").click().run()
    assert "Question 2 of 2" in _md(at)
    # question 2: answer wrongly
    q2 = learn.QUIZ[order[1]]
    wrong = next(i for i in range(len(q2["options"])) if i != q2["answer_index"])
    at.radio(key=f"learn_quiz_opt_{order[1]}").set_value(q2["options"][wrong]).run()
    at.button(key="learn_quiz_check").click().run()
    md = _md(at)
    assert "Not quite" in md and "your answer</span>" in md and "correct answer</span>" in md and "Score 1 / 2 answered" in md
    at.button(key="learn_quiz_next").click().run()
    _check_clean(at)
    md = _md(at)
    assert "1 / 2" in md and "Review the ones you missed" in md and "The LSS model" in md       # results + concept to revisit
    assert at.session_state["learn_quiz_pos"] == 2

    # restart: new seed, answers cleared, back to question 1
    seed_before = at.session_state["learn_quiz_seed"]
    at.button(key="learn_quiz_restart").click().run()
    _check_clean(at)
    assert at.session_state["learn_quiz_seed"] != seed_before
    assert at.session_state["learn_quiz_answers"] == {} and at.session_state["learn_quiz_pos"] == 0
    assert "Question 1 of 2" in _md(at)
    # all topics, no shuffle -> authored order
    at.multiselect(key="learn_quiz_topics").set_value([]).run()
    at.toggle(key="learn_quiz_shuffle").set_value(False).run()
    assert list(at.session_state["learn_quiz_order"]) == list(range(len(learn.QUIZ)))
    assert f"Question 1 of {len(learn.QUIZ)}" in _md(at)


def test_troubleshooting_filters_and_diagnosis():
    at = _app(section="Troubleshooting")
    _check_clean(at)
    at.pills(key="learn_ts_cats").set_value(["pressure"]).run()
    symptoms = [t["symptom"] for t in learn.TROUBLESHOOTING if t["category"] == "pressure"]
    shown = [l for l in _labels(at) if l in {t["symptom"] for t in learn.TROUBLESHOOTING}]
    assert set(shown) == set(symptoms) and len(symptoms) == 5
    at.pills(key="learn_ts_cats").set_value([]).run()
    at.text_input(key="learn_ts_search").set_value("ghost").run()
    shown = [l for l in _labels(at) if l in {t["symptom"] for t in learn.TROUBLESHOOTING}]
    assert "Ghost peaks appear in blank gradients" in shown and len(shown) < 36
    assert "Likely causes" in _md(at) and "Checks" in _md(at) and "Fixes" in _md(at)
    at.text_input(key="learn_ts_search").set_value("qqqzzz").run()
    assert any("No symptom matches" in i.value for i in at.info)
    # default peptide method: advisor flags map to symptoms and the box says it is a prediction
    md = _md(at)
    assert "Diagnose from my current run" in md and "not a diagnosis of a real run" in md
    assert any(l.endswith("Ion-pairing additive suppresses electrospray MS signal") for l in _labels(at))


def test_proteins_all_sections():
    at = _app("Proteins")
    for sec in SECTIONS:
        at.radio(key="learn_section").set_value(sec).run()
        _check_clean(at)
        if sec == "Method advisor":
            md = _md(at)
            assert "Back-pressure" in md or "Flow rate is far from the plate-height optimum" in md or "Acidic eluent" in md
        if sec == "Troubleshooting":
            assert "Diagnose from my current run" in _md(at)
    at.radio(key="learn_section").set_value("Glossary").run()
    at.toggle(key="learn_gloss_relevant").set_value(True).run()
    md = _md(at)
    assert "On/off behaviour" in md and "Hydrophobic footprint" in md


def test_small_molecules_all_sections():
    at = _app("Small molecules")
    for sec in SECTIONS:
        at.radio(key="learn_section").set_value(sec).run()
        _check_clean(at)
    at.radio(key="learn_section").set_value("Method advisor").run()
    assert "Formic-acid-type eluent absorbs at low UV wavelength" not in _md(at)     # small molecules default to 254 nm
    at.selectbox(key="detect_nm").set_value(214).run()                              # at 214 nm the formic-acid baseline warning applies
    at.radio(key="learn_section").set_value("Method advisor").run()
    assert "Formic-acid-type eluent absorbs at low UV wavelength" in _md(at)
    at.radio(key="learn_section").set_value("Glossary").run()
    at.toggle(key="learn_gloss_relevant").set_value(True).run()
    md = _md(at)
    assert "logP / logD" in md and "pKa" in md and "FA (formic acid)" in md


def test_advisor_with_synthetic_contexts():
    script = """
import sys
sys.path.insert(0, {root!r})
import streamlit as st
from types import SimpleNamespace
from rplc import learn
from tabs import learn_tab
case = st.session_state.get("case", "empty")
if case == "empty":
    advs, notes = [], {{}}
elif case == "error":
    advs, notes = [], {{"advisor_error": "boom"}}
else:
    advs = [learn.Advisory("error", "Pressure <b>too</b> high for Insulin <i>x</i>", "Detail & more", "backpressure", "pressure"),
            learn.Advisory("warn", "W", "w detail", None, "dwell_volume"),
            learn.Advisory("info", "I", "i detail", "no_such_concept", "weird_rule"),
            learn.Advisory("surprise", "S", "s detail", None, None)]
    notes = {{}}
ctx = SimpleNamespace(advisories=advs, notes=notes, sample_kind="peptide", compounds=[], instrument_key="HPLC",
                      column_key="X", cond=SimpleNamespace(additive="TFA_0.1", ligand="C18"))
st.session_state.setdefault("learn_section", "Method advisor")
learn_tab.render(ctx)
""".format(root=ROOT)
    at = AppTest.from_string(script, default_timeout=60)
    at.session_state["case"] = "empty"
    at.run()
    assert not at.exception and any("no messages" in i.value for i in at.info)
    at.session_state["case"] = "error"
    at.run()
    assert not at.exception and any("could not run" in w.value for w in at.warning)
    at.session_state["case"] = "mixed"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    md = _md(at)
    assert "&lt;b&gt;too&lt;/b&gt;" in md and "<b>too</b>" not in md and "Detail &amp; more" in md
    assert "Back-pressure, viscosity and column limits" in md and "Back-pressure rises steadily" in md
    assert "surprise" in md                                                   # unknown level still shown
    # same synthetic context through the other sections must not break either
    for sec in ("Troubleshooting", "Concepts", "Glossary", "Quiz"):
        at.radio(key="learn_section").set_value(sec).run()
        assert not at.exception, (sec, [e.value for e in at.exception])
    at.radio(key="learn_section").set_value("Troubleshooting").run()
    assert "Possible symptom: Back-pressure rises steadily" in _md(at)


def test_hostile_compound_names_are_escaped_in_advisor_and_diagnosis():
    at = _app("Small molecules")
    at.session_state["custom_small"] = [
        dict(name="<script>alert(1)</script>", logP=-3.0, mw=60.0, pKa_acid=None, pKa_base=None),   # barely retained -> 'unretained' warning
        dict(name="<img src=x onerror=alert(2)>", logP=9.0, mw=1400.0, pKa_acid=4.5, pKa_base=None),
    ]
    at.run()
    assert not at.exception
    for sec in ("Method advisor", "Troubleshooting"):
        at.radio(key="learn_section").set_value(sec).run()
        assert not at.exception, (sec, [e.value for e in at.exception])
        # elements built by this tab carry the reference line / diagnosis wording; none may contain the raw markup
        mine = [m.value for m in at.markdown if "rule <code>" in m.value or "Possible symptom" in m.value]
        assert mine, sec
        assert all("<script>" not in v and "<img src=x" not in v for v in mine), sec
    at.radio(key="learn_section").set_value("Method advisor").run()
    mine = [m.value for m in at.markdown if "rule <code>unretained</code>" in m.value]
    assert mine and "&lt;script&gt;alert(1)&lt;/script&gt;" in mine[0]


def test_edge_methods_isocratic_semiprep_many_compounds():
    from rplc import peptides
    at = _app()
    names = list(peptides.LIBRARY_PEPTIDES)[:40]
    at.multiselect(key="sel_peptide").set_value(names).run()
    assert not at.exception, [e.value for e in at.exception]
    for sec in SECTIONS:
        at.radio(key="learn_section").set_value(sec).run()
        _check_clean(at)
    at.selectbox(key="column_key").set_value("C18WP_21.2x250_10um_300A").run()                       # semi-prep column
    at.radio(key="grad_mode").set_value("Isocratic").run()                                           # method_dev-style edge: no gradient
    assert not at.exception, [e.value for e in at.exception]
    for sec in ("Troubleshooting", "Glossary", "Method advisor"):
        at.radio(key="learn_section").set_value(sec).run()
        _check_clean(at)
    assert "Rules checked" in _md(at) and "What the levels mean" in _md(at)
