"""Regression: user-supplied compound names (pasted FASTA headers, custom compounds) must never reach the page as raw HTML."""
from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app.py")
EVIL = '<img/src=x/onerror=alert(1)>'      # no spaces: FASTA headers keep only the first word; '/' still separates attributes for a browser
RAW = re.compile(r"<img\b|<script\b|<[a-z][^<>]*\son\w+\s*=", re.I)        # raw dangerous tag / event-handler attribute; escaped text uses &lt; and is harmless


def _all_html(at):
    chunks = [m.value for m in at.markdown]
    return "\n".join(chunks)


def test_hostile_names_are_escaped_everywhere():
    at = AppTest.from_file(APP, default_timeout=120).run()
    # peptide mode: hostile FASTA header on a fast, steep UHPLC method so that the advisor fires and echoes the name
    at.multiselect(key="sel_peptide").set_value([]).run()      # only the two custom peptides remain, so advisories must name the hostile one
    at.text_area(key="custom_seq_peptide").set_value(f'>{EVIL}\nDRVYIHPFHL\n>ok_peptide\nRPPGFSPFR').run()
    assert not at.exception, [e.value for e in at.exception]
    # a steep gradient makes warn-level advisories (rendered in the alert banner) echo the compound name
    at.session_state["_pending"] = {"grad_mode": "Linear", "b0": 5.0, "b1": 95.0, "tg": 3.0}
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    html = _all_html(at)
    assert "&lt;img" in html, "the hostile name should appear (escaped) in the alert banner / critical-pair text"
    assert "&amp;lt;" not in html, "double-escaped text found: a callout title was escaped twice"
    assert not RAW.search(html), RAW.search(html).group(0)
    # exercise the tabs that list compounds
    for section in ("Resolution map", "Calibrate to my column"):
        at.radio(key="develop_section").set_value(section).run()
        assert not at.exception, (section, [e.value for e in at.exception])
        assert not RAW.search(_all_html(at)), section
    for section in ("Concepts", "Method advisor"):
        at.radio(key="learn_section").set_value(section).run()
        assert not RAW.search(_all_html(at)), section


def test_hostile_small_molecule_name_is_escaped():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.radio(key="kind_label").set_value("Small molecules").run()
    ss = at.session_state
    ss["custom_small"] = [dict(name=EVIL, logP=2.0, mw=250.0, pKa_acid=None, pKa_base=None)]
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not RAW.search(_all_html(at))


if __name__ == "__main__":
    test_hostile_names_are_escaped_everywhere()
    test_hostile_small_molecule_name_is_escaped()
    print("2 security tests passed")
