"""Tab 4 - Method development: six lazily rendered workflow sections."""
from __future__ import annotations

import importlib
import traceback

import streamlit as st

SECTIONS = [
    ("Scouting & LSS fit", "tabs._develop_a", "scouting"),
    ("Resolution map", "tabs._develop_a", "resolution_map"),
    ("Auto-optimise", "tabs._develop_a", "optimise"),
    ("Focused gradient (prep)", "tabs._develop_b", "focused"),
    ("Scale-up", "tabs._develop_b", "scale_up"),
    ("Calibrate to my column", "tabs._develop_b", "calibrate"),
]


def render(ctx) -> None:
    labels = [s[0] for s in SECTIONS]
    st.caption("A typical workflow: scout with two gradients -> fit each analyte's own LSS parameters -> map and optimise -> "
               "focus for purification -> scale up. Calibrating the peptide model to your standards improves every prediction.")
    choice = st.radio("Section", labels, horizontal=True, key="develop_section", label_visibility="collapsed")
    _, modname, fn = SECTIONS[labels.index(choice)]
    try:
        getattr(importlib.import_module(modname), fn)(ctx)
    except (ModuleNotFoundError, AttributeError) as exc:
        st.info(f"The section '{choice}' is not available in this build ({exc}).")
    except Exception as exc:  # noqa: BLE001
        st.error(f"This section hit an unexpected error: {exc}")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())
