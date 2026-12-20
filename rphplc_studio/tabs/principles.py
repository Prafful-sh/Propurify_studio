"""Tab 3 - How RP-HPLC works: eight lazily rendered teaching sections (only the selected one computes)."""
from __future__ import annotations

import importlib
import traceback

import streamlit as st

SECTIONS = [
    ("Retention mechanism", "tabs._principles_a", "mechanism"),
    ("Solvent strength: k vs %B", "tabs._principles_a", "solvent_strength"),
    ("Gradient vs isocratic", "tabs._principles_a", "gradient_vs_isocratic"),
    ("Gradient steepness", "tabs._principles_a", "gradient_steepness"),
    ("Additives & ion pairing", "tabs._principles_b", "additives"),
    ("pH & ionisation", "tabs._principles_b", "ph_ionisation"),
    ("Organic, temperature, phase", "tabs._principles_b", "solvent_temperature_phase"),
    ("Sample solvent & injection", "tabs._principles_b", "sample_solvent"),
]


def render(ctx) -> None:
    labels = [s[0] for s in SECTIONS]
    st.caption("Each section is a small experiment on *your current sample and method*. Change the sidebar to see how the picture changes.")
    choice = st.radio("Section", labels, horizontal=True, key="principles_section", label_visibility="collapsed")
    _, modname, fn = SECTIONS[labels.index(choice)]
    try:
        getattr(importlib.import_module(modname), fn)(ctx)
    except (ModuleNotFoundError, AttributeError) as exc:
        st.info(f"The section '{choice}' is not available in this build ({exc}).")
    except Exception as exc:  # noqa: BLE001 - one broken section must not take the app down
        st.error(f"This section hit an unexpected error: {exc}")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())
