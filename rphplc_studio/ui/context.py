"""The object handed to every tab's ``render(ctx)``."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

from rplc import engine
from rplc.compounds import Compound
from rplc.phases import Conditions


@dataclass
class Ctx:
    sample_kind: str                      # dominant kind of the sample: 'peptide' | 'protein' | 'small'
    compounds: List[Compound]
    cond: Conditions
    method: engine.Method
    detect_nm: float
    analytes: List[engine.Analyte]
    sim: engine.Simulation
    column_key: str
    instrument_key: str
    builder: Callable[[engine.Method], List[engine.Analyte]]   # re-derives analytes for a modified method
    advisories: List[Any] = field(default_factory=list)         # learn.Advisory objects
    notes: dict = field(default_factory=dict)                   # free-form extras (e.g. calibration state)
