"""
Sample components independent of the chromatographic method.

A :class:`Compound` stores *what the molecule is* (sequence / logP / pKa ...).
Its retention under a given set of conditions is derived on demand:

    Compound --ref_params(cond)--> (log_kw_ref, S_ref)  on the REFERENCE system
             --phases.condition_modifiers(cond, kind)--> (d_logkw, S_scale)
             --> engine.Analyte  (effective LSS parameters for this method)

REFERENCE SYSTEM (all ``ref_params`` are defined for it): fully-porous C18,
acetonitrile/water, 25 degC, and the mobile-phase *additive of ``cond``* (the
peptide/small-molecule modules decide how additive/pH enters).  Stationary-phase,
organic-modifier and temperature changes are then applied generically.

The dispatch is by ``kind`` so Compounds stay plain, hashable-ish data (no closures).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import engine
from .phases import Conditions, condition_modifiers

# Okabe-Ito based categorical palette, extended; colour-blind safe ordering.
PALETTE = [
    "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000",
    "#8C510A", "#5E4FA2", "#1B7837", "#B2182B", "#4D4D4D", "#01665E", "#C51B7D", "#7F7F00",
]


@dataclass
class Compound:
    name: str
    kind: str                      # 'peptide' | 'protein' | 'small'
    mw: float                      # average molecular weight, Da
    amount_nmol: float = 1.0       # injected amount
    tailing_s: float = 0.0         # optional exponential tail (s); 0 = symmetric
    color: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)   # sequence / logP / pKa / flags ...

    def __post_init__(self):
        if self.kind not in ("peptide", "protein", "small"):
            raise ValueError(f"Compound.kind must be 'peptide'|'protein'|'small', got {self.kind!r}")


def ref_params(c: Compound, cond: Conditions) -> Tuple[float, float]:
    """(log_kw_ref, S_ref) on the reference system for these conditions' additive/pH."""
    if c.kind == "small":
        from . import smallmol
        return smallmol.ref_params(c, cond)
    from . import peptides
    return peptides.ref_params(c, cond)


def epsilon_at(c: Compound, detect_nm: float) -> float:
    """UV molar absorptivity (M^-1 cm^-1) at ``detect_nm``; approximate, for *relative* response."""
    if c.kind == "small":
        from . import smallmol
        return float(smallmol.epsilon_at(c, detect_nm))
    from . import peptides
    return float(peptides.epsilon_at(c, detect_nm))


def to_analyte(c: Compound, cond: Conditions, detect_nm: float = 214.0) -> engine.Analyte:
    lkw_ref, s_ref = ref_params(c, cond)
    d_logkw, s_scale = condition_modifiers(cond, c.kind)
    S = min(max(s_ref * s_scale, 0.5), 300.0)
    return engine.Analyte(
        name=c.name, log_kw=float(lkw_ref + d_logkw), S=float(S), mw=float(c.mw), kind=c.kind,
        amount_nmol=float(c.amount_nmol), epsilon=epsilon_at(c, detect_nm),
        tailing_s=float(c.tailing_s), color=c.color,
        meta={"ref_log_kw": float(lkw_ref), "ref_S": float(s_ref), **c.meta},
    )


def _extra_color(i: int) -> str:
    """Distinct colour for index >= len(PALETTE): golden-angle hue walk with alternating lightness."""
    import colorsys
    h = (0.61803398875 * i) % 1.0
    r, g, b = colorsys.hls_to_rgb(h, 0.38 if i % 2 else 0.50, 0.62)
    return "#{:02X}{:02X}{:02X}".format(int(r * 255), int(g * 255), int(b * 255))


def assign_colors(compounds: Sequence[Compound]) -> None:
    """Give every compound without a colour a distinct colour (in place): the colour-blind-safe palette
    first, then generated hues so runs with more than 16 compounds never repeat a colour."""
    for i, c in enumerate(compounds):
        if not c.color:
            c.color = PALETTE[i] if i < len(PALETTE) else _extra_color(i)


def build_analytes(compounds: Sequence[Compound], cond: Conditions, detect_nm: float = 214.0) -> List[engine.Analyte]:
    assign_colors(compounds)
    return [to_analyte(c, cond, detect_nm) for c in compounds]


def make_builder(compounds: Sequence[Compound], cond: Conditions, detect_nm: float = 214.0):
    """Return ``builder(method) -> List[Analyte]`` that re-derives analytes when the method's
    temperature / organic changes (used by method_dev sweeps).  The method's own
    ``temp_C`` and ``organic`` override those in ``cond``; ligand and additive are kept."""
    import dataclasses

    def builder(method: engine.Method) -> List[engine.Analyte]:
        c2 = dataclasses.replace(cond, temp_C=method.temp_C, organic=method.organic)
        return build_analytes(compounds, c2, detect_nm)

    return builder
