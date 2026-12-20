"""CSS + tiny HTML helpers. System fonts only (no external requests, works offline)."""
from __future__ import annotations

import html
from typing import Iterable, Optional, Sequence, Tuple

from rplc import theme as T

CSS = f"""
<style>
:root {{
  --canvas:{T.BG_CANVAS}; --surface:{T.BG_SURFACE}; --subtle:{T.BG_SUBTLE};
  --border:{T.BORDER_SOFT}; --border-strong:{T.BORDER_STRONG};
  --ink:{T.INK_STRONG}; --ink-h:{T.INK_HEADING}; --ink-b:{T.INK_BODY}; --ink-c:{T.INK_CAPTION}; --ink-m:{T.INK_MUTED};
  --teal:{T.TEAL}; --teal-deep:{T.TEAL_DEEP}; --teal-tint:{T.TEAL_TINT}; --teal-border:{T.TEAL_BORDER};
  --amber:{T.AMBER}; --amber-tint:{T.AMBER_TINT}; --amber-border:{T.AMBER_BORDER};
  --indigo:{T.INDIGO}; --indigo-tint:{T.INDIGO_TINT}; --indigo-border:{T.INDIGO_BORDER};
  --red:{T.RED}; --red-tint:{T.RED_TINT}; --green:{T.GREEN}; --green-tint:{T.GREEN_TINT};
  --font-sans:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif;
  --font-serif:Georgia,'Times New Roman',serif;
  --font-mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}}
.block-container {{ padding-top: 1.4rem; max-width: 1500px; }}
html, body, [class*="css"] {{ font-family: var(--font-sans); }}
h1,h2,h3 {{ color: var(--ink-h); letter-spacing:-0.01em; }}

.hero-banner {{ background:var(--surface); border:1px solid var(--border); border-top:3.5px solid var(--teal);
  border-radius:6px; padding:14px 20px; margin-bottom:12px; box-shadow:0 1px 3px rgba(17,24,39,.03); }}
.hero-eyebrow {{ font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.08em; color:var(--teal); margin-bottom:4px; }}
.hero-title {{ font-family:var(--font-serif); font-size:28px; font-weight:700; color:var(--ink); letter-spacing:-.015em; line-height:1.15; margin-bottom:4px; }}
.hero-subtitle {{ font-size:14.5px; color:var(--ink-c); line-height:1.5; max-width:1000px; }}
.hero-subtitle b {{ color:var(--ink); font-weight:600; }}

.kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; margin:6px 0 14px; }}
.kpi {{ position:relative; background:var(--surface); border:1px solid var(--border); border-radius:6px; padding:11px 13px 10px; overflow:hidden; }}
.kpi::before {{ content:""; position:absolute; top:0; left:0; right:0; height:2.5px; background:var(--teal); }}
.kpi.amber::before {{ background:var(--amber); }} .kpi.indigo::before {{ background:var(--indigo); }}
.kpi.red::before {{ background:var(--red); }} .kpi.green::before {{ background:var(--green); }} .kpi.slate::before {{ background:#64748B; }}
.kpi-title {{ font-size:10.5px; font-weight:700; color:var(--ink-m); text-transform:uppercase; letter-spacing:.06em; margin-bottom:4px; }}
.kpi-value {{ font-size:23px; font-weight:700; color:var(--ink); letter-spacing:-.02em; line-height:1.15; font-variant-numeric:tabular-nums; }}
.kpi-unit {{ font-size:12px; font-weight:600; color:var(--ink-m); }}
.kpi-sub {{ font-size:11.5px; color:var(--ink-m); margin-top:3px; line-height:1.35; }}

.pill {{ display:inline-block; font-size:11.5px; font-weight:600; padding:2px 8px; border-radius:11px; margin:0 5px 4px 0;
  border:1px solid var(--border); background:var(--subtle); color:var(--ink-b); white-space:nowrap; }}
.pill.teal {{ background:var(--teal-tint); border-color:var(--teal-border); color:var(--teal-deep); }}
.pill.amber {{ background:var(--amber-tint); border-color:var(--amber-border); color:#713F12; }}
.pill.indigo {{ background:var(--indigo-tint); border-color:var(--indigo-border); color:#1E3A64; }}
.pill.red {{ background:var(--red-tint); border-color:#F4B7B2; color:#7A1B13; }}
.pill.green {{ background:var(--green-tint); border-color:#B7DDC0; color:#14532D; }}

.callout {{ border:1px solid var(--border); border-left-width:4px; border-radius:5px; padding:10px 14px; margin:8px 0 12px;
  background:var(--surface); font-size:14px; color:var(--ink-b); line-height:1.5; }}
.callout .callout-title {{ font-weight:700; color:var(--ink-h); margin-bottom:2px; }}
.callout.info {{ border-left-color:var(--indigo); background:var(--indigo-tint); }}
.callout.tip {{ border-left-color:var(--teal); background:var(--teal-tint); }}
.callout.warn {{ border-left-color:var(--amber); background:var(--amber-tint); }}
.callout.error {{ border-left-color:var(--red); background:var(--red-tint); }}
.callout.ok {{ border-left-color:var(--green); background:var(--green-tint); }}

.card {{ background:var(--surface); border:1px solid var(--border); border-radius:6px; padding:14px 16px; margin-bottom:12px; }}
.card h4 {{ margin:0 0 6px; font-size:15px; color:var(--ink-h); }}
.card p, .card li {{ font-size:14px; color:var(--ink-b); line-height:1.5; }}
.section-title {{ font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:.07em; color:var(--teal); margin:18px 0 6px;
  padding-bottom:4px; border-bottom:1px solid var(--border); }}
.caption-note {{ font-size:12.5px; color:var(--ink-c); line-height:1.45; }}
table.simple {{ border-collapse:collapse; width:100%; font-size:13px; }}
table.simple th {{ text-align:left; background:var(--subtle); color:var(--ink-h); font-weight:700; padding:6px 8px; border-bottom:1px solid var(--border-strong); }}
table.simple td {{ padding:5px 8px; border-bottom:1px solid var(--border); color:var(--ink-b); font-variant-numeric:tabular-nums; }}
section[data-testid="stSidebar"] {{ background:{T.BG_SUBTLE}; }}
section[data-testid="stSidebar"] .stMarkdown h3 {{ font-size:13px; text-transform:uppercase; letter-spacing:.07em; color:var(--teal); margin-top:.6rem; }}
button[role="tab"] {{ font-weight:600; }}
@media (max-width:700px) {{ .hero-title {{ font-size:22px; }} .kpi-value {{ font-size:19px; }} .block-container {{ padding-left:.8rem; padding-right:.8rem; }} }}
</style>
"""


def hero(eyebrow: str, title: str, subtitle_html: str) -> str:
    return (f'<div class="hero-banner"><div class="hero-eyebrow">{html.escape(eyebrow)}</div>'
            f'<div class="hero-title">{html.escape(title)}</div><div class="hero-subtitle">{subtitle_html}</div></div>')


def kpi_grid(items: Iterable[Tuple[str, str, str, str, str]]) -> str:
    """items: (title, value_html, unit, sub_html, colour) colour in teal|amber|indigo|red|green|slate."""
    cells = []
    for title, value, unit, sub, colour in items:
        unit_html = f' <span class="kpi-unit">{html.escape(unit)}</span>' if unit else ""
        cells.append(f'<div class="kpi {colour}"><div class="kpi-title">{html.escape(title)}</div>'
                     f'<div class="kpi-value">{value}{unit_html}</div><div class="kpi-sub">{sub}</div></div>')
    return '<div class="kpi-grid">' + "".join(cells) + "</div>"


def pill(text: str, colour: str = "") -> str:
    return f'<span class="pill {colour}">{html.escape(str(text))}</span>'


def pills(items: Sequence[Tuple[str, str]]) -> str:
    return "".join(pill(t, c) for t, c in items)


def callout(kind: str, title: str, body_html: str) -> str:
    """kind in info|tip|warn|error|ok. body_html is trusted HTML (escape user text yourself)."""
    t = f'<div class="callout-title">{html.escape(title)}</div>' if title else ""
    return f'<div class="callout {kind}">{t}{body_html}</div>'


def card(title: str, body_html: str) -> str:
    return f'<div class="card"><h4>{html.escape(title)}</h4>{body_html}</div>'


def section_title(text: str) -> str:
    return f'<div class="section-title">{html.escape(text)}</div>'


def fmt_min(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}"


def fmt_s(x_min: float, nd: int = 1) -> str:
    return f"{x_min * 60:.{nd}f}"


def fmt_k(k: float) -> str:
    """Format a retention factor for display. Large-S solutes (proteins) have LSS extrapolations to the
    starting composition of 1e5-1e20: show those as a bound instead of a meaningless number."""
    if k != k:                       # NaN
        return "n/a"
    if k >= 1e6:
        return "> 10⁶"       # LSS extrapolation; the band stays at the column head (explained in captions)
    if k >= 100:
        return f"{k:,.0f}"
    if k >= 10:
        return f"{k:.1f}"
    if k >= 0.01:
        return f"{k:.2f}"
    return f"{k:.1e}"
