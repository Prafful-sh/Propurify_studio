"""Shared colours/typography so every figure and the Streamlit CSS match ProPurify Studio."""

BG_CANVAS = "#FAFBF9"
BG_SURFACE = "#FFFFFF"
BG_SUBTLE = "#F4F6F8"
BORDER_SOFT = "#DCE2E6"
BORDER_STRONG = "#B6C2CA"

INK_STRONG = "#111827"
INK_HEADING = "#16222E"
INK_BODY = "#2C3A47"
INK_CAPTION = "#52606D"
INK_MUTED = "#5C6B78"

TEAL = "#0F4C5C"
TEAL_DEEP = "#0A3642"
TEAL_TINT = "#EFF6F8"
TEAL_BORDER = "#C4DCE3"

AMBER = "#9A5B13"
AMBER_TINT = "#FDF8EF"
AMBER_BORDER = "#E8C991"

INDIGO = "#2B4C7E"
INDIGO_TINT = "#F0F4FA"
INDIGO_BORDER = "#C7D6EC"

RED = "#B42318"
RED_TINT = "#FEF3F2"
GREEN = "#1B7837"
GREEN_TINT = "#F0F8F2"

FONT_FAMILY = "Inter, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

# Colours with a fixed meaning across the whole app
GRADIENT_COLOR = "#9A5B13"      # %B / gradient traces
SIGNAL_COLOR = "#0F4C5C"        # total chromatogram
PRESSURE_COLOR = "#B42318"


def plotly_layout(title: str = "", height: int = 420, legend: bool = True) -> dict:
    """Base layout dict for plotly figures: ``fig.update_layout(**plotly_layout(...))``."""
    return dict(
        template="plotly_white",   # pinned: importing streamlit switches plotly's global default template
        title=dict(text=title, x=0.0, xanchor="left", font=dict(size=15, color=INK_HEADING)),
        height=height,
        paper_bgcolor=BG_SURFACE,
        plot_bgcolor=BG_SURFACE,
        font=dict(family=FONT_FAMILY, size=13, color=INK_BODY),
        margin=dict(l=60, r=30, t=50, b=50),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0, font=dict(size=12)),
        xaxis=dict(gridcolor="#EEF1F3", linecolor=BORDER_STRONG, zeroline=False),
        yaxis=dict(gridcolor="#EEF1F3", linecolor=BORDER_STRONG, zeroline=False),
        hoverlabel=dict(font=dict(family=FONT_FAMILY, size=12)),
    )
