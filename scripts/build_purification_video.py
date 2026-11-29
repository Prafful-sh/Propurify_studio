"""
ProPurify Studio — Bright Botanical-Teal Cutaway + Progressive HUD Video Builder
=================================================================================
Orchestrates headless Blender 4.5 (EEVEE Next) 3D cutaway hardware/GFP
rendering (80.0 s / 1,920 frames @ 24 fps) in ProPurify's alabaster-sage
architectural studio, Pillow editorial Georgia/Segoe UI typography with
progressive bullet explanations & 6 custom white schematic cards, and silent
H.264 MP4 encoding via imageio-ffmpeg.
"""

import argparse
import glob
import json
import math
import os
import subprocess
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLENDER_EXE_DEFAULT = r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"
BLENDER_SCENE_SCRIPT = os.path.join(ROOT_DIR, "scripts", "blender_purification_scenes.py")
DEFAULT_OUTPUT_MP4 = os.path.join(ROOT_DIR, "assets", "protein_purification_workflow.mp4")

WIDTH, HEIGHT = 1280, 720
FPS = 24
TOTAL_FRAMES = 1920  # 80.0 seconds @ 24 fps

ACT_META = {
    1: {
        "kicker": "STEP 1 / 6  •  EXPRESSION",
        "accent": "#0F4C5C",
        "title": "Overexpression in E. coli",
        "range": (1, 264),
        "bullets": [
            (0.05, "#0284C7", "plasmid drives 6xHis-TEV-GFP expression"),
            (0.32, "#059669", "26.9 kDa green β-barrel folds in cytoplasm"),
            (0.62, "#D97706", "N-terminal 6xHis tag awaits IMAC capture"),
        ],
    },
    2: {
        "kicker": "STEP 2 / 6  •  LYSIS & CLARIFICATION",
        "accent": "#0369A1",
        "title": "Cell Lysis & Centrifugation",
        "range": (265, 576),
        "bullets": [
            (0.04, "#0284C7", "ultrasonic probe ruptures cell membranes"),
            (0.42, "#475569", "18,000 × g spin pellets insoluble debris"),
            (0.64, "#059669", "soluble GFP stays in green supernatant"),
        ],
    },
    3: {
        "kicker": "STEP 3 / 6  •  AFFINITY CAPTURE",
        "accent": "#B45309",
        "title": "Ni-NTA Affinity (IMAC)",
        "range": (577, 912),
        "bullets": [
            (0.06, "#D97706", "6xHis tag coordinates Ni2+ agarose beads"),
            (0.24, "#64748B", "untagged host proteins wash to waste"),
            (0.50, "#EA580C", "imidazole displaces His-tag to elute GFP"),
        ],
    },
    4: {
        "kicker": "STEP 4 / 6  •  TAG REMOVAL & IEX",
        "accent": "#4338CA",
        "title": "TEV Cleavage & Q Sepharose",
        "range": (913, 1296),
        "bullets": [
            (0.06, "#4F46E5", "TEV protease clips off 6xHis affinity tag"),
            (0.45, "#2563EB", "acidic GFP (pI 5.67, −) binds (+) Q resin"),
            (0.66, "#0284C7", "rising NaCl gradient elutes pure charge band"),
        ],
    },
    5: {
        "kicker": "STEP 5 / 6  •  FINAL POLISHING",
        "accent": "#047857",
        "title": "Size-Exclusion (SEC • GFP)",
        "range": (1297, 1728),
        "bullets": [
            (0.08, "#DC2626", "aggregates bypass pores → void (7.8 mL)"),
            (0.32, "#D97706", "GFP dimers graze outer pores (10.1 mL)"),
            (0.54, "#059669", "GFP monomer enters deep pores (11.7 mL)"),
        ],
    },
    6: {
        "kicker": "STEP 6 / 6  •  VERIFIED PURITY",
        "accent": "#0F4C5C",
        "title": "Pure Monodisperse GFP",
        "range": (1729, 1920),
        "bullets": [
            (0.05, "#059669", "single symmetric 11.7 mL Superdex 75 peak"),
            (0.28, "#0284C7", "single 26.9 kDa band on 12% SDS-PAGE"),
            (0.52, "#D97706", "ready to model any protein in ProPurify"),
        ],
    },
}

CALLOUT_LABELS = {
    "plasmid": ("plasmid DNA", "#0369A1", "#E0F2FE"),
    "target": ("6xHis-TEV-GFP", "#047857", "#DCFCE7"),
    "hcp": ("host proteins", "#475569", "#F1F5F9"),
    "lysis_wave": ("ultrasonic probe", "#0369A1", "#E0F2FE"),
    "debris": ("membrane debris", "#44403C", "#F5F5F4"),
    "supernatant": ("GFP supernatant", "#047857", "#DCFCE7"),
    "pellet": ("debris pellet", "#44403C", "#F5F5F4"),
    "ni_beads": ("Ni2+ NTA beads", "#0F4C5C", "#EFF6F8"),
    "flowthrough": ("HCP flowthrough", "#475569", "#F1F5F9"),
    "imidazole": ("imidazole eluent", "#C2410C", "#FFEDD5"),
    "eluted_target": ("eluted 6xHis-GFP", "#047857", "#DCFCE7"),
    "tev": ("TEV protease", "#4338CA", "#EEF2FF"),
    "cleaved_tag": ("cleaved 6xHis tag", "#B45309", "#FEF3C7"),
    "core_protein": ("tag-free GFP", "#047857", "#DCFCE7"),
    "sp_resin": ("(+) Q AEX resin", "#1D4ED8", "#DBEAFE"),
    "nacl": ("NaCl gradient", "#0369A1", "#E0F2FE"),
    "eluted_cex": ("Q-eluted GFP", "#047857", "#DCFCE7"),
    "porous_beads": ("porous SEC beads", "#334155", "#F1F5F9"),
    "aggregates": ("aggregates (7.8 mL)", "#B91C1C", "#FEE2E2"),
    "dimers": ("GFP dimer (10.1 mL)", "#B45309", "#FEF3C7"),
    "monomers": ("GFP monomer (11.7 mL)", "#047857", "#DCFCE7"),
    "uv_detector": ("UV-280 detector", "#0369A1", "#E0F2FE"),
    "pure_vial": ("pure GFP stock", "#047857", "#DCFCE7"),
}


def _load_font(candidates: List[str], size: int) -> ImageFont.FreeTypeFont:
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


FONT_HEAD = _load_font([r"C:\Windows\Fonts\georgiab.ttf", r"C:\Windows\Fonts\segoeuib.ttf"], 29)
FONT_KICKER = _load_font([r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"], 12)
FONT_BULLET = _load_font([r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"], 17)
FONT_CARD_HDR = _load_font([r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"], 12)
FONT_CARD_TXT = _load_font([r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"], 13)
FONT_CARD_B = _load_font([r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"], 13)
FONT_CALLOUT = _load_font([r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"], 14)
FONT_MONO = _load_font([r"C:\Windows\Fonts\consolab.ttf", r"C:\Windows\Fonts\arialbd.ttf"], 12)


def _hex_rgba(hex_str: str, alpha: int = 255) -> Tuple[int, int, int, int]:
    h = hex_str.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


def draw_tracked_text(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, font, fill, tracking: int = 2):
    cx = float(x)
    for ch in text:
        draw.text((int(cx), y), ch, font=font, fill=fill)
        cx += draw.textlength(ch, font=font) + tracking


def _build_left_scrim() -> Image.Image:
    """Precomputes frosted alabaster-sage veil on left column so editorial ink stays 14:1 readable."""
    scrim = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    pix = scrim.load()
    for x in range(WIDTH):
        if x <= 470:
            a = 232
        elif x < 620:
            u = (x - 470) / 150.0
            a = int(232 * (1.0 - (u * u * (3.0 - 2.0 * u))))
        else:
            break
        for y in range(HEIGHT):
            pix[x, y] = (244, 248, 247, a)
    return scrim


LEFT_SCRIM = _build_left_scrim()


def _draw_light_card(draw: ImageDraw.ImageDraw, x0: int, y0: int, x1: int, y1: int, header: str, accent_hex: str):
    draw.rounded_rectangle(
        (x0, y0, x1, y1),
        radius=14,
        fill=(255, 255, 255, 245),
        outline=_hex_rgba("#CBD5E1", 255),
        width=2,
    )
    # Crisp 4 px botanical accent bar across top edge
    draw.rounded_rectangle((x0 + 18, y0 + 2, x1 - 18, y0 + 6), radius=2, fill=_hex_rgba(accent_hex, 235))
    draw_tracked_text(draw, x0 + 20, y0 + 16, header, FONT_CARD_HDR, _hex_rgba(accent_hex, 245), tracking=2)
    draw.line((x0 + 20, y0 + 38, x1 - 20, y0 + 38), fill=_hex_rgba("#E2E8F0", 255), width=1)


def _sec_uv280_profile(u: float) -> Tuple[float, float, float, float]:
    agg = 0.40 * math.exp(-((u - 0.24) / 0.040) ** 2)
    dim = 0.27 * math.exp(-((u - 0.48) / 0.044) ** 2)
    mon = 0.94 * math.exp(-((u - 0.74) / 0.042) ** 2)
    return min(1.0, agg + dim + mon), agg, dim, mon


def draw_act_schematic_card(draw: ImageDraw.ImageDraw, act_id: int, t: float):
    """Draws dedicated lower-left porcelain-white architectural 2D schematic card per act."""
    x0, y0, x1, y1 = 44, 336, 514, 678

    if act_id == 1:
        _draw_light_card(draw, x0, y0, x1, y1, "EXPRESSION CONSTRUCT  •  P42212", "#0F4C5C")
        draw.ellipse((x0 + 22, y0 + 74, x0 + 92, y0 + 144), fill=_hex_rgba("#E0F2FE"), outline=_hex_rgba("#0284C7"), width=4)
        draw.text((x0 + 39, y0 + 100), "pET", font=FONT_CARD_B, fill=_hex_rgba("#0369A1"))
        draw.line((x0 + 100, y0 + 110, x0 + 132, y0 + 110), fill=_hex_rgba("#64748B"), width=2)
        draw.polygon([(x0 + 132, y0 + 104), (x0 + 144, y0 + 110), (x0 + 132, y0 + 116)], fill=_hex_rgba("#64748B"))

        by0, by1 = y0 + 82, y0 + 138
        draw.rounded_rectangle((x0 + 150, by0, x0 + 216, by1), radius=8, fill=_hex_rgba("#FEF3C7"), outline=_hex_rgba("#D97706"), width=2)
        draw.text((x0 + 164, by0 + 18), "6xHis", font=FONT_CARD_B, fill=_hex_rgba("#92400E"))

        draw.rounded_rectangle((x0 + 224, by0, x0 + 282, by1), radius=8, fill=_hex_rgba("#EEF2FF"), outline=_hex_rgba("#4F46E5"), width=2)
        draw.text((x0 + 239, by0 + 18), "TEV", font=FONT_CARD_B, fill=_hex_rgba("#3730A3"))

        draw.rounded_rectangle((x0 + 290, by0, x1 - 20, by1), radius=8, fill=_hex_rgba("#DCFCE7"), outline=_hex_rgba("#059669"), width=2)
        draw.text((x0 + 322, by0 + 10), "GFP β-Barrel", font=FONT_CARD_B, fill=_hex_rgba("#065F46"))
        draw.text((x0 + 306, by0 + 30), "238 aa • 26.9 kDa", font=FONT_MONO, fill=_hex_rgba("#047857"))

        draw.rounded_rectangle((x0 + 22, y0 + 182, x1 - 20, y1 - 22), radius=10, fill=_hex_rgba("#F8FAFC"), outline=_hex_rgba("#CBD5E1"))
        rows = [
            ("MW (cleaved/intact)", "26.9 kDa / 28.6 kDa", "#059669"),
            ("pI & Net Charge", "pI 5.67 • Q(7.4) = −8.4", "#0284C7"),
            ("Chromophore Ex / Em", "488 nm / 509 nm green", "#0F4C5C"),
        ]
        for idx, (k, v, col) in enumerate(rows):
            ry = y0 + 202 + idx * 38
            draw.ellipse((x0 + 36, ry + 5, x0 + 44, ry + 13), fill=_hex_rgba(col))
            draw.text((x0 + 54, ry), k, font=FONT_CARD_TXT, fill=_hex_rgba("#475569"))
            draw.text((x0 + 226, ry), v, font=FONT_MONO, fill=_hex_rgba("#0F172A"))

    elif act_id == 2:
        _draw_light_card(draw, x0, y0, x1, y1, "CENTRIFUGE CLARIFICATION  •  18,000 × g", "#0369A1")
        draw.rounded_rectangle((x0 + 24, y0 + 66, x0 + 210, y0 + 256), radius=10, fill=_hex_rgba("#F8FAFC"), outline=_hex_rgba("#0284C7" if t < 0.46 else "#CBD5E1"), width=2)
        draw.text((x0 + 52, y0 + 82), "1. Crude Lysate", font=FONT_CARD_B, fill=_hex_rgba("#0F172A"))
        for dx, dy, dc in ((55, 130, "#10B981"), (92, 165, "#64748B"), (145, 140, "#44403C"), (78, 200, "#10B981"), (152, 208, "#64748B"), (118, 125, "#44403C")):
            draw.ellipse((x0 + dx, y0 + dy, x0 + dx + 14, y0 + dy + 14), fill=_hex_rgba(dc))
        draw.text((x0 + 38, y0 + 230), "GFP + HCPs + debris", font=FONT_CARD_TXT, fill=_hex_rgba("#475569"))

        draw.line((x0 + 220, y0 + 162, x0 + 252, y0 + 162), fill=_hex_rgba("#0369A1"), width=3)
        draw.polygon([(x0 + 252, y0 + 155), (x0 + 266, y0 + 162), (x0 + 252, y0 + 169)], fill=_hex_rgba("#0369A1"))

        active_spin = t >= 0.46
        draw.rounded_rectangle((x0 + 276, y0 + 66, x1 - 24, y0 + 256), radius=10, fill=_hex_rgba("#F8FAFC"), outline=_hex_rgba("#059669" if active_spin else "#CBD5E1"), width=2)
        draw.text((x0 + 298, y0 + 82), "2. Clarified Spin", font=FONT_CARD_B, fill=_hex_rgba("#0F172A"))
        draw.rounded_rectangle((x0 + 294, y0 + 114, x1 - 42, y0 + 188), radius=8, fill=_hex_rgba("#DCFCE7"), outline=_hex_rgba("#059669"), width=2)
        draw.text((x0 + 308, y0 + 142), "GFP Supernatant", font=FONT_CARD_B, fill=_hex_rgba("#065F46"))
        draw.rounded_rectangle((x0 + 294, y0 + 198, x1 - 42, y0 + 236), radius=8, fill=_hex_rgba("#E7E5E4"), outline=_hex_rgba("#57534E"), width=2)
        draw.text((x0 + 336, y0 + 208), "Debris Pellet", font=FONT_CARD_B, fill=_hex_rgba("#292524"))

        draw.text((x0 + 26, y1 - 44), "Soluble GFP stays dissolved cleanly above dense pellet", font=FONT_CARD_TXT, fill=_hex_rgba("#475569"))

    elif act_id == 3:
        _draw_light_card(draw, x0, y0, x1, y1, "IMAC MECHANISM  •  Ni2+-NTA CAPTURE", "#B45309")
        phase_load = t < 0.50
        draw.rounded_rectangle((x0 + 22, y0 + 58, x1 - 22, y0 + 174), radius=10, fill=_hex_rgba("#F8FAFC"), outline=_hex_rgba("#D97706" if phase_load else "#CBD5E1"), width=2)
        draw.text((x0 + 38, y0 + 70), "LOAD & WASH  (0–20 mM Imidazole)", font=FONT_CARD_HDR, fill=_hex_rgba("#B45309" if phase_load else "#64748B"))
        draw.ellipse((x0 + 46, y0 + 104, x0 + 96, y0 + 154), fill=_hex_rgba("#E0F2FE"), outline=_hex_rgba("#0F4C5C"), width=2)
        draw.text((x0 + 58, y0 + 121), "Ni2+", font=FONT_CARD_B, fill=_hex_rgba("#0F4C5C"))
        draw.line((x0 + 96, y0 + 129, x0 + 132, y0 + 129), fill=_hex_rgba("#D97706"), width=3)
        draw.rounded_rectangle((x0 + 132, y0 + 112, x0 + 264, y0 + 146), radius=8, fill=_hex_rgba("#DCFCE7"), outline=_hex_rgba("#059669"), width=2)
        draw.text((x0 + 144, y0 + 121), "6xHis-TEV-GFP", font=FONT_CARD_B, fill=_hex_rgba("#065F46"))
        draw.text((x0 + 282, y0 + 121), "HCP washes out →", font=FONT_CARD_TXT, fill=_hex_rgba("#475569"))

        draw.rounded_rectangle((x0 + 22, y0 + 190, x1 - 22, y1 - 22), radius=10, fill=_hex_rgba("#F8FAFC"), outline=_hex_rgba("#EA580C" if not phase_load else "#CBD5E1"), width=2)
        draw.text((x0 + 38, y0 + 202), "COMPETITIVE ELUTION  (250 mM Imidazole)", font=FONT_CARD_HDR, fill=_hex_rgba("#C2410C" if not phase_load else "#64748B"))
        draw.rounded_rectangle((x0 + 42, y0 + 236, x0 + 166, y0 + 276), radius=8, fill=_hex_rgba("#FFEDD5"), outline=_hex_rgba("#EA580C"), width=2)
        draw.text((x0 + 56, y0 + 247), "Imidazole Ring", font=FONT_CARD_B, fill=_hex_rgba("#9A3412"))
        draw.text((x0 + 178, y0 + 247), "displaces His6 →", font=FONT_CARD_TXT, fill=_hex_rgba("#334155"))
        draw.rounded_rectangle((x0 + 300, y0 + 236, x1 - 38, y0 + 276), radius=8, fill=_hex_rgba("#DCFCE7"), outline=_hex_rgba("#059669"), width=2)
        draw.text((x0 + 318, y0 + 247), "Pure 6xHis-GFP", font=FONT_CARD_B, fill=_hex_rgba("#065F46"))

    elif act_id == 4:
        _draw_light_card(draw, x0, y0, x1, y1, "TAG CLEAVAGE & Q-SEPHAROSE ANION EXCHANGE", "#4338CA")
        phase_tev = t < 0.45
        draw.rounded_rectangle((x0 + 22, y0 + 56, x1 - 22, y0 + 168), radius=10, fill=_hex_rgba("#F8FAFC"), outline=_hex_rgba("#4F46E5" if phase_tev else "#CBD5E1"), width=2)
        draw.text((x0 + 38, y0 + 68), "4A. TEV PROTEASE CLEAVAGE (ENLYFQ↓G)", font=FONT_CARD_HDR, fill=_hex_rgba("#4338CA" if phase_tev else "#64748B"))
        draw.text((x0 + 40, y0 + 98), "6xHis-TEV-GFP  (28.6 kDa)", font=FONT_CARD_TXT, fill=_hex_rgba("#334155"))
        draw.text((x0 + 40, y0 + 126), "→   Tag-Free GFP (26.9 kDa)  +  6xHis tail", font=FONT_CARD_B, fill=_hex_rgba("#047857"))

        draw.rounded_rectangle((x0 + 22, y0 + 184, x1 - 22, y1 - 20), radius=10, fill=_hex_rgba("#F8FAFC"), outline=_hex_rgba("#2563EB" if not phase_tev else "#CBD5E1"), width=2)
        draw.text((x0 + 38, y0 + 196), "4B. ANION EXCHANGE AT pH 7.4", font=FONT_CARD_HDR, fill=_hex_rgba("#1D4ED8" if not phase_tev else "#64748B"))
        draw.text((x0 + 40, y0 + 226), "GFP net charge = −8.4  →  binds (+) Q resin", font=FONT_CARD_B, fill=_hex_rgba("#1E40AF"))
        draw.text((x0 + 40, y0 + 256), "Cl− salt gradient competes  →  clean GFP elution", font=FONT_CARD_TXT, fill=_hex_rgba("#334155"))

    elif act_id == 5:
        _draw_light_card(draw, x0, y0, x1, y1, "LIVE UV-280 CHROMATOGRAM  •  SUPERDEX 75", "#047857")
        px0, py0, px1, py1 = x0 + 54, y0 + 66, x1 - 24, y1 - 74
        draw.rectangle((px0, py0, px1, py1), fill=(248, 250, 252, 255), outline=_hex_rgba("#CBD5E1"))

        for g in (0.25, 0.50, 0.75):
            gy = int(py1 - g * (py1 - py0))
            draw.line((px0, gy, px1, gy), fill=_hex_rgba("#E2E8F0"), width=1)

        for lbl, ux, col in (("7.8 mL", 0.24, "#DC2626"), ("10.1", 0.48, "#D97706"), ("11.7 mL", 0.74, "#047857")):
            vx = int(px0 + ux * (px1 - px0))
            for dy in range(py0 + 4, py1 - 4, 10):
                draw.line((vx, dy, vx, min(py1, dy + 5)), fill=_hex_rgba(col, 140), width=2)
            off_x = -20 if "mL" in lbl else -13
            draw.text((vx + off_x, py1 + 8), lbl, font=FONT_MONO, fill=_hex_rgba(col))

        draw.text((px0 - 38, py0 + 6), "A280", font=FONT_MONO, fill=_hex_rgba("#475569"))
        draw.text((px0 + 78, py1 + 28), "Elution Volume (mL) • Vt = 24 mL", font=FONT_CARD_TXT, fill=_hex_rgba("#475569"))

        u_cur = max(0.02, min(1.0, (t - 0.08) / 0.80))
        pts_all = []
        n_pts = 180
        for i in range(n_pts + 1):
            u = i / n_pts
            if u > u_cur:
                break
            ytot, ya, yd, ym = _sec_uv280_profile(u)
            sx = px0 + u * (px1 - px0)
            sy = py1 - ytot * (py1 - py0 - 24) - 4
            pts_all.append((sx, sy, ya, yd, ym))

        if len(pts_all) >= 2:
            for sx, sy, ya, yd, ym in pts_all:
                if ya > 0.03:
                    ay = py1 - ya * (py1 - py0 - 24) - 4
                    draw.line((sx, py1 - 1, sx, ay), fill=_hex_rgba("#EF4444", 65), width=3)
                if yd > 0.03:
                    dy_ = py1 - yd * (py1 - py0 - 24) - 4
                    draw.line((sx, py1 - 1, sx, dy_), fill=_hex_rgba("#F59E0B", 65), width=3)
                if ym > 0.03:
                    my = py1 - ym * (py1 - py0 - 24) - 4
                    draw.line((sx, py1 - 1, sx, my), fill=_hex_rgba("#10B981", 95), width=3)

            poly = [(p[0], p[1]) for p in pts_all]
            draw.line(poly, fill=_hex_rgba("#0F4C5C"), width=3)
            cx, cy = poly[-1]
            draw.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill=_hex_rgba("#10B981"), outline=_hex_rgba("#FFFFFF"), width=2)

        if u_cur >= 0.26:
            px = int(px0 + 0.24 * (px1 - px0))
            py = int(py1 - 0.40 * (py1 - py0 - 24)) - 26
            draw.text((px - 16, py), "Void", font=FONT_MONO, fill=_hex_rgba("#B91C1C"))
        if u_cur >= 0.50:
            px = int(px0 + 0.48 * (px1 - px0))
            py = int(py1 - 0.27 * (py1 - py0 - 24)) - 26
            draw.text((px - 18, py), "Dimer", font=FONT_MONO, fill=_hex_rgba("#B45309"))
        if u_cur >= 0.74:
            px = int(px0 + 0.74 * (px1 - px0))
            py = int(py1 - 0.94 * (py1 - py0 - 24)) - 24
            draw.text((px - 32, py), "Pure GFP", font=FONT_CARD_B, fill=_hex_rgba("#047857"))

    elif act_id == 6:
        _draw_light_card(draw, x0, y0, x1, y1, "PURITY VERIFICATION  •  12% SDS-PAGE", "#0F4C5C")
        gx0, gy0, gx1, gy1 = x0 + 24, y0 + 54, x1 - 24, y1 - 74
        draw.rounded_rectangle((gx0, gy0, gx1, gy1), radius=10, fill=_hex_rgba("#F8FAFC"), outline=_hex_rgba("#CBD5E1"))

        lanes = [
            ("Lysate", gx0 + 78, [0.16, 0.25, 0.34, 0.44, 0.54, 0.64, 0.75, 0.86], "#64748B", 0.64),
            ("Ni-NTA", gx0 + 210, [0.30, 0.50, 0.64], "#2563EB", 0.64),
            ("SEC Pure", gx0 + 344, [0.64], "#10B981", 0.64),
        ]
        for title, lx, bands, col, tgt_y in lanes:
            draw.text((lx - 26, gy0 + 10), title, font=FONT_CARD_B, fill=_hex_rgba("#1E293B"))
            draw.rectangle((lx - 32, gy0 + 32, lx + 32, gy0 + 42), fill=_hex_rgba("#FFFFFF"), outline=_hex_rgba("#94A3B8"))
            for byf in bands:
                by = int(gy0 + 52 + byf * (gy1 - gy0 - 66))
                is_tgt = abs(byf - tgt_y) < 0.02
                bh = 8 if is_tgt else 4
                bcol = _hex_rgba("#10B981" if (title == "SEC Pure" or is_tgt) else col, 240 if is_tgt else 145)
                draw.rounded_rectangle((lx - 30, by, lx + 30, by + bh), radius=3, fill=bcol)

        tgt_py = int(gy0 + 52 + 0.64 * (gy1 - gy0 - 66))
        draw.text((gx0 + 292, tgt_py - 20), "GFP • 26.9 kDa", font=FONT_MONO, fill=_hex_rgba("#047857"))
        draw.rounded_rectangle((x0 + 24, y1 - 58, x1 - 24, y1 - 18), radius=8, fill=_hex_rgba("#ECFDF5"), outline=_hex_rgba("#10B981"), width=2)
        draw.text((x0 + 46, y1 - 46), "ProPurify Studio  •  SEC  •  SDS-PAGE  •  Buffers  •  3D View", font=FONT_CARD_TXT, fill=_hex_rgba("#065F46"))


def draw_callouts(draw: ImageDraw.ImageDraw, anc_dict: Dict, act_id: int) -> None:
    """Renders frosted-white pill labels with crisp colored outlines and leader dots strictly on right side."""
    placed_boxes: List[Tuple[int, int, int, int]] = []
    min_x, max_x = 540, WIDTH - 20
    min_y, max_y = 26, HEIGHT - 28

    for key, xy in anc_dict.items():
        if not xy or key not in CALLOUT_LABELS:
            continue
        ax, ay = int(xy[0]), int(xy[1])
        if ax < 520 or ax > WIDTH - 25 or ay < 25 or ay > HEIGHT - 25:
            continue

        label_txt, fg_hex, bg_hex = CALLOUT_LABELS[key]
        tw = int(draw.textlength(label_txt, font=FONT_CALLOUT))
        pw, ph = tw + 24, 30

        candidates = [
            (ax + 54, ay - 26),
            (ax + 48, ay + 10),
            (ax - pw - 50, ay - 26),
            (ax - pw - 46, ay + 10),
            (ax + 24, ay - 58),
        ]
        chosen = None
        for cx, cy in candidates:
            cx = max(min_x, min(max_x - pw, cx))
            cy = max(min_y, min(max_y - ph, cy))
            box = (cx, cy, cx + pw, cy + ph)
            overlap = any(not (box[2] + 10 < pb[0] or box[0] - 10 > pb[2] or box[3] + 8 < pb[1] or box[1] - 8 > pb[3]) for pb in placed_boxes)
            if not overlap:
                chosen = box
                break
        if chosen is None:
            continue
        placed_boxes.append(chosen)

        bx0, by0, bx1, by1 = chosen
        lx = bx0 if ax < bx0 else (bx1 if ax > bx1 else (bx0 + bx1) // 2)
        ly = (by0 + by1) // 2
        draw.line((ax, ay, lx, ly), fill=_hex_rgba(fg_hex, 215), width=2)
        draw.ellipse((ax - 4, ay - 4, ax + 4, ay + 4), fill=_hex_rgba(fg_hex, 255), outline=_hex_rgba("#FFFFFF"), width=1)
        draw.rounded_rectangle(chosen, radius=8, fill=_hex_rgba(bg_hex, 242), outline=_hex_rgba(fg_hex, 235), width=2)
        draw.text((bx0 + 12, by0 + 5), label_txt, font=FONT_CALLOUT, fill=_hex_rgba("#0F172A", 255))


def composite_frame(img: Image.Image, act_id: int, act_t: float, frame_idx: int, anc_dict: Dict) -> Image.Image:
    """Applies frosted alabaster-sage veil, progressive bullets, custom 2D cards, and 3D callouts."""
    canvas = Image.alpha_composite(img.convert("RGBA"), LEFT_SCRIM)
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    meta = ACT_META[act_id]
    accent = meta["accent"]

    # 1. Tracked uppercase kicker + editorial Georgia Bold headline
    draw_tracked_text(draw, 44, 42, meta["kicker"], FONT_KICKER, _hex_rgba(accent, 255), tracking=2)
    draw.text((44, 68), meta["title"], font=FONT_HEAD, fill=_hex_rgba("#0F172A", 255))

    # 2. Progressive colored-dot explanation bullets (fade in smoothly synced to step events)
    for b_idx, (t_show, dot_col, text) in enumerate(meta["bullets"]):
        if act_t < t_show:
            continue
        alpha_f = min(1.0, (act_t - t_show) / 0.06)
        a_byte = int(255 * alpha_f)
        by = 132 + b_idx * 44
        draw.ellipse((48, by + 7, 57, by + 16), fill=_hex_rgba(dot_col, a_byte))
        draw.text((70, by), text, font=FONT_BULLET, fill=_hex_rgba("#1E293B", a_byte))

    # 3. Lower-left architectural 2D schematic card
    draw_act_schematic_card(draw, act_id, act_t)

    # 4. Projected 3D callout labels on right half
    draw_callouts(draw, anc_dict, act_id)

    # 5. Sleek 5 px 6-segment botanical-teal/emerald progress strip along bottom edge
    seg_w = WIDTH / 6.0
    for s_idx in range(1, 7):
        sx0 = int((s_idx - 1) * seg_w)
        sx1 = int(s_idx * seg_w) - 2
        if s_idx < act_id:
            draw.rectangle((sx0, HEIGHT - 5, sx1, HEIGHT), fill=_hex_rgba("#0D8A82", 255))
        elif s_idx == act_id:
            draw.rectangle((sx0, HEIGHT - 5, sx1, HEIGHT), fill=_hex_rgba("#CBD5E1", 230))
            fill_x = int(sx0 + (sx1 - sx0) * max(0.04, min(1.0, act_t)))
            draw.rectangle((sx0, HEIGHT - 5, fill_x, HEIGHT), fill=_hex_rgba(accent, 255))
        else:
            draw.rectangle((sx0, HEIGHT - 5, sx1, HEIGHT), fill=_hex_rgba("#CBD5E1", 190))

    return Image.alpha_composite(canvas, overlay).convert("RGB")


def encode_mp4(frames_dir: str, out_mp4: str, crf: int = 23) -> None:
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    pattern = os.path.join(frames_dir, "comp_%04d.png")
    cmd = [
        ffmpeg_exe,
        "-y",
        "-framerate", str(FPS),
        "-i", pattern,
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        out_mp4,
    ]
    print("[FFMPEG] Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    size_mb = os.path.getsize(out_mp4) / (1024 * 1024)
    print(f"[FFMPEG] Created {out_mp4} ({size_mb:.2f} MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["preview", "full"], default="preview")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--blender-exe", default=BLENDER_EXE_DEFAULT)
    parser.add_argument("--scratch-dir", default=os.path.join(os.path.dirname(ROOT_DIR), "prot_app_video_scratch"))
    parser.add_argument("--output", default=DEFAULT_OUTPUT_MP4)
    parser.add_argument("--skip-render", action="store_true")
    args = parser.parse_args()

    sub_dir = "video_preview" if args.mode == "preview" else "video_frames"
    work_dir = os.path.join(args.scratch_dir, sub_dir)
    os.makedirs(work_dir, exist_ok=True)

    if not args.skip_render:
        blender_cmd = [
            args.blender_exe,
            "--background",
            "--python", BLENDER_SCENE_SCRIPT,
            "--",
            "--out-dir", work_dir,
            "--mode", args.mode,
            "--samples", str(args.samples),
        ]
        print("[BUILD] Launching Blender:", " ".join(blender_cmd))
        subprocess.run(blender_cmd, check=True)

    anchors_path = os.path.join(work_dir, "anchors.json")
    with open(anchors_path, "r", encoding="utf-8") as fh:
        anchors_map = json.load(fh)

    raw_files = sorted(glob.glob(os.path.join(work_dir, "raw_*.png")))
    print(f"[COMPOSITE] Compositing {len(raw_files)} frames in {work_dir}...")

    if args.mode == "preview":
        for rf in raw_files:
            fnum = int(os.path.basename(rf).replace("raw_", "").replace(".png", ""))
            info = anchors_map.get(str(fnum), {"act": 1, "t": 0.0, "anchors": {}})
            with Image.open(rf) as raw_img:
                comp_img = composite_frame(raw_img, int(info["act"]), float(info["t"]), fnum, info.get("anchors", {}))
            comp_img.save(os.path.join(work_dir, f"preview_{fnum:04d}.png"))
        print(f"[PREVIEW] Saved {len(raw_files)} composited preview PNGs in {work_dir}")
        return

    # Full mode: 12-frame cross-dissolves across all act seams AND internal 2A->2B / 4A->4B transitions
    f2_0, f2_1 = ACT_META[2]["range"]
    f4_0, f4_1 = ACT_META[4]["range"]
    boundary_starts = sorted(
        [ACT_META[aid]["range"][0] for aid in range(2, 7)]
        + [f2_0 + math.ceil(0.46 * (f2_1 - f2_0)), f4_0 + math.ceil(0.45 * (f4_1 - f4_0))]
    )
    fade_len = 12
    prev_tail_img: Optional[Image.Image] = None
    bg_fade = Image.new("RGB", (WIDTH, HEIGHT), (236, 242, 241))

    for fnum in range(1, TOTAL_FRAMES + 1):
        rf = os.path.join(work_dir, f"raw_{fnum:04d}.png")
        info = anchors_map.get(str(fnum), {"act": 1, "t": 0.0, "anchors": {}})
        with Image.open(rf) as raw_img:
            img = composite_frame(raw_img, int(info["act"]), float(info["t"]), fnum, info.get("anchors", {}))

        if (fnum + 1) in boundary_starts:
            prev_tail_img = img.copy()

        if fnum <= 14:
            img = Image.blend(bg_fade, img, fnum / 14.0)
        elif fnum >= TOTAL_FRAMES - 14:
            img = Image.blend(img, bg_fade, (fnum - (TOTAL_FRAMES - 14)) / 14.0)
        else:
            for bs in boundary_starts:
                if bs <= fnum < bs + fade_len and prev_tail_img is not None:
                    alpha = (fnum - bs + 1) / (fade_len + 1)
                    img = Image.blend(prev_tail_img, img, alpha)
                    break

        img.save(os.path.join(work_dir, f"comp_{fnum:04d}.png"))
        if fnum % 240 == 0 or fnum == TOTAL_FRAMES:
            print(f"[COMPOSITE] Saved {fnum}/{TOTAL_FRAMES}")

    encode_mp4(work_dir, args.output, crf=23)
    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    if size_mb > 9.0:
        print(f"[FFMPEG] Output {size_mb:.2f} MB > 9.0 MB, tightening to CRF 25 for fast web playback...")
        encode_mp4(work_dir, args.output, crf=25)


if __name__ == "__main__":
    main()
