"""Fig. 1: overview of the study design.

Reproducible matplotlib source. The figure is drawn at its final printed size
(174 mm wide, a full text width),
so the font sizes below are the sizes that appear in print (8-9 pt).
Outputs: Fig1.tif (600 dpi, RGB, LZW) and Fig1.png (600 dpi), written next to
this script.

Usage : pip install -r requirements_figures.txt
        python make_figure1.py

Reproducibility: the font (Liberation Sans, metrically identical to Arial) is
loaded from the fonts/ folder next to this script rather than from the system,
and with matplotlib 3.10.0 (requirements_figures.txt) the output is
pixel-identical to the submitted Fig1.tif on any operating system.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from PIL import Image

HERE = Path(__file__).resolve().parent

REQUIRED_MPL = "3.10.0"
if matplotlib.__version__ != REQUIRED_MPL:
    print(f"Warning: matplotlib {matplotlib.__version__} found, {REQUIRED_MPL} required "
          "for a pixel-identical figure (pip install -r requirements_figures.txt).")

# Arial or Helvetica lettering is wanted. Liberation Sans is metrically
# identical to Arial and is bundled in fonts/ (SIL Open Font License, see
# fonts/OFL.txt), so the figure does not depend on the fonts of the machine.
# Any system copy of Liberation Sans is dropped first, so the bundled files are
# the only candidates even where another version is installed.
font_manager.fontManager.ttflist = [
    f for f in font_manager.fontManager.ttflist if f.name != "Liberation Sans"
]
for ttf in ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"):
    font_manager.fontManager.addfont(str(HERE / "fonts" / ttf))
plt.rcParams["font.family"] = "Liberation Sans"

MM = 1 / 25.4
FIG_W_MM = 174
W, H = 16.0, 9.0                          # drawing coordinates
TITLE_PT, SUB_PT = 9, 8                   # final printed sizes
LINE, LINE_BOLD = 0.8, 1.4                # line widths in pt (common minimum 0.3 pt)

fig, ax = plt.subplots(figsize=(FIG_W_MM * MM, FIG_W_MM * MM * H / W))
fig.subplots_adjust(0, 0, 1, 1)
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

def box(x, y, w, h, title, sub, fc, ec, lw=LINE, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.15",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
            fontsize=TITLE_PT, fontweight="bold", color="#1a1a1a")
    ax.text(x + w / 2, y + h * 0.29, sub, ha="center", va="center",
            fontsize=SUB_PT, color="#333333")

def arrow(y0, y1, x=W / 2):
    ax.annotate("", xy=(x, y1), xytext=(x, y0),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=LINE, mutation_scale=8))

# Backbone
box(4.0, 7.65, 8.0, 1.2, "Qwen2.5-1.5B, backbone frozen", "grouped-query attention",
    "#f2f2f2", "#555555")
arrow(7.65, 7.2)

# Condition group (dashed outline)
ax.add_patch(FancyBboxPatch((0.2, 3.62), 15.6, 3.5, boxstyle="round,pad=0,rounding_size=0.15",
                            fc="none", ec="#888888", lw=LINE, ls=(0, (4, 3))))
ax.text(0.55, 6.8, "Twelve target-module conditions", ha="left", va="center",
        fontsize=TITLE_PT, fontweight="bold", color="#1a1a1a")
cw, ch = 7.3, 1.2
box(0.55, 5.32, cw, ch, "C0 · head only", "4,608 parameters, no adapters", "#f2f2f2", "#555555")
box(8.15, 5.32, cw, ch, "C1–C4 · single projection", "q, k, v or o alone", "#e8f0fa", "#2a6fb0")
box(0.55, 3.92, cw, ch, "C5–C7, C10–C11 · attention subsets", "q+v, q+k+v, q+k+v+o; v+o, q+k", "#fbe9e2", "#d4642a")
box(8.15, 3.92, cw, ch, "C8–C9 · MLP, then all seven", "7.06M and 9.24M parameters", "#fdf3df", "#e0a21c")
arrow(3.62, 3.17)

# Matched pairs (emphasised by a heavier outline)
box(1.5, 1.92, 13.0, 1.22, "Three exactly parameter-matched contrasts",
    "k vs v (406,016) · q vs o (692,736) · v+o vs q+k (1,094,144 parameters)", "#ffffff", "#111111", lw=LINE_BOLD)
arrow(1.92, 1.47)

# Protocol
box(1.5, 0.22, 13.0, 1.22, "36 runs: 12 conditions × 3 seeds, one locked protocol",
    "validation-based selection, single evaluation on the locked test split", "#f2f2f2", "#555555")

fig.savefig(HERE / "Fig1.png", dpi=600, facecolor="white")
Image.open(HERE / "Fig1.png").convert("RGB").save(HERE / "Fig1.tif", dpi=(600, 600), compression="tiff_lzw")
