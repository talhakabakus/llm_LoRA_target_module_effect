"""Fig. 3 of the manuscript "Where to Adapt at a Fixed Budget:
A Parameter-Matched Study of LoRA Target-Module Selection on Two
Classification Tasks".

Caption:
Parameter-efficiency landscape. The horizontal axis gives trainable parameters
on a logarithmic scale, the vertical axis mean test Macro-F1 across three
seeds, with vertical bars spanning the observed seed range. Color encodes the
target-module family. Circled markers are Pareto-optimal and the dashed step
function traces the best Macro-F1 attainable at each parameter budget. Mean
Macro-F1 and trainable-parameter counts for each configuration are listed in
the panel legend.

Source: the corresponding figure cell of llm-lora-target-module-effect.ipynb,
made standalone. Only the input path, the output files, the non-interactive
backend and the font pin differ from the notebook; the plotting code is
otherwise unchanged.

Input : seed_level_test_macro_f1.csv (one row per run: experiment_id, seed,
        test_macro_f1), placed next to this script. The run registry written
        by the experiment runner (config/run_registry.csv) can be passed
        instead with --data, since it carries the same three columns.
Output: Fig3.png and Fig3.tif (600 dpi, RGB, LZW) in --out-dir.

Usage : pip install -r requirements_figures.txt
        python make_figure3.py [--data PATH] [--out-dir DIR]

Reproducibility: with matplotlib 3.10.0 (requirements_figures.txt) the output
is pixel-identical to the submitted figure. The font is pinned to DejaVu Sans,
which matplotlib bundles; the notebook listed Helvetica and Arial first, but
neither was installed on Kaggle, so DejaVu Sans is the font the figure was
actually drawn with, and pinning it stops a locally installed Helvetica or
Arial (e.g. on macOS) from changing the result.
"""

import argparse

import matplotlib
matplotlib.use("Agg")

# Pixel-exact reproduction requires the matplotlib version the figure was made
# with (see requirements_figures.txt); other versions give the same content
# with small anti-aliasing differences.
REQUIRED_MPL = "3.10.0"
if matplotlib.__version__ != REQUIRED_MPL:
    print(f"Warning: matplotlib {matplotlib.__version__} found, {REQUIRED_MPL} required "
          "for a pixel-identical figure (pip install -r requirements_figures.txt).")

# Use only the DejaVu fonts bundled with matplotlib, so that a system-wide DejaVu
# installation of another version cannot change the rendered glyphs.
from pathlib import Path as _Path
from matplotlib import font_manager as _fm
_BUNDLED = _Path(matplotlib.get_data_path()) / "fonts" / "ttf"
_fm.fontManager.ttflist = [
    f for f in _fm.fontManager.ttflist
    if not f.name.startswith("DejaVu") or _Path(f.fname).parent == _BUNDLED
]

from PIL import Image
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
_parser.add_argument("--data", type=Path,
                     default=Path(__file__).resolve().with_name("seed_level_test_macro_f1.csv"))
_parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
_args = _parser.parse_args()

REGISTRY_PATH = _args.data
FIG_DIR = _args.out_dir
FIG_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = FIG_DIR / "Fig3.png"

# ------------------------------------------------------------
# Experimental configuration — shared with make_figure2.py
# ------------------------------------------------------------

condition_names = {
    "C0": "Head-only",
    "C1": "Q-only",
    "C2": "K-only",
    "C3": "V-only",
    "C4": "O-only",
    "C5": "Q+V",
    "C6": "Q+K+V",
    "C7": "Q+K+V+O",
    "C10": "V+O",
    "C11": "Q+K",
    "C8": "MLP",
    "C9": "Attention+MLP",
}

condition_family = {
    "C0": "Baseline (head only)",
    "C1": "Single attention module",
    "C2": "Single attention module",
    "C3": "Single attention module",
    "C4": "Single attention module",
    "C5": "Attention combination",
    "C6": "Attention combination",
    "C7": "Attention combination",
    "C10": "Attention combination",
    "C11": "Attention combination",
    "C8": "MLP",
    "C9": "Attention + MLP",
}

trainable_params = {
    "C0": 4_608,
    "C1": 692_736,
    "C2": 406_016,
    "C3": 406_016,
    "C4": 692_736,
    "C5": 1_094_144,
    "C6": 1_495_552,
    "C7": 2_183_680,
    "C10": 1_094_144,
    "C11": 1_094_144,
    "C8": 7_057_920,
    "C9": 9_236_992,
}

condition_order = list(condition_names)

# Conditions to ring for emphasis in addition to the Pareto set.
EXTRA_HIGHLIGHT = {"C9"}

# ------------------------------------------------------------
# Okabe–Ito palette (colour-vision-deficiency safe)
# ------------------------------------------------------------

# Okabe–Ito palette, in the ordering used throughout the paper.
OKABE_ITO = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#E69F00",  # orange
    "#009E73",  # bluish green
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#CC79A7",  # reddish purple
    "#000000",  # black
]

# The baseline is a reference rather than a treatment, so it is held
# out of the sequence and drawn in neutral grey. Set this to False to
# assign it the first palette colour instead.
GREY_BASELINE = True
BASELINE_GREY = "#4D4D4D"

family_order = [
    "Baseline (head only)",
    "Single attention module",
    "Attention combination",
    "MLP",
    "Attention + MLP",
]

_sequenced = [f for f in family_order if not (GREY_BASELINE and f == family_order[0])]

family_palette = {
    f: OKABE_ITO[i % len(OKABE_ITO)] for i, f in enumerate(_sequenced)
}

if GREY_BASELINE:
    family_palette[family_order[0]] = BASELINE_GREY

# ------------------------------------------------------------
# Load and aggregate
# ------------------------------------------------------------

df = pd.read_csv(REGISTRY_PATH)

summary = (
    df.groupby("experiment_id")["test_macro_f1"]
    .agg(mean="mean", std="std", low="min", high="max")
    .reindex(condition_order)
    .reset_index()
)

summary["Configuration"] = summary["experiment_id"].map(condition_names)
summary["Family"] = summary["experiment_id"].map(condition_family)
summary["Params"] = summary["experiment_id"].map(trainable_params)

# ------------------------------------------------------------
# Pareto frontier: maximise Macro-F1, minimise trainable parameters
# ------------------------------------------------------------


def pareto_mask(frame: pd.DataFrame) -> list:
    """Flag rows not dominated by any other row."""
    flags = []

    for i, row_i in frame.iterrows():
        dominated = any(
            (row_j["mean"] >= row_i["mean"])
            and (row_j["Params"] <= row_i["Params"])
            and (
                row_j["mean"] > row_i["mean"]
                or row_j["Params"] < row_i["Params"]
            )
            for j, row_j in frame.iterrows()
            if j != i
        )
        flags.append(not dominated)

    return flags


summary["Pareto"] = pareto_mask(summary)
pareto_df = summary[summary["Pareto"]].sort_values("Params")

# ------------------------------------------------------------
# Style
# ------------------------------------------------------------

sns.set_theme(style="ticks", context="paper")

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.monospace": ["DejaVu Sans Mono"],
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.labelweight": "bold",
        "axes.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.minor.size": 1.4,
        "legend.frameon": False,
        "grid.linewidth": 0.4,
        "lines.linewidth": 0.8,
        "savefig.dpi": 600,
        "figure.dpi": 600,
    }
)

fig, ax = plt.subplots(figsize=(7.2, 3.9), layout="constrained")

# ------------------------------------------------------------
# Pareto step function — a discrete option set has no attainable
# points between two frontier members, so the frontier is a step,
# not a straight interpolation.
# ------------------------------------------------------------

ax.plot(
    pareto_df["Params"],
    pareto_df["mean"],
    drawstyle="steps-post",
    linestyle=(0, (4, 2.5)),
    linewidth=0.9,
    color="#6E6E6E",
    zorder=2,
)

# ------------------------------------------------------------
# Seed range and mean markers
# ------------------------------------------------------------

for _, row in summary.iterrows():

    colour = family_palette[row["Family"]]

    ax.vlines(
        row["Params"],
        row["low"],
        row["high"],
        color=colour,
        linewidth=1.0,
        alpha=0.55,
        zorder=3,
    )

    if row["Pareto"] or row["experiment_id"] in EXTRA_HIGHLIGHT:
        ax.plot(
            row["Params"],
            row["mean"],
            marker="o",
            markersize=9.5,
            markerfacecolor="none",
            markeredgecolor=colour,
            markeredgewidth=0.7,
            linestyle="none",
            zorder=4,
        )

    ax.plot(
        row["Params"],
        row["mean"],
        marker="o",
        markersize=5.0,
        markerfacecolor=colour,
        markeredgecolor="white",
        markeredgewidth=0.6,
        linestyle="none",
        zorder=5,
    )

# ------------------------------------------------------------
# Axes — set before labelling, because label placement is measured
# in display space and depends on the final limits.
# ------------------------------------------------------------

ax.set_xscale("log")

ax.set_xlabel("Trainable parameters (log scale)", labelpad=4)
ax.set_ylabel("Mean test Macro-F1", labelpad=4)

y_low = summary["low"].min()
y_high = summary["high"].max()
y_pad = 0.18 * (y_high - y_low)

ax.set_ylim(y_low - y_pad, y_high + y_pad)
ax.set_xlim(summary["Params"].min() / 3.0, summary["Params"].max() * 3.0)

ax.xaxis.set_major_locator(mpl.ticker.LogLocator(base=10.0))
ax.xaxis.set_major_formatter(mpl.ticker.LogFormatterMathtext(base=10.0))
ax.xaxis.set_minor_locator(
    mpl.ticker.LogLocator(base=10.0, subs=tuple(range(2, 10)), numticks=12)
)
ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())

ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5]))
ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2f"))

ax.grid(which="major", axis="both", color="#CFCFCF", alpha=0.7)
ax.grid(which="minor", axis="x", color="#E4E4E4", alpha=0.6)

sns.despine(ax=ax, top=True, right=True)

# ============================================================
# AUTOMATIC LABEL PLACEMENT
#
# Only the short condition id goes inside the panel; the numbers
# live in the legend. Each label is tried at 16 candidate
# positions (8 compass directions x 2 radii) and scored on
# measured overlap against already-placed labels, every data
# marker, and the axes boundary. The lowest-scoring candidate
# wins, so nothing needs hand-tuned coordinates.
# ============================================================

CANDIDATES = [
    # (dx, dy, ha, va) in typographic points
    (0, 9, "center", "bottom"),
    (0, -9, "center", "top"),
    (9, 0, "left", "center"),
    (-9, 0, "right", "center"),
    (7, 7, "left", "bottom"),
    (-7, 7, "right", "bottom"),
    (7, -7, "left", "top"),
    (-7, -7, "right", "top"),
    (0, 17, "center", "bottom"),
    (0, -17, "center", "top"),
    (18, 0, "left", "center"),
    (-18, 0, "right", "center"),
    (14, 13, "left", "bottom"),
    (-14, 13, "right", "bottom"),
    (14, -13, "left", "top"),
    (-14, -13, "right", "top"),
]

MARKER_HALF = 6.0   # display-space half-size reserved around a marker
LABEL_PAD = 1.5     # extra padding around measured text boxes
LEADER_THRESHOLD = 12.0  # displacement in points beyond which a leader is drawn


def _overlap_area(a: Bbox, b: Bbox) -> float:
    dx = min(a.x1, b.x1) - max(a.x0, b.x0)
    dy = min(a.y1, b.y1) - max(a.y0, b.y0)
    return dx * dy if dx > 0 and dy > 0 else 0.0


def place_labels(ax, xy_points, texts, **text_kwargs):
    """Annotate points with short labels, avoiding measured overlaps."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    # Reserve space around every marker so labels never sit on data.
    marker_boxes = []
    for x, y in xy_points:
        px, py = ax.transData.transform((x, y))
        marker_boxes.append(
            Bbox.from_extents(
                px - MARKER_HALF,
                py - MARKER_HALF,
                px + MARKER_HALF,
                py + MARKER_HALF,
            )
        )

    axes_box = ax.get_window_extent(renderer)
    placed_boxes = []
    annotations = []

    # Longest labels first: they are the hardest to fit.
    draw_order = sorted(
        range(len(texts)),
        key=lambda k: len(texts[k]),
        reverse=True,
    )

    for idx in draw_order:

        point = xy_points[idx]

        ann = ax.annotate(
            texts[idx],
            xy=point,
            xytext=CANDIDATES[0][:2],
            textcoords="offset points",
            **text_kwargs,
        )

        best = None

        for dx, dy, ha, va in CANDIDATES:

            ann.xyann = (dx, dy)
            ann.set_ha(ha)
            ann.set_va(va)

            box = ann.get_window_extent(renderer).expanded(1.0, 1.0)
            box = Bbox.from_extents(
                box.x0 - LABEL_PAD,
                box.y0 - LABEL_PAD,
                box.x1 + LABEL_PAD,
                box.y1 + LABEL_PAD,
            )

            cost = sum(_overlap_area(box, other) for other in placed_boxes)
            cost += sum(
                _overlap_area(box, mbox)
                for k, mbox in enumerate(marker_boxes)
                if k != idx
            )

            # Penalise anything spilling outside the axes.
            spill = box.width * box.height - _overlap_area(box, axes_box)
            cost += 4.0 * max(spill, 0.0)

            # Mild preference for earlier (closer, more conventional) slots.
            cost += 0.35 * (abs(dx) + abs(dy))

            if best is None or cost < best[0]:
                best = (cost, dx, dy, ha, va, box)

            if cost <= 0.35 * (abs(dx) + abs(dy)):
                break  # clean placement; no need to test farther slots

        _, dx, dy, ha, va, box = best

        ann.xyann = (dx, dy)
        ann.set_ha(ha)
        ann.set_va(va)

        # Only far-flung labels get a leader line.
        if (dx**2 + dy**2) ** 0.5 > LEADER_THRESHOLD:
            ann.set_arrowprops(
                dict(
                    arrowstyle="-",
                    color="#8C8C8C",
                    linewidth=0.5,
                    shrinkA=1.0,
                    shrinkB=4.0,
                )
            )

        placed_boxes.append(box)
        annotations.append(ann)

    return annotations


place_labels(
    ax,
    list(zip(summary["Params"], summary["mean"])),
    list(summary["experiment_id"]),
    fontsize=7.5,
    color="#1A1A1A",
    zorder=8,
)

# ============================================================
# LEGEND AS A COMPACT TABLE
#
# The per-condition numbers move out of the data area entirely.
# Monospace keeps the columns aligned.
# ============================================================

legend_handles = []

for _, row in summary.iterrows():

    cid = row["experiment_id"]
    flag = "*" if row["Pareto"] else " "

    # Sub-million counts would round to 0.00M, so switch units.
    params = row["Params"]
    params_str = (
        f"{params / 1_000_000:.2f}M"
        if params >= 1_000_000
        else f"{params / 1_000:.1f}K"
    )

    legend_handles.append(
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=4.2,
            markerfacecolor=family_palette[row["Family"]],
            markeredgecolor="white",
            markeredgewidth=0.5,
            label=(
                f"{cid:<3} {condition_names[cid]:<14}"
                f"{row['mean']:.3f}{flag} {params_str:>7}"
            ),
        )
    )

legend = ax.legend(
    handles=legend_handles,
    loc="upper left",
    bbox_to_anchor=(1.015, 1.0),
    ncol=1,
    handlelength=1.0,
    handletextpad=0.6,
    labelspacing=0.45,
    borderaxespad=0.0,
    prop={"family": "monospace", "size": 6.8},
    title=f"{'Configuration':<19}{'F1':<7}{'Params':>7}",
    title_fontproperties={"family": "monospace", "size": 6.8, "weight": "bold"},
)

legend._legend_box.align = "left"

ax.annotate(
    "* Pareto-optimal",
    xy=(1.015, 0.0),
    xycoords="axes fraction",
    ha="left",
    va="bottom",
    fontsize=6.5,
    color="#6E6E6E",
)

# ------------------------------------------------------------
# Export
# ------------------------------------------------------------

fig.savefig(
    OUTPUT_PATH,
    dpi=600,
    bbox_inches="tight",
    pad_inches=0.02,
    transparent=False,
)

Image.open(OUTPUT_PATH).convert("RGB").save(
    FIG_DIR / "Fig3.tif", dpi=(600, 600), compression="tiff_lzw"
)
plt.close(fig)

print(f"Saved: {OUTPUT_PATH} and {FIG_DIR / 'Fig3.tif'}")
print("Pareto-optimal:", ", ".join(pareto_df["experiment_id"]))