"""Fig. 2 of the manuscript "Where to Adapt at a Fixed Budget:
A Parameter-Matched Study of LoRA Target-Module Selection on Two
Classification Tasks".

Caption:
Change in test Macro-F1 relative to the head-only baseline for the twelve LoRA
target-module configurations. Bar length encodes the change; the right-hand
axis gives the corresponding absolute Macro-F1. Individual markers show the
three random seeds (42, 123, 2024). Color encodes the target-module family.
Values above each bar report the absolute mean Macro-F1 and, in gray, the
change from the baseline.

Source: the corresponding figure cell of llm-lora-target-module-effect.ipynb,
made standalone. Only the input path, the output files, the non-interactive
backend and the font pin differ from the notebook; the plotting code is
otherwise unchanged.

Input : seed_level_test_macro_f1.csv (one row per run: experiment_id, seed,
        test_macro_f1), placed next to this script. The run registry written
        by the experiment runner (config/run_registry.csv) can be passed
        instead with --data, since it carries the same three columns.
Output: Fig2.png and Fig2.tif (600 dpi, RGB, LZW) in --out-dir.

Usage : pip install -r requirements_figures.txt
        python make_figure2.py [--data PATH] [--out-dir DIR]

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
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ------------------------------------------------------------
# Options
# ------------------------------------------------------------

# "delta"    : bars show the difference from the Head-only baseline.
#              Zero is a true zero, so bar length is meaningful and the
#              axis needs no truncation.
# "absolute" : bars show mean Macro-F1 from zero. Honest, but the
#              between-condition differences compress into the top
#              eighth of the axis.
MODE = "delta"

# "range" : error bars span min-max over seeds (matches Fig. 3)
# "sd"    : error bars span +/-1 standard deviation
ERROR = "range"

# Overlay the individual seed observations on each bar. With n = 3 the
# three points carry everything the error bar does and additionally
# identify which seed produced which value, so the error bar is dropped
# when this is on.
SHOW_SEEDS = True

# Which of the two scales is the primary reading. The choice colours the
# axis line, ticks, axis title and value labels together, so the reader
# is never told one thing by the typography and another by the axes.
# "absolute" : absolute Macro-F1 in near-black, change from baseline grey
# "delta"    : the reverse, which matches the fact that bar length
#              encodes the change rather than the absolute value
EMPHASIS = "absolute"

PRIMARY_INK = "#1A1A1A"
SECONDARY_INK = "#6E6E6E"

# Marker shapes for the three seeds.
SEED_MARKERS = ["o", "^", "s", "D", "v", "P"]

_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
_parser.add_argument("--data", type=Path,
                     default=Path(__file__).resolve().with_name("seed_level_test_macro_f1.csv"))
_parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
_args = _parser.parse_args()

REGISTRY_PATH = _args.data
FIG_DIR = _args.out_dir
FIG_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = FIG_DIR / "Fig2.png"

# ------------------------------------------------------------
# Conditions — shared with make_figure3.py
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

order = list(condition_names)
BASELINE_ID = "C0"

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
# Data
# ------------------------------------------------------------

df = pd.read_csv(REGISTRY_PATH)

summary = (
    df.groupby("experiment_id")["test_macro_f1"]
    .agg(mean="mean", std="std", low="min", high="max")
    .reindex(order)
    .reset_index()
)

summary["Configuration"] = summary["experiment_id"].map(condition_names)
summary["Family"] = summary["experiment_id"].map(condition_family)

seed_df = df[["experiment_id", "seed", "test_macro_f1"]].copy()
seed_order = sorted(seed_df["seed"].unique())
seed_marker = {
    s: SEED_MARKERS[i % len(SEED_MARKERS)] for i, s in enumerate(seed_order)
}

baseline_mean = summary.loc[
    summary["experiment_id"] == BASELINE_ID, "mean"
].iloc[0]

if MODE == "delta":
    shift = baseline_mean
    value_label = "Change in test Macro-F1 vs. Head-only"
else:
    shift = 0.0
    value_label = "Mean test Macro-F1"

summary["value"] = summary["mean"] - shift
summary["err_low"] = summary["value"] - (
    summary["low"] - shift if ERROR == "range" else summary["value"] - summary["std"]
)
summary["err_high"] = (
    summary["high"] - shift if ERROR == "range" else summary["value"] + summary["std"]
) - summary["value"]

# ------------------------------------------------------------
# Style
# ------------------------------------------------------------

sns.set_theme(style="ticks", context="paper")

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.labelweight": "bold",
        "axes.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "legend.frameon": False,
        "grid.linewidth": 0.4,
        "lines.linewidth": 0.8,
        "savefig.dpi": 600,
        "figure.dpi": 600,
    }
)

fig, ax = plt.subplots(figsize=(7.2, 3.7), layout="constrained")

x = np.arange(len(summary))
colours = [family_palette[f] for f in summary["Family"]]

# ------------------------------------------------------------
# Bars
# ------------------------------------------------------------

ax.bar(
    x,
    summary["value"],
    width=0.66,
    color=colours,
    edgecolor="white",
    linewidth=0.4,
    zorder=3,
)

if SHOW_SEEDS:

    # Seed points sit on top of the bar, spread horizontally so that
    # near-identical values stay distinguishable. White fill keeps them
    # legible against the filled bar.
    spread = np.linspace(-0.17, 0.17, len(seed_order))

    for offset, seed in zip(spread, seed_order):

        vals = (
            seed_df[seed_df["seed"] == seed]
            .set_index("experiment_id")
            .reindex(order)["test_macro_f1"]
            - shift
        )

        ax.plot(
            x + offset,
            vals.to_numpy(),
            marker=seed_marker[seed],
            markersize=3.8,
            markerfacecolor="white",
            markeredgecolor="#1A1A1A",
            markeredgewidth=0.6,
            linestyle="none",
            zorder=5,
        )

else:

    ax.errorbar(
        x,
        summary["value"],
        yerr=[summary["err_low"], summary["err_high"]],
        fmt="none",
        ecolor="#333333",
        elinewidth=0.7,
        capsize=2.0,
        capthick=0.7,
        zorder=4,
    )

# Zero line: in delta mode this is the baseline itself. Drawn under the
# seed markers so the baseline's own spread stays visible where its bar
# has zero height.
ax.axhline(0.0, color="#4D4D4D", linewidth=0.7, zorder=1)

# ------------------------------------------------------------
# Value labels, placed clear of the error bar
# ------------------------------------------------------------

# In delta mode the bar length is the change, but the absolute
# Macro-F1 must stay readable, so both are printed: the absolute mean
# on top, the change beneath it in grey.
for xi, row in zip(x, summary.itertuples()):

    if row.value >= 0:
        y = row.value + row.err_high
        va, dy_near, dy_far = "bottom", 3, 11.5
    else:
        y = row.value - row.err_low
        va, dy_near, dy_far = "top", -3, -11.5

    if MODE == "delta":
        if EMPHASIS == "delta":
            primary, secondary = f"{row.value:+.3f}", f"{row.mean:.3f}"
        else:
            primary, secondary = f"{row.mean:.3f}", f"{row.value:+.3f}"
    else:
        primary, secondary = f"{row.mean:.3f}", None

    ax.annotate(
        primary,
        xy=(xi, y),
        xytext=(0, dy_far if secondary else dy_near),
        textcoords="offset points",
        ha="center",
        va=va,
        fontsize=7.5,
        color=PRIMARY_INK,
        zorder=6,
    )

    if secondary:
        ax.annotate(
            secondary,
            xy=(xi, y),
            xytext=(0, dy_near),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=6.5,
            color=SECONDARY_INK,
            zorder=6,
        )

# ------------------------------------------------------------
# Axes
# ------------------------------------------------------------

ax.set_xticks(x)
ax.set_xticklabels(summary["Configuration"], rotation=30, ha="right")
ax.set_xlim(-0.7, len(summary) - 0.3)

ax.set_xlabel("LoRA target-module configuration", labelpad=4)
ax.set_ylabel(value_label, labelpad=4)

top = (summary["value"] + summary["err_high"]).max()
bottom = min((summary["value"] - summary["err_low"]).min(), 0.0)
span = top - bottom

head = 0.26 * span if MODE == "delta" else 0.16 * span
ax.set_ylim(bottom - 0.14 * span, top + head)

ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5]))
ax.yaxis.set_major_formatter(
    mpl.ticker.FormatStrFormatter("%+.02f" if MODE == "delta" else "%.02f")
)

ax.grid(axis="y", color="#CFCFCF", alpha=0.7)
ax.grid(axis="x", visible=False)

sns.despine(ax=ax, top=True, right=(MODE != "delta"))


def _ink_axis(axis_obj, side, colour):
    """Tint an axis line and its tick labels.

    The axis title stays near-black on both sides: it names the
    quantity rather than ranking it, and a greyed title reads as a
    disabled control instead of a secondary scale.
    """
    axis_obj.tick_params(axis="y", colors=colour)
    if side in axis_obj.spines:
        axis_obj.spines[side].set_color(colour)
    axis_obj.set_ylabel(axis_obj.get_ylabel(), color=PRIMARY_INK)


delta_ink = PRIMARY_INK if EMPHASIS == "delta" else SECONDARY_INK
absolute_ink = PRIMARY_INK if EMPHASIS == "absolute" else SECONDARY_INK

if MODE == "delta":
    _ink_axis(ax, "left", delta_ink)

# A second axis carrying the absolute Macro-F1 scale. It is a
# relabelling of the same axis, not a second plot, so the two scales
# can never disagree.
if MODE == "delta":
    ax_abs = ax.secondary_yaxis(
        "right",
        functions=(lambda v: v + baseline_mean, lambda v: v - baseline_mean),
    )
    ax_abs.set_ylabel("Mean test Macro-F1", labelpad=5)
    ax_abs.yaxis.set_major_locator(
        mpl.ticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5])
    )
    ax_abs.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.02f"))
    ax_abs.tick_params(width=0.6, size=2.4, labelsize=8, colors=absolute_ink)
    ax_abs.spines["right"].set_linewidth(0.6)
    ax_abs.spines["right"].set_color(absolute_ink)
    ax_abs.set_ylabel("Mean test Macro-F1", labelpad=5, color=PRIMARY_INK)

# ------------------------------------------------------------
# Legend
# ------------------------------------------------------------

family_handles = [
    Patch(facecolor=family_palette[f], edgecolor="none", label=f)
    for f in family_order
]

seed_handles = [
    Line2D(
        [],
        [],
        marker=seed_marker[s],
        markersize=3.8,
        markerfacecolor="white",
        markeredgecolor="#1A1A1A",
        markeredgewidth=0.6,
        linestyle="none",
        label=f"Seed {int(s)}",
    )
    for s in seed_order
] if SHOW_SEEDS else []

# Matplotlib fills legend columns top-to-bottom, so the two groups are
# interleaved to keep families on the first row and seeds on the second.
blank = Line2D([], [], linestyle="none", marker="none", label="")
n_col = max(len(family_handles), len(seed_handles))

handles = []
for i in range(n_col):
    handles.append(family_handles[i] if i < len(family_handles) else blank)
    if seed_handles:
        handles.append(seed_handles[i] if i < len(seed_handles) else blank)

fig.legend(
    handles=handles,
    loc="outside upper center",
    ncol=n_col,
    frameon=False,
    fontsize=7.5,
    handlelength=1.0,
    handleheight=1.0,
    handletextpad=0.5,
    columnspacing=1.4,
    borderaxespad=0.2,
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
    FIG_DIR / "Fig2.tif", dpi=(600, 600), compression="tiff_lzw"
)
plt.close(fig)

print(f"Saved: {OUTPUT_PATH} and {FIG_DIR / 'Fig2.tif'}  (mode={MODE}, error={ERROR})")