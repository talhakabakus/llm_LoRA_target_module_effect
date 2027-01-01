"""Shared helpers: locating the results folder and computing Macro-F1 from confusion counts."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2024]
BOOTSTRAP_SEED = 20261230
N_BOOT = 10_000
NAMES = {"C0": "Head-only", "C1": "Q-only", "C2": "K-only", "C3": "V-only", "C4": "O-only", "C5": "Q+V",
         "C6": "Q+K+V", "C7": "Q+K+V+O", "C8": "MLP", "C9": "Attention+MLP", "C10": "V+O", "C11": "Q+K"}


def macro_f1(cm):
    """Macro-F1 from confusion counts with axes (..., true, predicted)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    denominator = cm.sum(-2) + cm.sum(-1)
    return np.where(denominator > 0, 2 * tp / np.maximum(denominator, 1e-12), 0.0).mean(-1)


def holm(p_values):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    adjusted, running = np.empty(len(p)), 0.0
    for rank, index in enumerate(np.argsort(p, kind="stable")):
        running = max(running, min(1.0, (len(p) - rank) * p[index]))
        adjusted[index] = running
    return adjusted
