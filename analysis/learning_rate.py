"""Learning-rate sensitivity check (TweetEval, seed 42), recomputed from the stored predictions.

Writes lr_runs.csv (Table 10) and lr_contrasts.csv (Table 11) to results/tables.
MLP at 4e-4 is absent: that run was aborted by the finite-loss check
(results/lr_sensitivity/runs/C8_seed42_lr4e-04/error.txt).
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import BOOTSTRAP_SEED, N_BOOT, NAMES, RESULTS, TABLES, holm, macro_f1

MAIN, LR = RESULTS / "main", RESULTS / "lr_sensitivity"
CONDS = ["C0", "C1", "C2", "C3", "C4", "C5", "C8", "C9", "C10", "C11"]
PAIRS = [("C3", "C2"), ("C4", "C1"), ("C10", "C11"), ("C3", "C9"), ("C3", "C5")]
y = np.load(MAIN / "predictions" / "test_labels.npy").astype(int)
assert (np.load(LR / "predictions" / "test_labels.npy").astype(int) == y).all()
registry = pd.read_csv(MAIN / "run_registry.csv").set_index("run_id")

P, V, E = {}, {}, {}
for c in CONDS:   # the 2e-4 column repeats the main experiment
    P[c, 2e-4] = np.load(MAIN / "predictions" / f"{c}_seed42_test_predictions.npy").astype(int)
    V[c, 2e-4] = registry.loc[f"{c}_seed42", "validation_macro_f1"]
    E[c, 2e-4] = int(registry.loc[f"{c}_seed42", "best_epoch"])
for path in sorted((LR / "runs").glob("*/metrics.json")):
    m = json.loads(path.read_text(encoding="utf-8"))
    key = (m["experiment_id"], m["learning_rate"])
    P[key] = np.load(LR / "predictions" / f"{m['run_id']}_test_predictions.npy").astype(int)
    V[key], E[key] = m["validation_macro_f1"], m["best_epoch"]
F = {k: f1_score(y, p, average="macro") for k, p in P.items()}
order = sorted(P, key=lambda k: (int(k[0][1:]), k[1]))
pd.DataFrame([dict(id=c, condition=NAMES[c], learning_rate=lr, validation_macro_f1=V[c, lr],
                   test_macro_f1=F[c, lr], best_epoch=E[c, lr]) for c, lr in order]
             ).to_csv(TABLES / "lr_runs.csv", index=False)

rng, n = np.random.default_rng(BOOTSTRAP_SEED), len(y)
boot = {k: np.empty(N_BOOT) for k in P}
for i in range(N_BOOT):
    w = np.bincount(rng.integers(0, n, n), minlength=n)
    for k, p in P.items():
        boot[k][i] = macro_f1(np.bincount(y * 3 + p, weights=w, minlength=9).reshape(3, 3))

best = {c: max((k for k in P if k[0] == c), key=V.get) for c in CONDS}
comparisons = [(f"{lr:g}", (a, lr), (b, lr)) for lr in (1e-4, 2e-4, 4e-4) for a, b in PAIRS]
comparisons += [("validation-selected", best[a], best[b]) for a, b in PAIRS]
rows = []
for kind, a, b in comparisons:
    d = boot[a] - boot[b]
    low, high = np.quantile(d, [0.025, 0.975])
    rows.append(dict(learning_rate=kind, a=f"{a[0]}@{a[1]:g}", b=f"{b[0]}@{b[1]:g}",
                     contrast=f"{NAMES[a[0]]} - {NAMES[b[0]]}", diff_pp=100 * (F[a] - F[b]),
                     ci95_low_pp=100 * low, ci95_high_pp=100 * high,
                     p_boot=max(2 * min((d > 0).mean(), (d < 0).mean()), 1 / N_BOOT)))
table = pd.DataFrame(rows)
same_rate = table["learning_rate"] != "validation-selected"
table.loc[same_rate, "p_holm_same_rate"] = holm(table.loc[same_rate, "p_boot"])
table.to_csv(TABLES / "lr_contrasts.csv", index=False)
print(table.drop(columns=["a", "b"]).round(4).to_string(index=False))
