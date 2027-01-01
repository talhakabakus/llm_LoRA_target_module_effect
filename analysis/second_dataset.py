"""Replication on 20 Newsgroups (6 configurations x 3 seeds), recomputed from the stored predictions.

Writes newsgroups_runs.csv (Table 12) and newsgroups_contrasts.csv (Table 13 and all 15 pairs)
to results/tables.
"""
import itertools
import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

from common import BOOTSTRAP_SEED, N_BOOT, NAMES, RESULTS, SEEDS, TABLES, holm, macro_f1

NG = RESULTS / "newsgroups"
CONDS, K = ["C0", "C1", "C2", "C3", "C4", "C9"], 20
KEY = [("C3", "C2"), ("C4", "C1"), ("C3", "C9")]   # fixed before the runs
y = np.load(NG / "predictions" / "test_labels.npy").astype(int)
P, rows = {}, []
for c in CONDS:
    for s in SEEDS:
        run = f"{c}_seed{s}_20ng"
        m = json.loads((NG / "runs" / run / "metrics.json").read_text(encoding="utf-8"))
        P[c, s] = np.load(NG / "predictions" / f"{run}_test_predictions.npy").astype(int)
        f1 = f1_score(y, P[c, s], average="macro")
        assert abs(f1 - m["test_macro_f1"]) < 1e-9, run
        rows.append(dict(id=c, condition=NAMES[c], seed=s, test_macro_f1=f1,
                         validation_macro_f1=m["validation_macro_f1"], best_epoch=m["best_epoch"],
                         trainable_parameters=m["trainable_parameters"],
                         training_minutes=m["training_time_sec"] / 60,
                         peak_gpu_memory_gb=m["peak_gpu_memory_allocated_gb"]))
runs = pd.DataFrame(rows)
runs.to_csv(TABLES / "newsgroups_runs.csv", index=False)
F = runs.pivot(index="id", columns="seed", values="test_macro_f1")[SEEDS]

rng, n = np.random.default_rng(BOOTSTRAP_SEED), len(y)
boot = {c: np.zeros(N_BOOT) for c in CONDS}
for i in range(N_BOOT):
    w = np.bincount(rng.integers(0, n, n), minlength=n)
    for (c, s), p in P.items():
        boot[c][i] += macro_f1(np.bincount(y * K + p, weights=w, minlength=K * K).reshape(K, K)) / len(SEEDS)

rest = [x for x in itertools.combinations(CONDS, 2) if x not in KEY and x[::-1] not in KEY]
rows = []
for a, b in KEY + rest:
    d, e = boot[a] - boot[b], (F.loc[a] - F.loc[b]).to_numpy()
    low, high = np.quantile(d, [0.025, 0.975])
    half = stats.t.ppf(0.975, 2) * e.std(ddof=1) / np.sqrt(3)
    rows.append(dict(a=a, b=b, contrast=f"{NAMES[a]} - {NAMES[b]}", diff_pp=100 * e.mean(),
                     ci95_low_pp=100 * low, ci95_high_pp=100 * high,
                     p_boot=max(2 * min((d > 0).mean(), (d < 0).mean()), 1 / N_BOOT),
                     **{f"seed_{s}_pp": 100 * x for s, x in zip(SEEDS, e)},
                     seed_t95_low_pp=100 * (e.mean() - half), seed_t95_high_pp=100 * (e.mean() + half)))
table = pd.DataFrame(rows)
table.insert(7, "p_holm", holm(table["p_boot"]))
table.to_csv(TABLES / "newsgroups_contrasts.csv", index=False)
print(F.assign(mean=F.mean(axis=1), sd=F.std(axis=1)).round(4).to_string())
print(table.head(3).round(4).to_string(index=False))
