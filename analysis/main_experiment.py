"""Main experiment (TweetEval, 12 configurations x 3 seeds), recomputed from the stored predictions.

Writes to results/tables:
  main_configurations.csv   Table 6 (per-seed Macro-F1, mean, SD, range, bootstrap interval, rank)
  main_contrasts.csv        Table 7 and all 66 pairwise contrasts (paired bootstrap, Holm, seed-level t)
  main_secondary.csv        Table 9 (accuracy, weighted F1, macro recall, per-class F1)
  main_friedman.json        Friedman test with Kendall's W and the Iman-Davenport statistic
  main_registry_check.csv   logged versus recomputed Macro-F1
"""
import itertools
import json

import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.metrics import accuracy_score, f1_score, recall_score

from common import BOOTSTRAP_SEED, N_BOOT, NAMES, RESULTS, SEEDS, TABLES, holm, macro_f1

MAIN = RESULTS / "main"
CONDS = list(NAMES)
y = np.load(MAIN / "predictions" / "test_labels.npy").astype(int)
n = len(y)
P = {(c, s): np.load(MAIN / "predictions" / f"{c}_seed{s}_test_predictions.npy").astype(int)
     for c in CONDS for s in SEEDS}
F = pd.DataFrame({s: {c: f1_score(y, P[c, s], average="macro") for c in CONDS} for s in SEEDS})
mean = F.mean(axis=1)

# Logged versus recomputed values
registry = pd.read_csv(MAIN / "run_registry.csv").set_index("run_id")
check = pd.DataFrame([dict(run=f"{c}_seed{s}", recomputed=F.loc[c, s],
                           logged=registry.loc[f"{c}_seed{s}", "test_macro_f1"]) for c, s in P])
check["abs_delta"] = (check["recomputed"] - check["logged"]).abs()
check.to_csv(TABLES / "main_registry_check.csv", index=False)

# Paired bootstrap: the same resampled test indices are applied to every run
rng = np.random.default_rng(BOOTSTRAP_SEED)
boot = {k: np.empty(N_BOOT) for k in P}
cells = {k: sparse.csr_matrix((np.ones(n), (np.arange(n), y * 3 + p)), shape=(n, 9)) for k, p in P.items()}
for start in range(0, N_BOOT, 500):
    b = min(500, N_BOOT - start)
    index = rng.integers(0, n, size=(b, n))
    weights = np.zeros((b, n), dtype=np.float32)
    np.add.at(weights, (np.repeat(np.arange(b), n), index.ravel()), 1)
    weights = sparse.csr_matrix(weights)
    for k in P:
        boot[k][start:start + b] = macro_f1((weights @ cells[k]).toarray().reshape(b, 3, 3))
cond_boot = {c: np.mean([boot[c, s] for s in SEEDS], axis=0) for c in CONDS}

# Table 6
table6 = F.rename(columns=lambda s: f"seed_{s}")
table6.insert(0, "condition", pd.Series(NAMES))
table6["mean"], table6["sd"] = mean, F.std(axis=1)
table6["range"] = F.max(axis=1) - F.min(axis=1)
table6["ci95_low"] = [np.quantile(cond_boot[c], 0.025) for c in CONDS]
table6["ci95_high"] = [np.quantile(cond_boot[c], 0.975) for c in CONDS]
table6["mean_rank"] = F.rank(ascending=False).mean(axis=1)
table6["delta_vs_head_pp"] = 100 * (mean - mean["C0"])
table6.sort_values("mean", ascending=False).to_csv(TABLES / "main_configurations.csv", index_label="id")

# All pairwise contrasts, including Table 7
rows = []
KEY = [("C3", "C2"), ("C4", "C1"), ("C10", "C11"), ("C3", "C9")]   # Table 7
pairs = KEY + [x for x in itertools.combinations(CONDS, 2) if x not in KEY and x[::-1] not in KEY]
n_pairs = len(pairs)
for a, b in pairs:
    d = cond_boot[a] - cond_boot[b]
    e = (F.loc[a] - F.loc[b]).to_numpy()
    half = stats.t.ppf(0.975, 2) * e.std(ddof=1) / np.sqrt(3)
    low, high = np.quantile(d, [0.025, 0.975])
    sim_low, sim_high = np.quantile(d, [0.025 / n_pairs, 1 - 0.025 / n_pairs])
    rows.append(dict(a=a, b=b, contrast=f"{NAMES[a]} - {NAMES[b]}", diff_pp=100 * e.mean(),
                     ci95_low_pp=100 * low, ci95_high_pp=100 * high,
                     simultaneous_low_pp=100 * sim_low, simultaneous_high_pp=100 * sim_high,
                     p_boot=max(2 * min((d > 0).mean(), (d < 0).mean()), 1 / N_BOOT),
                     **{f"seed_{s}_pp": 100 * x for s, x in zip(SEEDS, e)},
                     seed_t95_low_pp=100 * (e.mean() - half), seed_t95_high_pp=100 * (e.mean() + half)))
contrasts = pd.DataFrame(rows)
contrasts.insert(9, "p_holm", holm(contrasts["p_boot"]))
contrasts.to_csv(TABLES / "main_contrasts.csv", index=False)

# Table 9
rows = []
for c in CONDS:
    acc = [accuracy_score(y, P[c, s]) for s in SEEDS]
    wf1 = [f1_score(y, P[c, s], average="weighted") for s in SEEDS]
    per_class = np.mean([f1_score(y, P[c, s], average=None) for s in SEEDS], axis=0)
    rows.append(dict(id=c, condition=NAMES[c], accuracy=np.mean(acc), accuracy_sd=np.std(acc, ddof=1),
                     weighted_f1=np.mean(wf1), weighted_f1_sd=np.std(wf1, ddof=1),
                     macro_recall=np.mean([recall_score(y, P[c, s], average="macro") for s in SEEDS]),
                     f1_negative=per_class[0], f1_neutral=per_class[1], f1_positive=per_class[2]))
pd.DataFrame(rows).to_csv(TABLES / "main_secondary.csv", index=False)


# Friedman test over configurations, with seeds as blocks
def friedman(frame):
    k, blocks = frame.shape
    chi2, p = stats.friedmanchisquare(*[frame.loc[c] for c in frame.index])
    f = (blocks - 1) * chi2 / (blocks * (k - 1) - chi2)
    return dict(k=k, chi2=chi2, p=p, kendall_w=chi2 / (blocks * (k - 1)), iman_davenport_f=f,
                p_f=stats.f.sf(f, k - 1, (k - 1) * (blocks - 1)))


result = {"all_configurations": friedman(F), "without_head_only": friedman(F.drop(index="C0"))}
(TABLES / "main_friedman.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

print(contrasts.head(len(KEY))[["contrast", "diff_pp", "ci95_low_pp", "ci95_high_pp", "p_holm"]].round(4).to_string(index=False))
print("largest |logged - recomputed|:", check["abs_delta"].max())
