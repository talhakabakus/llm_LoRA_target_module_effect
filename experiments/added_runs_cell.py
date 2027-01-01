# ============================================================
# ADDED RUNS — C1_seed42 re-run + V+O (C10) and Q+K (C11)
# ============================================================
# What this cell does:
#   1. Checks that the earlier session state is present (tokenized data,
#      registry, original runner script).
#   2. Writes a patched copy of the original runner. The locked training
#      protocol is unchanged; the patch only
#        - adds C10 (v_proj + o_proj) and C11 (q_proj + k_proj), both
#          exactly 1,094,144 trainable parameters, like C5 (q_proj + v_proj),
#        - saves test predictions and labels for every new run,
#        - records peak GPU memory,
#        - logs per-projection gradient norms and the fraction of exactly-zero
#          gradient entries every 500 optimizer steps (FP16 underflow check).
#   3. Backs up the registry, archives the historical C1_seed42 predictions,
#      sets C1_seed42 back to pending and adds the six new runs.
# The runner itself is started in the NEXT cell, so this cell can be re-run
# safely; it changes nothing that is already in place.
# ============================================================

import json
import re
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path("/kaggle/working")
PROJECT_ROOT = ROOT / "lora_target_module_study"
DATA_DIR = PROJECT_ROOT / "data" / "tokenized"
REGISTRY_PATH = PROJECT_ROOT / "config" / "run_registry.csv"
PRED_DIR = PROJECT_ROOT / "results" / "predictions"
ORIGINAL_RUNNER = ROOT / "lora_target_module_study_runner.py"
ADDED_RUNNER = ROOT / "lora_target_module_study_runner_added.py"

# ------------------------------------------------------------
# 1. Preflight
# ------------------------------------------------------------
missing = [
    str(p) for p in [
        DATA_DIR / "train", DATA_DIR / "validation", DATA_DIR / "test",
        REGISTRY_PATH, ORIGINAL_RUNNER,
    ]
    if not p.exists()
]
if missing:
    raise SystemExit(
        "Missing from this session:\n  " + "\n  ".join(missing) +
        "\n\nIf the runner script is missing, run the cell "
        "'TÜMLEŞİK KODU KAGGLE'A YAZMA' (%%writefile) first. If the tokenized "
        "data is missing, re-run Cell 11 (Dataset Pipeline & Tokenization) "
        "and the cells it depends on."
    )

try:
    import torchao  # noqa: F401
    raise SystemExit(
        "torchao is installed and breaks PEFT here. Run `!pip uninstall -y torchao`, "
        "restart the kernel, then run this cell again."
    )
except ImportError:
    pass

# ------------------------------------------------------------
# 2. Patched runner
# ------------------------------------------------------------
src = ORIGINAL_RUNNER.read_text(encoding="utf-8")
if src.startswith("%%writefile"):
    src = src.split("\n", 1)[1]


def patch(text, anchor, new, where="after"):
    count = text.count(anchor)
    if count != 1:
        raise RuntimeError(f"Patch anchor found {count} times, expected 1:\n{anchor}")
    return text.replace(anchor, anchor + new if where == "after" else new + anchor)


# 2a. New conditions
src = patch(src, 'EXPECTED_PARAMS = {\n', '''    "C10": {
        "trainable": 1_094_144,
        "total": 1_544_813_056,
    },
    "C11": {
        "trainable": 1_094_144,
        "total": 1_544_813_056,
    },
''')
src = patch(src, 'CONDITIONS = {\n', '''    "C10": {
        "name": "vo",
        "target_modules": ["v_proj", "o_proj"],
    },
    "C11": {
        "name": "qk",
        "target_modules": ["q_proj", "k_proj"],
    },
''')

# 2b. Peak GPU memory
src = patch(src, "        training_start = time.time()\n",
            "        torch.cuda.reset_peak_memory_stats(DEVICE)\n", where="before")
src = patch(src, '            "training_time_sec": training_time,\n',
            '            "peak_gpu_memory_allocated_gb": torch.cuda.max_memory_allocated(DEVICE) / 1024**3,\n'
            '            "peak_gpu_memory_reserved_gb": torch.cuda.max_memory_reserved(DEVICE) / 1024**3,\n')

# 2c. Gradient diagnostics (raw gradients, before clipping)
src = patch(src, "        history = []\n", "        grad_diag = []\n")
src = patch(src, "                    torch.nn.utils.clip_grad_norm_(\n", '''                    if batch_idx % (GRAD_ACCUM_STEPS * 500) == 0:
                        _stats = {}
                        for _n, _p in model.named_parameters():
                            if not _p.requires_grad or _p.grad is None:
                                continue
                            _m = re.search(r"\\.(\\w+_proj)\\.(lora_[AB])\\.", _n)
                            _key = f"{_m.group(1)}.{_m.group(2)}" if _m else "score"
                            _g = _p.grad.detach().float()
                            _s = _stats.setdefault(_key, [0.0, 0, 0])
                            _s[0] += float((_g ** 2).sum())
                            _s[1] += int((_g == 0).sum())
                            _s[2] += _g.numel()
                        grad_diag.append({
                            "epoch": epoch,
                            "micro_batch": batch_idx,
                            "modules": {
                                k: {"grad_norm": v[0] ** 0.5, "zero_fraction": v[1] / v[2]}
                                for k, v in _stats.items()
                            },
                        })
''', where="before")
if "\nimport re\n" not in src:
    src = src.replace("\nimport json\n", "\nimport json\nimport re\n", 1)

# 2d. Save predictions, labels and gradient diagnostics
src = patch(src, "        cm_df.to_csv(\n            confusion_path\n        )\n", '''        PRED_DIR = PROJECT_ROOT / "results" / "predictions"
        PRED_DIR.mkdir(parents=True, exist_ok=True)
        _y_pred = np.asarray(test["y_pred"])
        _y_true = np.asarray(test["y_true"])
        np.save(run_dir / "test_predictions.npy", _y_pred)
        np.save(run_dir / "test_labels.npy", _y_true)
        np.save(PRED_DIR / f"{run_id}_test_predictions.npy", _y_pred)
        np.save(PRED_DIR / f"{run_id}_test_labels.npy", _y_true)
''')
src = patch(src,
            '        registry = load_registry()\n\n        update_registry(\n            registry,\n'
            '            run_id,\n            status="completed",\n',
            '        with open(run_dir / "grad_diagnostics.json", "w", encoding="utf-8") as f:\n'
            '            json.dump(grad_diag, f, indent=2)\n',
            where="before")

src = ("# PATCHED COPY of lora_target_module_study_runner.py (written by this cell).\n"
       "# Adds C10/C11, saves test predictions, peak GPU memory and gradient diagnostics.\n"
       "# C1_seed42 is re-run under the correct scheduler; the historical run is archived.\n") + src
compile(src, str(ADDED_RUNNER), "exec")
ADDED_RUNNER.write_text(src, encoding="utf-8")
print(f"Patched runner written: {ADDED_RUNNER}")

# ------------------------------------------------------------
# 3. Registry
# ------------------------------------------------------------
reg = pd.read_csv(REGISTRY_PATH, dtype=str, keep_default_na=False)
if (reg["status"] == "running").any():
    raise SystemExit("Registry has a 'running' row; an earlier run was interrupted. "
                     "Set it to 'pending' before continuing.")

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
backup_dir = PROJECT_ROOT / "config" / "_registry_backups"
backup_dir.mkdir(parents=True, exist_ok=True)

new_rows = {
    "C10": ("vo", ["v_proj", "o_proj"]),
    "C11": ("qk", ["q_proj", "k_proj"]),
}
seeds = [42, 123, 2024]
metric_cols = [c for c in reg.columns if c not in
               ("run_id", "experiment_id", "condition", "seed", "target_modules", "status")]

changed = False
template = reg[reg["run_id"] == "C5_seed42"].iloc[0]
for exp_id, (name, modules) in new_rows.items():
    for seed in seeds:
        run_id = f"{exp_id}_seed{seed}"
        if (reg["run_id"] == run_id).any():
            continue
        row = template.copy()
        row["run_id"], row["experiment_id"], row["condition"] = run_id, exp_id, name
        row["seed"], row["target_modules"], row["status"] = str(seed), json.dumps(modules), "pending"
        row[metric_cols] = ""
        reg = pd.concat([reg, row.to_frame().T], ignore_index=True)
        changed = True

# C1_seed42: keep the historical run, then mark it for re-running once.
hist_marker = PRED_DIR / "_historical" / "C1_seed42_historical_scheduler.json"
c1 = reg["run_id"] == "C1_seed42"
if not hist_marker.exists():
    (PRED_DIR / "_historical").mkdir(parents=True, exist_ok=True)
    for suffix in ("test_predictions.npy", "test_labels.npy"):
        p = PRED_DIR / f"C1_seed42_{suffix}"
        if p.exists():
            shutil.copy2(p, PRED_DIR / "_historical" / f"C1_seed42_historical_{suffix}")
    hist_marker.write_text(json.dumps(reg[c1].iloc[0].to_dict(), indent=2), encoding="utf-8")
    reg.loc[c1, "status"] = "pending"
    changed = True

if changed:
    shutil.copy2(REGISTRY_PATH, backup_dir / f"run_registry_before_added_{stamp}.csv")
    reg.to_csv(REGISTRY_PATH, index=False)
    print(f"Registry updated (backup: run_registry_before_added_{stamp}.csv)")
else:
    print("Registry already prepared; nothing changed.")

todo = reg[reg["status"].isin(["pending", "failed"])]
print("\nRuns queued for the next cell:")
print(todo[["run_id", "condition", "target_modules", "status"]].to_string(index=False))
print("\nEstimated time: about 40 min per run on a T4.")
