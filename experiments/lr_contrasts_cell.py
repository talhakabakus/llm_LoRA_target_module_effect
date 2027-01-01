# ============================================================
# LEARNING-RATE CHECK OF THE MATCHED CONTRASTS (both T4 GPUs)
# ============================================================
# Do V-K, O-Q and V+O - Q+K hold at learning rates other than 2e-4?
#   - C1 (Q), C2 (K), C4 (O), C10 (V+O), C11 (Q+K): lr 1e-4 and 4e-4
#   - seed 42, everything else identical to the locked protocol
# C3 (V-only) already has both learning rates; the 2e-4 runs exist too.
# 10 runs, 5 per GPU: about 3.5-4 hours in total.
# The cell can be re-run after an interruption: completed runs are skipped.
# ============================================================

import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path("/kaggle/working")
PROJECT_ROOT = ROOT / "lora_target_module_study"
DATA_DIR = PROJECT_ROOT / "data" / "tokenized"
MAIN_REGISTRY = PROJECT_ROOT / "config" / "run_registry.csv"
ORIGINAL_RUNNER = ROOT / "lora_target_module_study_runner.py"
LR_RUNNER = ROOT / "lora_lr_contrasts_runner.py"
LR_DIR = PROJECT_ROOT / "results" / "lr_sensitivity"
LOG_DIR = LR_DIR / "logs"

# ------------------------------------------------------------
# 1. Preflight
# ------------------------------------------------------------
missing = [str(p) for p in [DATA_DIR / "train", DATA_DIR / "validation", DATA_DIR / "test",
                            MAIN_REGISTRY, ORIGINAL_RUNNER] if not p.exists()]
if missing:
    raise SystemExit(
        "Missing from this session:\n  " + "\n  ".join(missing) +
        "\n\nIf the runner script is missing, run the cell 'TÜMLEŞİK KODU KAGGLE'A YAZMA' "
        "(%%writefile) first. If the tokenized data is missing, re-run Cell 11 "
        "(Dataset Pipeline & Tokenization) and the cells it depends on."
    )
try:
    import torchao  # noqa: F401
    raise SystemExit("torchao is installed and breaks PEFT here. Run `!pip uninstall -y torchao`, "
                     "restart the kernel, then run this cell again.")
except ImportError:
    pass
import torch
if torch.cuda.device_count() < 2:
    raise SystemExit(f"{torch.cuda.device_count()} GPU(s) visible. Select the 'GPU T4 x2' accelerator.")

# ------------------------------------------------------------
# 2. Runner copy with a per-run learning rate
# ------------------------------------------------------------
src = ORIGINAL_RUNNER.read_text(encoding="utf-8")
if src.startswith("%%writefile"):
    src = src.split("\n", 1)[1]


def patch(text, anchor, new, where="after"):
    count = text.count(anchor)
    if count != 1:
        raise RuntimeError(f"Patch anchor found {count} times, expected 1:\n{anchor}")
    return text.replace(anchor, anchor + new if where == "after" else new + anchor)


src = patch(src, 'EXPECTED_PARAMS = {\n', '''    "C10": {"trainable": 1_094_144, "total": 1_544_813_056},
    "C11": {"trainable": 1_094_144, "total": 1_544_813_056},
''')
src = patch(src, 'CONDITIONS = {\n', '''    "C10": {"name": "vo", "target_modules": ["v_proj", "o_proj"]},
    "C11": {"name": "qk", "target_modules": ["q_proj", "k_proj"]},
''')
src = patch(src, 'REGISTRY_PATH = PROJECT_ROOT / "config" / "run_registry.csv"\n',
            'REGISTRY_PATH = Path(os.environ["LR_REGISTRY"])\n')
src = src.replace('REGISTRY_PATH = PROJECT_ROOT / "config" / "run_registry.csv"\n', "", 1)
src = patch(src, 'RESULTS_DIR = PROJECT_ROOT / "results" / "runs"\n',
            'RESULTS_DIR = PROJECT_ROOT / "results" / "lr_sensitivity" / "runs"\n')
src = src.replace('RESULTS_DIR = PROJECT_ROOT / "results" / "runs"\n', "", 1)
src = patch(src, "def run_one(run_row, tokenizer, datasets):\n",
            '    global LEARNING_RATE\n    LEARNING_RATE = float(run_row["learning_rate"])\n')
src = patch(src, "        training_start = time.time()\n",
            "        torch.cuda.reset_peak_memory_stats(DEVICE)\n", where="before")
src = patch(src, '            "training_time_sec": training_time,\n',
            '            "peak_gpu_memory_allocated_gb": torch.cuda.max_memory_allocated(DEVICE) / 1024**3,\n')
src = patch(src, "        cm_df.to_csv(\n            confusion_path\n        )\n", '''        PRED_DIR = PROJECT_ROOT / "results" / "lr_sensitivity" / "predictions"
        PRED_DIR.mkdir(parents=True, exist_ok=True)
        np.save(PRED_DIR / f"{run_id}_test_predictions.npy", np.asarray(test["y_pred"]))
        np.save(PRED_DIR / f"{run_id}_test_labels.npy", np.asarray(test["y_true"]))
''')
if "\nimport os\n" not in src:
    src = src.replace("\nimport json\n", "\nimport json\nimport os\n", 1)
src = ("# LEARNING-RATE SENSITIVITY COPY of lora_target_module_study_runner.py.\n"
       "# Learning rate is read per run from the registry; outputs go to results/lr_sensitivity.\n") + src
compile(src, str(LR_RUNNER), "exec")
LR_RUNNER.write_text(src, encoding="utf-8")

# ------------------------------------------------------------
# 3. One registry per GPU (created once, then reused)
# ------------------------------------------------------------
plan = {
    0: [("C2", 1e-4), ("C2", 4e-4), ("C10", 1e-4), ("C10", 4e-4), ("C4", 1e-4)],
    1: [("C1", 1e-4), ("C1", 4e-4), ("C11", 1e-4), ("C11", 4e-4), ("C4", 4e-4)],
}
main = pd.read_csv(MAIN_REGISTRY, dtype=str, keep_default_na=False)
metric_cols = [c for c in main.columns if c not in
               ("run_id", "experiment_id", "condition", "seed", "target_modules", "status")]
registries = {}
for gpu, runs in plan.items():
    path = PROJECT_ROOT / "config" / f"lr_contrasts_registry_gpu{gpu}.csv"
    registries[gpu] = path
    if path.exists():
        reg = pd.read_csv(path, dtype=str, keep_default_na=False)
        reg.loc[reg["status"] == "running", "status"] = "pending"   # interrupted earlier
        reg.to_csv(path, index=False)
        continue
    rows = []
    for cid, lr in runs:
        t = main[main["run_id"] == f"{cid}_seed42"].iloc[0].copy()
        t["run_id"] = f"{cid}_seed42_lr{lr:.0e}"
        t["status"] = "pending"
        t[metric_cols] = ""
        t["learning_rate"] = f"{lr:.0e}"
        rows.append(t)
    pd.DataFrame(rows).to_csv(path, index=False)

LR_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
for gpu, path in registries.items():
    reg = pd.read_csv(path, dtype=str, keep_default_na=False)
    print(f"GPU {gpu}: " + ", ".join(f"{r.run_id} [{r.status}]" for r in reg.itertuples()))

# ------------------------------------------------------------
# 4. Run both GPUs in parallel and report progress every 10 minutes
# ------------------------------------------------------------
procs = {}
for gpu, path in registries.items():
    log = open(LOG_DIR / f"contrasts_gpu{gpu}.log", "a", encoding="utf-8")
    env = dict(__import__("os").environ, CUDA_VISIBLE_DEVICES=str(gpu), LR_REGISTRY=str(path))
    procs[gpu] = subprocess.Popen(["python", str(LR_RUNNER)], stdout=log, stderr=subprocess.STDOUT, env=env)
print(f"\nStarted at {datetime.now():%H:%M}. Logs: {LOG_DIR}\n")

while True:
    time.sleep(600)
    line = []
    for gpu, path in registries.items():
        reg = pd.read_csv(path, dtype=str, keep_default_na=False)
        done = (reg["status"] == "completed").sum()
        line.append(f"GPU {gpu}: {done}/{len(reg)} done" + (" (finished)" if procs[gpu].poll() is not None else ""))
    print(f"{datetime.now():%H:%M}  " + " | ".join(line), flush=True)
    if all(p.poll() is not None for p in procs.values()):
        break

print("\nFinished.")
for gpu, path in registries.items():
    reg = pd.read_csv(path, dtype=str, keep_default_na=False)
    print(reg[["run_id", "status", "best_epoch", "validation_macro_f1", "test_macro_f1"]].to_string(index=False))
    if (reg["status"] != "completed").any():
        print(f"  -> some GPU {gpu} runs did not complete; see {LOG_DIR / f'contrasts_gpu{gpu}.log'}")
