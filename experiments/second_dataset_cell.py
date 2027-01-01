# ============================================================
# SECOND DATASET: 20 NEWSGROUPS (both T4 GPUs in parallel)
# ============================================================
# Does the placement result hold on another domain and label structure?
#   - 20 Newsgroups: 20 topics, official by-date train/test split,
#     headers, signatures and quotations already removed
#   - C0 (head only), C1 (Q), C2 (K), C3 (V), C4 (O), C9 (Attention+MLP)
#   - seeds 42, 123, 2024: 18 runs, 9 per GPU
#   - training protocol identical to the main experiment
# Analysis fixed BEFORE running (all results are reported, whatever they show):
#   matched contrasts V-K and O-Q; breadth contrast V-All.
# Expected time: roughly 3-4 hours (estimate).
# The cell can be re-run after an interruption: completed runs are skipped.
# ============================================================

import json
import os
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/kaggle/working")
PROJECT_ROOT = ROOT / "lora_target_module_study"
ORIGINAL_RUNNER = ROOT / "lora_target_module_study_runner.py"
NG_RUNNER = ROOT / "lora_newsgroups_runner.py"
NG_DATA = PROJECT_ROOT / "data" / "tokenized_newsgroups"
NG_DIR = PROJECT_ROOT / "results" / "newsgroups"
LOG_DIR = NG_DIR / "logs"
CONFIG_DIR = PROJECT_ROOT / "config"
MODEL_NAME = "Qwen/Qwen2.5-1.5B"
MAX_LENGTH = 128
NUM_LABELS = 20

# ------------------------------------------------------------
# 1. Preflight
# ------------------------------------------------------------
if not ORIGINAL_RUNNER.exists():
    raise SystemExit("Runner script is missing. Run the cell 'TÜMLEŞİK KODU KAGGLE'A YAZMA' "
                     "(%%writefile) first, then run this cell again.")
# torchao breaks PEFT here; the runs start in fresh processes, so no kernel restart is needed.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
check = subprocess.run([sys.executable, "-c",
                        "import torch, peft, transformers; print(torch.cuda.device_count(), peft.__version__, transformers.__version__)"],
                       capture_output=True, text=True)
if check.returncode != 0:
    raise SystemExit("Environment problem:\n" + check.stderr[-1500:])
n_gpu, peft_version, tf_version = check.stdout.split()[-3:]
print(f"GPUs: {n_gpu} | peft {peft_version} | transformers {tf_version}")
if int(n_gpu) < 2:
    raise SystemExit("Select the 'GPU T4 x2' accelerator.")
for d in (NG_DIR, LOG_DIR, CONFIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 2. Data (prepared once, then reused)
# ------------------------------------------------------------
DATA_REPORT = NG_DIR / "data_report.json"
if not DATA_REPORT.exists():
    from datasets import Dataset, load_dataset
    from sklearn.model_selection import train_test_split
    from transformers import AutoTokenizer

    raw = load_dataset("SetFit/20_newsgroups")
    train = raw["train"].to_pandas()
    test = raw["test"].to_pandas()
    report = {"dataset": "SetFit/20_newsgroups", "train_raw": len(train), "test_raw": len(test)}
    names = train.drop_duplicates("label").sort_values("label")["label_text"].tolist()
    assert sorted(train["label"].unique()) == list(range(NUM_LABELS)) and len(names) == NUM_LABELS

    # Posts left empty by the header/signature/quote removal carry no text.
    train["key"], test["key"] = train["text"].str.strip(), test["text"].str.strip()
    report["train_empty_removed"] = int((train["key"] == "").sum())
    report["test_empty_removed"] = int((test["key"] == "").sum())
    train, test = train[train["key"] != ""], test[test["key"] != ""]
    # Training texts that recur in the test split, or within training, are dropped.
    leak = train["key"].isin(set(test["key"]))
    report["train_overlap_with_test_removed"] = int(leak.sum())
    train = train[~leak]
    dup = train["key"].duplicated()
    report["train_duplicates_removed"] = int(dup.sum())
    train = train[~dup]
    train, val = train_test_split(train, test_size=0.10, random_state=42, stratify=train["label"])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    for split, df in (("train", train), ("validation", val), ("test", test)):
        full = [len(x) for x in tokenizer(df["text"].tolist())["input_ids"]]
        ds = Dataset.from_pandas(df[["text", "label"]].reset_index(drop=True), preserve_index=False)
        ds = ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=MAX_LENGTH), batched=True)
        ds.save_to_disk(str(NG_DATA / split))
        report[split] = {"examples": len(df), "median_tokens": float(np.median(full)),
                         "truncated_fraction": float(np.mean(np.array(full) > MAX_LENGTH)),
                         "class_min": int(df["label"].value_counts().min()),
                         "class_max": int(df["label"].value_counts().max())}
    report["label_names"] = names
    DATA_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
report = json.loads(DATA_REPORT.read_text(encoding="utf-8"))
print(json.dumps({k: v for k, v in report.items() if k != "label_names"}, indent=2))

# ------------------------------------------------------------
# 3. Runner copy for the second dataset
# ------------------------------------------------------------
src = ORIGINAL_RUNNER.read_text(encoding="utf-8")
if src.startswith("%%writefile"):
    src = src.split("\n", 1)[1]


def swap(text, old, new):
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Patch anchor found {count} times, expected 1:\n{old}")
    return text.replace(old, new)


src = swap(src, 'DATA_DIR = PROJECT_ROOT / "data" / "tokenized"\n',
           'DATA_DIR = PROJECT_ROOT / "data" / "tokenized_newsgroups"\n')
src = swap(src, 'REGISTRY_PATH = PROJECT_ROOT / "config" / "run_registry.csv"\n',
           'REGISTRY_PATH = Path(os.environ["NG_REGISTRY"])\n')
src = swap(src, 'RESULTS_DIR = PROJECT_ROOT / "results" / "runs"\n',
           'RESULTS_DIR = PROJECT_ROOT / "results" / "newsgroups" / "runs"\n')
src = swap(src, "NUM_LABELS = 3\n", f"NUM_LABELS = {NUM_LABELS}\n")
src = swap(src, 'LABEL_NAMES = ["negative", "neutral", "positive"]\n', f"LABEL_NAMES = {report['label_names']!r}\n")
src = swap(src, "labels=[0, 1, 2],", "labels=list(range(NUM_LABELS)),")
# The classification head grows from 3 to 20 outputs; PEFT keeps a second copy of it.
src = swap(src, "def set_seed(seed: int):\n", '''_EXTRA_HEAD = (NUM_LABELS - 3) * 1536
for _cid, _p in EXPECTED_PARAMS.items():
    _p["trainable"] += _EXTRA_HEAD
    _p["total"] += _EXTRA_HEAD * (1 if _cid == "C0" else 2)


def set_seed(seed: int):
''')
src = swap(src, "        training_start = time.time()\n",
           "        torch.cuda.reset_peak_memory_stats(DEVICE)\n        training_start = time.time()\n")
src = swap(src, '            "training_time_sec": training_time,\n',
           '            "training_time_sec": training_time,\n'
           '            "peak_gpu_memory_allocated_gb": torch.cuda.max_memory_allocated(DEVICE) / 1024**3,\n')
src = swap(src, "        cm_df.to_csv(\n            confusion_path\n        )\n",
           '''        cm_df.to_csv(
            confusion_path
        )
        PRED_DIR = PROJECT_ROOT / "results" / "newsgroups" / "predictions"
        PRED_DIR.mkdir(parents=True, exist_ok=True)
        np.save(PRED_DIR / f"{run_id}_test_predictions.npy", np.asarray(test["y_pred"]))
        np.save(PRED_DIR / f"{run_id}_test_labels.npy", np.asarray(test["y_true"]))
''')
src = "# 20 NEWSGROUPS COPY of lora_target_module_study_runner.py; protocol unchanged.\n" + src
compile(src, str(NG_RUNNER), "exec")
NG_RUNNER.write_text(src, encoding="utf-8")

# ------------------------------------------------------------
# 4. One registry per GPU (created once, then reused)
# ------------------------------------------------------------
CONDS = {"C0": ("head_only", ""), "C1": ("q_only", "q_proj"), "C2": ("k_only", "k_proj"),
         "C3": ("v_only", "v_proj"), "C4": ("o_only", "o_proj"),
         "C9": ("attention_mlp", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")}
COLUMNS = ["run_id", "experiment_id", "condition", "seed", "target_modules", "status", "error", "error_path",
           "run_dir", "metrics_path", "checkpoint_path", "best_epoch", "validation_loss", "validation_accuracy",
           "validation_macro_f1", "validation_weighted_f1", "test_loss", "test_accuracy", "test_macro_f1",
           "test_weighted_f1", "trainable_parameters", "trainable_ratio_percent", "training_time_sec"]
plan = {0: [(c, 42) for c in CONDS] + [("C0", 2024), ("C4", 2024), ("C9", 2024)],
        1: [(c, 123) for c in CONDS] + [("C1", 2024), ("C2", 2024), ("C3", 2024)]}


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


registries = {}
for gpu, runs in plan.items():
    path = registries[gpu] = CONFIG_DIR / f"newsgroups_registry_gpu{gpu}.csv"
    if path.exists():
        reg = read(path)
        reg.loc[reg["status"] == "running", "status"] = "pending"   # interrupted earlier
    else:
        reg = pd.DataFrame([{**dict.fromkeys(COLUMNS, ""), "run_id": f"{c}_seed{s}_20ng", "experiment_id": c,
                             "condition": CONDS[c][0], "seed": str(s), "target_modules": CONDS[c][1],
                             "status": "pending"} for c, s in runs], columns=COLUMNS)
    reg.to_csv(path, index=False)
    print(f"GPU {gpu}: " + ", ".join(f"{r.run_id} [{r.status}]" for r in reg.itertuples()))

# ------------------------------------------------------------
# 5. Run both GPUs in parallel and report progress every 10 minutes
# ------------------------------------------------------------
procs = {}
for gpu, path in registries.items():
    log = open(LOG_DIR / f"gpu{gpu}.log", "a", encoding="utf-8")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), NG_REGISTRY=str(path))
    procs[gpu] = subprocess.Popen([sys.executable, str(NG_RUNNER)], stdout=log, stderr=subprocess.STDOUT, env=env)
print(f"\nStarted at {datetime.now():%H:%M}. Logs: {LOG_DIR}\n")

ticks = 0
while any(p.poll() is None for p in procs.values()):
    time.sleep(10)
    ticks += 1
    if ticks % 60 == 0:
        print(f"{datetime.now():%H:%M}  " + " | ".join(
            f"GPU {g}: {(read(p)['status'] == 'completed').sum()}/{len(read(p))} done, "
            f"{(read(p)['status'] == 'failed').sum()} failed" for g, p in registries.items()), flush=True)

# ------------------------------------------------------------
# 6. Summary and download file
# ------------------------------------------------------------
allreg = pd.concat([read(p) for p in registries.values()], ignore_index=True)
print("\nFinished.\n" + allreg[["run_id", "status", "best_epoch", "validation_macro_f1", "test_macro_f1"]].to_string(index=False))
done = allreg[allreg["status"] == "completed"].copy()
if len(done):
    done["f1"] = done["test_macro_f1"].astype(float) * 100
    table = done.pivot(index="experiment_id", columns="seed", values="f1")
    print("\nTest Macro-F1 (%)\n" + table.assign(mean=table.mean(axis=1)).round(2).to_string())
    for name, a, b in (("V - K", "C3", "C2"), ("O - Q", "C4", "C1"), ("V - All", "C3", "C9")):
        if a in table.index and b in table.index:
            d = table.loc[a] - table.loc[b]
            print(f"{name}: " + ", ".join(f"seed {s} {x:+.2f}" for s, x in d.items()) + f" | mean {d.mean():+.2f}")
if len(done) < len(allreg):
    print(f"\n{len(allreg) - len(done)} run(s) not completed. Run this cell again to retry them; logs: {LOG_DIR}")

out = ROOT / "newsgroups_results.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in list(NG_DIR.rglob("*")) + list(registries.values()) + [NG_RUNNER]:
        if p.is_file() and p.suffix != ".pt":        # adapter checkpoints are not needed
            z.write(p, p.relative_to(ROOT))
print(f"\nDownload this file: {out} ({out.stat().st_size / 1e6:.1f} MB)")
