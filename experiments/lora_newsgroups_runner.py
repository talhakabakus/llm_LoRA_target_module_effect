# 20 NEWSGROUPS COPY of lora_target_module_study_runner.py; protocol unchanged.

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LoRA Target Module Study — Standalone 24-Run Runner
===================================================

Runs every currently-pending experiment in the registry, one run at a time.

Locked protocol:
- Model: Qwen/Qwen2.5-1.5B
- Dataset: TweetEval sentiment
- Max sequence length: 128
- LoRA rank: 8
- LoRA alpha: 16
- LoRA dropout: 0.05
- Learning rate: 2e-4
- Weight decay: 0.01
- Epochs: 3
- Micro-batch: 8
- Gradient accumulation: 2
- Effective batch size: 16
- Warmup ratio: 0.05
- Gradient clipping: 1.0
- Seeds: 42, 123, 2024
- Selection: best validation Macro-F1
- Device: cuda:0
- Frozen backbone: FP16
- Trainable LoRA + score head: FP32
- Forward: FP16 autocast
- No GradScaler

Important:
- Completed runs are never rerun.
- Failed/interrupted runs are reset to pending before they are retried.
- C1_seed42 is preserved as completed even though it used the historical
  scheduler (17,106 micro-batch scheduler steps instead of 8,553 optimizer
  steps). It is NOT rerun by this script.
- The script removes no packages and does not modify the Python environment.
  torchao should remain uninstalled because PEFT 0.19.1 is incompatible
  with torchao 0.10.0 in this environment.
"""

import gc
import json
import math
import os
import random
import shutil
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_from_disk
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
)
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path("/kaggle/working/lora_target_module_study")

DATA_DIR = PROJECT_ROOT / "data" / "tokenized_newsgroups"
REGISTRY_PATH = Path(os.environ["NG_REGISTRY"])
RESULTS_DIR = PROJECT_ROOT / "results" / "newsgroups" / "runs"
PREVIOUS_DIR = RESULTS_DIR / "_previous_runs"

MODEL_NAME = "Qwen/Qwen2.5-1.5B"

DEVICE = torch.device("cuda:0")

MAX_LENGTH = 128

MICRO_BATCH_SIZE = 8
GRAD_ACCUM_STEPS = 2
EFFECTIVE_BATCH_SIZE = MICRO_BATCH_SIZE * GRAD_ACCUM_STEPS

EPOCHS = 3
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.05
MAX_GRAD_NORM = 1.0

LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05

NUM_LABELS = 20
LABEL_NAMES = ['alt.atheism', 'comp.graphics', 'comp.os.ms-windows.misc', 'comp.sys.ibm.pc.hardware', 'comp.sys.mac.hardware', 'comp.windows.x', 'misc.forsale', 'rec.autos', 'rec.motorcycles', 'rec.sport.baseball', 'rec.sport.hockey', 'sci.crypt', 'sci.electronics', 'sci.med', 'sci.space', 'soc.religion.christian', 'talk.politics.guns', 'talk.politics.mideast', 'talk.politics.misc', 'talk.religion.misc']

SEEDS = [42, 123, 2024]

# Conditions are deliberately explicit so the script is self-auditing.
CONDITIONS = {
    "C0": {
        "name": "head_only",
        "target_modules": [],
    },
    "C1": {
        "name": "q_only",
        "target_modules": ["q_proj"],
    },
    "C2": {
        "name": "k_only",
        "target_modules": ["k_proj"],
    },
    "C3": {
        "name": "v_only",
        "target_modules": ["v_proj"],
    },
    "C4": {
        "name": "o_only",
        "target_modules": ["o_proj"],
    },
    "C5": {
        "name": "qv",
        "target_modules": ["q_proj", "v_proj"],
    },
    "C6": {
        "name": "qkv",
        "target_modules": ["q_proj", "k_proj", "v_proj"],
    },
    "C7": {
        "name": "qkvo",
        "target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        ],
    },
    "C8": {
        "name": "mlp",
        "target_modules": [
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    },
    "C9": {
        "name": "attention_mlp",
        "target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    },
}

EXPECTED_PARAMS = {
    "C0": {
        "trainable": 4_608,
        "total": 1_543_718_912,
    },
    "C1": {
        "trainable": 692_736,
        "total": 1_544_411_648,
    },
    "C2": {
        "trainable": 406_016,
        "total": 1_544_124_928,
    },
    "C3": {
        "trainable": 406_016,
        "total": 1_544_124_928,
    },
    "C4": {
        "trainable": 692_736,
        "total": 1_544_411_648,
    },
    "C5": {
        "trainable": 1_094_144,
        "total": 1_544_813_056,
    },
    "C6": {
        "trainable": 1_495_552,
        "total": 1_545_214_464,
    },
    "C7": {
        "trainable": 2_183_680,
        "total": 1_545_902_592,
    },
    "C8": {
        "trainable": 7_057_920,
        "total": 1_550_776_832,
    },
    "C9": {
        "trainable": 9_236_992,
        "total": 1_552_955_904,
    },
}


# ============================================================
# REPRODUCIBILITY
# ============================================================

_EXTRA_HEAD = (NUM_LABELS - 3) * 1536
for _cid, _p in EXPECTED_PARAMS.items():
    _p["trainable"] += _EXTRA_HEAD
    _p["total"] += _EXTRA_HEAD * (1 if _cid == "C0" else 2)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Keep CUDA behavior deterministic where practical.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# DATASET / COLLATOR
# ============================================================

def prepare_split(path: Path):
    ds = load_from_disk(str(path))

    if "text" in ds.column_names:
        ds = ds.remove_columns(["text"])

    if "label" in ds.column_names:
        ds = ds.rename_column("label", "labels")

    ds.set_format(
        type="torch",
        columns=[
            "input_ids",
            "attention_mask",
            "labels",
        ],
    )

    return ds


def dynamic_padding_collate(batch):
    input_ids = [item["input_ids"] for item in batch]
    attention_masks = [item["attention_mask"] for item in batch]
    labels = [item["labels"] for item in batch]

    max_len = max(x.shape[0] for x in input_ids)

    padded_input_ids = []
    padded_attention_masks = []

    pad_id = PAD_TOKEN_ID

    for ids, mask in zip(input_ids, attention_masks):
        pad_len = max_len - ids.shape[0]

        if pad_len > 0:
            ids = torch.cat(
                [
                    ids,
                    torch.full(
                        (pad_len,),
                        pad_id,
                        dtype=ids.dtype,
                    ),
                ]
            )

            mask = torch.cat(
                [
                    mask,
                    torch.zeros(
                        pad_len,
                        dtype=mask.dtype,
                    ),
                ]
            )

        padded_input_ids.append(ids)
        padded_attention_masks.append(mask)

    return {
        "input_ids": torch.stack(padded_input_ids),
        "attention_mask": torch.stack(padded_attention_masks),
        "labels": torch.stack(labels),
    }


# ============================================================
# MODEL HELPERS
# ============================================================

def build_model(experiment_id: str):
    condition = CONDITIONS[experiment_id]

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        torch_dtype=torch.float16,
        device_map={"": DEVICE},
    )

    if experiment_id == "C0":
        # PEFT cannot be used with target_modules=[].
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("score.")

    else:
        lora_config = LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type=TaskType.SEQ_CLS,
            target_modules=condition["target_modules"],
            modules_to_save=["score"],
        )

        model = get_peft_model(
            model,
            lora_config,
        )

    # Explicitly propagate the tokenizer pad token to the model config.
    # SequenceClassification needs this for batched inputs.
    model.config.pad_token_id = PAD_TOKEN_ID

    # Locked precision protocol:
    # trainable parameters FP32, frozen parameters FP16.
    for name, param in model.named_parameters():
        if param.requires_grad:
            param.data = param.data.float()
        else:
            param.data = param.data.half()

    return model


def parameter_audit(model, experiment_id):
    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    expected = EXPECTED_PARAMS[experiment_id]

    if total != expected["total"]:
        raise RuntimeError(
            f"{experiment_id}: total parameter mismatch. "
            f"Expected {expected['total']:,}, got {total:,}"
        )

    if trainable != expected["trainable"]:
        raise RuntimeError(
            f"{experiment_id}: trainable parameter mismatch. "
            f"Expected {expected['trainable']:,}, got {trainable:,}"
        )

    trainable_dtypes = sorted(
        {str(p.dtype) for p in model.parameters() if p.requires_grad}
    )

    frozen_dtypes = sorted(
        {str(p.dtype) for p in model.parameters() if not p.requires_grad}
    )

    if trainable_dtypes != ["torch.float32"]:
        raise RuntimeError(
            f"Unexpected trainable dtypes: {trainable_dtypes}"
        )

    if frozen_dtypes != ["torch.float16"]:
        raise RuntimeError(
            f"Unexpected frozen dtypes: {frozen_dtypes}"
        )

    return total, trainable


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(model, loader):
    model.eval()

    total_loss = 0.0
    total_examples = 0

    all_preds = []
    all_labels = []

    for batch in loader:
        input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
        attention_mask = batch["attention_mask"].to(
            DEVICE,
            non_blocking=True,
        )
        labels = batch["labels"].to(
            DEVICE,
            non_blocking=True,
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        ):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )

        batch_size = labels.size(0)

        total_loss += (
            outputs.loss.detach().float().item()
            * batch_size
        )

        total_examples += batch_size

        preds = outputs.logits.argmax(dim=-1)

        all_preds.append(
            preds.detach().cpu().numpy()
        )

        all_labels.append(
            labels.detach().cpu().numpy()
        )

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)

    loss = total_loss / total_examples
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    weighted_f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    return {
        "loss": float(loss),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "y_true": y_true,
        "y_pred": y_pred,
    }


# ============================================================
# REGISTRY HELPERS
# ============================================================

def load_registry():
    if not REGISTRY_PATH.exists():
        raise FileNotFoundError(
            f"Registry not found: {REGISTRY_PATH}"
        )

    return pd.read_csv(
        REGISTRY_PATH,
        dtype=str,
        keep_default_na=False,
    )


def save_registry(registry):
    registry.to_csv(
        REGISTRY_PATH,
        index=False,
    )


def update_registry(
    registry,
    run_id,
    status=None,
    error=None,
    error_path=None,
    **kwargs,
):
    mask = registry["run_id"] == run_id

    if mask.sum() != 1:
        raise RuntimeError(
            f"Expected exactly one registry row for {run_id}."
        )

    if status is not None:
        registry.loc[mask, "status"] = str(status)

    if error is not None:
        registry.loc[mask, "error"] = str(error)

    if error_path is not None:
        registry.loc[mask, "error_path"] = str(error_path)

    for key, value in kwargs.items():
        if key not in registry.columns:
            continue

        if isinstance(value, (np.floating, float)):
            value = f"{float(value):.12g}"
        elif isinstance(value, (np.integer, int)):
            value = str(int(value))
        else:
            value = str(value)

        registry.loc[mask, key] = value

    save_registry(registry)


def get_pending_runs(registry):
    pending = registry[
        registry["status"].isin(["pending", "failed"])
    ].copy()

    def sort_key(row):
        exp = row["experiment_id"]
        seed = int(row["seed"])
        return (
            int(exp[1:]),
            SEEDS.index(seed) if seed in SEEDS else 999,
        )

    rows = pending.to_dict("records")
    rows.sort(key=sort_key)
    return rows


# ============================================================
# RUN DIRECTORY
# ============================================================

def archive_existing_run_dir(run_dir, run_id):
    if not run_dir.exists():
        return None

    PREVIOUS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    archive_dir = (
        PREVIOUS_DIR
        / f"{run_id}_previous_{timestamp}"
    )

    shutil.move(
        str(run_dir),
        str(archive_dir),
    )

    return archive_dir


# ============================================================
# SINGLE RUN
# ============================================================

def run_one(run_row, tokenizer, datasets):
    run_id = run_row["run_id"]
    experiment_id = run_row["experiment_id"]
    condition_name = run_row["condition"]
    seed = int(run_row["seed"])

    if experiment_id not in CONDITIONS:
        raise RuntimeError(
            f"Unknown experiment ID: {experiment_id}"
        )

    expected_condition = CONDITIONS[
        experiment_id
    ]["name"]

    if condition_name != expected_condition:
        raise RuntimeError(
            f"{run_id}: registry condition mismatch. "
            f"Expected {expected_condition}, got {condition_name}"
        )

    expected_modules = CONDITIONS[
        experiment_id
    ]["target_modules"]

    registry = load_registry()

    update_registry(
        registry,
        run_id,
        status="running",
        error="",
        error_path="",
    )

    run_dir = RESULTS_DIR / run_id

    archived = archive_existing_run_dir(
        run_dir,
        run_id,
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if archived is not None:
        print(
            f"Archived previous directory: {archived}"
        )

    metrics_path = run_dir / "metrics.json"
    history_path = run_dir / "history.json"
    confusion_path = (
        run_dir / "test_confusion_matrix.csv"
    )
    checkpoint_path = (
        run_dir / "best_trainable_state.pt"
    )
    error_path = run_dir / "error.txt"

    set_seed(seed)

    print()
    print("=" * 72)
    print("STARTING RUN")
    print("=" * 72)
    print(f"Run ID              : {run_id}")
    print(f"Experiment ID       : {experiment_id}")
    print(f"Condition           : {condition_name}")
    print(f"Seed                : {seed}")
    print(f"Target modules      : {expected_modules}")
    print(
        f"Expected trainable  : "
        f"{EXPECTED_PARAMS[experiment_id]['trainable']:,}"
    )
    print(
        f"Expected total      : "
        f"{EXPECTED_PARAMS[experiment_id]['total']:,}"
    )

    train_loader = DataLoader(
        datasets["train"],
        batch_size=MICRO_BATCH_SIZE,
        shuffle=True,
        collate_fn=dynamic_padding_collate,
        num_workers=0,
        pin_memory=True,
    )

    val_loader = DataLoader(
        datasets["validation"],
        batch_size=32,
        shuffle=False,
        collate_fn=dynamic_padding_collate,
        num_workers=0,
        pin_memory=True,
    )

    test_loader = DataLoader(
        datasets["test"],
        batch_size=32,
        shuffle=False,
        collate_fn=dynamic_padding_collate,
        num_workers=0,
        pin_memory=True,
    )

    micro_batches_per_epoch = len(train_loader)
    optimizer_steps_per_epoch = math.ceil(
        micro_batches_per_epoch
        / GRAD_ACCUM_STEPS
    )

    total_optimizer_steps = (
        optimizer_steps_per_epoch * EPOCHS
    )

    warmup_steps = math.ceil(
        total_optimizer_steps
        * WARMUP_RATIO
    )

    print()
    print("TRAINING SCHEDULE")
    print("-" * 72)
    print(
        f"Micro-batches / epoch : "
        f"{micro_batches_per_epoch:,}"
    )
    print(
        f"Optimizer steps/epoch: "
        f"{optimizer_steps_per_epoch:,}"
    )
    print(
        f"Total optimizer steps: "
        f"{total_optimizer_steps:,}"
    )
    print(
        f"Warmup steps          : "
        f"{warmup_steps:,}"
    )

    model = None
    optimizer = None
    scheduler = None

    try:
        print()
        print("LOADING MODEL")
        print("-" * 72)

        model = build_model(experiment_id)

        total_params, trainable_params = (
            parameter_audit(
                model,
                experiment_id,
            )
        )

        trainable_ratio = (
            100.0
            * trainable_params
            / total_params
        )

        print()
        print("PARAMETER AUDIT")
        print("-" * 72)
        print(
            f"Total parameters     : "
            f"{total_params:,}"
        )
        print(
            f"Trainable parameters : "
            f"{trainable_params:,}"
        )
        print(
            f"Trainable ratio      : "
            f"{trainable_ratio:.6f}%"
        )

        trainable_parameters = [
            p
            for p in model.parameters()
            if p.requires_grad
        ]

        optimizer = AdamW(
            trainable_parameters,
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
        )

        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_optimizer_steps,
        )

        history = []
        best_val_f1 = -float("inf")
        best_epoch = None

        torch.cuda.reset_peak_memory_stats(DEVICE)
        training_start = time.time()

        print()
        print("=" * 72)
        print("TRAINING START")
        print("=" * 72)

        for epoch in range(1, EPOCHS + 1):
            epoch_start = time.time()

            model.train()

            optimizer.zero_grad(
                set_to_none=True
            )

            running_loss = 0.0
            running_examples = 0

            for batch_idx, batch in enumerate(
                train_loader,
                start=1,
            ):
                input_ids = batch["input_ids"].to(
                    DEVICE,
                    non_blocking=True,
                )

                attention_mask = batch[
                    "attention_mask"
                ].to(
                    DEVICE,
                    non_blocking=True,
                )

                labels = batch["labels"].to(
                    DEVICE,
                    non_blocking=True,
                )

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                ):
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )

                    loss = (
                        outputs.loss
                        / GRAD_ACCUM_STEPS
                    )

                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite loss at epoch "
                        f"{epoch}, batch {batch_idx}"
                    )

                loss.backward()

                batch_size = labels.size(0)

                running_loss += (
                    outputs.loss.detach().float().item()
                    * batch_size
                )

                running_examples += batch_size

                should_step = (
                    batch_idx % GRAD_ACCUM_STEPS == 0
                    or batch_idx == micro_batches_per_epoch
                )

                if should_step:
                    torch.nn.utils.clip_grad_norm_(
                        trainable_parameters,
                        MAX_GRAD_NORM,
                    )

                    optimizer.step()
                    scheduler.step()

                    optimizer.zero_grad(
                        set_to_none=True
                    )

            train_loss = (
                running_loss
                / running_examples
            )

            val = evaluate(
                model,
                val_loader,
            )

            epoch_time = (
                time.time()
                - epoch_start
            )

            epoch_record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val["loss"],
                "val_accuracy": val["accuracy"],
                "val_macro_f1": val["macro_f1"],
                "val_weighted_f1": val["weighted_f1"],
                "epoch_time_sec": epoch_time,
            }

            history.append(epoch_record)

            print(
                f"Epoch {epoch}/{EPOCHS} | "
                f"train_loss={train_loss:.6f} | "
                f"val_loss={val['loss']:.6f} | "
                f"val_acc={val['accuracy']:.6f} | "
                f"val_macro_f1={val['macro_f1']:.6f} | "
                f"val_weighted_f1={val['weighted_f1']:.6f} | "
                f"time={epoch_time:.2f}s"
            )

            if val["macro_f1"] > best_val_f1:
                best_val_f1 = val["macro_f1"]
                best_epoch = epoch

                trainable_state = {
                    name: param.detach().cpu().clone()
                    for name, param in model.named_parameters()
                    if param.requires_grad
                }

                torch.save(
                    trainable_state,
                    checkpoint_path,
                )

                print(
                    f"-> New best model saved "
                    f"(epoch {epoch}, "
                    f"val Macro-F1={best_val_f1:.6f})"
                )

        training_time = (
            time.time()
            - training_start
        )

        print()
        print("=" * 72)
        print("RESTORING BEST MODEL")
        print("=" * 72)

        best_state = torch.load(
            checkpoint_path,
            map_location="cpu",
        )

        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad:
                    if name not in best_state:
                        raise RuntimeError(
                            f"Missing trainable parameter "
                            f"in checkpoint: {name}"
                        )

                    param.copy_(
                        best_state[name].to(
                            device=param.device,
                            dtype=param.dtype,
                        )
                    )

        print()
        print("=" * 72)
        print("FINAL TEST EVALUATION")
        print("=" * 72)

        test = evaluate(
            model,
            test_loader,
        )

        cm = confusion_matrix(
            test["y_true"],
            test["y_pred"],
            labels=list(range(NUM_LABELS)),
        )

        cm_df = pd.DataFrame(
            cm,
            index=LABEL_NAMES,
            columns=LABEL_NAMES,
        )

        cm_df.to_csv(
            confusion_path
        )
        PRED_DIR = PROJECT_ROOT / "results" / "newsgroups" / "predictions"
        PRED_DIR.mkdir(parents=True, exist_ok=True)
        np.save(PRED_DIR / f"{run_id}_test_predictions.npy", np.asarray(test["y_pred"]))
        np.save(PRED_DIR / f"{run_id}_test_labels.npy", np.asarray(test["y_true"]))

        metrics = {
            "run_id": run_id,
            "experiment_id": experiment_id,
            "condition": condition_name,
            "seed": seed,
            "model": MODEL_NAME,
            "target_modules": expected_modules,
            "max_length": MAX_LENGTH,
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "lora_dropout": LORA_DROPOUT,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "epochs": EPOCHS,
            "micro_batch_size": MICRO_BATCH_SIZE,
            "gradient_accumulation_steps": GRAD_ACCUM_STEPS,
            "effective_batch_size": EFFECTIVE_BATCH_SIZE,
            "warmup_ratio": WARMUP_RATIO,
            "warmup_steps": warmup_steps,
            "micro_batches_per_epoch": micro_batches_per_epoch,
            "optimizer_steps_per_epoch": optimizer_steps_per_epoch,
            "total_optimizer_steps": total_optimizer_steps,
            "best_epoch": best_epoch,
            "validation_loss": history[best_epoch - 1]["val_loss"],
            "validation_accuracy": history[best_epoch - 1]["val_accuracy"],
            "validation_macro_f1": best_val_f1,
            "validation_weighted_f1": history[best_epoch - 1]["val_weighted_f1"],
            "test_loss": test["loss"],
            "test_accuracy": test["accuracy"],
            "test_macro_f1": test["macro_f1"],
            "test_weighted_f1": test["weighted_f1"],
            "test_confusion_matrix": cm.tolist(),
            "trainable_parameters": trainable_params,
            "total_parameters": total_params,
            "trainable_ratio_percent": trainable_ratio,
            "training_time_sec": training_time,
            "peak_gpu_memory_allocated_gb": torch.cuda.max_memory_allocated(DEVICE) / 1024**3,
            "timestamp": datetime.now().isoformat(),
        }

        with open(
            metrics_path,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                metrics,
                f,
                indent=2,
            )

        with open(
            history_path,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                history,
                f,
                indent=2,
            )

        registry = load_registry()

        update_registry(
            registry,
            run_id,
            status="completed",
            error="",
            error_path="",
            run_dir=str(run_dir),
            metrics_path=str(metrics_path),
            checkpoint_path=str(checkpoint_path),
            best_epoch=best_epoch,
            validation_loss=metrics["validation_loss"],
            validation_accuracy=metrics["validation_accuracy"],
            validation_macro_f1=metrics["validation_macro_f1"],
            validation_weighted_f1=metrics["validation_weighted_f1"],
            test_loss=metrics["test_loss"],
            test_accuracy=metrics["test_accuracy"],
            test_macro_f1=metrics["test_macro_f1"],
            test_weighted_f1=metrics["test_weighted_f1"],
            trainable_parameters=trainable_params,
            trainable_ratio_percent=trainable_ratio,
            training_time_sec=training_time,
        )

        print()
        print("TEST RESULTS")
        print("-" * 72)
        print(
            f"Test loss       : "
            f"{test['loss']:.6f}"
        )
        print(
            f"Test accuracy   : "
            f"{test['accuracy']:.6f}"
        )
        print(
            f"Test Macro-F1   : "
            f"{test['macro_f1']:.6f}"
        )
        print(
            f"Test Weighted-F1: "
            f"{test['weighted_f1']:.6f}"
        )

        print()
        print("Test confusion matrix:")
        print(cm)

        print()
        print("=" * 72)
        print("RUN COMPLETE")
        print("=" * 72)
        print(
            f"Completed run      : {run_id}"
        )
        print(
            f"Best epoch         : {best_epoch}"
        )
        print(
            f"Best validation F1 : {best_val_f1:.6f}"
        )
        print(
            f"Test Macro-F1      : {test['macro_f1']:.6f}"
        )
        print(
            f"Training time      : "
            f"{training_time / 60:.2f} min"
        )

        return True

    except Exception as exc:
        error_text = traceback.format_exc()

        try:
            error_path.write_text(
                error_text,
                encoding="utf-8",
            )
        except Exception:
            pass

        registry = load_registry()

        update_registry(
            registry,
            run_id,
            status="failed",
            error=str(exc),
            error_path=str(error_path),
            run_dir=str(run_dir),
        )

        print()
        print("=" * 72)
        print("RUN FAILED")
        print("=" * 72)
        print(
            f"Run ID: {run_id}"
        )
        print(
            f"Error : {exc}"
        )
        print(
            f"Error file: {error_path}"
        )

        return False

    finally:
        del scheduler
        del optimizer
        del model

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()


# ============================================================
# MAIN
# ============================================================

def main():
    global PAD_TOKEN_ID

    print("=" * 72)
    print("LOADED ENVIRONMENT")
    print("=" * 72)

    print(
        f"PyTorch      : {torch.__version__}"
    )

    try:
        import transformers
        import peft

        print(
            f"Transformers : "
            f"{transformers.__version__}"
        )
        print(
            f"PEFT         : "
            f"{peft.__version__}"
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not import core packages: {exc}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available."
        )

    if torch.cuda.device_count() < 1:
        raise RuntimeError(
            "cuda:0 is not available."
        )

    free_mem, total_mem = torch.cuda.mem_get_info(
        DEVICE
    )

    print(
        f"GPU free before run : "
        f"{free_mem / 1024**3:.2f} GiB"
    )
    print(
        f"GPU total           : "
        f"{total_mem / 1024**3:.2f} GiB"
    )
    print(
        f"Device              : {DEVICE}"
    )

    # --------------------------------------------------------
    # Tokenizer
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print("TOKENIZER")
    print("=" * 72)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=True,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    PAD_TOKEN_ID = tokenizer.pad_token_id

    print(
        f"Tokenizer length : "
        f"{len(tokenizer):,}"
    )
    print(
        f"Vocab size       : "
        f"{tokenizer.vocab_size:,}"
    )
    print(
        f"Pad token        : "
        f"{tokenizer.pad_token}"
    )
    print(
        f"Pad token ID     : "
        f"{PAD_TOKEN_ID}"
    )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print("LOADING DATASET SPLITS")
    print("=" * 72)

    datasets = {
        "train": prepare_split(
            DATA_DIR / "train"
        ),
        "validation": prepare_split(
            DATA_DIR / "validation"
        ),
        "test": prepare_split(
            DATA_DIR / "test"
        ),
    }

    print(
        f"Train      : {len(datasets['train']):,}"
    )
    print(
        f"Validation : {len(datasets['validation']):,}"
    )
    print(
        f"Test       : {len(datasets['test']):,}"
    )

    # --------------------------------------------------------
    # Registry
    # --------------------------------------------------------

    registry = load_registry()

    expected_columns = [
        "run_id",
        "experiment_id",
        "condition",
        "seed",
        "target_modules",
        "status",
        "error",
        "error_path",
        "run_dir",
        "metrics_path",
        "checkpoint_path",
        "best_epoch",
        "validation_loss",
        "validation_accuracy",
        "validation_macro_f1",
        "validation_weighted_f1",
        "test_loss",
        "test_accuracy",
        "test_macro_f1",
        "test_weighted_f1",
        "trainable_parameters",
        "trainable_ratio_percent",
        "training_time_sec",
    ]

    missing = [
        c
        for c in expected_columns
        if c not in registry.columns
    ]

    if missing:
        raise RuntimeError(
            f"Registry is missing columns: {missing}"
        )

    # Never rerun completed experiments.
    pending_rows = get_pending_runs(
        registry
    )

    completed_count = int(
        (registry["status"] == "completed").sum()
    )

    failed_count = int(
        (registry["status"] == "failed").sum()
    )

    running_count = int(
        (registry["status"] == "running").sum()
    )

    print()
    print("=" * 72)
    print("REGISTRY STATUS BEFORE BATCH")
    print("=" * 72)
    print(
        f"Completed : {completed_count}"
    )
    print(
        f"Pending   : "
        f"{int((registry['status'] == 'pending').sum())}"
    )
    print(
        f"Failed    : {failed_count}"
    )
    print(
        f"Running   : {running_count}"
    )
    print(
        f"To run    : {len(pending_rows)}"
    )

    if not pending_rows:
        print()
        print(
            "No pending/failed runs remain."
        )
        return

    # Reset stale running/failed rows to pending before batch.
    # A run currently being executed by another process should
    # not be duplicated, so abort if stale running rows exist.
    if running_count > 0:
        raise RuntimeError(
            "Registry contains running runs. "
            "Do not start another batch process."
        )

    registry.loc[
        registry["status"] == "failed",
        "status",
    ] = "pending"

    save_registry(registry)

    # Re-read after normalization.
    registry = load_registry()

    pending_rows = get_pending_runs(
        registry
    )

    print()
    print("=" * 72)
    print("EXECUTION ORDER")
    print("=" * 72)

    for i, row in enumerate(
        pending_rows,
        start=1,
    ):
        print(
            f"{i:02d}. "
            f"{row['run_id']} | "
            f"{row['condition']} | "
            f"seed={row['seed']}"
        )

    batch_start = time.time()

    completed_this_batch = 0
    failed_this_batch = 0

    # --------------------------------------------------------
    # Sequential execution
    # --------------------------------------------------------

    for position, row in enumerate(
        pending_rows,
        start=1,
    ):
        run_id = row["run_id"]

        print()
        print()
        print("#" * 72)
        print(
            f"BATCH RUN {position}/{len(pending_rows)}"
        )
        print(
            f"RUN ID: {run_id}"
        )
        print("#" * 72)

        # Re-read registry immediately before each run.
        # This prevents stale state if the file was changed.
        registry_now = load_registry()

        status_now = registry_now.loc[
            registry_now["run_id"] == run_id,
            "status",
        ].iloc[0]

        if status_now == "completed":
            print(
                f"Skipping {run_id}: already completed."
            )
            continue

        row_now = registry_now[
            registry_now["run_id"] == run_id
        ].iloc[0].to_dict()

        ok = run_one(
            row_now,
            tokenizer,
            datasets,
        )

        if ok:
            completed_this_batch += 1
        else:
            failed_this_batch += 1

            # Continue to the next independent experiment.
            # The failed run remains marked failed and can be
            # retried later.
            print(
                f"Continuing to next run after failure: "
                f"{run_id}"
            )

        # Clean between runs.
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

        registry_after = load_registry()

        print()
        print(
            f"Progress: "
            f"{position}/{len(pending_rows)}"
        )
        print(
            f"Completed this batch: "
            f"{completed_this_batch}"
        )
        print(
            f"Failed this batch: "
            f"{failed_this_batch}"
        )
        print(
            f"Registry completed: "
            f"{int((registry_after['status'] == 'completed').sum())}"
        )
        print(
            f"Registry pending: "
            f"{int((registry_after['status'] == 'pending').sum())}"
        )
        print(
            f"Registry failed: "
            f"{int((registry_after['status'] == 'failed').sum())}"
        )

    batch_time = (
        time.time()
        - batch_start
    )

    final_registry = load_registry()

    print()
    print()
    print("=" * 72)
    print("BATCH COMPLETE")
    print("=" * 72)

    print(
        f"Runs attempted       : "
        f"{len(pending_rows)}"
    )
    print(
        f"Completed this batch : "
        f"{completed_this_batch}"
    )
    print(
        f"Failed this batch    : "
        f"{failed_this_batch}"
    )
    print(
        f"Batch time           : "
        f"{batch_time / 3600:.2f} hours"
    )

    print()
    print("FINAL REGISTRY STATUS")
    print("-" * 72)

    for status in [
        "completed",
        "pending",
        "running",
        "failed",
    ]:
        print(
            f"{status:10s}: "
            f"{int((final_registry['status'] == status).sum())}"
        )

    print()
    print(
        f"Registry: {REGISTRY_PATH}"
    )
    print(
        f"Results : {RESULTS_DIR}"
    )


if __name__ == "__main__":
    main()
