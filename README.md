# Where to Adapt at a Fixed Budget

Code, run records and test predictions for the manuscript

> A. T. Kabakus, "Where to Adapt at a Fixed Budget: A Parameter-Matched Study of LoRA Target-Module Selection on Two Classification Tasks."

The study compares LoRA target-module configurations of Qwen2.5-1.5B. In this model the key and value projections, and likewise the query and output projections, have identical dimensions, so adapting one or the other costs exactly the same number of parameters and placement can be compared at a fixed budget.

## Main results

Differences in test Macro-F1 in percentage points, averaged over seeds 42, 123 and 2024, with 95% paired bootstrap intervals.

| Contrast | TweetEval sentiment | 20 Newsgroups |
|---|---|---|
| V-only − K-only (equal budget) | +2.15 [+1.66, +2.64] | +1.76 [+1.20, +2.33] |
| O-only − Q-only (equal budget) | +1.41 [+0.93, +1.88] | +1.84 [+1.32, +2.36] |
| V+O − Q+K (equal budget) | +1.99 [+1.51, +2.46] | not run |
| V-only − Attention+MLP (more than 21 times the budget) | +0.03 [−0.41, +0.47] | −2.03 [−2.58, −1.51] |

At a fixed budget the value and output projections are the better targets on both datasets. Whether a larger budget helps depends on the task and on the learning rate.

## Repository layout

| Path | Content |
|---|---|
| `notebooks/` | The original Kaggle notebook: data audit, tokenization, parameter-budget checks, pilots and the unified runner. Outputs are stripped. |
| `experiments/` | Training code: the unified runner and the cells that add the later runs |
| `analysis/` | Scripts that recompute every table of results from the stored predictions |
| `figures/` | Scripts, fonts and final files for Figs. 1–3 |
| `results/main/` | Main experiment, 36 runs: registry, test predictions, environment record |
| `results/lr_sensitivity/` | Learning-rate check, 20 runs (19 completed, 1 aborted) |
| `results/newsgroups/` | Replication on 20 Newsgroups, 18 runs |
| `results/tables/` | Output of the analysis scripts |

Conditions: C0 head only, C1 Q, C2 K, C3 V, C4 O, C5 Q+V, C6 Q+K+V, C7 Q+K+V+O, C8 MLP, C9 Attention+MLP, C10 V+O, C11 Q+K.

## Recomputing the results (no GPU needed)

```bash
pip install -r requirements.txt
cd analysis
python main_experiment.py    # Tables 6, 7 and 9, Friedman test
python learning_rate.py      # Tables 10 and 11
python second_dataset.py     # Tables 12 and 13
```

Each script finishes within a few minutes and writes CSV or JSON files to `results/tables/`. The bootstrap uses 10,000 resamples with a fixed generator seed (20261230), so the intervals are reproduced exactly.

Figures (use a separate environment, because the versions are pinned for pixel-identical output):

```bash
cd figures
pip install -r requirements_figures.txt
python make_figure1.py && python make_figure2.py && python make_figure3.py
```

## Repeating the training

The runs were made on Kaggle with the "GPU T4 x2" accelerator, PyTorch 2.10.0, Transformers 5.0.0, Datasets 5.0.0 and PEFT 0.19.1. The scripts use Kaggle paths (`/kaggle/working/...`). `torchao` must be uninstalled, as the preinstalled version is incompatible with PEFT.

1. **TweetEval data.** Run Cells 1–11 of the notebook in order. They download and audit TweetEval sentiment, tokenize it and create the run registry.
2. **Main experiment, C0–C9.** Place `experiments/lora_target_module_study_runner.py` in `/kaggle/working/` and run it.
3. **C10, C11 and the C1/seed 42 re-run.** Run `experiments/added_runs_cell.py` as a notebook cell; it writes a patched copy of the runner, which is then run as a script.
4. **Learning-rate check.** Run `lr_sensitivity_cell.py`, then `lr_contrasts_cell.py`.
5. **20 Newsgroups.** Run `second_dataset_cell.py`. It needs only the runner from step 2 and prepares its own data. `lora_newsgroups_runner.py` is the runner it generated for the reported runs.

The reported protocol is the one defined in the unified runner: 3 epochs, learning rate 2 × 10⁻⁴, micro-batches of 8 with 2 accumulation steps, no early stopping. Two parts of the notebook differ from it and are kept only as a record:

- Cells 3 and 9 write an initial configuration with different settings (for example early stopping and, in Cell 3, another numbering of the conditions). The final numbering C0–C9 is set in Cell 8.
- Cells 12–40 contain one-epoch pilot runs and earlier versions of the runner. The registry was reset in Cell 21 before the three-epoch runs, and no pilot result enters the analysis.

## Notes on the data

- `*_test_predictions.npy` holds the predicted class indices in test-set order; `test_labels.npy` in the same folder holds the labels shared by all runs. No tweet or post text is included.
- All reported values are recomputed from these predictions. For one run, C0/seed 42, the registry value differs from the recomputed one by 3.2 × 10⁻⁴; the recomputed value is the one reported.
- C1/seed 42 in `results/main/` is the re-run under the final runner. The predictions of the superseded run (Macro-F1 0.7085, scheduler advanced per micro-batch) are in `results/main/historical/` and enter no analysis.
- MLP at a learning rate of 4 × 10⁻⁴ was aborted by the finite-loss check in the second epoch; see `results/lr_sensitivity/runs/C8_seed42_lr4e-04/error.txt`.
- Per-run folders in `results/main/runs/` exist for the seven most recent runs of the main experiment. Adapter checkpoints are not included.

Data and model sources: [TweetEval](https://huggingface.co/datasets/cardiffnlp/tweet_eval), [20 Newsgroups](https://huggingface.co/datasets/SetFit/20_newsgroups), [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B). They remain subject to their own terms.

## License

Released under the [MIT License](LICENSE). The Liberation Sans fonts in `figures/fonts/` are covered by the SIL Open Font License (`figures/fonts/OFL.txt`).

## Contact

Abdullah Talha Kabakus, Department of Computer Engineering, Duzce University (talhakabakus@duzce.edu.tr)
