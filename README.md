# CS877 Project: reproducing *Generative AI-based approach for player behavior analysis and gray area identification*

Paper: Vinay K. & Sriram Sankaran, *Frontiers in Artificial Intelligence* 9:1730018 (2026), doi:10.3389/frai.2026.1730018.
Data: OCS Lab / HKSecurity **Game Bot Detection** dataset (Aion, 9 Apr – 5 Jul 2010, 49,739 characters),
<https://ocslab.hksecurity.net/Datasets/game-bot-detection>. Cite Kang et al. (2016), SpringerPlus 5:1, when using it.

## What is here

| File | What it does |
|---|---|
| `deliverable1.py` | Deliverable 1: loads and merges the five per-character feature tables (49,739 × 115 + label), prints summary statistics, 10-fold Random Forest baseline. |
| `compare_models.py` | Deliverable 1: 13 classifiers on the same 10-fold CV. Output `model_comparison.csv`. |
| `pipeline.py` | The paper's method: EGBAD-style anomaly features (encoder, decoder, latent discriminator), CTGAN minority augmentation with a KS filter, stacked RF + XGBoost + ANN → logistic regression, Platt calibration, gray-zone triage, metrics. All guessed hyperparameters are in `HPARAMS`. |
| `reproduce.py` | Deliverable 2 experiments: the full pipeline, ablations, an augment-before-split leakage test, random vs account-grouped splits, several seeds. Writes `logs/*.log` and `results/runs.csv`. |
| `conformal_triage.py` | Our novelty: segment-conditional conformal triage instead of the paper's fixed 0.45–0.65 band. Writes `logs/conformal_*.log` and `results/conformal_*.csv`. |
| `make_figures.py` | Tables and charts for the slides from `results/`. |
| `logs/` | Timestamped logs of every run whose numbers are on the slides. |

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

PyTorch is the CUDA 13.2 build (`--index-url https://download.pytorch.org/whl/cu132`); CTGAN, EGBAD, the ANN and
XGBoost run on the GPU (RTX 3050 6 GB here). scikit-learn's Random Forest has no GPU version on Windows and runs on the CPU.

If this folder is inside OneDrive or another synced folder, keep the environment (about 3 GB) outside it, and use
its `python.exe` wherever the commands below say `.venv\Scripts\python.exe`:

```powershell
python -m venv $env:USERPROFILE\.venvs\cs877-gamebot
& "$env:USERPROFILE\.venvs\cs877-gamebot\Scripts\python.exe" -m pip install -r requirements.txt
```

`run_all.ps1` finds either location by itself, or set `CS877_PYTHON` to a `python.exe` path.

Download the dataset from the page above and extract it so that `1_1_Data Processing` sits either at
`data/raw/extracted/1_1_Data Processing`, next to this folder as `../11) Game Bot Detection/1_1_Data Processing`,
in your Downloads folder as `Downloads/11) Game Bot Detection/1_1_Data Processing`, or anywhere you point
`GAMEBOT_DATA_DIR` to.

## Reproduce the numbers

Everything (about 1.5 h on an RTX 3050): `powershell -ExecutionPolicy Bypass -File .\run_all.ps1`. Or step by step:

```powershell
# headline: paper pipeline and plain stack, both split protocols, 5 seeds
.venv\Scripts\python.exe reproduce.py --configs "full,stack_only" --splits "random,grouped" --seeds "0,1,2,3,4" --tag headline
# ablations and leakage test
.venv\Scripts\python.exe reproduce.py --configs "no_ctgan,no_egbad,leak_before_split" --splits random --seeds "0,1,2" --tag ablation
# novelty
.venv\Scripts\python.exe conformal_triage.py --config full --splits "random,grouped" --seeds "0,1,2,3,4" --tag conformal
# sensitivity to how many CTGAN rows are added (0.25 and 0.5 of the bot-human gap; 1.0 is the paper's balance)
.venv\Scripts\python.exe reproduce.py --configs full --splits random --seeds "0,1,2" --aug-ratio 0.25 --tag sensitivity
.venv\Scripts\python.exe reproduce.py --configs full --splits random --seeds "0,1,2" --aug-ratio 0.5 --tag sensitivity
# slides' tables and charts
.venv\Scripts\python.exe make_figures.py
```

Quote comma lists in PowerShell. `--subsample 0.1 --ctgan-epochs 5 --ks-max 1.0` gives a two-minute smoke test
(its outputs are kept apart in `logs/smoke/` and `results/smoke/`).

## Deliverable 3: regenerating every table and figure of the Results and Discussion section

Raw results are committed: `results/runs.csv` (every model run), `results/preds/` (saved test scores), `results/triage_study_runs.csv`
and `results/triage_study_segments.csv` (every triage rule at every operating point), `results/cost_benchmark.csv`,
`results/cost_from_logs.csv`, and the timestamped `logs/`. The first three commands below recompute them; the last
regenerates all tables and figures from them in about a minute.

```powershell
# 1. detection runs (also in run_all.ps1; about 1.5 h): writes results/runs.csv and results/preds/
.venv\Scripts\python.exe reproduce.py --configs "full,stack_only" --splits "random,grouped" --seeds "0,1,2,3,4" --tag headline
.venv\Scripts\python.exe reproduce.py --configs "no_ctgan,no_egbad,leak_before_split" --splits random --seeds "0,1,2" --tag ablation
.venv\Scripts\python.exe reproduce.py --configs full --splits random --seeds "0,1,2" --aug-ratio 0.25 --tag sensitivity
.venv\Scripts\python.exe reproduce.py --configs full --splits random --seeds "0,1,2" --aug-ratio 0.5 --tag sensitivity
# 2. every triage rule, both groupings, epsilon sweep (seconds): results/triage_study_*.csv
.venv\Scripts\python.exe triage_study.py --config full --splits "random,grouped" --seeds "0,1,2,3,4"
# 3. cost benchmark (about 5 min): results/cost_benchmark.csv, results/cost_from_logs.csv
.venv\Scripts\python.exe cost_benchmark.py
# 4. all tables, figures and quoted numbers: results/report/*.csv, figures/report/*.png, results/report/report_numbers.json
.venv\Scripts\python.exe make_report_assets.py
```

| Item in the report | File produced by step 4 | Raw inputs |
|---|---|---|
| Table 1, detection results | `results/report/T1_detection.csv` | `results/runs.csv` |
| Table 2, ablation and leak test | `results/report/T2_ablation.csv` | `results/runs.csv` |
| Table 3, triage rules (playtime, random split) | `results/report/T4_triage_playtime_random.csv` | `results/triage_study_*.csv` |
| Table 4, groupings and splits | `results/report/T5_triage_generality.csv` | `results/triage_study_*.csv` |
| Table 5, cost | `results/report/T7_cost.csv` | `results/cost_benchmark.csv`, `results/cost_from_logs.csv` |
| Table 6, CTGAN sensitivity | `results/report/T3_ctgan_sweep.csv` | `results/runs.csv` |
| Table 7, epsilon sensitivity | `results/report/T6_epsilon_sensitivity.csv` | `results/triage_study_*.csv` |
| Table 8, missed bots | `results/report/T8_missed_bots.csv` | `results/preds/`, dataset |
| Figure 1, detection and CTGAN sensitivity | `figures/report/F1_detection.png` | `results/runs.csv` |
| Figure 2, triage per segment and trade-off | `figures/report/F2_triage.png` | `results/triage_study_*.csv` |
| Figure 3, realised vs target cap | `figures/report/F3_validity.png` | `results/triage_study_*.csv` |
| Figure 4, missed bots | `figures/report/F4_missed_bots.png` | `results/preds/`, dataset |

Every number quoted in the text is in `results/report/report_numbers.json` or in one of these tables.
Rerunning step 1 on a different GPU or library version changes the last digits; the raw results of the reported runs are included.

## Results (26 Nov 2026)

Stacked model, paper's protocol (stratified split, 20% test), mean ± SD over 5 seeds; paper's Table 11 in brackets.
Accuracy 95.34 ± 0.18% [95.98%] · macro F1 0.885 ± 0.005 [0.90] · ROC-AUC 0.904 ± 0.008 [0.915] · PR-AUC 0.807 ± 0.020 [0.906].
**Partially reproduced.** Without CTGAN and EGBAD the stack does better (ROC-AUC 0.915, PR-AUC 0.845).
Novelty: with a 0.5% cap, per-segment conformal triage keeps the share of innocent players auto-banned at 0.29–0.44% in every
playtime quartile; the paper's fixed band reaches 2.48% for heavy players. Details: `QA_notes.md`, `results/`.
