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

Download the dataset from the page above and extract it so that `1_1_Data Processing` sits either at
`data/raw/extracted/1_1_Data Processing`, next to this folder as `../11) Game Bot Detection/1_1_Data Processing`,
or anywhere you point `GAMEBOT_DATA_DIR` to.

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

## Results (26 Nov 2026)

Stacked model, paper's protocol (stratified split, 20% test), mean ± SD over 5 seeds; paper's Table 11 in brackets.
Accuracy 95.34 ± 0.18% [95.98%] · macro F1 0.885 ± 0.005 [0.90] · ROC-AUC 0.904 ± 0.008 [0.915] · PR-AUC 0.807 ± 0.020 [0.906].
**Partially reproduced.** Without CTGAN and EGBAD the stack does better (ROC-AUC 0.915, PR-AUC 0.845).
Novelty: with a 0.5% cap, per-segment conformal triage keeps the share of innocent players auto-banned at 0.29–0.44% in every
playtime quartile; the paper's fixed band reaches 2.48% for heavy players. Details: `QA_notes.md`, `results/`.
