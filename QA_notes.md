# Deliverable 2: speaker timing and Q&A prep

All numbers come from our own runs: `logs/headline_20261126_183437.log`, `logs/ablation_20261126_192650.log`,
`logs/conformal_20261126_195000.log`, `logs/sensitivity_*.log`, summarised in `results/reproduction_vs_paper.csv`
and `results/summary_by_config.csv`. "±" is the standard deviation over seeds; each seed changes both the split and the models.

## Five-minute timing (6 slides)

| Slide | Time | Say this, in one breath |
|---|---|---|
| 1 Paper & status | 0:00–0:40 | Paper, headline result (stack: 95.98%, ROC-AUC 0.915, macro F1 0.90). **Partially reproduced.** Since D1: whole pipeline, 5 seeds, 2 protocols. |
| 2 Method | 0:40–1:40 | Four stages, left to right. Point at A(x): E, D, C, α. Then the meta-learner equation. |
| 3 Results | 1:40–2:30 | Within 1.7% on accuracy, macro F1, ROC-AUC; PR-AUC −11%. ROC-AUC gap is 1.4 seed SDs. Read the differences list quickly. |
| 4 Mismatches | 2:30–3:30 | One sentence per row: averaging ambiguity, CTGAN hurts, leakage overshoots, account overlap is small. |
| 5 Novelty | 3:30–4:30 | Problem (27× disparity) → hypothesis → result (every segment ≤ 0.5%, review 7.3% → 10.1%) → closest work. |
| 6 Plan | 4:30–5:00 | Four rows, deadline 5 Dec. Stop. |

## Questions the brief says to expect

**Which hyperparameter is your result most sensitive to, and how do you know?**
How far CTGAN augments the bots. We swept the share of the bot–human gap that synthetic bots fill (3 seeds, random split, stack):

| CTGAN rows added | Accuracy | ROC-AUC | PR-AUC |
|---|---|---|---|
| 0 (none) | 95.83 ± 0.24% | 0.915 ± 0.008 | 0.847 ± 0.013 |
| 25% of the gap | 95.74 ± 0.21% | 0.915 ± 0.005 | 0.845 ± 0.014 |
| 50% of the gap | 95.74 ± 0.26% | 0.915 ± 0.011 | 0.844 ± 0.017 |
| 100%, balanced 1:1 (paper) | 95.39 ± 0.12% | 0.904 ± 0.011 | 0.807 ± 0.026 |

Flat up to half the gap, then PR-AUC falls by 0.04 (about 2.5 seed SDs) at full balance, the paper's setting.
Other knobs move results by less than one seed SD: EGBAD on/off (PR-AUC 0.845 vs 0.847 without CTGAN) and the split protocol (ROC-AUC 0.904 random vs 0.896 by account).

**What did the paper leave out that you had to guess?**
- How precision, recall and F1 are averaged (abstract says "macro F1"; Table 11's F1 0.90 is not the harmonic mean of its P 0.94 and R 0.91, which is 0.925).
- How the 1,969 "gray-area" labels were made; they are not in the public data (public: 6,250 bots, 43,489 humans; paper: 4,570 bots, 1,969 gray, 43,200 legitimate).
- Which 65 features it used (public tables give 115).
- CTGAN epochs, batch size and the KS / chi-square thresholds; whether augmentation happened before or after the split ("the datasets were combined").
- EGBAD architecture, latent size, epochs and the weight α in the anomaly score.
- Random Forest and XGBoost hyperparameters; ANN epochs and batch size (only 128-64, ReLU, dropout 0.5, batch norm, Adam 1e-3 are given in its text).
- What data Platt scaling was fitted on, how many seeds, and any variance.
All our guesses are in `pipeline.py` → `HPARAMS` and printed at the top of every log.

**Open your code and show me where the loss is computed.**
- ANN (cross-entropy): `pipeline.py:229` defines it, `pipeline.py:239` computes it per batch, `pipeline.py:243` on the validation split for early stopping.
- EGBAD: `pipeline.py:122` latent-discriminator loss (binary cross-entropy, prior samples vs codes); `pipeline.py:126` reconstruction MSE; `pipeline.py:127` adversarial loss; `pipeline.py:128` their sum, weight 0.1.
- Meta-learner: scikit-learn `LogisticRegression` (log-loss), `pipeline.py:277`. Platt scaling: `pipeline.py:288`.
- CTGAN's loss (WGAN-GP with conditional cross-entropy) is inside the `ctgan` library, `CTGAN.fit`.
- Novelty thresholds: `conformal_triage.py:40` (the conformal quantile), `:49` bots, `:56` humans per segment.

**If you removed one component, what would happen and why?** (3 seeds, random split, stack)
- Remove CTGAN → **better**: PR-AUC 0.807 → 0.847, accuracy 95.34% → 95.83%. Balanced synthetic bots are easy to fit; the stack's internal folds then over-trust the model that fits them (seed 0 meta weights: RF 12.8, XGB −5.6, ANN −0.1), and calibration on real data cannot undo the ranking damage.
- Remove EGBAD → no change (PR-AUC 0.818 vs 0.807 with CTGAN; 0.845 vs 0.847 without). The anomaly score alone only reaches ROC-AUC 0.76; the trees already see the raw features it is built from.
- Remove the ANN → no change expected: its meta weight is about 0 (−0.09 in seed 0); RF alone has ROC-AUC 0.911 vs the stack's 0.904.

**Why did the authors use this metric, and is it right for the problem?**
Accuracy and ROC-AUC are the usual headline numbers, but with 87.4% humans a model that always says "human" scores 87.4% accuracy (see `model_comparison.csv`, Deliverable 1). ROC-AUC hides how many innocent players are hit at the operating point. For bans, what matters is the false-ban rate on humans at the threshold actually used, and PR-AUC or recall at a fixed low false-positive rate for the bots. That is why our novelty is measured as "share of innocent players auto-banned, per segment".

**Is the gap between your number and the paper's larger than the variation across random seeds?**
- ROC-AUC: −0.012 vs seed SD 0.008 → 1.4 SDs: **within noise**.
- Accuracy: −0.64 pt vs SD 0.18 → 3.5 SDs; macro F1: −0.015 vs SD 0.005 → 3.1 SDs: **real but small**.
- PR-AUC: −0.099 vs SD 0.020 → 5 SDs: **a real gap**.
The paper reports no variance at all, so its own numbers could move by a similar amount.

## Other likely questions

**Why log1p before scaling?** Some count features have a maximum 600 times their 99th percentile (e.g. `m_out_deg`). Without it, the ANN and the autoencoder are dominated by a few accounts. Trees are unaffected (monotone transform).

**Why snap CTGAN outputs to observed values?** 89 of the 115 features are integer counts, mostly 0, 1, 2. CTGAN treats them as continuous and smears the spikes, so the KS filter rejected every batch (median KS 0.31). Snapping each value to the nearest observed one brings it to 0.09, under our 0.20 threshold.

**Why didn't the GPU make CTGAN faster?** CTGAN applies a separate small activation to each of the ~230 column blocks in every batch, so the GPU waits on Python launching tiny operations (we measured 0% utilisation and ≈2.2 s per epoch on both GPU and CPU). The ANN, EGBAD and XGBoost did run on the GPU.

**What does the conformal guarantee assume?** That calibration and test players are exchangeable within a segment. Then for each segment g the expected share of innocent players auto-banned is at most ε_h. It is a guarantee in expectation over the calibration draw, so a single run can sit slightly above the cap (83% of seed × segment cells were under 0.5% on the random split, 78% on the account-grouped one; the per-segment means were 0.29–0.44%). It needs at least (1 − ε)/ε calibration humans per segment, about 200 for ε = 0.5%; we had about 1,100.

**Why does the paper's band send only 0.8% to review when the paper reports 6.8%?** Our calibrated probabilities are sharp: few players fall between 0.45 and 0.65. The paper's figure depends on its model's calibration, which is exactly why a band in probability units has no fixed meaning; the conformal version is defined by the error rate instead.

**Is account overlap leakage?** 59.5% of test characters share an account with a training character under the random split. Keeping accounts together costs 0.007 ROC-AUC and 0.02 PR-AUC, about one seed SD, so the paper's protocol is only slightly optimistic.
