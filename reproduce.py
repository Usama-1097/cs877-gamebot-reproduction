"""CS877 Deliverable 2: reproduce Table 11 of K & Sankaran (2026) on the public Aion data.

Configs (all evaluated on a held-out real test set):
  full               EGBAD anomaly features + CTGAN augmentation + stack   (the paper's pipeline)
  no_ctgan           EGBAD + stack                                          (ablation)
  no_egbad           CTGAN + stack                                          (ablation)
  stack_only         stack on the 115 public features                       (ablation / D1-style baseline)
  leak_before_split  CTGAN fit on ALL bots, synthetic rows mixed in, THEN split
                     (one reading of the paper's "datasets were combined"; tests whether that inflates scores)
Splits:
  random   stratified by label, characters split at random (the paper's protocol)
  grouped  stratified by label, all characters of one account kept on the same side

Usage:  .venv\\Scripts\\python.exe reproduce.py --configs full --splits random --seeds 0,1,2,3,4
"""
import argparse
import json
import logging
import platform
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
import xgboost
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

import pipeline as P
from deliverable1 import DATA_DIR, SOURCE_URL, load_dataset

ROOT = Path(__file__).resolve().parent
LOG_DIR, RES_DIR = ROOT / "logs", ROOT / "results"
PRED_DIR, CACHE_DIR = RES_DIR / "preds", RES_DIR / "cache"
log = logging.getLogger("reproduce")
# XGBoost on the GPU warns when it is handed CPU (numpy) arrays at predict time; harmless.
warnings.filterwarnings("ignore", message=".*mismatched devices.*")
warnings.filterwarnings("ignore", category=FutureWarning)


def setup_logging(tag):
    LOG_DIR.mkdir(exist_ok=True)
    path = LOG_DIR / f"{tag}_{datetime.now():%Y%m%d_%H%M%S}.log"
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, encoding="utf-8")):
        h.setFormatter(fmt)
        root.addHandler(h)
    for noisy in ("rdt", "ctgan", "sdv", "copulas"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return path


def make_split(y, groups, seed, kind):
    """Returns index arrays (fit 70%, calibration 10%, test 20%)."""
    idx = np.arange(len(y))
    if kind == "random":
        trv, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
        fit, cal = train_test_split(trv, test_size=0.125, stratify=y[trv], random_state=seed)
    elif kind == "grouped":
        trv, te = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(idx, y, groups))
        a, b = next(StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=seed)
                    .split(trv, y[trv], groups[trv]))
        fit, cal = trv[a], trv[b]
    else:
        raise ValueError(kind)
    return fit, cal, te


def synth(key, X_log_min, n, seed, epochs):
    """CTGAN rows, cached on disk so ablations with the same seed and split reuse them."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"ctgan_{key}_s{seed}_e{epochs}_n{n}.npz"
    if path.exists():
        log.info(f"    CTGAN: reusing {path.name}")
        return np.load(path)["syn"]
    t = time.time()
    syn, stats = P.ctgan_synthesize(X_log_min, n, seed, epochs=epochs, batch_size=P.HPARAMS["ctgan"]["batch_size"],
                                    ks_max=P.HPARAMS["ctgan"]["ks_max"])
    np.savez_compressed(path, syn=syn, ks=np.array(stats))
    log.info(f"    CTGAN: fit + sample took {time.time() - t:.0f}s")
    return syn


def run_one(cfg, split, seed, X_raw, y, groups, args):
    t0 = time.time()
    use_ctgan = cfg in ("full", "no_egbad", "leak_before_split")
    use_egbad = cfg in ("full", "no_ctgan", "leak_before_split")
    np.random.seed(seed)
    torch.manual_seed(seed)
    n_syn_test = 0

    if cfg == "leak_before_split":
        pre = P.LogScaler().fit(X_raw)
        L = pre.log(X_raw)
        n_new = int((y == 0).sum() - (y == 1).sum())
        syn = synth(f"all_{args.data_key}", L[y == 1], n_new, seed, args.ctgan_epochs)
        L_all = np.vstack([L, syn])
        y_all = np.concatenate([y, np.ones(len(syn), dtype=int)])
        is_syn = np.concatenate([np.zeros(len(y), bool), np.ones(len(syn), bool)])
        fit, cal, te = make_split(y_all, None, seed, "random")
        X_fit_l, y_fit = L_all[fit], y_all[fit]
        X_cal_l, y_cal = L_all[cal], y_all[cal]
        X_te_l, y_te = L_all[te], y_all[te]
        real_fit_humans = X_fit_l[(y_fit == 0) & ~is_syn[fit]]
        n_syn_fit, n_syn_test = int(is_syn[fit].sum()), int(is_syn[te].sum())
        overlap = np.nan
    else:
        fit, cal, te = make_split(y, groups, seed, split)
        pre = P.LogScaler().fit(X_raw[fit])
        L = pre.log(X_raw)
        X_fit_l, y_fit = L[fit], y[fit]
        X_cal_l, y_cal = L[cal], y[cal]
        X_te_l, y_te = L[te], y[te]
        real_fit_humans = X_fit_l[y_fit == 0]
        overlap = float(np.isin(groups[te], groups[fit]).mean())
        n_syn_fit = 0
        if use_ctgan:
            n_new = int((y_fit == 0).sum() - (y_fit == 1).sum())
            syn = synth(f"{split}_{args.data_key}", X_fit_l[y_fit == 1], n_new, seed, args.ctgan_epochs)
            syn = syn[:int(round(args.aug_ratio * n_new))]   # sensitivity: share of the gap to 1:1 that is filled
            X_fit_l = np.vstack([X_fit_l, syn])
            y_fit = np.concatenate([y_fit, np.ones(len(syn), dtype=int)])
            n_syn_fit = len(syn)

    X_fit, X_cal, X_te = pre.scale(X_fit_l), pre.scale(X_cal_l), pre.scale(X_te_l)
    log.info(f"  sizes: fit {len(y_fit)} ({int(y_fit.sum())} bots, {n_syn_fit} synthetic) | "
             f"cal {len(y_cal)} | test {len(y_te)} ({int(y_te.sum())} bots, {n_syn_test} synthetic)"
             + ("" if np.isnan(overlap) else f" | test chars whose account is also in fit: {overlap:.1%}"))

    egbad_auc = np.nan
    if use_egbad:
        t = time.time()
        e = P.HPARAMS["egbad"]
        aae = P.AnomalyAAE(latent_dim=e["latent_dim"], hidden=e["hidden"], epochs=e["epochs"],
                           batch_size=e["batch_size"], lr=e["lr"], adv_weight=e["adv_weight"],
                           alpha=e["alpha"], seed=seed).fit(pre.scale(real_fit_humans))
        A_fit, A_cal, A_te = aae.transform(X_fit), aae.transform(X_cal), aae.transform(X_te)
        egbad_auc = sklearn.metrics.roc_auc_score(y_te, A_te[:, 2])
        log.info(f"    EGBAD: trained in {time.time() - t:.0f}s; anomaly score alone has test ROC-AUC {egbad_auc:.3f}")
        X_fit, X_cal, X_te = np.hstack([X_fit, A_fit]), np.hstack([X_cal, A_cal]), np.hstack([X_te, A_te])

    t = time.time()
    stack = P.build_stack(seed).fit(X_fit, y_fit)
    fit_secs = time.time() - t
    ann = stack.named_estimators_["ann"]
    log.info(f"    stack trained in {fit_secs:.0f}s (ANN stopped after {ann.n_epochs_} epochs); "
             f"meta weights RF/XGB/ANN = {np.round(stack.final_estimator_.coef_.ravel(), 2).tolist()}")

    raw = {}
    for name in ("rf", "xgb", "ann"):
        m = stack.named_estimators_[name]
        raw[name] = (m.predict_proba(X_cal)[:, 1], m.predict_proba(X_te)[:, 1])
    raw["rf_ann_vote"] = tuple((raw["rf"][i] + raw["ann"][i]) / 2 for i in (0, 1))
    raw["stack"] = (stack.predict_proba(X_cal)[:, 1], stack.predict_proba(X_te)[:, 1])

    label = cfg if (args.aug_ratio == 1 or not use_ctgan) else f"{cfg}_aug{args.aug_ratio:g}"
    rows, saved = [], {"y_cal": y_cal, "y_te": y_te, "te_index": te, "cal_index": cal}
    for name, (p_cal, p_te) in raw.items():
        p_te_cal = P.Platt().fit(p_cal, y_cal)(p_te)
        row = {"run_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "config": label, "split": split,
               "seed": seed, "model": name, **P.metrics(y_te, p_te_cal),
               "roc_auc_uncalibrated": sklearn.metrics.roc_auc_score(y_te, p_te),
               "accuracy_uncalibrated": float(((p_te >= 0.5) == y_te).mean())}
        if name == "stack":
            row.update(P.triage(y_te, p_te_cal))
            row["egbad_only_auc"] = egbad_auc
        row.update({"n_fit": len(y_fit), "n_cal": len(y_cal), "n_test": len(y_te),
                    "n_synthetic_test": n_syn_test, "account_overlap": overlap,
                    "run_secs": round(time.time() - t0, 1)})
        rows.append(row)
        saved.update({f"cal_{name}": p_cal, f"te_{name}": p_te, f"te_cal_{name}": p_te_cal})

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PRED_DIR / f"{label}_{split}_s{seed}_{args.data_key}.npz", **saved)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="full")
    ap.add_argument("--splits", default="random")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--ctgan-epochs", type=int, default=P.HPARAMS["ctgan"]["epochs"])
    ap.add_argument("--ks-max", type=float, default=P.HPARAMS["ctgan"]["ks_max"],
                    help="CTGAN batch filter: max median per-feature KS statistic")
    ap.add_argument("--subsample", type=float, default=1.0, help="fraction of characters, for smoke tests")
    ap.add_argument("--aug-ratio", type=float, default=1.0,
                    help="CTGAN rows added, as a share of (humans - bots) in the training part; 1 = balanced (paper)")
    ap.add_argument("--tag", default="reproduce")
    ap.add_argument("--out", default="results/runs.csv")
    args = ap.parse_args()
    args.data_key = "full" if args.subsample >= 1 else f"sub{args.subsample:g}"
    P.HPARAMS["ctgan"]["epochs"] = args.ctgan_epochs
    P.HPARAMS["ctgan"]["ks_max"] = args.ks_max

    log_path = setup_logging(args.tag)
    started = datetime.now()
    log.info("=" * 78)
    log.info(f"Run started {started:%Y-%m-%d %H:%M:%S} | log file {log_path.name}")
    log.info(f"Command: {' '.join(sys.argv)}")
    log.info(f"Python {platform.python_version()} | torch {torch.__version__} | scikit-learn {sklearn.__version__} "
             f"| xgboost {xgboost.__version__} | {platform.processor()}")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    log.info(f"Device: {P.DEVICE} (GPU: {gpu}) for CTGAN, EGBAD, ANN, XGBoost; Random Forest on CPU")
    log.info(f"Data: {SOURCE_URL}  ->  {str(DATA_DIR).replace(str(Path.home()), '~')}")
    log.info("Hyperparameters: " + json.dumps(P.HPARAMS))
    log.info("=" * 78)

    df = load_dataset()
    feats = [c for c in df.columns if c not in ("Actor", "A_Acc", "Type")]
    if args.subsample < 1:
        df = df.groupby("Type", group_keys=False).sample(frac=args.subsample, random_state=0).reset_index(drop=True)
    X_raw = df[feats].to_numpy(dtype=np.float64)
    y = (df["Type"] == "Bot").to_numpy().astype(int)
    groups = df["A_Acc"].to_numpy()
    log.info(f"Dataset: {len(y)} characters x {len(feats)} features | bots {y.sum()} ({y.mean():.1%}) | "
             f"accounts {len(np.unique(groups))}")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    configs, splits = args.configs.split(","), args.splits.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    for seed in seeds:
        for split in splits:
            for cfg in configs:
                if cfg == "leak_before_split" and split != "random":
                    continue
                log.info(f"--- config={cfg} split={split} seed={seed}")
                rows = run_one(cfg, split, seed, X_raw, y, groups, args)
                res = pd.DataFrame(rows)
                res.to_csv(out, mode="a", header=not out.exists(), index=False)
                show = res.set_index("model")[["accuracy", "precision", "recall", "f1", "macro_f1", "roc_auc", "pr_auc"]]
                for line in show.to_string(float_format=lambda v: f"{v:.4f}").splitlines():
                    log.info("    " + line)
                st = rows[-1]
                log.info(f"    gray zone [0.45, 0.65]: review {st['review_rate']:.1%} | false-ban rate "
                         f"{st['false_ban_rate']:.2%} | missed-bot rate {st['missed_bot_rate']:.1%} | "
                         f"run {st['run_secs']:.0f}s")
    finished = datetime.now()
    log.info(f"Run finished {finished:%Y-%m-%d %H:%M:%S} (elapsed {(finished - started).total_seconds() / 60:.1f} min, "
             f"no errors) -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
