"""Deliverable 3: cost of each component (training time, inference latency, memory, parameters).

Trains each model 3 times on the seed-0 random-split training part (115 real features, no augmentation) and
times inference on the 9,948-character test part. CTGAN / EGBAD / stack timings for the full pipeline are
parsed from the headline log of the 5-seed run. Writes results/cost_benchmark.csv and results/cost_from_logs.csv.

Usage: python cost_benchmark.py
"""
import io
import logging
import pickle
import re
import statistics as st
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

import pipeline as P
from conformal_triage import conformal_quantile
from deliverable1 import load_dataset
from reproduce import ROOT, make_split, setup_logging
from triage_study import decide_sets

log = logging.getLogger("cost")
REPEATS = 3


def timeit(fn, repeats):
    out = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t)
    return out


def pickle_mb(model):
    buf = io.BytesIO()
    pickle.dump(model, buf)
    return len(buf.getvalue()) / 1e6


def main():
    setup_logging("cost_benchmark")
    log.info(f"Run started {datetime.now():%Y-%m-%d %H:%M:%S}; device {P.DEVICE}; torch {torch.__version__}")
    df = load_dataset()
    feats = [c for c in df.columns if c not in ("Actor", "A_Acc", "Type")]
    X_raw = df[feats].to_numpy(float)
    y = (df["Type"] == "Bot").to_numpy().astype(int)
    fit, cal, te = make_split(y, df["A_Acc"].to_numpy(), 0, "random")
    pre = P.LogScaler().fit(X_raw[fit])
    Xf, Xt = pre.scale(pre.log(X_raw[fit])), pre.scale(pre.log(X_raw[te]))
    h = P.HPARAMS
    makers = {
        "Random Forest": lambda: RandomForestClassifier(**h["rf"], random_state=0, n_jobs=-1),
        "XGBoost (GPU)": lambda: XGBClassifier(**h["xgb"], random_state=0, n_jobs=-1, verbosity=0),
        "Neural net (GPU)": lambda: P.TorchMLPClassifier(epochs=h["ann"]["epochs"], random_state=0),
        "Stacked RF+XGB+ANN": lambda: P.build_stack(0),
    }
    rows = []
    for name, make in makers.items():
        fits = []
        for _ in range(REPEATS):
            m = make()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            fits += timeit(lambda: m.fit(Xf, y[fit]), 1)
        peak_gpu = torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0
        m.predict_proba(Xt[:50])                                   # warm-up
        batch = timeit(lambda: m.predict_proba(Xt), 10)
        single = timeit(lambda: [m.predict_proba(Xt[i:i + 1]) for i in range(30)], 3)
        if name == "Random Forest":
            n_par = sum(t.tree_.node_count for t in m.estimators_)
        elif name.startswith("XGBoost"):
            n_par = int(m.get_booster().trees_to_dataframe().shape[0])
        elif name.startswith("Neural"):
            n_par = sum(p.numel() for p in m.net_.parameters())
        else:
            n_par = (sum(t.tree_.node_count for t in m.named_estimators_["rf"].estimators_)
                     + int(m.named_estimators_["xgb"].get_booster().trees_to_dataframe().shape[0])
                     + sum(p.numel() for p in m.named_estimators_["ann"].net_.parameters()) + 4)
        rows.append({"component": name, "train_s_mean": st.mean(fits), "train_s_sd": st.pstdev(fits),
                     "infer_ms_per_1000": 1000 * st.median(batch) / len(Xt) * 1000,
                     "infer_ms_single": 1000 * st.median(single) / 30, "model_mb": pickle_mb(m),
                     "gpu_peak_mb": peak_gpu, "n_parameters": n_par})
        log.info(f"  {name}: train {st.mean(fits):.1f}s, {rows[-1]['infer_ms_per_1000']:.1f} ms/1000 rows, "
                 f"{rows[-1]['infer_ms_single']:.1f} ms/row, {rows[-1]['model_mb']:.1f} MB")

    aae = P.AnomalyAAE(epochs=1, seed=0).fit(Xf[y[fit] == 0][:2000])
    n_aae = sum(p.numel() for mod in (aae.enc, aae.dec, aae.disc) for p in mod.parameters())
    aae.transform(Xt[:50])
    batch = timeit(lambda: aae.transform(Xt), 10)
    rows.append({"component": "EGBAD scorer (GPU, inference only)", "train_s_mean": np.nan, "train_s_sd": np.nan,
                 "infer_ms_per_1000": 1000 * st.median(batch) / len(Xt) * 1000, "infer_ms_single": np.nan,
                 "model_mb": np.nan, "gpu_peak_mb": np.nan, "n_parameters": n_aae})

    # triage decision cost: conformal thresholds per segment plus decisions for the whole test part
    ps, yc = np.random.rand(len(cal)), y[cal]
    pt = np.random.rand(len(te))
    seg_c, seg_t = np.random.randint(0, 4, len(cal)), np.random.randint(0, 4, len(te))
    dec = timeit(lambda: decide_sets(ps, yc, seg_c, pt, seg_t, 0.005, 0.2, True, conformal_quantile), 20)
    rows.append({"component": "Per-segment conformal triage (CPU)", "train_s_mean": np.nan, "train_s_sd": np.nan,
                 "infer_ms_per_1000": 1000 * st.median(dec) / len(te) * 1000, "infer_ms_single": np.nan,
                 "model_mb": np.nan, "gpu_peak_mb": np.nan, "n_parameters": 0})
    pd.DataFrame(rows).to_csv(ROOT / "results" / "cost_benchmark.csv", index=False)

    # full-pipeline timings parsed from the 5-seed headline log
    text = max((ROOT / "logs").glob("headline_*.log"), key=lambda p: p.stat().st_mtime).read_text(encoding="utf-8")
    blocks = re.split(r"--- config=", text)[1:]
    out = []
    for b in blocks:
        cfg = b.split()[0]
        get = lambda pat: [float(x) for x in re.findall(pat, b)]
        out.append({"config": cfg, "split": re.search(r"split=(\w+)", b).group(1),
                    "ctgan_s": (get(r"fit \+ sample took (\d+)s") or [np.nan])[0],
                    "egbad_s": (get(r"EGBAD: trained in (\d+)s") or [np.nan])[0],
                    "stack_s": (get(r"stack trained in (\d+)s") or [np.nan])[0],
                    "run_s": (get(r"\| run (\d+)s") or [np.nan])[0]})
    pd.DataFrame(out).to_csv(ROOT / "results" / "cost_from_logs.csv", index=False)
    log.info(f"Run finished {datetime.now():%Y-%m-%d %H:%M:%S}")


if __name__ == "__main__":
    main()
