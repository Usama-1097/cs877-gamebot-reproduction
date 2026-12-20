"""Deliverable 3: full triage study on the saved stack predictions (no model is retrained).

Methods compared at every operating point (all use the same calibration / test players):
  band          paper's fixed gray-zone band on Platt-calibrated p (Vinay & Sankaran 2026); band swept for a curve
  class_cp      class-conditional (Mondrian) conformal sets with deferral (Singh et al. 2026)
  crc           conformal risk control on the false-ban / missed-bot losses (Angelopoulos et al. 2024)
  seg_quantile  per-segment empirical quantile threshold, no finite-sample correction (no guarantee)
  seg_cp        per-segment split conformal thresholds (ours)
Two groupings of players into quartiles: total playtime, and maximum character level.

Usage: python triage_study.py --config full --splits random,grouped --seeds 0,1,2,3,4
Writes results/triage_study_runs.csv and results/triage_study_segments.csv, log in logs/.
"""
import argparse
import logging
from datetime import datetime

import numpy as np
import pandas as pd

from conformal_triage import conformal_quantile, decide_band, evaluate
from deliverable1 import load_dataset
from reproduce import PRED_DIR, ROOT, setup_logging

log = logging.getLogger("triage_study")
EPS_H = [0.001, 0.0025, 0.005, 0.01, 0.02]
EPS_B = [0.1, 0.2, 0.3]
GROUPINGS = {"playtime": "Playtime", "level": "Max_level"}


def empirical_quantile(scores, eps):
    """(1 - eps) empirical quantile with no finite-sample correction."""
    return -np.inf if len(scores) == 0 else float(np.quantile(scores, 1 - eps))


def decide_sets(p_cal, y_cal, seg_cal, p, seg, eps_h, eps_b, per_segment, qfn=conformal_quantile):
    """Conformal-set decision: ban if only 'bot' is plausible, clear if only 'human', else review."""
    q_b = qfn(1 - p_cal[y_cal == 1], eps_b)
    bot_in = (1 - p) <= q_b
    human_in = np.zeros(len(p), bool)
    for g in (np.unique(seg_cal) if per_segment else [None]):
        cal_mask = (y_cal == 0) & ((seg_cal == g) if per_segment else True)
        test_mask = (seg == g) if per_segment else np.ones(len(p), bool)
        human_in[test_mask] = p[test_mask] <= qfn(p_cal[cal_mask], eps_h)
    return np.where(bot_in & ~human_in, 1, np.where(human_in & ~bot_in, -1, 0))


def decide_crc(p_cal, y_cal, p, eps_h, eps_b):
    """Conformal risk control (Angelopoulos et al. 2024), pooled over all players.

    Losses: false ban 1[ban & human] and missed bot 1[clear & bot], each bounded by 1. The target risks are
    eps * (class share), so the expected overall rate equals the per-class cap eps on average.
    """
    n = len(y_cal)
    hum, bot = np.sort(p_cal[y_cal == 0]), np.sort(p_cal[y_cal == 1])
    a_h, a_b = eps_h * len(hum) / n, eps_b * len(bot) / n
    # ban above lam: smallest lam with (#humans above lam + 1)/(n + 1) <= a_h
    k = int(np.ceil(len(hum) + 1 - a_h * (n + 1)))
    hi = -1.0 if k < 1 else hum[min(k, len(hum)) - 1]
    # clear below lam: largest lam with (#bots below lam + 1)/(n + 1) <= a_b
    j = int(np.floor(a_b * (n + 1) - 1))
    lo = -1.0 if j < 0 else bot[min(j, len(bot) - 1)]
    return np.where(p > hi, 1, np.where(p < lo, -1, 0))


def digitize(values_cal, values):
    edges = np.unique(np.quantile(values_cal, [0.25, 0.5, 0.75]))
    return np.digitize(values, edges), edges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="full")
    ap.add_argument("--splits", default="random,grouped")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--tag", default="triage_study")
    args = ap.parse_args()
    log_path = setup_logging(args.tag)
    log.info(f"Run started {datetime.now():%Y-%m-%d %H:%M:%S} | log {log_path.name} | config={args.config}")

    df = load_dataset()
    feat = {k: df[c].to_numpy(float) for k, c in GROUPINGS.items()}
    rows, seg_rows = [], []
    for split in args.splits.split(","):
        for seed in [int(s) for s in args.seeds.split(",")]:
            d = np.load(PRED_DIR / f"{args.config}_{split}_s{seed}_full.npz")
            y_cal, y_te = d["y_cal"], d["y_te"]
            p_cal, p_te, p_platt = d["cal_stack"], d["te_stack"], d["te_cal_stack"]
            for gname, values in feat.items():
                seg_cal, edges = digitize(values[d["cal_index"]], values[d["cal_index"]])
                seg_te = np.digitize(values[d["te_index"]], edges)
                names = [f"Q{i + 1}" for i in range(len(edges) + 1)]
                log.info(f"split={split} seed={seed} grouping={gname}: {len(edges) + 1} segments, edges {np.round(edges, 1).tolist()}")
                points = []
                for lo in np.round(np.arange(0.05, 0.80, 0.05), 2):          # fixed band of width 0.2, position swept
                    points.append(("band", np.nan, np.nan, round(float(lo), 2), decide_band(p_platt, lo, lo + 0.2)))
                for eh in EPS_H:
                    for eb in EPS_B:
                        points += [
                            ("class_cp", eh, eb, np.nan, decide_sets(p_cal, y_cal, seg_cal, p_te, seg_te, eh, eb, False)),
                            ("crc", eh, eb, np.nan, decide_crc(p_cal, y_cal, p_te, eh, eb)),
                            ("seg_quantile", eh, eb, np.nan, decide_sets(p_cal, y_cal, seg_cal, p_te, seg_te, eh, eb, True, empirical_quantile)),
                            ("seg_cp", eh, eb, np.nan, decide_sets(p_cal, y_cal, seg_cal, p_te, seg_te, eh, eb, True)),
                        ]
                for method, eh, eb, band_lo, dec in points:
                    summ, per = evaluate(dec, y_te, seg_te)
                    base = {"grouping": gname, "split": split, "seed": seed, "method": method, "eps_h": eh, "eps_b": eb, "band_lo": band_lo}
                    rows.append({**base, **summ})
                    for g, v in per.items():
                        seg_rows.append({**base, "segment": names[g], **v})
    out = ROOT / "results"
    pd.DataFrame(rows).to_csv(out / "triage_study_runs.csv", index=False)
    pd.DataFrame(seg_rows).to_csv(out / "triage_study_segments.csv", index=False)
    log.info(f"wrote {len(rows)} run rows and {len(seg_rows)} segment rows")
    log.info(f"Run finished {datetime.now():%Y-%m-%d %H:%M:%S}")


if __name__ == "__main__":
    main()
