"""Novelty: segment-conditional conformal triage, replacing the paper's fixed 0.45-0.65 gray zone.

The paper sends a player to a human moderator when the calibrated bot probability p is in [0.45, 0.65],
auto-bans above 0.65 and clears below 0.45. Those cut-offs are hand-picked: nothing bounds how many
innocent players get auto-banned, overall or within any player segment.

Here a moderator sets two caps instead:
    eps_h  = max share of innocent (human) players who are auto-banned, guaranteed in EVERY segment g
    eps_b  = max share of bots that are auto-cleared (overall)
Split conformal prediction on the held-out calibration set (never used for training) turns the caps into
thresholds.  With nonconformity score s(x, c) = 1 - p_hat(c | x):
    q_h[g] = ceil((n_hg + 1)(1 - eps_h))-th smallest  s(x_i, human)  over calibration humans in segment g
    q_b    = ceil((n_b  + 1)(1 - eps_b))-th smallest  s(x_i, bot)    over calibration bots
    Gamma(x) = { c : s(x, c) <= q_c }
    Gamma = {bot} -> auto-ban,   Gamma = {human} -> auto-clear,   otherwise (both / empty) -> human review
Guarantee (exchangeable calibration and test players):  P(auto-ban | human, segment g) <= eps_h  for every g.

Compared against:  (1) the paper's fixed band on Platt-calibrated p,
                   (2) pooled class-conditional (Mondrian) conformal, as in Singh et al. (arXiv 2607.27143, 2026).
Segments: quartiles of total playtime (the paper's Sec 5.11 fairness proxy), cut on the calibration set.

Usage: .venv\\Scripts\\python.exe conformal_triage.py --config full --splits random,grouped --seeds 0,1,2,3,4
"""
import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from deliverable1 import load_dataset
from reproduce import PRED_DIR, ROOT, setup_logging

log = logging.getLogger("conformal")
SEG_NAMES = ["Q1 light", "Q2", "Q3", "Q4 heavy"]


def conformal_quantile(scores, eps):
    """ceil((n+1)(1-eps))-th smallest score; +inf when n is too small to certify eps (class never excluded)."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - eps)))
    return np.inf if k > n or n == 0 else float(np.sort(scores)[k - 1])


def decide_conformal(p_cal, y_cal, seg_cal, p, seg, eps_h, eps_b, per_segment=True):
    """Returns +1 auto-ban, 0 review, -1 auto-clear. p = bot score (any monotone transform works)."""
    q_b = conformal_quantile(1 - p_cal[y_cal == 1], eps_b)
    in_b = (1 - p) <= q_b
    in_h = np.zeros(len(p), bool)
    groups = np.unique(seg_cal) if per_segment else [None]
    for g in groups:
        cal_mask = (y_cal == 0) & ((seg_cal == g) if per_segment else True)
        test_mask = (seg == g) if per_segment else np.ones(len(p), bool)
        q_h = conformal_quantile(p_cal[cal_mask], eps_h)     # s(x, human) = 1 - (1 - p) = p
        in_h[test_mask] = p[test_mask] <= q_h
    return np.where(in_b & ~in_h, 1, np.where(in_h & ~in_b, -1, 0))


def decide_band(p_calibrated, lo=0.45, hi=0.65):
    return np.where(p_calibrated > hi, 1, np.where(p_calibrated < lo, -1, 0))


def evaluate(decision, y, seg):
    humans, bots = y == 0, y == 1
    out = {
        "review_rate": float((decision == 0).mean()),
        "false_ban_rate": float(((decision == 1) & humans).sum() / humans.sum()),
        "missed_bot_rate": float(((decision == -1) & bots).sum() / bots.sum()),
        "auto_error_rate": float((((decision == 1) & humans) | ((decision == -1) & bots)).sum() / len(y)),
    }
    per = {}
    for g in np.unique(seg):
        m = seg == g
        per[int(g)] = {
            "false_ban_rate": float(((decision == 1) & humans & m).sum() / max(1, (humans & m).sum())),
            "missed_bot_rate": float(((decision == -1) & bots & m).sum() / max(1, (bots & m).sum())),
            "review_rate": float((decision[m] == 0).mean()),
            "n_humans": int((humans & m).sum()), "n_bots": int((bots & m).sum()),
        }
    out["worst_segment_false_ban"] = max(v["false_ban_rate"] for v in per.values())
    return out, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="full")
    ap.add_argument("--splits", default="random,grouped")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--eps-h", default="0.0025,0.005,0.01", help="caps on the auto-ban rate of humans")
    ap.add_argument("--eps-b", default="0.10,0.20,0.30", help="caps on the auto-clear rate of bots")
    ap.add_argument("--subsample", type=float, default=1.0)
    ap.add_argument("--tag", default="conformal")
    args = ap.parse_args()
    data_key = "full" if args.subsample >= 1 else f"sub{args.subsample:g}"

    log_path = setup_logging(args.tag)
    log.info("=" * 78)
    log.info(f"Run started {datetime.now():%Y-%m-%d %H:%M:%S} | log file {log_path.name}")
    log.info(f"Conformal triage on stack scores from config={args.config}, data={data_key}")
    log.info("=" * 78)

    df = load_dataset()
    if args.subsample < 1:
        df = df.groupby("Type", group_keys=False).sample(frac=args.subsample, random_state=0).reset_index(drop=True)
    playtime = df["Playtime"].to_numpy(dtype=float)

    eps_h_list = [float(e) for e in args.eps_h.split(",")]
    eps_b_list = [float(e) for e in args.eps_b.split(",")]
    rows, seg_rows = [], []
    for split in args.splits.split(","):
        for seed in [int(s) for s in args.seeds.split(",")]:
            path = PRED_DIR / f"{args.config}_{split}_s{seed}_{data_key}.npz"
            if not path.exists():
                log.info(f"missing {path.name}, skipped")
                continue
            d = np.load(path)
            y_cal, y_te = d["y_cal"], d["y_te"]
            p_cal, p_te, p_te_platt = d["cal_stack"], d["te_stack"], d["te_cal_stack"]
            edges = np.quantile(playtime[d["cal_index"]], [0.25, 0.5, 0.75])
            seg_cal = np.digitize(playtime[d["cal_index"]], edges)
            seg_te = np.digitize(playtime[d["te_index"]], edges)

            methods = {"paper band [0.45,0.65]": decide_band(p_te_platt)}
            for eh in eps_h_list:
                for eb in eps_b_list:
                    tag = f"eps_h={eh:g}, eps_b={eb:g}"
                    methods[f"pooled CP ({tag})"] = decide_conformal(p_cal, y_cal, seg_cal, p_te, seg_te, eh, eb, per_segment=False)
                    methods[f"segment CP ({tag})"] = decide_conformal(p_cal, y_cal, seg_cal, p_te, seg_te, eh, eb, per_segment=True)
            for name, dec in methods.items():
                summ, per = evaluate(dec, y_te, seg_te)
                kind = name.split(" (")[0]
                eh = eb = np.nan
                if "eps_h=" in name:
                    eh = float(name.split("eps_h=")[1].split(",")[0]); eb = float(name.split("eps_b=")[1].rstrip(")"))
                rows.append({"split": split, "seed": seed, "method": kind, "eps_h": eh, "eps_b": eb, **summ})
                for g, v in per.items():
                    seg_rows.append({"split": split, "seed": seed, "method": kind, "eps_h": eh, "eps_b": eb,
                                     "segment": SEG_NAMES[g], **v})
            log.info(f"--- split={split} seed={seed}: {len(y_te)} test players ({int(y_te.sum())} bots); "
                     f"playtime cut points {np.round(edges / 3600, 1).tolist()} h")
            for name in ["paper band [0.45,0.65]", "pooled CP (eps_h=0.005, eps_b=0.2)", "segment CP (eps_h=0.005, eps_b=0.2)"]:
                if name in methods:
                    s, per = evaluate(methods[name], y_te, seg_te)
                    log.info(f"    {name:<38} review {s['review_rate']:6.1%} | false-ban {s['false_ban_rate']:.2%} "
                             f"(worst segment {s['worst_segment_false_ban']:.2%}) | missed bots {s['missed_bot_rate']:.1%}")

    res, seg = pd.DataFrame(rows), pd.DataFrame(seg_rows)
    out_dir = ROOT / "results"
    res.to_csv(out_dir / f"conformal_runs_{data_key}.csv", index=False)
    seg.to_csv(out_dir / f"conformal_segments_{data_key}.csv", index=False)

    keys = ["split", "method", "eps_h", "eps_b"]
    agg = res.groupby(keys, dropna=False)[["review_rate", "false_ban_rate", "worst_segment_false_ban",
                                           "missed_bot_rate", "auto_error_rate"]].agg(["mean", "std"])
    log.info("Mean (std) over seeds:")
    for line in agg.to_string(float_format=lambda v: f"{v:.4f}").splitlines():
        log.info("  " + line)
    # validity check: share of (seed, segment) cells whose realized human auto-ban rate is within the cap
    cp = seg[seg["method"] != "paper band [0.45,0.65]"].copy()
    cp["within_cap"] = cp["false_ban_rate"] <= cp["eps_h"]
    val = cp.groupby(["split", "method", "eps_h"])["within_cap"].mean()
    log.info("Share of (seed x segment) cells with false-ban rate <= eps_h:")
    for line in val.to_string().splitlines():
        log.info("  " + line)
    log.info(f"Run finished {datetime.now():%Y-%m-%d %H:%M:%S} -> results/conformal_runs_{data_key}.csv, "
             f"results/conformal_segments_{data_key}.csv")


if __name__ == "__main__":
    main()
