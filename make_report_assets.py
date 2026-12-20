"""Deliverable 3: every table, figure and quoted number of the Results and Discussion section, from results/.

    python make_report_assets.py

Writes results/report/T*.csv, results/report/report_numbers.json and figures/report/F*.png.
Inputs: results/runs.csv, results/triage_study_*.csv, results/cost_*.csv, results/preds/*.npz and the dataset.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from deliverable1 import load_dataset
from make_figures import PAPER

ROOT = Path(__file__).resolve().parent
RES, OUT, FIG = ROOT / "results", ROOT / "results" / "report", ROOT / "figures" / "report"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
EH, EB = 0.005, 0.2                      # headline operating point: 0.5% false-ban cap, 20% missed-bot cap
SEG = ["Q1", "Q2", "Q3", "Q4"]
LABEL = {"band": "Fixed band (Vinay & Sankaran)", "class_cp": "Class-conditional CP (Singh et al.)",
         "crc": "Conformal risk control (Angelopoulos et al.)", "seg_quantile": "Per-segment quantile (no correction)",
         "seg_cp": "Per-segment CP (ours)"}
COL = {"band": "#AEB6C4", "class_cp": "#2F6FBF", "crc": "#2E9E8F", "seg_quantile": "#F2B134", "seg_cp": "#E07A2E"}
INK = "#14213D"
N = {}                                   # every number quoted in the text

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#5B6475", "figure.facecolor": "white"})


def ms(s, pct=False, d=3):
    return f"{100 * s.mean():.2f} ± {100 * s.std():.2f}" if pct else f"{s.mean():.{d}f} ± {s.std():.{d}f}"


# ------------------------------------------------------------------ detection tables
def detection():
    r = pd.read_csv(RES / "runs.csv").drop_duplicates(["config", "split", "seed", "model"], keep="last")
    st = r[r.model == "stack"]
    pick = lambda cfg, split, seeds=None, model="stack": r[(r.config == cfg) & (r.split == split) & (r.model == model)
                                                          & (r.seed.isin(seeds) if seeds else True)]
    cols = [("accuracy", "Accuracy (%)", True), ("macro_f1", "Macro F1", False), ("roc_auc", "ROC-AUC", False),
            ("pr_auc", "PR-AUC", False), ("recall", "Bot recall", False), ("recall_at_1pct_fpr", "Recall @1% FPR", False)]
    rows = [{"Method": "Reported by Vinay & Sankaran (3 classes, Table 11)", "Seeds": "n/a", "Accuracy (%)": "95.98",
             "Macro F1": "0.90", "ROC-AUC": "0.915", "PR-AUC": "0.906", "Bot recall": "0.91*", "Recall @1% FPR": "n/r"}]
    spec = [("Reproduced pipeline: EGBAD + CTGAN + stack", pick("full", "random"), 5),
            ("Plain stack (RF + XGBoost + ANN)", pick("stack_only", "random"), 5),
            ("Random Forest alone", pick("stack_only", "random", model="rf"), 5),
            ("XGBoost alone", pick("stack_only", "random", model="xgb"), 5),
            ("Neural net alone", pick("stack_only", "random", model="ann"), 5),
            ("Reproduced pipeline, account-grouped split", pick("full", "grouped"), 5),
            ("Plain stack, account-grouped split", pick("stack_only", "grouped"), 5)]
    for name, d, n in spec:
        row = {"Method": name, "Seeds": str(len(d))}
        for c, lab, pct in cols:
            row[lab] = ms(d[c], pct)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "T1_detection.csv", index=False)

    full, plain = pick("full", "random"), pick("stack_only", "random")
    for key, d in {"full": full, "plain": plain, "full_g": pick("full", "grouped"), "plain_g": pick("stack_only", "grouped")}.items():
        for c in ["accuracy", "macro_f1", "roc_auc", "pr_auc", "recall", "precision", "recall_at_1pct_fpr", "f1"]:
            N[f"{key}_{c}"] = (d[c].mean(), d[c].std())
    N["n_seeds"] = len(full)
    paper = {"accuracy": .9598, "macro_f1": .90, "roc_auc": .915, "pr_auc": .906}
    for c, v in paper.items():
        m, s = N[f"full_{c}"]
        N[f"gap_{c}"] = (m - v, 100 * (m - v) / v, abs(m - v) / s)
    # paired differences (same seeds 0-2) for the ablations
    s3 = [0, 1, 2]
    abl = []
    for name, cfg in [("Full pipeline", "full"), ("Without CTGAN", "no_ctgan"), ("Without EGBAD", "no_egbad"),
                      ("Without both (plain stack)", "stack_only")]:
        d = pick(cfg, "random", s3)
        row = {"Configuration": name, "Seeds": str(len(d))}
        for c, lab in [("accuracy", "Accuracy (%)"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("recall", "Bot recall")]:
            row[lab] = ms(d[c], c == "accuracy")
            N[f"abl_{cfg}_{c}"] = (d[c].mean(), d[c].std())
        abl.append(row)
    d = pick("leak_before_split", "random", s3)
    abl.append({"Configuration": "CTGAN fitted on all data before the split (leak test)", "Seeds": str(len(d)),
                "Accuracy (%)": ms(d.accuracy, True), "ROC-AUC": ms(d.roc_auc), "PR-AUC": ms(d.pr_auc), "Bot recall": ms(d.recall)})
    for c in ["accuracy", "roc_auc", "pr_auc", "recall", "egbad_only_auc"]:
        N[f"leak_{c}"] = (d[c].mean(), d[c].std())
    N["egbad_alone_auc"] = (pick("full", "random")["egbad_only_auc"].mean(), pick("full", "random")["egbad_only_auc"].std())
    pd.DataFrame(abl).to_csv(OUT / "T2_ablation.csv", index=False)

    # CTGAN amount sweep
    sweep = {0.0: "no_ctgan", 0.25: "full_aug0.25", 0.5: "full_aug0.5", 1.0: "full"}
    sw = []
    for ratio, cfg in sweep.items():
        d = pick(cfg, "random", s3)
        sw.append({"ctgan_share": ratio, "seeds": len(d), "accuracy_mean": d.accuracy.mean(), "accuracy_sd": d.accuracy.std(),
                   "roc_auc_mean": d.roc_auc.mean(), "roc_auc_sd": d.roc_auc.std(), "pr_auc_mean": d.pr_auc.mean(),
                   "pr_auc_sd": d.pr_auc.std(), "recall_mean": d.recall.mean(), "recall_sd": d.recall.std()})
    sw = pd.DataFrame(sw)
    sw.to_csv(OUT / "T3_ctgan_sweep.csv", index=False)
    N["sweep"] = sw.set_index("ctgan_share")[["pr_auc_mean", "pr_auc_sd", "roc_auc_mean", "recall_mean"]].to_dict("index")

    # paired t-style check: how many seed-SDs separate full from plain (same seeds)
    a, b = pick("full", "random", s3).sort_values("seed"), pick("no_ctgan", "random", s3).sort_values("seed")
    diff = (a.pr_auc.values - b.pr_auc.values)
    N["pr_diff_full_vs_noctgan"] = (diff.mean(), diff.std(ddof=1), int((diff < 0).sum()))

    # Figure 2: detection vs paper and CTGAN sweep
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    names = ["Accuracy", "Macro F1", "ROC-AUC", "PR-AUC"]
    keys = ["accuracy", "macro_f1", "roc_auc", "pr_auc"]
    x = np.arange(4)
    ax[0].bar(x - 0.27, [paper[k] for k in keys], 0.27, color="#AEB6C4", label="Reported by Vinay & Sankaran")
    ax[0].bar(x, [N[f"full_{k}"][0] for k in keys], 0.27, yerr=[N[f"full_{k}"][1] for k in keys], capsize=3, color="#2F6FBF",
              label="Reproduced pipeline (ours, 5 seeds)")
    ax[0].bar(x + 0.27, [N[f"plain_{k}"][0] for k in keys], 0.27, yerr=[N[f"plain_{k}"][1] for k in keys], capsize=3,
              color="#E07A2E", label="Plain stack (ours, 5 seeds)")
    ax[0].set_xticks(x, names)
    ax[0].set_ylim(0.75, 1.0)
    ax[0].set_ylabel("Test-split score\n(higher is better)")
    ax[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    ax[0].set_title("(a) Paper vs reproduction", fontsize=11)
    for k, c, mk in [("pr_auc", "#E07A2E", "o"), ("roc_auc", "#2F6FBF", "s")]:
        ax[1].errorbar(100 * sw.ctgan_share, sw[f"{k}_mean"], yerr=sw[f"{k}_sd"], marker=mk, color=c, capsize=3,
                       label=k.replace("_", "-").upper())
    ax[1].set_xlabel("Synthetic bots added (% of the bot-human gap)")
    ax[1].set_ylabel("Test-split score\n(higher is better)")
    ax[1].set_title("(b) Sensitivity to CTGAN augmentation", fontsize=11)
    ax[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "F1_detection.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ triage tables
def triage():
    runs = pd.read_csv(RES / "triage_study_runs.csv")
    seg = pd.read_csv(RES / "triage_study_segments.csv")
    op = lambda d, m: d[(d.method == m) & (np.isclose(d.band_lo, 0.45) if m == "band" else (np.isclose(d.eps_h, EH) & np.isclose(d.eps_b, EB)))]

    def block(grouping, split):
        out = {}
        for m in LABEL:
            r, s = op(runs[(runs.grouping == grouping) & (runs.split == split)], m), op(seg[(seg.grouping == grouping) & (seg.split == split)], m)
            segm = s.groupby("segment").false_ban_rate.mean().reindex(SEG)
            segsd = s.groupby("segment").false_ban_rate.std().reindex(SEG)
            out[m] = {"review": (r.review_rate.mean(), r.review_rate.std()), "fb": (r.false_ban_rate.mean(), r.false_ban_rate.std()),
                      "missed": (r.missed_bot_rate.mean(), r.missed_bot_rate.std()), "seg_mean": segm.tolist(), "seg_sd": segsd.tolist(),
                      "worst": float(segm.max()), "auto_err": (r.auto_error_rate.mean(), r.auto_error_rate.std())}
        return out
    B = {(g, s): block(g, s) for g in ("playtime", "level") for s in ("random", "grouped")}
    N["tri"] = {f"{g}_{s}": v for (g, s), v in B.items()}

    rows = []
    for m in LABEL:
        b = B[("playtime", "random")][m]
        rows.append({"Method": LABEL[m], "Review (%)": ms(pd.Series([b["review"][0]]), True).split(" ")[0] + f" ± {100 * b['review'][1]:.2f}",
                     **{f"False bans {q} (%)": f"{100 * v:.2f}" for q, v in zip(SEG, b["seg_mean"])},
                     "Worst segment (%)": f"{100 * b['worst']:.2f}", "All humans (%)": f"{100 * b['fb'][0]:.2f}",
                     "Missed bots (%)": f"{100 * b['missed'][0]:.1f}"})
    pd.DataFrame(rows).to_csv(OUT / "T4_triage_playtime_random.csv", index=False)

    rows = []
    for g in ("playtime", "level"):
        for s in ("random", "grouped"):
            for m in ("band", "class_cp", "seg_quantile", "seg_cp"):
                b = B[(g, s)][m]
                rows.append({"Grouping": {"playtime": "Total playtime", "level": "Maximum level"}[g],
                             "Split": {"random": "Random", "grouped": "By account"}[s], "Method": LABEL[m],
                             "Review (%)": f"{100 * b['review'][0]:.1f}", "Worst segment false bans (%)": f"{100 * b['worst']:.2f}",
                             "Missed bots (%)": f"{100 * b['missed'][0]:.1f}"})
    pd.DataFrame(rows).to_csv(OUT / "T5_triage_generality.csv", index=False)

    # epsilon sensitivity: realised worst segment mean vs target, and review load
    eps_rows, valid = [], {}
    for m in ("class_cp", "seg_quantile", "seg_cp"):
        for eh in sorted(runs.eps_h.dropna().unique()):
            cells, review = [], []
            for g in ("playtime", "level"):
                for s in ("random", "grouped"):
                    sd = seg[(seg.grouping == g) & (seg.split == s) & (seg.method == m) & np.isclose(seg.eps_h, eh) & np.isclose(seg.eps_b, EB)]
                    mean_by_seg = sd.groupby("segment").false_ban_rate.mean()
                    cells += mean_by_seg.tolist()
                    review.append(runs[(runs.grouping == g) & (runs.split == s) & (runs.method == m) & np.isclose(runs.eps_h, eh)
                                       & np.isclose(runs.eps_b, EB)].review_rate.mean())
            cells = np.array(cells)
            eps_rows.append({"method": m, "eps_h": eh, "worst_segment_mean": cells.max(), "mean_segment": cells.mean(),
                             "share_cells_within_cap": float((cells <= eh).mean()), "review_rate": float(np.mean(review))})
    eps = pd.DataFrame(eps_rows)
    eps.to_csv(OUT / "T6_epsilon_sensitivity.csv", index=False)
    N["valid"] = {m: float(((eps[eps.method == m].share_cells_within_cap * 16).sum()) / (16 * 5)) for m in ("class_cp", "seg_quantile", "seg_cp")}
    N["eps"] = {f"{m}|{eh:g}": v for (m, eh), v in eps.set_index(["method", "eps_h"]).to_dict("index").items()}

    # Figure 3: per-segment false bans for the headline setting (playtime, random split)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [1.15, 1]})
    methods = ["band", "class_cp", "seg_quantile", "seg_cp"]
    w = 0.2
    for j, m in enumerate(methods):
        b = B[("playtime", "random")][m]
        ax[0].bar(np.arange(4) + (j - 1.5) * w, 100 * np.array(b["seg_mean"]), w, yerr=100 * np.array(b["seg_sd"]), capsize=2,
                  color=COL[m], label=LABEL[m] + f" · review {100 * b['review'][0]:.1f}%")
    ax[0].axhline(100 * EH, color=INK, ls="--", lw=1.3, label="Cap ε = 0.5%")
    ax[0].set_xticks(range(4), ["Q1 (light)", "Q2", "Q3", "Q4 (heavy)"])
    ax[0].set_xlabel("Players by total playtime (quartile)")
    ax[0].set_ylabel("Innocent players auto-banned (%)\n(lower is better)")
    ax[0].set_ylim(0, 3.6)
    ax[0].legend(fontsize=7, frameon=False, loc="upper left")
    ax[0].set_title("(a) False bans per playtime segment", fontsize=11)
    # trade-off curves: worst segment mean vs review load
    for m in ["band", "class_cp", "seg_quantile", "seg_cp"]:
        pts = []
        sub = runs[(runs.grouping == "playtime") & (runs.split == "random") & (runs.method == m)]
        sseg = seg[(seg.grouping == "playtime") & (seg.split == "random") & (seg.method == m)]
        keys = sub.band_lo.unique() if m == "band" else sub[np.isclose(sub.eps_b, EB)].eps_h.unique()
        for k in keys:
            if m == "band":
                rr, ss = sub[np.isclose(sub.band_lo, k)], sseg[np.isclose(sseg.band_lo, k)]
            else:
                rr = sub[np.isclose(sub.eps_h, k) & np.isclose(sub.eps_b, EB)]
                ss = sseg[np.isclose(sseg.eps_h, k) & np.isclose(sseg.eps_b, EB)]
            pts.append((100 * rr.review_rate.mean(), 100 * ss.groupby("segment").false_ban_rate.mean().max()))
        pts.sort()
        if m == "band":
            ax[1].scatter(*zip(*pts), marker="x", s=14, color=COL[m], label=LABEL[m] + " (position swept)")
        else:
            ax[1].plot(*zip(*pts), marker="o", ms=4, color=COL[m], label=LABEL[m])
    ax[1].axhline(100 * EH, color=INK, ls="--", lw=1.3)
    ax[1].set_xlabel("Players sent to human review (%)")
    ax[1].set_ylabel("Worst-segment false bans (%)\n(lower is better)")
    ax[1].set_ylim(0, 3.6)
    ax[1].set_xlim(0, 16)
    ax[1].set_title("(b) Review load vs worst-segment false bans", fontsize=11)
    fig.tight_layout()
    ax[1].legend(fontsize=7, frameon=False, loc="upper right")
    fig.savefig(FIG / "F2_triage.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # Figure 4: realised vs target cap
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for m in ("class_cp", "seg_quantile", "seg_cp"):
        e = eps[eps.method == m]
        ax.plot(100 * e.eps_h, 100 * e.worst_segment_mean, marker="o", color=COL[m], label=LABEL[m])
    lim = 100 * eps.eps_h.max()
    ax.plot([0, lim], [0, lim], color=INK, ls="--", lw=1.2, label="Target = realised")
    ax.set_xlabel("Target cap on false bans of innocent players (%)")
    ax.set_ylabel("Worst-segment false bans (%)\n(lower is better)")
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("Realised vs target false-ban rate\n(16 segment settings per point)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "F3_validity.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ cost
def cost():
    c = pd.read_csv(RES / "cost_benchmark.csv")
    f = pd.read_csv(RES / "cost_from_logs.csv")
    g = lambda cfg, col: f[(f.config == cfg) & (f.split == "random")][col]
    pipe = [("CTGAN fit and sampling (GPU)", "full", "ctgan_s"), ("EGBAD training (GPU)", "full", "egbad_s"),
            ("Stack training inside the full pipeline (GPU+CPU)", "full", "stack_s"), ("Stack training without CTGAN/EGBAD", "stack_only", "stack_s")]
    rows = []
    for _, r in c.iterrows():
        rows.append({"Component": r.component, "Training (s)": "-" if pd.isna(r.train_s_mean) else f"{r.train_s_mean:.1f} ± {r.train_s_sd:.1f}",
                     "Batch inference (ms per 1000 players)": f"{r.infer_ms_per_1000:.2f}",
                     "Single-player latency (ms)": "-" if pd.isna(r.infer_ms_single) else f"{r.infer_ms_single:.1f}",
                     "Model size (MB)": "-" if pd.isna(r.model_mb) else f"{r.model_mb:.1f}", "Parameters / nodes": f"{int(r.n_parameters):,}"})
    for name, cfg, col in pipe:
        rows.append({"Component": name + " [5-seed log]", "Training (s)": f"{g(cfg, col).mean():.0f} ± {g(cfg, col).std():.0f}",
                     "Batch inference (ms per 1000 players)": "-", "Single-player latency (ms)": "-", "Model size (MB)": "-", "Parameters / nodes": "-"})
    pd.DataFrame(rows).to_csv(OUT / "T7_cost.csv", index=False)
    N["cost"] = {r.component: r._asdict() for r in c.itertuples(index=False)}
    N["cost_log"] = {n: (g(cfg, col).mean(), g(cfg, col).std()) for n, cfg, col in pipe}
    N["full_run_s"] = (g("full", "run_s").mean(), g("full", "run_s").std())
    N["plain_run_s"] = (g("stack_only", "run_s").mean(), g("stack_only", "run_s").std())


# ------------------------------------------------------------------ error analysis
def errors():
    df = load_dataset()
    feats = [c for c in df.columns if c not in ("Actor", "A_Acc", "Type")]
    L = np.log1p(df[feats].to_numpy(float))
    rows, per_seg = [], []
    cau, mis, hum_ok, hum_ban = [], [], [], []
    for seed in range(5):
        d = np.load(ROOT / "results" / "preds" / f"full_random_s{seed}_full.npz")
        idx, y, p = d["te_index"], d["y_te"], d["te_cal_stack"]
        cau.append(idx[(y == 1) & (p >= .5)])
        mis.append(idx[(y == 1) & (p < .5)])
        hum_ok.append(idx[(y == 0) & (p <= .65)])
        hum_ban.append(idx[(y == 0) & (p > .65)])
    cau, mis, hum_ok, hum_ban = map(np.concatenate, (cau, mis, hum_ok, hum_ban))
    N["err"] = {"caught": len(cau), "missed": len(mis), "banned_humans": len(hum_ban), "other_humans": len(hum_ok)}

    def cohen(a, b):
        sa, sb = L[a].std(0, ddof=1), L[b].std(0, ddof=1)
        sp = np.sqrt((sa ** 2 + sb ** 2) / 2) + 1e-9
        return (L[a].mean(0) - L[b].mean(0)) / sp

    d_miss = cohen(mis, cau)
    d_mh = cohen(mis, hum_ok)
    d_ban = cohen(hum_ban, hum_ok)
    raw = df[feats].to_numpy(float)
    table = []
    for i in np.argsort(-np.abs(d_miss))[:8]:
        table.append({"Feature": feats[i], "Median, caught bots": np.median(raw[cau, i]), "Median, missed bots": np.median(raw[mis, i]),
                      "Median, cleared humans": np.median(raw[hum_ok, i]), "d (missed vs caught)": d_miss[i], "d (missed vs humans)": d_mh[i]})
    et = pd.DataFrame(table)
    et.to_csv(OUT / "T8_missed_bots.csv", index=False)
    N["miss_top"] = table[:4]
    N["miss_mean_abs_d_vs_humans"] = float(np.mean(np.abs(d_mh)))
    N["miss_mean_abs_d_vs_caught"] = float(np.mean(np.abs(d_miss)))
    ban_top = [{"feature": feats[i], "d": d_ban[i], "median_banned": float(np.median(raw[hum_ban, i])),
                "median_other": float(np.median(raw[hum_ok, i]))} for i in np.argsort(-np.abs(d_ban))[:5]]
    N["ban_top"] = ban_top
    pd.DataFrame(ban_top).to_csv(OUT / "T9_false_ban_features.csv", index=False)

    # missed-bot rate by playtime and level quartile (random split, threshold 0.5)
    for gname, col in (("playtime", "Playtime"), ("level", "Max_level")):
        v = df[col].to_numpy(float)
        rec = {}
        for seed in range(5):
            d = np.load(ROOT / "results" / "preds" / f"full_random_s{seed}_full.npz")
            idx, y, p, cal = d["te_index"], d["y_te"], d["te_cal_stack"], d["cal_index"]
            seg = np.digitize(v[idx], np.unique(np.quantile(v[cal], [.25, .5, .75])))
            for q in range(4):
                m = (seg == q) & (y == 1)
                rec.setdefault(q, []).append(float((p[m] < .5).mean()))
        per_seg.append({"grouping": gname, **{SEG[q]: (np.mean(v_), np.std(v_, ddof=1)) for q, v_ in rec.items()}})
    N["missed_by_seg"] = per_seg
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    top = np.argsort(-np.abs(d_miss))[:10][::-1]
    ax.barh([feats[i] for i in top], [d_miss[i] for i in top], color="#E07A2E", label="Missed bots vs caught bots")
    ax.barh([feats[i] for i in top], [d_mh[i] for i in top], color="#2F6FBF", height=0.35, label="Missed bots vs cleared humans")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("Standardised difference (Cohen's d on log1p features)")
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "F4_missed_bots.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    detection()
    triage()
    cost()
    errors()
    (OUT / "report_numbers.json").write_text(json.dumps(N, indent=1, default=lambda o: o if not isinstance(o, np.generic) else o.item()), encoding="utf-8")
    print("wrote", sorted(p.name for p in OUT.iterdir()), sorted(p.name for p in FIG.iterdir()))


if __name__ == "__main__":
    main()
