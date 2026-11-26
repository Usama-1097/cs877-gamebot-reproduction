"""Tables and charts for the Deliverable 2 slides, built only from results/ (our own runs)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

# Paper, Table 11 "Proposed (RF+XGB+ANN -> LR)" row and RF row.
PAPER = {
    "stack": {"accuracy": 0.9598, "precision": 0.94, "recall": 0.91, "f1": 0.90, "roc_auc": 0.915, "pr_auc": 0.906},
    "rf": {"accuracy": 0.959, "precision": 0.93, "recall": 0.89, "f1": 0.91, "roc_auc": 0.916, "pr_auc": 0.901},
    "ann": {"accuracy": 0.939, "precision": 0.91, "recall": 0.86, "f1": 0.88, "roc_auc": 0.878, "pr_auc": 0.860},
    "rf_ann_vote": {"accuracy": 0.951, "precision": 0.92, "recall": 0.88, "f1": 0.90, "roc_auc": 0.912, "pr_auc": 0.895},
    "xgb": {"accuracy": 0.947, "precision": 0.92, "recall": 0.90, "f1": 0.91, "roc_auc": 0.910, "pr_auc": 0.892},
}
METRICS = ["accuracy", "precision", "recall", "f1", "macro_precision", "macro_recall", "macro_f1",
           "roc_auc", "pr_auc", "recall_at_1pct_fpr"]
# Our two readings of the paper's precision / recall / F1: macro-averaged (abstract says "macro F1") and bot class.
READINGS = [("accuracy", "accuracy"), ("precision", "macro_precision"), ("recall", "macro_recall"),
            ("f1", "macro_f1"), ("roc_auc", "roc_auc"), ("pr_auc", "pr_auc"),
            ("precision", "precision"), ("recall", "recall"), ("f1", "f1")]

INK, PAPER_BG, MUTED = "#14213D", "#F7F5F0", "#5B6475"
C_PAPER, C_RANDOM, C_GROUPED, C_LEAK = "#AEB6C4", "#2F6FBF", "#14213D", "#D9622B"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 20, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": PAPER_BG, "axes.facecolor": PAPER_BG, "savefig.facecolor": PAPER_BG,
})


def add_macro_metrics(runs):
    """The paper never says how P/R/F1 are averaged; its abstract calls the F1 'macro'. Recompute
    macro-averaged precision and recall from the saved test predictions (same threshold 0.5)."""
    from sklearn.metrics import precision_score, recall_score
    mp, mr = [], []
    for r in runs.itertuples():
        path = RES / "preds" / f"{r.config}_{r.split}_s{r.seed}_full.npz"
        if not path.exists():
            mp.append(np.nan); mr.append(np.nan); continue
        d = np.load(path)
        y, pred = d["y_te"], (d[f"te_cal_{r.model}"] >= 0.5).astype(int)
        mp.append(precision_score(y, pred, average="macro")); mr.append(recall_score(y, pred, average="macro"))
    runs["macro_precision"], runs["macro_recall"] = mp, mr
    return runs


def summarise():
    runs = pd.read_csv(RES / "runs.csv")
    runs = runs.drop_duplicates(subset=["config", "split", "seed", "model"], keep="last")
    runs = add_macro_metrics(runs)
    g = runs.groupby(["config", "split", "model"])
    summ = g[METRICS + ["review_rate", "false_ban_rate", "missed_bot_rate", "egbad_only_auc", "account_overlap"]].agg(["mean", "std"])
    summ["n_seeds"] = g.size()
    summ.to_csv(RES / "summary_by_config.csv")

    # Slide 3: paper vs ours on the paper's protocol (random stratified split), full pipeline.
    rows = []
    for model in ["rf", "ann", "rf_ann_vote", "xgb", "stack"]:
        sub = runs[(runs.config == "full") & (runs.split == "random") & (runs.model == model)]
        if sub.empty:
            continue
        for paper_key, ours_key in READINGS:
            ours, sd, paper = sub[ours_key].mean(), sub[ours_key].std(), PAPER[model][paper_key]
            rows.append({"model": model, "metric": ours_key, "paper": paper, "ours_mean": ours, "ours_std": sd,
                         "n_seeds": len(sub), "abs_gap": ours - paper, "pct_gap": 100 * (ours - paper) / paper,
                         "gap_in_seed_sd": (ours - paper) / sd if sd > 0 else np.nan})
    rep = pd.DataFrame(rows)
    rep.to_csv(RES / "reproduction_vs_paper.csv", index=False)
    return runs, summ, rep


def fig_protocols(runs):
    """Same stack, three evaluation protocols, vs the paper's reported numbers."""
    metrics = [("accuracy", "Accuracy"), ("macro_f1", "Macro F1"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]
    paper = dict(PAPER["stack"], macro_f1=PAPER["stack"]["f1"])
    series = [("Paper (Table 11)", None, C_PAPER, "D"),
              ("Ours: random split (paper's protocol)", ("full", "random"), C_RANDOM, "o"),
              ("Ours: account-grouped split", ("full", "grouped"), C_GROUPED, "s"),
              ("Ours: CTGAN before split (leak)", ("leak_before_split", "random"), C_LEAK, "^")]
    fig, ax = plt.subplots(figsize=(16, 7.2))
    offsets = np.linspace(-0.27, 0.27, len(series))
    for (label, key, color, marker), off in zip(series, offsets):
        xs, ys, es = [], [], []
        for i, (m, _) in enumerate(metrics):
            if key is None:
                v, e = paper[m], 0
            else:
                sub = runs[(runs.config == key[0]) & (runs.split == key[1]) & (runs.model == "stack")]
                if sub.empty:
                    continue
                v, e = sub[m].mean(), sub[m].std() if len(sub) > 1 else 0
            xs.append(i + off); ys.append(v); es.append(e)
        if xs:
            ax.errorbar(xs, ys, yerr=es, fmt=marker, ms=15, color=color, ecolor=color, capsize=6, lw=2, label=label)
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 16), ha="center", fontsize=15, color=INK)
    ax.set_xticks(range(len(metrics)), [t for _, t in metrics])
    ax.set_ylim(0.6, 1.02)
    ax.set_ylabel("Score (stacked ensemble, test set)")
    ax.grid(axis="y", color="#D9D6CE", lw=1)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", fontsize=16, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "protocols.png", dpi=100)
    plt.close(fig)


def fig_segments(eps_h=0.005, eps_b=0.2, split="random"):
    seg = pd.read_csv(RES / "conformal_segments_full.csv")
    runs = pd.read_csv(RES / "conformal_runs_full.csv")
    names = ["Q1 light", "Q2", "Q3", "Q4 heavy"]
    methods = [("paper band [0.45,0.65]", "Paper’s fixed band", C_PAPER),
               ("pooled CP", "Class-conditional CP", C_RANDOM),
               ("segment CP", "Ours: per-segment CP", C_LEAK)]
    fig, ax = plt.subplots(figsize=(10.6, 6.6))
    w = 0.27

    def pick(d, key):
        d = d[(d.split == split) & (d.method == key)]
        return d if key == "paper band [0.45,0.65]" else d[np.isclose(d.eps_h, eps_h) & np.isclose(d.eps_b, eps_b)]

    for j, (key, label, color) in enumerate(methods):
        agg = pick(seg, key).groupby("segment")["false_ban_rate"].agg(["mean", "std"]).reindex(names)
        review = pick(runs, key)["review_rate"].mean()
        x = np.arange(len(names)) + (j - 1) * w
        ax.bar(x, 100 * agg["mean"], w, yerr=100 * agg["std"].fillna(0), color=color, capsize=4,
               label=f"{label} · review {100 * review:.1f}%", error_kw={"ecolor": INK, "lw": 1.2})
        for xi, v, e in zip(x, agg["mean"], agg["std"].fillna(0)):
            ax.annotate(f"{100 * v:.2f}", (xi, 100 * (v + e)), textcoords="offset points", xytext=(0, 4),
                        ha="center", fontsize=15, color=INK)
    ax.axhline(100 * eps_h, color=INK, ls="--", lw=2, label=f"Cap ε_h = {100 * eps_h:g}% in every segment")
    ax.set_xticks(range(len(names)), ["Light\n(Q1)", "Q2", "Q3", "Heavy\n(Q4)"])
    ax.set_xlabel("Players by total playtime (quartiles)")
    ax.set_ylabel("Innocent players auto-banned (%)")
    ax.grid(axis="y", color="#D9D6CE", lw=1)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=17, frameon=False)
    ax.set_ylim(0, 3.7)
    fig.tight_layout()
    fig.savefig(FIG / f"segments_{split}.png", dpi=100)
    plt.close(fig)


def main():
    runs, summ, rep = summarise()
    pd.set_option("display.width", 220)
    print(rep.round(4).to_string(index=False))
    fig_protocols(runs)
    if (RES / "conformal_segments_full.csv").exists():
        for split in ("random", "grouped"):
            fig_segments(split=split)
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
