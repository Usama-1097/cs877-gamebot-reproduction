"""CS877 Project Deliverable 1: load the Aion game bot dataset, summarise it,
and reproduce the paper's Random Forest accuracy baseline.

Paper: K & Sankaran (2026), "Generative AI-based approach for player behavior
analysis and gray area identification", Front. Artif. Intell. 9:1730018.
"""
from datetime import datetime
from pathlib import Path
import os
import platform

import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

SOURCE_URL = "https://ocslab.hksecurity.net/Datasets/game-bot-detection"
_HERE = Path(__file__).resolve().parent
# Where the extracted "1_1_Data Processing" folder lives. Set GAMEBOT_DATA_DIR to override.
_CANDIDATES = [
    Path(os.environ["GAMEBOT_DATA_DIR"]) if os.environ.get("GAMEBOT_DATA_DIR") else None,
    _HERE / "data" / "raw" / "extracted" / "1_1_Data Processing",
    _HERE.parent / "11) Game Bot Detection" / "1_1_Data Processing",
    Path.home() / "Downloads" / "11) Game Bot Detection" / "1_1_Data Processing",   # where the zip was extracted
]
DATA_DIR = next((p for p in _CANDIDATES if p is not None and p.is_dir()), _CANDIDATES[1])

# The five per-character feature tables released by the dataset authors.
FEATURE_FILES = [
    "(Data aggregation) - Results(Player information features)/(after) Player information features.csv",
    "(Frequency & ratio analysis) - Results/(after) Player actions features.csv",
    "(Data aggregation) - Results(group activities features)/(after) Group activities features.csv",
    "(Entropy analysis) - Results/(after) Social interaction diversity features.csv",
    "(Clustering) - Results/(after) Network measures features.csv",
]

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 12)


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def load_dataset():
    merged = None
    for name in FEATURE_FILES:
        part = pd.read_csv(DATA_DIR / name)
        print(f"  loaded {part.shape[0]:>6} rows x {part.shape[1]:>3} cols  <- {Path(name).name}")
        if merged is None:
            merged = part
        else:
            # Actor/A_Acc/Type repeat in every file; keep one copy.
            new_cols = [c for c in part.columns if c not in merged.columns]
            merged = merged.merge(part[["Actor"] + new_cols], on="Actor", how="inner", validate="1:1")
    # Move the label to the end.
    return merged[[c for c in merged.columns if c != "Type"] + ["Type"]]


def main():
    started = datetime.now()
    section(f"Run started: {started:%Y-%m-%d %H:%M:%S}")
    print(f"Python {platform.python_version()} | pandas {pd.__version__} | scikit-learn {sklearn.__version__}")
    print(f"Data source : {SOURCE_URL}")
    print("Obtained via: Dropbox download link on the page above (public, academic use)")
    print(f"Local path  : {DATA_DIR}")

    section("1. Loading and merging the five feature tables on Actor")
    df = load_dataset()

    section("2. Dataset summary")
    features = [c for c in df.columns if c not in ("Actor", "A_Acc", "Type")]
    print(f"Rows (characters): {df.shape[0]}")
    print(f"Columns          : {df.shape[1]}  ({len(features)} features + Actor, A_Acc, Type)")
    print(f"Missing values   : {int(df[features].isna().sum().sum())}")
    counts = df["Type"].value_counts()
    print("\nClass balance:")
    for label, n in counts.items():
        print(f"  {label:<6} {n:>6}  ({n / len(df):.1%})")

    section("3. First five rows")
    print(df.head(5))

    section("4. Summary statistics (first 8 features)")
    print(df[features[:8]].describe().T.round(2))

    section("5. Baseline: Random Forest, 10-fold stratified CV")
    # Paper reports RF accuracy 95.9% (Section 4.3.1, Table 11).
    X = df[features].fillna(0)
    y = (df["Type"] == "Bot").astype(int)
    rf = RandomForestClassifier(n_estimators=100, random_state=1, n_jobs=-1)
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=1)
    proba = cross_val_predict(rf, X, y, cv=cv, method="predict_proba")[:, 1]
    pred = (proba >= 0.5).astype(int)
    acc = accuracy_score(y, pred)
    print(f"{'Metric':<22}{'Paper (Table 11)':>18}{'Our run':>12}")
    print(f"{'Accuracy':<22}{'95.9%':>18}{acc:>12.2%}")
    print(f"{'ROC-AUC':<22}{'0.916':>18}{roc_auc_score(y, proba):>12.3f}")
    print(f"{'Macro F1':<22}{'0.91':>18}{f1_score(y, pred, average='macro'):>12.3f}")
    print(f"{'Bot recall':<22}{'-':>18}{(pred[y == 1] == 1).mean():>12.3f}")

    finished = datetime.now()
    section(f"Run finished: {finished:%Y-%m-%d %H:%M:%S}  (elapsed {(finished - started).total_seconds():.1f}s, no errors)")


if __name__ == "__main__":
    main()
