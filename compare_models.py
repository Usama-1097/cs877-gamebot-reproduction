"""Compare several classifiers on the Aion bot dataset using the same
10-fold stratified CV folds as deliverable1.py."""
from datetime import datetime
import time
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from deliverable1 import load_dataset

warnings.filterwarnings("ignore")
SEED = 1
BOT_RATIO = 43489 / 6250  # humans per bot, for class weighting


def models():
    return {
        "Always 'Human' (dummy)": DummyClassifier(strategy="most_frequent"),
        "Naive Bayes": make_pipeline(QuantileTransformer(output_distribution="normal"), GaussianNB()),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Decision Tree": DecisionTreeClassifier(min_samples_leaf=5, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
        "Random Forest (balanced)": RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                           min_samples_leaf=2, random_state=SEED, n_jobs=-1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "Neural Net (MLP 128-64)": make_pipeline(QuantileTransformer(output_distribution="normal"),
                                                 MLPClassifier((128, 64), early_stopping=True, random_state=SEED)),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8,
                                 colsample_bytree=0.8, random_state=SEED, n_jobs=-1, verbosity=0),
        "LightGBM": LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=63, subsample=0.8,
                                   subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1),
        "LightGBM (class-weighted)": LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=63,
                                                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                                    scale_pos_weight=BOT_RATIO ** 0.5, random_state=SEED, verbose=-1),
        # The paper's proposed architecture: RF + XGBoost + ANN -> logistic regression.
        "Stacked RF+XGB+ANN -> LR (paper)": StackingClassifier(
            estimators=[
                ("rf", RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)),
                ("xgb", XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8,
                                      colsample_bytree=0.8, random_state=SEED, n_jobs=-1, verbosity=0)),
                ("ann", make_pipeline(QuantileTransformer(output_distribution="normal"),
                                      MLPClassifier((128, 64), early_stopping=True, random_state=SEED))),
            ],
            final_estimator=LogisticRegression(), cv=5, stack_method="predict_proba", n_jobs=1),
    }


def recall_at_fpr(y, proba, max_fpr=0.01):
    fpr, tpr, _ = roc_curve(y, proba)
    return tpr[fpr <= max_fpr].max()


def main():
    print(f"Run started: {datetime.now():%Y-%m-%d %H:%M:%S}\n")
    df = load_dataset()
    features = [c for c in df.columns if c not in ("Actor", "A_Acc", "Type")]
    X = df[features].fillna(0).to_numpy(dtype=np.float32)
    y = (df["Type"] == "Bot").astype(int).to_numpy()
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    print(f"\n{len(y)} characters, {len(features)} features, {y.sum()} bots; 10-fold stratified CV\n")

    rows = []
    for name, model in models().items():
        t0 = time.time()
        proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        pred = (proba >= 0.5).astype(int)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y, pred),
            "Macro F1": f1_score(y, pred, average="macro"),
            "ROC-AUC": roc_auc_score(y, proba),
            "PR-AUC": average_precision_score(y, proba),
            "Bot recall": pred[y == 1].mean(),
            "Bot precision": y[pred == 1].mean() if pred.sum() else 0.0,
            "Recall@1%FPR": recall_at_fpr(y, proba),
            "Secs": time.time() - t0,
        })
        r = rows[-1]
        print(f"  {name:<34} acc {r['Accuracy']:.2%}  bot recall {r['Bot recall']:.3f}  ({r['Secs']:.0f}s)")

    res = pd.DataFrame(rows).set_index("Model").sort_values("PR-AUC", ascending=False)
    pd.set_option("display.width", 200)
    print("\nResults (sorted by PR-AUC):")
    print(res.to_string(float_format=lambda v: f"{v:.4f}"))
    res.to_csv("model_comparison.csv")
    print(f"\nSaved model_comparison.csv | Run finished: {datetime.now():%Y-%m-%d %H:%M:%S}")


if __name__ == "__main__":
    main()
