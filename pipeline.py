"""Building blocks for reproducing K & Sankaran (2026), Front. Artif. Intell. 9:1730018.

Paper pipeline (Sections 3.2-3.7):
  features -> EGBAD-style anomaly scores (Sec 3.3) -> CTGAN minority augmentation (Sec 3.4)
  -> stacked ensemble RF + XGBoost + ANN -> logistic regression (Sec 3.5)
  -> Platt calibration -> gray-zone triage: 0.45 <= p <= 0.65 goes to a human (Sec 3.5.3).

Everything the paper leaves unspecified is set in HPARAMS below and logged with every run.
"""
import copy
import logging

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import ks_2samp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

log = logging.getLogger(__name__)

# GPU for CTGAN, EGBAD, the ANN and XGBoost when available (the paper ran on a CPU, Ryzen 7 7435HS).
# scikit-learn's Random Forest has no GPU implementation on Windows, so it stays on the CPU.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Values marked "paper" are stated in the paper; everything else is our guess because the paper is silent.
HPARAMS = {
    "device": DEVICE,
    "split": "stratified 80/20 train/test (paper Sec 3.2.4); 10% of all data carved from train for calibration",
    "preprocess": "log1p then StandardScaler fit on the training part (paper: StandardScaler only)",
    "egbad": {"latent_dim": 16, "hidden": [64, 32], "epochs": 40, "batch_size": 256, "lr": 1e-3,
              "adv_weight": 0.1, "alpha": 0.9, "trained_on": "real training humans only"},
    "ctgan": {"epochs": 100, "batch_size": 500, "target": "balance bots to humans in the training part",
              "postprocess": "each synthetic value snapped to the nearest value seen in that feature among the real "
                             "training bots (restores the point masses of the 89 integer count features)",
              "ks_filter": "accept a 5,000-row batch if median per-feature KS statistic <= ks_max",
              "ks_max": 0.20,
              "fit_on": "training-part bots only (log1p space)"},
    "rf": {"n_estimators": 100},
    "xgb": {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6, "subsample": 0.8,
            "colsample_bytree": 0.8, "tree_method": "hist", "device": DEVICE},
    "ann": {"hidden": [128, 64], "dropout": 0.5, "batchnorm": True, "activation": "ReLU",
            "optimizer": "Adam", "lr": 1e-3, "loss": "cross-entropy", "epochs": 30, "batch_size": 512,
            "early_stopping": "10% validation, patience 5"},
    "stack": {"meta": "LogisticRegression", "cv": 5, "stack_method": "predict_proba"},
    "calibration": "Platt scaling on the held-out calibration part (paper: Platt / isotonic)",
    "gray_zone": [0.45, 0.65],
}


# ---------------------------------------------------------------- preprocessing
class LogScaler:
    """log1p followed by StandardScaler; clips standardized values to +-10."""

    def fit(self, X_raw):
        L = self.log(X_raw)
        self.scaler_ = StandardScaler().fit(L)
        self.lo_, self.hi_ = L.min(axis=0), L.max(axis=0)
        return self

    @staticmethod
    def log(X_raw):
        return np.log1p(np.clip(np.asarray(X_raw, dtype=np.float64), 0, None))

    def scale(self, X_log):
        return np.clip(self.scaler_.transform(X_log), -10, 10).astype(np.float32)


# ---------------------------------------------------------------- EGBAD-style anomaly features (Sec 3.3)
def _mlp(sizes, out_act=None):
    layers = []
    for a, b in zip(sizes[:-2], sizes[1:-1]):
        layers += [nn.Linear(a, b), nn.LeakyReLU(0.2)]
    layers.append(nn.Linear(sizes[-2], sizes[-1]))
    if out_act is not None:
        layers.append(out_act)
    return nn.Sequential(*layers)


class AnomalyAAE:
    """Encoder E, decoder D and latent discriminator C, as the paper describes EGBAD.

    Trained on normal (human) sessions only.  Anomaly score (paper's weighted combination):
        A(x) = alpha * ||x - D(E(x))||^2 / d  +  (1 - alpha) * [-log C(E(x))]
    C outputs the probability that a latent code came from the prior N(0, I).  A session whose
    code looks unlike the prior, or which reconstructs badly, gets a high score.
    """

    def __init__(self, latent_dim=16, hidden=(64, 32), epochs=40, batch_size=256, lr=1e-3,
                 adv_weight=0.1, alpha=0.9, seed=0, device=DEVICE):
        self.latent_dim, self.hidden, self.epochs = latent_dim, tuple(hidden), epochs
        self.batch_size, self.lr, self.adv_weight, self.alpha, self.seed = batch_size, lr, adv_weight, alpha, seed
        self.device = device

    def fit(self, X):
        torch.manual_seed(self.seed)
        dev = self.device
        X = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(dev)
        d = X.shape[1]
        self.enc = _mlp([d, *self.hidden, self.latent_dim]).to(dev)
        self.dec = _mlp([self.latent_dim, *self.hidden[::-1], d]).to(dev)
        self.disc = _mlp([self.latent_dim, 32, 16, 1]).to(dev)
        opt_ae = torch.optim.Adam(list(self.enc.parameters()) + list(self.dec.parameters()), lr=self.lr)
        opt_c = torch.optim.Adam(self.disc.parameters(), lr=self.lr)
        bce = nn.BCEWithLogitsLoss()
        g = torch.Generator().manual_seed(self.seed)
        for epoch in range(self.epochs):
            perm = torch.randperm(len(X), generator=g).to(dev)
            tot_rec = tot_c = 0.0
            for i in range(0, len(X), self.batch_size):
                xb = X[perm[i:i + self.batch_size]]
                ones = torch.ones(len(xb), 1, device=dev)
                # 1) latent discriminator: prior samples are "real" (1), encoder codes are "fake" (0)
                z_fake = self.enc(xb).detach()
                z_real = torch.randn_like(z_fake)
                loss_c = bce(self.disc(z_real), ones) + bce(self.disc(z_fake), torch.zeros_like(ones))
                opt_c.zero_grad(); loss_c.backward(); opt_c.step()
                # 2) autoencoder: reconstruction loss + adversarial loss that pushes codes toward the prior
                z = self.enc(xb)
                loss_rec = ((xb - self.dec(z)) ** 2).mean()
                loss_adv = bce(self.disc(z), ones)
                loss_ae = loss_rec + self.adv_weight * loss_adv
                opt_ae.zero_grad(); loss_ae.backward(); opt_ae.step()
                tot_rec += loss_rec.item() * len(xb); tot_c += loss_c.item() * len(xb)
            if epoch in (0, self.epochs // 2, self.epochs - 1):
                log.info(f"    EGBAD epoch {epoch + 1:>3}/{self.epochs}  recon {tot_rec / len(X):.4f}  disc {tot_c / len(X):.4f}")
        return self

    @torch.no_grad()
    def transform(self, X):
        """Returns [reconstruction error, latent discrimination error, combined anomaly score]."""
        X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        out = []
        for i in range(0, len(X), 8192):
            xb = X[i:i + 8192].to(self.device)
            z = self.enc(xb)
            rec = ((xb - self.dec(z)) ** 2).mean(dim=1)
            lat = nn.functional.binary_cross_entropy_with_logits(
                self.disc(z).squeeze(1), torch.ones(len(xb), device=self.device), reduction="none")
            out.append(torch.stack([rec, lat, self.alpha * rec + (1 - self.alpha) * lat], dim=1).cpu())
        return torch.cat(out).numpy()


# ---------------------------------------------------------------- CTGAN augmentation (Sec 3.4)
def snap_to_observed(S, R):
    """Replace each synthetic value by the nearest value observed in the same column of the real data R.

    CTGAN models every column as continuous, so count features (mostly 0, 1, 2, ...) come out smeared and
    fail a KS test (median KS ~0.30 -> ~0.09 after snapping, see logs)."""
    out = np.empty_like(S)
    for j in range(S.shape[1]):
        u = np.unique(R[:, j])
        if len(u) == 1:
            out[:, j] = u[0]
            continue
        k = np.clip(np.searchsorted(u, S[:, j]), 1, len(u) - 1)
        left, right = u[k - 1], u[k]
        out[:, j] = np.where(np.abs(S[:, j] - left) <= np.abs(right - S[:, j]), left, right)
    return out


def ctgan_synthesize(X_log_minority, n_samples, seed, epochs=300, batch_size=500, ks_max=0.20,
                     chunk=5000, max_batches=60):
    """Fit CTGAN on minority rows (log1p space) and draw n_samples rows that pass the KS filter."""
    from ctgan import CTGAN

    X = np.asarray(X_log_minority, dtype=np.float64)
    cols = [f"f{i}" for i in range(X.shape[1])]
    model = CTGAN(epochs=epochs, batch_size=batch_size, enable_gpu=(DEVICE == "cuda"), verbose=False)
    model.set_random_state(seed)
    model.fit(pd.DataFrame(X, columns=cols))
    lo, hi = X.min(axis=0), X.max(axis=0)
    kept, stats = [], []
    for b in range(max_batches):
        if sum(len(k) for k in kept) >= n_samples:
            break
        s = snap_to_observed(np.clip(model.sample(chunk)[cols].to_numpy(dtype=np.float64), lo, hi), X)
        ks = np.array([ks_2samp(s[:, j], X[:, j]).statistic for j in range(X.shape[1])])
        ok = np.median(ks) <= ks_max
        stats.append((float(np.median(ks)), float(ks.max()), bool(ok)))
        if ok:
            kept.append(s)
    if not kept:
        raise RuntimeError(f"CTGAN produced no batch with median KS <= {ks_max}; stats={stats[:5]}")
    syn = np.vstack(kept)[:n_samples]
    med = np.array([s[0] for s in stats])
    log.info(f"    CTGAN: {len(syn)} rows kept from {len(stats)} batches "
             f"({sum(s[2] for s in stats)} accepted); median KS per batch {med.min():.3f}-{med.max():.3f}")
    return syn, stats


# ---------------------------------------------------------------- ANN base learner (Sec 3.5)
class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    """MLP 128-64 with BatchNorm, ReLU and dropout 0.5, trained with cross-entropy and Adam."""

    def __init__(self, hidden=(128, 64), dropout=0.5, lr=1e-3, epochs=30, batch_size=512,
                 patience=5, val_fraction=0.1, random_state=0, device=DEVICE):
        self.hidden, self.dropout, self.lr, self.epochs = hidden, dropout, lr, epochs
        self.batch_size, self.patience, self.val_fraction, self.random_state = batch_size, patience, val_fraction, random_state
        self.device = device

    def _net(self, d, k):
        layers = []
        for h in self.hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(self.dropout)]
            d = h
        layers.append(nn.Linear(d, k))
        return nn.Sequential(*layers)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        self.classes_ = np.unique(y)
        yi = np.searchsorted(self.classes_, np.asarray(y))
        torch.manual_seed(self.random_state)
        rng = np.random.RandomState(self.random_state)
        idx = rng.permutation(len(X))
        n_val = max(1, int(len(X) * self.val_fraction))
        dev = self.device
        va, tr = torch.from_numpy(idx[:n_val]).to(dev), torch.from_numpy(idx[n_val:]).to(dev)
        Xt, yt = torch.from_numpy(X).to(dev), torch.from_numpy(yi).long().to(dev)
        net = self._net(X.shape[1], len(self.classes_)).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()  # <- the ANN's training loss
        g = torch.Generator().manual_seed(self.random_state)
        best, best_state, bad = np.inf, None, 0
        for epoch in range(self.epochs):
            net.train()
            perm = tr[torch.randperm(len(tr), generator=g).to(dev)]
            for i in range(0, len(perm), self.batch_size):
                b = perm[i:i + self.batch_size]
                if len(b) < 2:
                    continue
                loss = loss_fn(net(Xt[b]), yt[b])
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                val_loss = loss_fn(net(Xt[va]), yt[va]).item()
            if val_loss < best - 1e-4:
                best, best_state, bad = val_loss, copy.deepcopy(net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        net.load_state_dict(best_state)
        net.eval()
        self.net_, self.n_epochs_, self.best_val_loss_ = net, epoch + 1, best
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        return torch.cat([torch.softmax(self.net_(X[i:i + 8192].to(self.device)), dim=1).cpu()
                          for i in range(0, len(X), 8192)]).numpy()

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


# ---------------------------------------------------------------- stacked ensemble (Sec 3.5)
def build_stack(seed):
    h = HPARAMS
    return StackingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(**h["rf"], random_state=seed, n_jobs=-1)),
            ("xgb", XGBClassifier(**h["xgb"], random_state=seed, n_jobs=-1, verbosity=0)),
            ("ann", TorchMLPClassifier(hidden=tuple(h["ann"]["hidden"]), dropout=h["ann"]["dropout"],
                                       lr=h["ann"]["lr"], epochs=h["ann"]["epochs"],
                                       batch_size=h["ann"]["batch_size"], random_state=seed)),
        ],
        # z = [p_RF, p_XGB, p_ANN]  ->  p(bot) = sigmoid(w.z + b)
        final_estimator=LogisticRegression(max_iter=1000),
        cv=h["stack"]["cv"], stack_method="predict_proba", n_jobs=1,
    )


# ---------------------------------------------------------------- calibration and metrics
def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


class Platt:
    def fit(self, p, y):
        self.lr_ = LogisticRegression(C=1e4, max_iter=1000).fit(_logit(p), y)
        return self

    def __call__(self, p):
        return self.lr_.predict_proba(_logit(p))[:, 1]


def metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    fpr, tpr, _ = roc_curve(y, p)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "recall_at_1pct_fpr": float(tpr[fpr <= 0.01].max()),
    }


def triage(y, p, lo=0.45, hi=0.65):
    """Paper's gray zone: lo <= p <= hi goes to a human; above hi is auto-banned; below lo is cleared."""
    review = (p >= lo) & (p <= hi)
    ban, clear = p > hi, p < lo
    auto = ~review
    return {
        "review_rate": review.mean(),
        "auto_accuracy": ((p[auto] >= 0.5).astype(int) == y[auto]).mean() if auto.any() else np.nan,
        "false_ban_rate": (ban & (y == 0)).sum() / max(1, (y == 0).sum()),
        "missed_bot_rate": (clear & (y == 1)).sum() / max(1, (y == 1).sum()),
    }
