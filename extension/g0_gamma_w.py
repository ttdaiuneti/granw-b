"""G0 gate for the GranW extension: does a reduct criterion aligned with GranW's own
balanced objective (gamma_w) beat gamma_soft / gamma_soft_bal, and does the bound
BER_LOO(GranW on B) <= 2 (1 - gamma_w(B)) hold on every fold?

Same outer folds (StratifiedKFold seed=42) and the same per-fold delta as the locked
raw_results.csv, so the gamma_soft rows must reproduce the published B* sizes.
Append-only, resumable per (dataset, fold, criterion).
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

PP2 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PP2))

from baseline_ifrowann_faithful import (  # noqa: E402
    LOADERS, preprocess_minmax, compute_sigma_and_range, greedy_reduct_JFRS_generic,
    compute_gamma_soft,
)
from pilot_gamma_balanced import compute_gamma_soft_balanced  # noqa: E402
from pilot_granule_classifier import granule_predict, eval_external, metrics_from_pred  # noqa: E402

OUT = Path(__file__).resolve().parent / "g0_results.csv"
M0, K0 = 5, 5
FIELDS = ["dataset", "fold", "criterion", "delta", "reduct", "reduct_size", "time_reduct_s",
          "gamma_w", "ber_loo", "bound", "bound_holds",
          "granw_acc", "granw_gmean", "granw_wr", "svmbal_acc", "svmbal_gmean", "svmbal_wr"]


def loo_weighted_masses(R, y, delta, fallback=True, loo=True):
    """Leave-one-out GranW masses on the training set: row i uses U\\{i} as training
    data, i.e. the neighbourhood excludes i and class weights use |D_k| - [y_i = k]."""
    yv = np.asarray(y)
    classes = np.unique(yv)
    n = len(yv)
    onehot = (yv[:, None] == classes[None, :]).astype(float)
    Rl = R.copy()
    if loo:
        np.fill_diagonal(Rl, -np.inf)
    mask = Rl >= delta
    W = np.where(mask, R, 0.0)
    if loo:
        np.fill_diagonal(W, 0.0)
    empty = ~mask.any(axis=1)
    if fallback and empty.any():
        for i in np.where(empty)[0]:
            nn = np.argsort(Rl[i])[-K0:]
            W[i, nn] = R[i, nn]
    with np.errstate(all="ignore"):  # spurious numpy-2.0/Accelerate matmul warnings
        mass = W @ onehot
    counts = onehot.sum(axis=0)[None, :] - (onehot if loo else 0)
    w = 1.0 / np.maximum(counts, M0)
    return classes, onehot, mass * w


def gamma_w(R, y, delta, fallback=True, loo=True):
    classes, onehot, mw = loo_weighted_masses(R, y, delta, fallback, loo)
    tot = mw.sum(axis=1)
    mu_true = np.where(tot > 0, (mw * onehot).sum(axis=1) / np.where(tot > 0, tot, 1), 0.0)
    return float(np.mean([mu_true[onehot[:, k] > 0].mean() for k in range(len(classes))]))


def ber_loo(R, y, delta):
    classes, onehot, mw = loo_weighted_masses(R, y, delta)
    pred = np.argmax(mw, axis=1)
    true = np.argmax(onehot, axis=1)
    recalls = [np.mean(pred[true == k] == k) for k in range(len(classes))]
    return 1.0 - float(np.mean(recalls))


def full_R(X, sigma, attr_types, B):
    from pilot_granule_classifier import cross_R_CO
    return cross_R_CO(X, X, B, sigma, attr_types, m_total=X.shape[1])


CRITERIA = {"gamma_soft": compute_gamma_soft, "gamma_soft_bal": compute_gamma_soft_balanced,
            "gamma_w": gamma_w,
            "gamma_w0": lambda R, y, d: gamma_w(R, y, d, fallback=False),
            "gamma_w_self": lambda R, y, d: gamma_w(R, y, d, fallback=False, loo=False)}


def done_keys():
    if not OUT.exists():
        return set()
    with open(OUT) as f:
        return {(r["dataset"], r["fold"], r["criterion"]) for r in csv.DictReader(f)}


def main(only=None):
    raw = pd.read_csv(PP2 / "raw_results.csv")
    locked = raw[raw.method == "GranW"].set_index(["dataset", "fold"])
    done = done_keys()
    new_file = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            wr.writeheader()
        for name, loader in LOADERS:
            if only and name not in only:
                continue
            X, y, attr_types = loader()
            X = preprocess_minmax(X, attr_types)
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            for fold, (tr, te) in enumerate(cv.split(X, y), start=1):
                Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
                delta = float(locked.loc[(name, fold), "delta"])
                sigma, ranges = compute_sigma_and_range(Xtr, attr_types)
                labels = np.unique(ytr.values)
                for crit, fn in CRITERIA.items():
                    if (name, str(fold), crit) in done:
                        continue
                    t0 = time.perf_counter()
                    red, _ = greedy_reduct_JFRS_generic(Xtr, ytr, sigma, delta, attr_types, fn,
                                                         value_ranges=ranges)
                    t_red = time.perf_counter() - t0
                    R = full_R(Xtr, sigma, attr_types, red)
                    gw, ber = gamma_w(R, ytr, delta), ber_loo(R, ytr, delta)
                    pred = granule_predict(Xtr, ytr, Xte, red, sigma, attr_types, delta, weighted=True)
                    ga, gg, gr = metrics_from_pred(yte.values, pred, labels)
                    sa, sg, sr = eval_external(Xtr, ytr, Xte, yte, red, "svm", class_weight="balanced")
                    wr.writerow({"dataset": name, "fold": fold, "criterion": crit, "delta": delta,
                                 "reduct": " ".join(map(str, sorted(red))), "reduct_size": len(red),
                                 "time_reduct_s": t_red, "gamma_w": gw, "ber_loo": ber,
                                 "bound": 2 * (1 - gw), "bound_holds": ber <= 2 * (1 - gw) + 1e-12,
                                 "granw_acc": ga, "granw_gmean": gg, "granw_wr": gr,
                                 "svmbal_acc": sa, "svmbal_gmean": sg, "svmbal_wr": sr})
                    f.flush()
                    print(f"[{name}] fold {fold} {crit}: |B|={len(red)} gmean={gg:.3f} "
                          f"wr={gr:.3f} BER_loo={ber:.3f} bound={2*(1-gw):.3f} ({t_red:.1f}s)",
                          flush=True)


if __name__ == "__main__":
    main(set(sys.argv[1:]) or None)
