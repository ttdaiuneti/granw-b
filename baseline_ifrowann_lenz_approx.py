"""Best-effort reimplementations of the two closest literature priors identified in
literature_gap.md, for a fair(er) empirical comparison against the COFRS granule-weighted
classifier. NEITHER is verified against the original paper's exact algorithm (no full-text
access at the time of writing) -- both approximate the technique described in the
paper's abstract/general fuzzy-rough-classification literature. Replace with a faithful
reimplementation if/when the original papers become available:

  - IFROWANN (Ramentol et al. 2015, IEEE TFS, DOI 10.1109/TFUZZ.2014.2371472):
    OWA-aggregated fuzzy-rough lower/upper approximation membership, with a
    class-size-dependent OWA weight vector (sharper/more max-like for the minority
    class, flatter/more mean-like for the majority class) so minority evidence isn't
    smoothed away by averaging over many neighbours. Designed for COMPLETE data --
    approximated here on top of COFRS's own mu_a per-attribute similarity so it can run
    on the same incomplete benchmarks (this is itself a limitation to flag: it does not
    have its own principled missing-value treatment).

  - Lenz et al. 2021 ("Adapting Fuzzy Rough Sets for Classification with Missing
    Values"): interval-valued lower/upper approximation via an OPTIMISTIC bound
    (missing attributes treated as a wildcard match, contributing mu_a=1) and a
    PESSIMISTIC bound (missing attributes contribute 0, as COFRS's own R_CO already
    does) -- classify by the class with the highest interval MIDPOINT.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import recall_score

CODE_DIR = Path(__file__).resolve().parent / "cofrs_code"
import netcache  # noqa: E402,F401  (local copies of the UCI files, uci_cache/)
sys.path.insert(0, str(CODE_DIR))

from prototype_medical_compare import (  # noqa: E402
    preprocess_minmax, compute_sigma_and_range, compute_gamma_soft,
    load_hepatitis, load_horse_colic, load_cleveland,
)
from datasets import (  # noqa: E402
    load_pima, load_credit, load_automobile, load_mammographic,
    load_cylinder_bands, load_congressional, load_heart_hungarian, load_hypothyroid,
)
from pilot_gamma_balanced import greedy_reduct_JFRS_generic  # noqa: E402
from pilot_granule_classifier import granule_predict  # noqa: E402

KNOWN_DELTAS = {
    "Hepatitis": [0.3, 0.05, 0.25, 0.3, 0.3], "Horse_Colic": [0.15, 0.25, 0.3, 0.15, 0.3],
    "Cleveland": [0.2, 0.2, 0.25, 0.25, 0.2], "Pima": [0.3, 0.3, 0.3, 0.3, 0.3],
    "Credit": [0.15, 0.05, 0.15, 0.15, 0.15], "Automobile": [0.1, 0.2, 0.2, 0.1, 0.3],
    "Mammographic": [0.05, 0.25, 0.2, 0.25, 0.25], "Cylinder_Bands": [0.25, 0.25, 0.25, 0.25, 0.1],
    "Congressional": [0.05, 0.05, 0.05, 0.05, 0.05], "Heart_Hungarian": [0.25, 0.2, 0.25, 0.2, 0.25],
    "Hypothyroid": [0.1, 0.15, 0.1, 0.05, 0.15],
}
LOADERS = [
    ("Hepatitis", load_hepatitis), ("Horse_Colic", load_horse_colic), ("Cleveland", load_cleveland),
    ("Pima", load_pima), ("Credit", load_credit), ("Automobile", load_automobile),
    ("Mammographic", load_mammographic), ("Cylinder_Bands", load_cylinder_bands),
    ("Congressional", load_congressional), ("Heart_Hungarian", load_heart_hungarian),
    ("Hypothyroid", load_hypothyroid),
]


def _attr_sims(Xtr, Xte, B, sigma, attr_types):
    """Per-attribute (sim, both_observed) stacks, shape (len(B), n_te, n_tr) each --
    shared groundwork for both baselines below."""
    cols = Xtr.columns.tolist()
    arr_tr = Xtr.values.astype(float)
    arr_te = Xte.values.astype(float)
    sims, boths = [], []
    for c in B:
        col_tr = arr_tr[:, c][None, :]
        col_te = arr_te[:, c][:, None]
        both = (~np.isnan(col_tr)) & (~np.isnan(col_te))
        if attr_types[cols[c]] == "categorical":
            sim = (col_tr == col_te).astype(float)
        else:
            d = np.abs(col_tr - col_te)
            s = sigma.get(c, 1.0)
            sim = (d == 0).astype(float) if s <= 1e-12 else np.exp(-(d ** 2) / (s ** 2))
        sims.append(sim)
        boths.append(both)
    return np.stack(sims), np.stack(boths)  # (|B|, n_te, n_tr)


def ifrowann_approx_predict(Xtr, ytr, Xte, B, sigma, attr_types):
    """Approximate IFROWANN: OWA-aggregated similarity per class, class-size-dependent
    sharpness (minority -> near-max via a small effective top-p neighbourhood; majority
    -> near-mean via full averaging). Missing attributes contribute 0 (reuses COFRS's own
    conservative convention since IFROWANN itself has no missing-value treatment)."""
    yv = ytr.values
    classes = np.unique(yv)
    sizes = {k: np.sum(yv == k) for k in classes}
    n_max = max(sizes.values())
    m_total = len(B)
    sims, boths = _attr_sims(Xtr, Xte, B, sigma, attr_types)
    R = np.where(boths, sims, 0.0).sum(axis=0) / m_total  # (n_te, n_tr), same R_CO as COFRS
    preds = []
    for i in range(R.shape[0]):
        row = R[i]
        scores = {}
        for k in classes:
            idx_k = np.where(yv == k)[0]
            vals = np.sort(row[idx_k])[::-1]  # descending similarity within class k
            # class-size-dependent OWA sharpness: minority keeps only its top-p share
            # of neighbours (max-like), majority averages over all of them (mean-like)
            p = max(1, int(round(len(vals) * sizes[k] / n_max)))
            scores[k] = float(np.mean(vals[:p])) if p > 0 else 0.0
        preds.append(max(scores, key=scores.get))
    return np.array(preds)


def lenz_approx_predict(Xtr, ytr, Xte, B, sigma, attr_types, delta):
    """Approximate Lenz et al. 2021: optimistic (missing -> wildcard, mu_a=1) vs
    pessimistic (missing -> 0, COFRS's own convention) bounds on the delta-granule
    positive-region membership; classify by the interval MIDPOINT per class."""
    yv = ytr.values
    classes = np.unique(yv)
    m_total = len(B)
    sims, boths = _attr_sims(Xtr, Xte, B, sigma, attr_types)
    R_pess = np.where(boths, sims, 0.0).sum(axis=0) / m_total          # COFRS-style
    R_opt = np.where(boths, sims, 1.0).sum(axis=0) / m_total           # wildcard-style
    preds = []
    for i in range(R_pess.shape[0]):
        row_p, row_o = R_pess[i], R_opt[i]
        g_p = np.where(row_p >= delta)[0]
        g_o = np.where(row_o >= delta)[0]
        if len(g_p) == 0 and len(g_o) == 0:
            preds.append(yv[int(np.argmax(row_o))])
            continue
        mids = {}
        for k in classes:
            lo = (np.sum(row_p[g_p[yv[g_p] == k]]) / np.sum(row_p[g_p])) if len(g_p) and np.sum(row_p[g_p]) > 0 else 0.0
            hi = (np.sum(row_o[g_o[yv[g_o] == k]]) / np.sum(row_o[g_o])) if len(g_o) and np.sum(row_o[g_o]) > 0 else 0.0
            mids[k] = (lo + hi) / 2.0
        preds.append(max(mids, key=mids.get))
    return np.array(preds)


def gmean_wr(y_true, pred, labels):
    recalls = recall_score(y_true, pred, average=None, labels=labels, zero_division=0)
    gmean = float(np.exp(np.mean(np.log(np.maximum(recalls, 1e-12)))))
    return gmean, float(np.min(recalls))


def run(name, loader):
    X, y, attr_types = loader()
    X = preprocess_minmax(X, attr_types)
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    deltas = KNOWN_DELTAS[name]
    rows = []
    for fold, (tr, te) in enumerate(outer_cv.split(X, y), start=1):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]
        best_delta = deltas[fold - 1]
        sigma, ranges = compute_sigma_and_range(Xtr, attr_types)
        red, _ = greedy_reduct_JFRS_generic(Xtr, ytr, sigma, best_delta, attr_types,
                                             compute_gamma_soft, value_ranges=ranges)
        labels = np.unique(ytr.values)
        pred_if = ifrowann_approx_predict(Xtr, ytr, Xte, red, sigma, attr_types)
        pred_lz = lenz_approx_predict(Xtr, ytr, Xte, red, sigma, attr_types, best_delta)
        pred_gw = granule_predict(Xtr, ytr, Xte, red, sigma, attr_types, best_delta, weighted=True)
        gm_if, wr_if = gmean_wr(yte.values, pred_if, labels)
        gm_lz, wr_lz = gmean_wr(yte.values, pred_lz, labels)
        gm_gw, wr_gw = gmean_wr(yte.values, pred_gw, labels)
        rows.append((gm_if, wr_if, gm_lz, wr_lz, gm_gw, wr_gw))
    arr = np.array(rows)
    return arr.mean(axis=0)


def main():
    print(f"{'Dataset':<16}{'IR':>6}  {'IFROWANN~gm':>12}{'Lenz~gm':>9}{'GranW-gm':>10}"
          f"   {'IFROWANN~wr':>12}{'Lenz~wr':>9}{'GranW-wr':>10}")
    print("-" * 92)
    IR = {"Hepatitis": 3.84, "Horse_Colic": 4.05, "Cleveland": 1.18, "Pima": 1.87, "Credit": 1.25,
          "Automobile": 1.01, "Mammographic": 1.16, "Cylinder_Bands": 1.38, "Congressional": 1.59,
          "Heart_Hungarian": 1.77, "Hypothyroid": 19.95}
    means = []
    for name, loader in LOADERS:
        m = run(name, loader)
        means.append(m)
        print(f"{name:<16}{IR[name]:>6.2f}  {m[0]:>12.3f}{m[2]:>9.3f}{m[4]:>10.3f}   "
              f"{m[1]:>12.3f}{m[3]:>9.3f}{m[5]:>10.3f}")
    means = np.array(means)
    print("-" * 92)
    print(f"{'MEAN':<24}{means[:,0].mean():>12.3f}{means[:,2].mean():>9.3f}{means[:,4].mean():>10.3f}   "
          f"{means[:,1].mean():>12.3f}{means[:,3].mean():>9.3f}{means[:,5].mean():>10.3f}")


if __name__ == "__main__":
    main()
