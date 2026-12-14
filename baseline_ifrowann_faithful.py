"""Faithful reimplementation of IFROWANN (Ramentol et al. 2015, IEEE Trans.
Fuzzy Systems, DOI 10.1109/TFUZZ.2014.2371472), reconstructed directly from
the paper (now in PP2/ref/) -- Sections III-IV, equations (5)-(24). This
REPLACES the OWA/weight-vector approximation in
`baseline_ifrowann_lenz_approx.py::ifrowann_approx_predict`, which was
explicitly flagged as not verified and unusable for a real comparison.
The Lenz et al. 2021 half of that file is untouched here -- its source paper
was never obtained, so it is still an approximation.

Algorithm, exactly as derived from the paper:
  - Per-attribute indiscernibility R_a: eq (25) for continuous attributes
    (R_a(x,y) = 1 - |a(x)-a(y)| / range(a), range computed on the training
    fold), eq (26) for categorical (equality).
  - Attribute aggregation into R(x,y): eq (27)-(29), three relations
    TL (Lukasiewicz t-norm), MIN, AV (mean). AV is the paper's own
    best-performing relation in every IR bracket (Tables IV, VI, VIII) and
    is what is reported as "the" IFROWANN number here; TL/MIN are kept for
    completeness.
  - OWA-weighted lower approximation: eq (11)-(12) with the simplification
    I(a,b)=max(1-a,b), T(a,b)=min(a,b) from Sec. III/IV -- this reduces to an
    OWA-aggregated sum of (1 - R(x,y)) over the OPPOSITE class, weighted by
    rank (closest neighbour = highest weight). Four weight-vector strategies
    from Sec. IV-B are implemented: linear decay (eq 17/21, "w1"),
    exponential decay (eq 18/22, "w2"), and the gamma-truncated linear
    variant (eq 24, "w1g", gamma=0.1) that keeps only the r=ceil(p+gamma*(n-p))
    closest opposite-class neighbours nonzero. Combined per Sec. V-B into six
    named configurations W1..W6 (W1=(w1,w1), W2=(w1,w2), W3=(w2,w1),
    W4=(w2,w2), W5=(w1g,w1), W6=(w1g,w2)).
  - Classification rule: by Proposition 1 (upper approx = 1 - complementary
    lower approx under these weight-vector symmetry conditions), the paper's
    mu_P(x)>=mu_N(x) decision (eq 15-16) reduces algebraically to simply
    P_lower_W(x) >= N_lower_W(x) -- verified by hand from eq (15)-(16).
  - Per-IR-bracket best config: the paper's own Table VI shows AV-W4 wins
    for IR<9 and AV-W6 wins for IR>=9; `ifrowann_best_predict` picks between
    them the same way, rather than reporting one fixed variant as "the"
    method.

Two deliberate scope deviations, both required to run this on OUR benchmarks
and documented here rather than left implicit:
  - IFROWANN assumes complete data; for our incomplete datasets, a missing
    attribute contributes 0 similarity (COFRS's own conservative convention,
    reused since IFROWANN itself defines no missing-value treatment).
  - IFROWANN operates on the full attribute set; here it is evaluated on the
    same COFRS-selected reduct B used by the granule-weighted classifier and
    the other baselines in this pilot, for a fair like-for-like comparison
    (the reduct-vs-full-attribute-set question is a different comparison,
    not attempted here).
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
    load_hepatitis, load_horse_colic, load_cleveland, DELTAS,
)
from datasets import (  # noqa: E402
    load_pima, load_credit, load_automobile, load_mammographic,
    load_cylinder_bands, load_congressional, load_heart_hungarian, load_hypothyroid,
    load_primary_tumor,
)
from pilot_gamma_balanced import greedy_reduct_JFRS_generic, tune_delta  # noqa: E402
from pilot_granule_classifier import granule_predict  # noqa: E402
from baseline_ifrowann_lenz_approx import lenz_approx_predict  # noqa: E402
from pp2_extra_datasets import (  # noqa: E402
    load_dermatology_binary, load_lymphography_binary, load_mushroom_fixed,
)

KNOWN_DELTAS = {
    "Hepatitis": [0.3, 0.05, 0.25, 0.3, 0.3], "Horse_Colic": [0.15, 0.25, 0.3, 0.15, 0.3],
    "Cleveland": [0.2, 0.2, 0.25, 0.25, 0.2], "Pima": [0.3, 0.3, 0.3, 0.3, 0.3],
    "Credit": [0.15, 0.05, 0.15, 0.15, 0.15], "Automobile": [0.1, 0.2, 0.2, 0.1, 0.3],
    "Mammographic": [0.05, 0.25, 0.2, 0.25, 0.25], "Cylinder_Bands": [0.25, 0.25, 0.25, 0.25, 0.1],
    "Congressional": [0.05, 0.05, 0.05, 0.05, 0.05], "Heart_Hungarian": [0.25, 0.2, 0.25, 0.2, 0.25],
    "Hypothyroid": [0.1, 0.15, 0.1, 0.05, 0.15],
    # Primary_Tumor, Dermatology, Lymphography, Mushroom have no precomputed delta
    # cache (added 2026-08-23 to sharpen the G-mean/worst-recall significance tests)
    # -- `run()` falls back to `tune_delta` (the same nested-CV, G-mean-maximising
    # inner search used to produce every other row of this table in the first
    # place) whenever a dataset is missing here.
}
LOADERS = [
    ("Hepatitis", load_hepatitis), ("Horse_Colic", load_horse_colic), ("Cleveland", load_cleveland),
    ("Pima", load_pima), ("Credit", load_credit), ("Automobile", load_automobile),
    ("Mammographic", load_mammographic), ("Cylinder_Bands", load_cylinder_bands),
    ("Congressional", load_congressional), ("Heart_Hungarian", load_heart_hungarian),
    ("Hypothyroid", load_hypothyroid), ("Primary_Tumor", load_primary_tumor),
    ("Dermatology", load_dermatology_binary), ("Lymphography", load_lymphography_binary),
    ("Mushroom", load_mushroom_fixed),
]
IR = {"Hepatitis": 3.84, "Horse_Colic": 4.05, "Cleveland": 1.18, "Pima": 1.87, "Credit": 1.25,
      "Automobile": 1.01, "Mammographic": 1.16, "Cylinder_Bands": 1.38, "Congressional": 1.59,
      "Heart_Hungarian": 1.77, "Hypothyroid": 19.95, "Primary_Tumor": 3.04,
      "Dermatology": 2.27, "Lymphography": 1.21, "Mushroom": 1.11}


# ---------------------------------------------------------------- eq (25)-(29)

def _attr_sims_paper(Xtr, Xte, B, ranges, attr_types):
    """Per-attribute (sim, both_observed), shape (|B|, n_te, n_tr) each.
    Continuous: eq (25), linear in the training-fold range, clipped to
    [0, 1] (handles a test value outside the training range -- the paper's
    "dynamically change the range" case -- without needing a second,
    per-test-point range for every other pair). Categorical: eq (26)."""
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
            rng = ranges.get(c, 1.0)
            d = np.abs(col_tr - col_te)
            sim = (d == 0).astype(float) if rng <= 1e-12 else np.clip(1.0 - d / rng, 0.0, 1.0)
        sims.append(sim)
        boths.append(both)
    return np.stack(sims), np.stack(boths)


def _aggregate_relation(sims, boths, relation):
    """eq (27) TL (Lukasiewicz), (28) MIN, (29) AV. Missing attributes
    contribute 0 (see module docstring)."""
    m = sims.shape[0]
    sims0 = np.where(boths, sims, 0.0)
    if relation == "AV":
        return sims0.sum(axis=0) / m
    if relation == "MIN":
        return sims0.min(axis=0)
    if relation == "TL":
        return np.maximum(sims0.sum(axis=0) - m + 1, 0.0)
    raise ValueError(relation)


# ------------------------------------------------------------- OWA weights

def _w_linear(k):
    """eq (17)/(21): rank i=1 (closest) gets the largest weight."""
    i = np.arange(1, k + 1)
    return 2.0 * (k - i + 1) / (k * (k + 1))


def _w_exp(k):
    """eq (18)/(22): exponential decay, rank i=1 (closest) largest.
    Computed as 2^-i renormalized (mathematically identical to
    2^(k-i)/(2^k-1): both numerator and denominator scaled by 2^-k) --
    avoids computing 2**k directly, which overflows to inf/nan for the
    large majority-class sizes seen in our high-IR datasets (e.g.
    Hypothyroid, n in the thousands) and was silently corrupting
    predictions rather than raising."""
    i = np.arange(1, k + 1, dtype=np.float64)
    w = 2.0 ** (-i)
    return w / w.sum()


def _w_linear_truncated(k, r):
    """eq (24), gamma-truncated: only the r closest ranks get a (linear,
    sized-for-r) nonzero weight; the k-r farthest ranks get 0."""
    w = np.zeros(k)
    r = max(1, min(r, k))
    w[:r] = _w_linear(r)
    return w


def _owa_lower(vals, strategy, gamma=0.1, p=None, n=None):
    """vals: (n_te, k) array of 1-R(x,y) for y ranging over one class
    (size k). Returns the OWA-weighted lower-approximation value per row."""
    k = vals.shape[1]
    order = np.argsort(vals, axis=1)  # ascending: col 0 = closest neighbour
    sorted_vals = np.take_along_axis(vals, order, axis=1)
    if strategy == "w1":
        w = _w_linear(k)
    elif strategy == "w2":
        w = _w_exp(k)
    elif strategy == "w1g":
        r = int(np.ceil(p + gamma * (n - p)))
        w = _w_linear_truncated(k, r)
    else:
        raise ValueError(strategy)
    # macOS's Accelerate BLAS raises spurious divide-by-zero/overflow/invalid
    # FP flags on some large dot products (verified: inputs and outputs are
    # finite, sorted_vals in [0,1] and w sums to 1 -- confirmed by direct
    # inspection and by reproducing the same warning on plain random data of
    # the same shape). Suppressed locally rather than masking a real error
    # elsewhere in the module.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return sorted_vals @ w


# ---------------------------------------------------------------- IFROWANN

_CONFIGS = {  # name -> (P-side strategy, N-side strategy)
    "W1": ("w1", "w1"), "W2": ("w1", "w2"), "W3": ("w2", "w1"),
    "W4": ("w2", "w2"), "W5": ("w1g", "w1"), "W6": ("w1g", "w2"),
}


def ifrowann_predict(Xtr, ytr, Xte, B, ranges, attr_types, config="W6", relation="AV"):
    """Predict with one named IFROWANN configuration (Wi, i=1..6) under one
    indiscernibility relation ('AV'/'MIN'/'TL'). Classification rule derived
    from eq (15)-(16) + Proposition 1: positive iff P_lower_W(x) >= N_lower_W(x)."""
    yv = ytr.values
    classes = np.unique(yv)
    counts = {c: int(np.sum(yv == c)) for c in classes}
    pos_label = min(counts, key=counts.get)   # minority = positive, per the paper's convention
    neg_label = max(counts, key=counts.get)
    idx_P = np.where(yv == pos_label)[0]
    idx_N = np.where(yv == neg_label)[0]
    p, n = len(idx_P), len(idx_N)

    sims, boths = _attr_sims_paper(Xtr, Xte, B, ranges, attr_types)
    R = _aggregate_relation(sims, boths, relation)  # (n_te, n_tr)

    p_strategy, n_strategy = _CONFIGS[config]
    P_lower = _owa_lower(1.0 - R[:, idx_N], p_strategy, p=p, n=n)
    N_lower = _owa_lower(1.0 - R[:, idx_P], n_strategy, p=n, n=p)  # roles swapped: aggregating over P

    return np.where(P_lower >= N_lower, pos_label, neg_label)


def ifrowann_best_predict(Xtr, ytr, Xte, B, ranges, attr_types, ir):
    """Paper's own per-IR-bracket recommendation (Table VI): AV-W4 for
    IR<9, AV-W6 otherwise."""
    config = "W4" if ir < 9 else "W6"
    return ifrowann_predict(Xtr, ytr, Xte, B, ranges, attr_types, config=config, relation="AV")


def gmean_wr(y_true, pred, labels):
    recalls = recall_score(y_true, pred, average=None, labels=labels, zero_division=0)
    gmean = float(np.exp(np.mean(np.log(np.maximum(recalls, 1e-12)))))
    return gmean, float(np.min(recalls))


def run(name, loader):
    X, y, attr_types = loader()
    X = preprocess_minmax(X, attr_types)
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    deltas = KNOWN_DELTAS.get(name)
    ir = IR[name]
    rows = []
    for fold, (tr, te) in enumerate(outer_cv.split(X, y), start=1):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]
        if deltas is not None:
            best_delta = deltas[fold - 1]
        else:
            # No precomputed delta cache for this dataset: reproduce the same
            # nested-CV, G-mean-maximising inner search (tune_delta) used to
            # build KNOWN_DELTAS for every other dataset in the first place.
            best_delta = tune_delta(Xtr, ytr, attr_types, DELTAS, compute_gamma_soft,
                                     k_knn=5, inner_seed=100 + fold)
        sigma, ranges = compute_sigma_and_range(Xtr, attr_types)
        red, _ = greedy_reduct_JFRS_generic(Xtr, ytr, sigma, best_delta, attr_types,
                                             compute_gamma_soft, value_ranges=ranges)
        labels = np.unique(ytr.values)

        pred_if = ifrowann_best_predict(Xtr, ytr, Xte, red, ranges, attr_types, ir)
        pred_lz = lenz_approx_predict(Xtr, ytr, Xte, red, sigma, attr_types, best_delta)
        pred_gw = granule_predict(Xtr, ytr, Xte, red, sigma, attr_types, best_delta, weighted=True)

        gm_if, wr_if = gmean_wr(yte.values, pred_if, labels)
        gm_lz, wr_lz = gmean_wr(yte.values, pred_lz, labels)
        gm_gw, wr_gw = gmean_wr(yte.values, pred_gw, labels)
        rows.append((gm_if, wr_if, gm_lz, wr_lz, gm_gw, wr_gw))
    arr = np.array(rows)
    return arr.mean(axis=0)


def main():
    print(f"{'Dataset':<16}{'IR':>6}  {'IFROWANN-gm':>12}{'Lenz~gm':>9}{'GranW-gm':>10}"
          f"   {'IFROWANN-wr':>12}{'Lenz~wr':>9}{'GranW-wr':>10}")
    print("-" * 92)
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
