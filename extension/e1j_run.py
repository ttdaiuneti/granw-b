"""E1j runner (e1_config.md section 15): OEFRSI and SMOTE-NDERR reducts, each evaluated with the
GranW classifier and with SVM_bal_T, on the 17 real datasets and the same 5x5 folds as E1.
One CSV per (dataset, seed) in e1j_out/, appended one (seed, fold) block at a time; reruns skip finished blocks.

usage: python3 e1j_run.py [--workers N] [--smoke NAME SEED FOLD] [NAME ...]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import e1_core as C  # noqa: E402
import e1b_baselines as Bl  # noqa: E402
import e1j_reducers as RD  # noqa: E402
from e1_data import all_loaders, HERE  # noqa: E402

from pathlib import Path  # noqa: E402
OUT = Path(os.environ.get("E1J_OUT", str(HERE / "e1j_out")))
OUT.mkdir(exist_ok=True)
SEEDS = [42, 43, 44, 45, 46]
DELTAS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]          # GranW classifier threshold
OEF_GRID = [(kf, dl) for kf in (0.05, 0.15, 0.30) for dl in (0.01, 0.05)]
NDER_GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
REDUCERS = {"OEFRSI": OEF_GRID, "NDERR": NDER_GRID}
CLFS = {"GranW": DELTAS, "SVMbal": Bl.SVM_GRID}
FIELDS = ["dataset", "group", "seed", "fold", "method", "reducer_cfg", "clf_cfg", "reduct", "reduct_size",
          "n_attr", "empty_reduct", "accuracy", "gmean", "worst_recall", "macro_f1", "time_tune_s",
          "time_reduct_s", "time_eval_s"]


def _pad(raw, out):
    """Re-insert, as a column of zeros, every column of `raw` that is entirely missing (dropped by the imputer)."""
    keep = ~np.all(np.isnan(raw.astype(float)), axis=0)
    if keep.all():
        return out
    full = np.zeros((len(raw), raw.shape[1]))
    full[:, keep] = out
    return full


def imputed(arr_rows, is_cat, seed):
    """Fold-wise median/mode + MinMax (e1b_baselines.Prep), returned in the ORIGINAL attribute order."""
    p = Bl.Prep(arr_rows, is_cat, "simple", seed)
    con, cat = p.parts(arr_rows)
    # sklearn's SimpleImputer drops columns that are entirely missing in the training rows; such an
    # attribute carries no information, so it is kept as a constant (distance 0 for every pair).
    con, cat = _pad(arr_rows[:, p.con], con), _pad(arr_rows[:, p.cat], cat)
    Z = np.empty((len(arr_rows), arr_rows.shape[1]))
    Z[:, p.con] = con
    Z[:, p.cat] = cat
    return p, Z, con, cat


def reduce_(name, cfg, arr_rows, y_rows, is_cat, seed):
    """Run reducer `name` with configuration `cfg` on training rows; returns (B, empty_flag, seconds)."""
    t0 = time.perf_counter()
    p, Z, con, cat = imputed(arr_rows, is_cat, seed)
    if name == "OEFRSI":
        kf, dl = cfg
        B = RD.OEFRSI(Z, y_rows, is_cat, kf * len(y_rows), dl).select()
    else:
        key = ("smote", seed, arr_rows.shape, hash(np.ascontiguousarray(arr_rows).tobytes()))
        if key not in _SMOTE_CACHE:
            con2, cat2, ys = Bl._smote(con, cat, y_rows, seed)
            Zs = np.empty((len(ys), arr_rows.shape[1]))
            Zs[:, p.con] = con2
            Zs[:, p.cat] = cat2
            _SMOTE_CACHE[key] = (Zs, np.unique(ys, return_inverse=True)[1])
        Zs, yi = _SMOTE_CACHE[key]
        B = RD.smote_nderr(Zs, yi, is_cat, cfg)
    empty = len(B) == 0
    if empty:                      # no attribute selected: the classifier uses every attribute
        B = list(range(arr_rows.shape[1]))
    return sorted(int(b) for b in B), empty, time.perf_counter() - t0


def evaluate(clf, ccfg, B, Xdf, arr, is_cat, types, cols, y, a, b, seed):
    """Predictions of classifier `clf` (config ccfg) trained on rows a, attributes B, for rows b."""
    if clf == "GranW":
        sigma, _ = _sigma(Xdf.iloc[a], types)
        return C.granule_predict(arr[a], y[a], arr[b], B, is_cat, sigma, ccfg, True)
    sub = arr[:, B]
    return Bl._fit_predict("SVM_bal_T", ccfg, sub[a], y[a], sub[b], is_cat[B],
                           {cols[i]: types[cols[i]] for i in B}, [cols[i] for i in B], seed)


def _sigma(Xdf_tr, types):
    from baseline_ifrowann_faithful import compute_sigma_and_range
    sig, rng = compute_sigma_and_range(Xdf_tr, types)
    return [sig[c] for c in range(Xdf_tr.shape[1])], rng


_SMOTE_CACHE = {}


def run_fold(name, group, Xdf, arr, is_cat, types, y, seed, fold, tr, te):
    _SMOTE_CACHE.clear()
    Bl._PREP_CACHE.clear()
    cols = list(Xdf.columns)
    base = {"dataset": name, "group": group, "seed": seed, "fold": fold, "n_attr": arr.shape[1]}
    inner = list(StratifiedKFold(3, shuffle=True, random_state=seed * 100 + fold).split(arr[tr], y[tr]))
    rows = []
    for rname, rgrid in REDUCERS.items():
        t0 = time.perf_counter()
        score = {c: np.zeros((len(rgrid), len(g))) for c, g in CLFS.items()}
        for itr, iva in inner:
            a, b = tr[itr], tr[iva]
            labels = np.unique(y[a])
            for ri, rcfg in enumerate(rgrid):
                B, _, _ = reduce_(rname, rcfg, arr[a], y[a], is_cat, seed)
                for c, g in CLFS.items():
                    for ci, ccfg in enumerate(g):
                        try:
                            pr = evaluate(c, ccfg, B, Xdf, arr, is_cat, types, cols, y, a, b, seed)
                            score[c][ri, ci] += C.metrics(y[b], pr, labels)[1]
                        except Exception as e:  # recorded, never silently dropped
                            warnings.warn(f"{name} {rname} {rcfg} {c} {ccfg} inner failed: {e}")
                            score[c][ri, ci] += -1.0
        t_tune = time.perf_counter() - t0
        labels = np.unique(y[tr])
        red_cache = {}
        for c, g in CLFS.items():
            ri, ci = np.unravel_index(int(np.argmax(score[c])), score[c].shape)
            rcfg, ccfg = rgrid[ri], g[ci]
            if ri not in red_cache:
                red_cache[ri] = reduce_(rname, rcfg, arr[tr], y[tr], is_cat, seed)
            B, empty, t_red = red_cache[ri]
            t1 = time.perf_counter()
            try:
                pred = evaluate(c, ccfg, B, Xdf, arr, is_cat, types, cols, y, tr, te, seed)
                acc, gm, wr, f1 = C.metrics(y[te], pred, labels)
            except Exception as e:
                warnings.warn(f"{name} {rname}+{c} outer failed: {e}")
                acc = gm = wr = f1 = float("nan")
            rows.append(dict(base, method=f"{rname}+{c}", reducer_cfg=str(rcfg), clf_cfg=str(ccfg),
                             reduct=json.dumps(B), reduct_size=len(B), empty_reduct=empty, accuracy=acc,
                             gmean=gm, worst_recall=wr, macro_f1=f1, time_tune_s=t_tune, time_reduct_s=t_red,
                             time_eval_s=time.perf_counter() - t1))
    return rows


def done_blocks(f):
    if not f.exists():
        return set()
    with open(f) as fh:
        return {(int(r["seed"]), int(r["fold"])) for r in csv.DictReader(fh)}


def run_dataset(name, group, only_block=None, seeds=None):
    """Blocks of `name` for the given seeds; one CSV per (dataset, seed) so that seeds can run in parallel."""
    warnings.filterwarnings("ignore")
    import e1_run as R
    loader = {n: l for n, g, l in all_loaders()}[name]
    X, y, types = loader()
    Xdf, arr, is_cat = R._prep(X, types)
    is_cat = np.array(is_cat)
    yv = np.asarray(y)
    t_all = time.perf_counter()
    for seed in (seeds or SEEDS):
        f = OUT / f"{name}__s{seed}.csv"
        done = done_blocks(f)
        new = not f.exists()
        with open(f, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            cv = StratifiedKFold(5, shuffle=True, random_state=seed)
            for fold, (tr, te) in enumerate(cv.split(X, y), 1):
                if (seed, fold) in done or (only_block and (seed, fold) != only_block):
                    continue
                for r in run_fold(name, group, Xdf, arr, is_cat, types, yv, seed, fold, tr, te):
                    w.writerow({k: r.get(k, "") for k in FIELDS})
                fh.flush()
    return name, time.perf_counter() - t_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", nargs=3, metavar=("NAME", "SEED", "FOLD"))
    a = ap.parse_args()
    L = {n: g for n, g, l in all_loaders() if g in ("A", "B")}
    if a.smoke:
        n, s, fo = a.smoke[0], int(a.smoke[1]), int(a.smoke[2])
        print(run_dataset(n, L[n], only_block=(s, fo), seeds=[s]))
        return
    names = a.names or list(L)
    sizes = {n: len(l()[0]) ** 2 * l()[0].shape[1] for n, g, l in all_loaders() if n in names}
    tasks = sorted(((n, s) for n in names for s in SEEDS), key=lambda t: -sizes[t[0]])
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(run_dataset, n, L[n], None, [s]): (n, s) for n, s in tasks}
        for fu in as_completed(futs):
            try:
                n, t = fu.result()
                print(f"DONE {n} seed {futs[fu][1]} {t/60:.1f} min", flush=True)
            except Exception as e:     # report and keep the other tasks running
                print(f"FAILED {futs[fu]}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
