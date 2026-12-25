"""E1r runner (e1r_config.md): leave-one-out with the scales sigma_a recomputed without x, and the empty-granule
diagnostics, at the locked threshold delta* and reduct B* of GranW-B (P4, e1_out) on the 17 real-world datasets.
Output: e1r_out/<name>__s<seed>.csv, one row per (seed, fold); reruns skip finished blocks.
usage: python3 e1r_run.py [--workers N] [--smoke NAME SEED FOLD] [NAME ...]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("E1R_OUT", str(HERE / "e1r_out")))
FIELDS = ["dataset", "seed", "fold", "delta", "m", "n_tr", "B_star", "B_strict", "same", "size_star", "size_strict",
          "ctrl_B_ok", "ctrl_S_ok", "ctrl_gmean_ok",
          "gmean_star", "worst_star", "gmean_strict", "worst_strict",
          "gw_B_fixed", "gw_B_strict", "gw_A_fixed", "gw_A_strict",
          "ber_fixed", "ber_strict", "bound_strict_ok",
          "empty_loo", "empty_loo_min", "fb_loo_correct", "n_fb_loo", "ber_nofb",
          "empty_test", "fb_test_correct", "n_fb_test", "time_s"]


def strict_sigma_rows(col, sigma_full):
    """sigma_a^{(-x)} for every row x of a continuous column (std, ddof=1, over observed values of U minus x)."""
    o = ~np.isnan(col)
    n = int(o.sum())
    out = np.full(len(col), float(sigma_full))
    if n - 1 < 2:                                         # fewer than two values left: pandas gives NaN -> 1.0
        out[o] = 1.0
        return out
    v = col[o].astype(np.float64)
    m = v.mean()
    ss = ((v - m) ** 2).sum()
    ss_minus = np.maximum(ss - (v - m) ** 2 * n / (n - 1), 0.0)
    out[o] = np.sqrt(ss_minus / (n - 2))
    return out


def build_S_rows(arr, is_cat, sig_rows):
    """(m, n, n) float32; row x of attribute a uses sig_rows[a][x] (categorical: exact match)."""
    m, n = arr.shape[1], arr.shape[0]
    S = np.empty((m, n, n), dtype=np.float32)
    for c in range(m):
        a = arr[:, c][:, None]
        b = arr[:, c][None, :]
        both = ~np.isnan(a) & ~np.isnan(b)
        if is_cat[c]:
            s = (a == b).astype(float)
        else:
            d = np.abs(a - b)
            sg = sig_rows[c][:, None]
            with np.errstate(all="ignore"):
                s = np.where(sg <= 1e-12, (d == 0).astype(float), np.exp(-(d ** 2) / (sg ** 2)))
        S[c] = np.where(both, s, 0.0)
    return S


def loo_stats(C, T, y, thr):
    classes, oh, mass = C._masses(T, y, thr, loo=True, fallback=True, weighted=True)
    pred = C.argmax_lowest(mass)
    true = np.argmax(oh, axis=1)
    mask = T >= thr
    np.fill_diagonal(mask, False)
    empty = ~mask.any(axis=1)
    ok = pred == true
    K = oh.shape[1]
    ber = 1 - np.mean([ok[true == k].mean() for k in range(K)])
    ber_nofb = 1 - np.mean([(ok & ~empty)[true == k].mean() for k in range(K)])
    kmin = int(np.argmin(oh.sum(axis=0)))
    return dict(ber=float(ber), ber_nofb=float(ber_nofb), empty=float(empty.mean()),
                empty_min=float(empty[true == kmin].mean()), n_fb=int(empty.sum()),
                fb_correct=float(ok[empty].mean()) if empty.any() else float("nan"))


def run_block(name, X, y, types, seed, fold, tr, te, locked):
    import e1_core as C
    import e1_run as R
    t0 = time.perf_counter()
    Xdf, arr, is_cat = R._prep(X, types)
    yv = np.asarray(y)
    m = arr.shape[1]
    d = float(locked["delta"])
    Bstar = sorted(json.loads(locked["reduct"]))
    thr = d * m - C.TOL
    sigma, _ = R._sigma(Xdf.iloc[tr], types)
    a_tr, y_tr = arr[tr], yv[tr]
    labels = np.unique(y_tr)
    S = C.build_S(a_tr, is_cat, sigma)
    Bfix, *_ = C.backward_search(S, y_tr, d, "w0")
    ctrl_B = sorted(Bfix) == Bstar
    ctrl_S = np.array_equal(build_S_rows(a_tr, is_cat, [np.full(len(tr), float(s)) for s in sigma]), S)
    pred_star = C.granule_predict(a_tr, y_tr, arr[te], Bstar, is_cat, sigma, d, True)
    _, gm_s, wr_s, _ = C.metrics(yv[te], pred_star, labels)
    ctrl_g = abs(gm_s - float(locked["gmean"])) <= 1e-9
    Tte = C.cross_T(a_tr, arr[te], Bstar, is_cat, sigma)
    e_te = ~(Tte >= thr).any(axis=1)
    TA, TB = S.sum(axis=0, dtype=np.float64), S[Bstar].sum(axis=0, dtype=np.float64)
    gwA, gwB = C.gamma_w0(TA, y_tr, thr), C.gamma_w0(TB, y_tr, thr)
    lf = loo_stats(C, TB, y_tr, thr)
    del S
    sig_rows = [strict_sigma_rows(a_tr[:, c], sigma[c]) if not is_cat[c] else None for c in range(m)]
    Ss = build_S_rows(a_tr, is_cat, sig_rows)
    Bst, *_ = C.backward_search(Ss, y_tr, d, "w0")
    Bst = sorted(Bst)
    TAs, TBs = Ss.sum(axis=0, dtype=np.float64), Ss[Bstar].sum(axis=0, dtype=np.float64)
    gwAs, gwBs = C.gamma_w0(TAs, y_tr, thr), C.gamma_w0(TBs, y_tr, thr)
    ls = loo_stats(C, TBs, y_tr, thr)
    del Ss
    pred_st = C.granule_predict(a_tr, y_tr, arr[te], Bst, is_cat, sigma, d, True)
    _, gm_t, wr_t, _ = C.metrics(yv[te], pred_st, labels)
    ok_te = pred_star == yv[te]
    return dict(dataset=name, seed=seed, fold=fold, delta=d, m=m, n_tr=len(tr), B_star=json.dumps(Bstar),
                B_strict=json.dumps(Bst), same=int(Bst == Bstar), size_star=len(Bstar), size_strict=len(Bst),
                ctrl_B_ok=int(ctrl_B), ctrl_S_ok=int(ctrl_S), ctrl_gmean_ok=int(ctrl_g),
                gmean_star=gm_s, worst_star=wr_s, gmean_strict=gm_t, worst_strict=wr_t,
                gw_B_fixed=gwB, gw_B_strict=gwBs, gw_A_fixed=gwA, gw_A_strict=gwAs,
                ber_fixed=lf["ber"], ber_strict=ls["ber"], bound_strict_ok=int(ls["ber"] <= 2 * (1 - gwBs) + 1e-9),
                empty_loo=lf["empty"], empty_loo_min=lf["empty_min"], fb_loo_correct=lf["fb_correct"],
                n_fb_loo=lf["n_fb"], ber_nofb=lf["ber_nofb"],
                empty_test=float(e_te.mean()), fb_test_correct=float(ok_te[e_te].mean()) if e_te.any() else float("nan"),
                n_fb_test=int(e_te.sum()), time_s=time.perf_counter() - t0)


def loaders():
    from e1b_data import all_loaders_b
    return {n: ld for n, g, ld in all_loaders_b() if g in ("A", "B")}


def run_task(name, seed, only_fold=None):
    warnings.filterwarnings("ignore")
    __import__("e1_run")
    X, y, types = loaders()[name]()
    lk = pd.read_csv(HERE / "e1_out" / f"{name}.csv")
    lk = lk[(lk.method == "P4") & (lk.seed == seed)].set_index("fold")
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{name}__s{seed}.csv"
    done = set()
    if f.exists():
        with open(f) as fh:
            done = {int(r["fold"]) for r in csv.DictReader(fh)}
    new = not f.exists()
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y), 1):
            if fold in done or (only_fold and fold != only_fold):
                continue
            w.writerow(run_block(name, X, y, types, seed, fold, tr, te, lk.loc[fold]))
            fh.flush()
    return name, seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", nargs=3, metavar=("NAME", "SEED", "FOLD"))
    a = ap.parse_args()
    if a.smoke:
        n, s, fo = a.smoke
        run_task(n, int(s), int(fo))
        return
    names = a.names or list(loaders())
    tasks = [(n, s) for n in names for s in range(42, 47)]
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run_task, n, s): (n, s) for n, s in tasks}
        for fu in as_completed(futs):
            try:
                fu.result()
                print("DONE", futs[fu], flush=True)
            except Exception as e:
                print("FAILED", futs[fu], repr(e), flush=True)


if __name__ == "__main__":
    main()
