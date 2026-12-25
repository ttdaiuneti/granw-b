"""E1s runner (e1s_config.md): the bound with the fallback neighbourhood, the size of the fallback
neighbourhoods, and the criterion values of every candidate subset on the gamma^w search path, at the locked
threshold delta* and reduct B* of GranW-B (P4, e1_out) on the 17 real-world datasets.
Output: e1s_out/<name>__s<seed>.csv (one row per block) and e1s_cand/<name>__s<seed>.csv (one row per candidate).
usage: python3 e1s_run.py [--workers N] [--smoke NAME SEED FOLD] [NAME ...]"""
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
OUT = Path(os.environ.get("E1S_OUT", str(HERE / "e1s_out")))
CAND = Path(os.environ.get("E1S_CAND", str(HERE / "e1s_cand")))
FIELDS = ["dataset", "seed", "fold", "delta", "m", "n_tr", "n_te", "B_star",
          "ctrl_B_ok", "ctrl_gw_ok", "ctrl_ber_ok", "ctrl_gmean_ok", "ctrl_pred_ok",
          "gw_B", "gwN_B", "ber_fb", "bound", "boundN", "boundN_ok", "test_ber", "gmean_star",
          "n_fb_loo", "fb_loo_size_mean", "fb_loo_size_max", "fb_loo_gt_k0",
          "n_fb_test", "fb_test_size_mean", "fb_test_size_max", "fb_test_gt_k0", "time_s"]
CFIELDS = ["dataset", "seed", "fold", "round", "a", "size", "gw", "gsoft", "gwN", "ber_loo_fb", "test_ba", "test_gmean"]


def predict_from_T(C, T, y_tr, thr):
    """GranW prediction from the (n_te, n_tr) unnormalised cross-similarity T; same rule as C.granule_predict."""
    classes, oh = C._onehot(y_tr)
    w = 1.0 / np.maximum(oh.sum(axis=0), C.M0)
    mask = T >= thr
    W = np.where(mask, T, 0.0)
    empty = np.where(~mask.any(axis=1))[0]
    sizes = []
    if len(empty):
        nn = C.topk_with_ties(T[empty], C.K0)
        for r, i in enumerate(empty):
            W[i, nn[r]] = T[i, nn[r]]
            sizes.append(len(nn[r]))
    with np.errstate(all="ignore"):
        mass = (W @ oh) * w[None, :]
    return classes[C.argmax_lowest(mass)], sizes


def loo_fb_sizes(C, T, thr):
    mask = T >= thr
    np.fill_diagonal(mask, False)
    empty = np.where(~mask.any(axis=1))[0]
    if not len(empty):
        return []
    Tl = T[empty].copy()
    Tl[np.arange(len(empty)), empty] = -np.inf
    return [len(v) for v in C.topk_with_ties(Tl, C.K0)]


def bal_acc(y, pred, labels):
    return float(np.mean([np.mean(pred[y == k] == k) for k in labels]))


def run_block(name, X, y, types, seed, fold, tr, te, locked, lockr):
    import e1_core as C
    import e1_run as R
    from e1r_run import loo_stats
    t0 = time.perf_counter()
    Xdf, arr, is_cat = R._prep(X, types)
    yv = np.asarray(y)
    m = arr.shape[1]
    d = float(locked["delta"])
    Bstar = sorted(json.loads(locked["reduct"]))
    thr = d * m - C.TOL
    sigma, _ = R._sigma(Xdf.iloc[tr], types)
    a_tr, y_tr, y_te = arr[tr], yv[tr], yv[te]
    labels = np.unique(y_tr)
    S = C.build_S(a_tr, is_cat, sigma)
    Ste = np.stack([C.attr_sim(arr[te][:, c], a_tr[:, c], is_cat[c], sigma[c]) for c in range(m)]).astype(np.float64)
    cand = []
    # gamma^w search path, recording every candidate (same steps as C.backward_search with crit "w0")
    B = list(range(m))
    T = S.sum(axis=0, dtype=np.float64)
    g_full = C.gamma_w0(T, y_tr, thr)
    rnd = 0
    while len(B) > 1:
        rnd += 1
        best_a, best_g = None, -1.0
        for a in B:
            Tc = T - S[a]
            g = C.gamma_w0(Tc, y_tr, thr)
            if g > best_g:
                best_a, best_g = a, g
            Bc = [b for b in B if b != a]
            pc, _ = predict_from_T(C, Ste[Bc].sum(axis=0), y_tr, thr)
            _, gm_c, _, _ = C.metrics(y_te, pc, labels)
            cand.append(dict(dataset=name, seed=seed, fold=fold, round=rnd, a=a, size=len(Bc), gw=g,
                             gsoft=C.gamma_soft(Tc, y_tr, thr), gwN=C.gamma_wfb(Tc, y_tr, thr),
                             ber_loo_fb=loo_stats(C, Tc, y_tr, thr)["ber"],
                             test_ba=bal_acc(y_te, pc, labels), test_gmean=gm_c))
        if best_g >= g_full - C.EPS and best_g > C.TAU:
            B.remove(best_a)
            T = S[B].sum(axis=0, dtype=np.float64)
        else:
            break
    ctrl_B = sorted(B) == Bstar
    TB = S[Bstar].sum(axis=0, dtype=np.float64)
    gwB, gwN = C.gamma_w0(TB, y_tr, thr), C.gamma_wfb(TB, y_tr, thr)
    ber_fb = loo_stats(C, TB, y_tr, thr)["ber"]
    pred_ref = C.granule_predict(a_tr, y_tr, arr[te], Bstar, is_cat, sigma, d, True)
    pred, te_sizes = predict_from_T(C, Ste[Bstar].sum(axis=0), y_tr, thr)
    _, gm, _, _ = C.metrics(y_te, pred, labels)
    loo_sizes = loo_fb_sizes(C, TB, thr)
    k0 = C.K0

    def _st(v):
        return (float(np.mean(v)), int(np.max(v)), float(np.mean(np.array(v) > k0))) if v else (np.nan, 0, np.nan)
    ls, ts = _st(loo_sizes), _st(te_sizes)
    row = dict(dataset=name, seed=seed, fold=fold, delta=d, m=m, n_tr=len(tr), n_te=len(te), B_star=json.dumps(Bstar),
               ctrl_B_ok=int(ctrl_B), ctrl_gw_ok=int(abs(gwB - float(lockr["gw_B_fixed"])) <= 1e-12),
               ctrl_ber_ok=int(abs(ber_fb - float(lockr["ber_fixed"])) <= 1e-12),
               ctrl_gmean_ok=int(abs(gm - float(locked["gmean"])) <= 1e-9),
               ctrl_pred_ok=int(np.array_equal(pred, pred_ref)),
               gw_B=gwB, gwN_B=gwN, ber_fb=ber_fb, bound=2 * (1 - gwB), boundN=2 * (1 - gwN),
               boundN_ok=int(ber_fb <= 2 * (1 - gwN) + 1e-9), test_ber=1 - bal_acc(y_te, pred, labels), gmean_star=gm,
               n_fb_loo=len(loo_sizes), fb_loo_size_mean=ls[0], fb_loo_size_max=ls[1], fb_loo_gt_k0=ls[2],
               n_fb_test=len(te_sizes), fb_test_size_mean=ts[0], fb_test_size_max=ts[1], fb_test_gt_k0=ts[2],
               time_s=time.perf_counter() - t0)
    return row, cand


def loaders():
    from e1b_data import all_loaders_b
    return {n: ld for n, g, ld in all_loaders_b() if g in ("A", "B")}


def _done(f):
    if not f.exists():
        return set()
    with open(f) as fh:
        return {int(r["fold"]) for r in csv.DictReader(fh)}


def run_task(name, seed, only_fold=None):
    warnings.filterwarnings("ignore")
    __import__("e1_run")
    X, y, types = loaders()[name]()
    lk = pd.read_csv(HERE / "e1_out" / f"{name}.csv")
    lk = lk[(lk.method == "P4") & (lk.seed == seed)].set_index("fold")
    lr = pd.read_csv(HERE / "e1r_out" / f"{name}__s{seed}.csv").set_index("fold")
    OUT.mkdir(parents=True, exist_ok=True)
    CAND.mkdir(parents=True, exist_ok=True)
    f, fc = OUT / f"{name}__s{seed}.csv", CAND / f"{name}__s{seed}.csv"
    done = _done(f)
    newf, newc = not f.exists(), not fc.exists()
    with open(f, "a", newline="") as fh, open(fc, "a", newline="") as fhc:
        w, wc = csv.DictWriter(fh, fieldnames=FIELDS), csv.DictWriter(fhc, fieldnames=CFIELDS)
        if newf:
            w.writeheader()
        if newc:
            wc.writeheader()
        for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y), 1):
            if fold in done or (only_fold and fold != only_fold):
                continue
            row, cand = run_block(name, X, y, types, seed, fold, tr, te, lk.loc[fold], lr.loc[fold])
            wc.writerows(cand)          # candidates first, so a block row implies its candidates are written
            fhc.flush()
            w.writerow(row)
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
