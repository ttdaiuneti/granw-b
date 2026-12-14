"""Tie-rule sensitivity of GranW on the 17 primary datasets, using the delta and reduct
stored by E1 for P2 and P4 (no reduct search is repeated).

For every (dataset, seed, fold, pipeline):
  * new rule (e1_core): recomputed and ASSERTED equal to the E1 G-mean / worst-recall;
  * old rule (pilot_granule_classifier.granule_predict: argsort fallback, float arg-max)
    under N_PERM random permutations of the training rows, which changes only how ties
    are ordered;
  * share of test points whose granule is empty (fallback) or whose top masses tie.
Output: e1_ties.csv (one row per block x pipeline x permutation) and a printed summary.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import e1_core as C  # noqa: E402
from e1_data import all_loaders, HERE  # noqa: E402
from e1_run import _prep, _sigma  # noqa: E402

N_PERM = 20
OUT = HERE / "e1_ties.csv"
PIPE_W = {"P2": True, "P4": True}


def tie_stats(T, ytr, delta, m, weighted):
    """Per test row: empty granule? top-2 class masses equal up to REL_TIE?"""
    classes = np.unique(ytr)
    oh = (ytr[:, None] == classes[None, :]).astype(float)
    w = 1.0 / np.maximum(oh.sum(axis=0), C.M0) if weighted else np.ones(len(classes))
    mask = T >= delta * m - C.TOL
    empty = ~mask.any(axis=1)
    mass = (np.where(mask, T, 0.0) @ oh) * w[None, :]
    mx = mass.max(axis=1)
    tie = (mass >= (mx - C.REL_TIE * np.abs(mx))[:, None]).sum(axis=1) > 1
    return empty, tie & ~empty


def run_one(name):
    warnings.filterwarnings("ignore")
    from pilot_granule_classifier import granule_predict as old_predict
    L = {n: l for n, g, l in all_loaders()}
    X, y, types = L[name]()
    Xdf, arr, is_cat = _prep(X, types)
    yv = np.asarray(y)
    e1 = pd.read_csv(HERE / "e1_out" / f"{name}.csv")
    e1 = e1[e1.method.isin(PIPE_W)].set_index(["seed", "fold", "method"])
    rows = []
    for seed in sorted(e1.index.get_level_values(0).unique()):
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(cv.split(X, y), 1):
            sigma, _ = _sigma(Xdf.iloc[tr], types)
            sig_dict = dict(enumerate(sigma))
            labels = np.unique(yv[tr])
            m = arr.shape[1]
            for p, wtd in PIPE_W.items():
                rec = e1.loc[(seed, fold, p)]
                d = float(rec.delta)
                B = json.loads(rec.reduct)
                pn = C.granule_predict(arr[tr], yv[tr], arr[te], B, is_cat, sigma, d, wtd)
                acc, gm, wr, f1 = C.metrics(yv[te], pn, labels)
                assert abs(gm - rec.gmean) < 1e-12 and abs(wr - rec.worst_recall) < 1e-12, \
                    (name, seed, fold, p, gm, rec.gmean)
                T = C.cross_T(arr[tr], arr[te], B, is_cat, sigma)
                empty, tie = tie_stats(T, yv[tr], d, m, wtd)
                base = dict(dataset=name, seed=seed, fold=fold, method=p, delta=d,
                            new_gmean=gm, new_wr=wr, frac_fallback=empty.mean(),
                            frac_mass_tie=tie.mean())
                rng = np.random.default_rng(seed * 7919 + fold * 31 + (p == "P4"))
                for k in range(N_PERM):
                    perm = rng.permutation(len(tr))
                    trp = tr[perm]
                    po = old_predict(Xdf.iloc[trp], y.iloc[trp] if hasattr(y, "iloc") else pd.Series(yv[trp]),
                                     Xdf.iloc[te], B, sig_dict, types, d, weighted=wtd)
                    _, ogm, owr, _ = C.metrics(yv[te], np.asarray(po), labels)
                    rows.append(dict(base, perm=k, old_gmean=ogm, old_wr=owr,
                                     n_diff=int(np.sum(np.asarray(po) != pn))))
    return rows


def summarize(d):
    blk = d.groupby(["dataset", "method", "perm"])[["old_gmean", "old_wr"]].mean()
    new = d.groupby(["dataset", "method"])[["new_gmean", "new_wr", "frac_fallback", "frac_mass_tie"]].mean()
    rng_ = blk.groupby(["dataset", "method"]).agg(["min", "max", "std"])
    rng_.columns = ["_".join(c) for c in rng_.columns]
    s = new.join(rng_)
    pd.set_option("display.width", 250)
    print(s.round(4).to_string())
    for p in PIPE_W:
        t = s.xs(p, level="method")
        span = t["old_gmean_max"] - t["old_gmean_min"]
        print(f"\n{p}: fallback share mean {t.frac_fallback.mean():.3f} (max {t.frac_fallback.max():.3f}); "
              f"mass-tie share mean {t.frac_mass_tie.mean():.3f}; old-rule dataset-level G-mean span "
              f"(max-min over {N_PERM} perms) mean {span.mean():.4f}, max {span.max():.4f} ({span.idxmax()})")


def main():
    names = sys.argv[1:] or [n for n, g, l in all_loaders() if g in ("A", "B")]
    with ProcessPoolExecutor(max_workers=min(6, len(names))) as ex:
        allrows = [r for rows in ex.map(run_one, names) for r in rows]
    d = pd.DataFrame(allrows)
    d.to_csv(OUT if len(sys.argv) == 1 else HERE / "e1_ties_test.csv", index=False)
    summarize(d)


if __name__ == "__main__":
    main()
