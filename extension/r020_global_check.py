"""R020 round 2, C4: does the global min-max of e1_run._prep change any recorded result?
Reruns, with that step switched off (continuous columns raw; every method then scales on its own training rows):
  (H) every block flagged by r020_const_cols.py (a continuous attribute constant on the training rows of some split
      but not on its evaluated rows), and
  (N) one block per dataset that is NOT flagged (the first of seed 42..46 x fold 1..5), as a control for the
      blocks where exact arithmetic predicts no change;
and in each block every recorded pipeline: the main pipelines and untuned external methods (e1_out; group D:
e1b_out_full), tuned external methods (e1b_out), tuned external methods on the GranW-B reduct (e1c_out) and the
published-reducer pipelines (e1j_out, groups A and B). Compares with the locked files.
usage: python3 r020_global_check.py <scratch dir> [--workers N] [--compare-only]
output: <scratch>/global_rows.csv, <scratch>/global_compare.csv; summary on stdout (log: r020_global_check.log)"""
import argparse
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from r020_const_rerun import patch, hits_of  # noqa: E402

HERE = Path(__file__).resolve().parent
KEEP = ["method", "config", "delta", "reduct", "gmean", "worst_recall"]


def run_block(name, group, seed, fold, kind, scratch):
    warnings.filterwarnings("ignore")
    import e1_run as R
    patch()
    import e1b_baselines as Bl
    import e1b_run as BR
    from e1b_data import all_loaders_b
    X, y, types = {n: ld for n, g, ld in all_loaders_b()}[name]()
    Xdf, arr, is_cat = R._prep(X, types)
    cols, yv, is_cat = list(Xdf.columns), np.asarray(y), np.array(is_cat)
    tr, te = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))[fold - 1]
    base = dict(dataset=name, group=group, seed=seed, fold=fold, kind=kind)
    rows = []

    def add(src, r, method=None):
        d = {k: r.get(k) for k in KEEP}
        if method:
            d["method"] = method
        rows.append(dict(base, src=src, **d))
    main = BR.cofrs_rows(name, group, X, y, types, seed, fold, tr, te) if group == "D" else \
        R.run_fold(name, group, X, y, types, seed, fold, tr, te)
    for r in main:
        add("e1b_out_full" if group == "D" else "e1_out", r)
    Bl.MODELS = ["kNN_T", "SVM_T", "SVM_bal_T", "SMOTE_kNN_T", "SMOTE_SVM_T", "MICE_SMOTE_SVM_T",
                 "kNN_polar_T", "SVM_polar_T"]
    for r in Bl.run_fair_baselines(arr, yv, tr, te, is_cat, types, cols, seed, fold):
        add("e1b_out", r)
    p4 = pd.read_csv(HERE / ("e1b_out_full" if group == "D" else "e1_out") / f"{name}.csv")
    B = sorted(json.loads(p4[(p4.method == "P4") & (p4.seed == seed) & (p4.fold == fold)].reduct.iloc[0]))
    Bl.MODELS = ["SVM_bal_T", "SMOTE_SVM_T", "kNN_T"]
    for r in Bl.run_fair_baselines(arr[:, B], yv, tr, te, is_cat[B], {cols[i]: types[cols[i]] for i in B},
                                   [cols[i] for i in B], seed, fold):
        add("e1c_out", r, r["method"] + "@B4")
    if group in ("A", "B"):
        import e1j_run as J
        jdir = Path(scratch) / "e1j" / f"{name}__s{seed}__f{fold}"
        jdir.mkdir(parents=True, exist_ok=True)
        J.OUT = jdir                       # one folder per block: parallel blocks never share a file
        J.run_dataset(name, group, only_block=(seed, fold), seeds=[seed])
        jj = pd.read_csv(jdir / f"{name}__s{seed}.csv")
        for _, r in jj[jj.fold == fold].iterrows():
            add("e1j_out", dict(method=r.method, config=f"{r.reducer_cfg}|{r.clf_cfg}", reduct=r.reduct,
                                gmean=r.gmean, worst_recall=r.worst_recall))
    return rows


def locked(src, name, seed, fold):
    if src == "e1j_out":
        t = pd.read_csv(HERE / src / f"{name}__s{seed}.csv")
        t = t.assign(config=t.reducer_cfg.astype(str) + "|" + t.clf_cfg.astype(str))
    else:
        f = HERE / src / f"{name}.csv"
        if not f.exists():
            return None
        t = pd.read_csv(f)
    return t[(t.seed == seed) & (t.fold == fold)]


def same(a, b):
    if pd.isna(a) and pd.isna(b):
        return True
    try:
        return abs(float(a) - float(b)) < 1e-12
    except (TypeError, ValueError):
        return str(a) == str(b)


def compare(new, scratch):
    out = []
    for (name, seed, fold, src), g in new.groupby(["dataset", "seed", "fold", "src"]):
        old = locked(src, name, seed, fold)
        for _, r in g.iterrows():
            o = old[old.method == r.method] if old is not None else pd.DataFrame()
            if len(o) != 1:
                continue                   # e.g. diagnostic rows that are not stored in this file
            o = o.iloc[0]
            diff = [k for k in ("config", "delta", "reduct", "gmean", "worst_recall")
                    if k in o.index and not same(r[k], o[k])]
            out.append(dict(dataset=name, seed=seed, fold=fold, kind=r.kind, src=src, method=r.method,
                            changed=",".join(diff), dG=float(r.gmean) - float(o.gmean)
                            if pd.notna(r.gmean) and pd.notna(o.gmean) else np.nan,
                            dW=float(r.worst_recall) - float(o.worst_recall)
                            if pd.notna(r.worst_recall) and pd.notna(o.worst_recall) else np.nan))
    c = pd.DataFrame(out)
    c.to_csv(Path(scratch) / "global_compare.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 500)
    s = c.groupby(["kind", "src", "method"]).agg(
        rows=("changed", "size"), changed=("changed", lambda x: int((x != "").sum())),
        result_changed=("dG", lambda x: int((np.abs(x.fillna(0)) > 1e-12).sum())),
        max_abs_dG=("dG", lambda x: float(np.nanmax(np.abs(x))) if x.notna().any() else 0.0))
    print(s.to_string())
    print("\nblocks:", c.groupby("kind")[["dataset", "seed", "fold"]].apply(lambda t: len(t.drop_duplicates())).to_dict())
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scratch")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--compare-only", action="store_true")
    a = ap.parse_args()
    if a.compare_only:
        return compare(pd.read_csv(Path(a.scratch) / "global_rows.csv"), a.scratch)
    Path(a.scratch, "e1j").mkdir(parents=True, exist_ok=True)
    import e1_run as R
    from e1b_data import all_loaders_b
    jobs = []
    for name, group, loader in all_loaders_b():
        X, y, types = loader()
        _, arr, is_cat = R._prep(X, types)
        h = hits_of(arr, np.asarray(y), np.where(~np.asarray(is_cat))[0])
        jobs += [(name, group, s, f, "H") for (s, f) in h]
        free = [(s, f) for s in range(42, 47) for f in range(1, 6) if (s, f) not in h]
        if free:                           # a dataset whose 25 blocks are all flagged has no control block
            jobs.append((name, group, *free[0], "N"))
    print(len(jobs), "blocks:", sum(j[4] == "H" for j in jobs), "flagged,", sum(j[4] == "N" for j in jobs),
          "control", flush=True)
    rows, fails = [], []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(run_block, *j, a.scratch): j for j in jobs}
        for fu in as_completed(futs):
            try:
                rows += fu.result()
                pd.DataFrame(rows).to_csv(Path(a.scratch) / "global_rows.csv", index=False)
            except Exception as e:     # noqa: BLE001
                fails.append((futs[fu], repr(e)))
                print("FAILED", futs[fu], repr(e), flush=True)
    print("failed blocks:", len(fails), flush=True)
    return compare(pd.DataFrame(rows), a.scratch)


if __name__ == "__main__":
    sys.exit(main())
