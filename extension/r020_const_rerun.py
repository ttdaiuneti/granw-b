"""R020 round 2, C4 exception. For every (dataset, seed, outer fold) block in which some split (outer, or one of the
three inner splits) has a continuous attribute constant on its training rows but not on its evaluated rows
(r020_const_cols.py), rerun with the global min-max of e1_run._prep switched off (continuous columns raw, every
method then scales on its own training rows only) and compare with the locked results:
  - tuned external methods (e1b_baselines.run_fair_baselines)           vs e1b_out
  - tuned external methods on the reduct of GranW-B (MODELS_B4)         vs e1c_out
  - untuned external methods (e1_run.run_baselines), outer hits only     vs e1_out
  - the four published-reducer pipelines (groups A and B)               vs e1j_out
usage: python3 r020_const_rerun.py <scratch dir> [--workers N]   (log: r020_const_rerun.log, rows: <scratch>/*.csv)"""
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

HERE = Path(__file__).resolve().parent
COLS = ["method", "config", "gmean", "worst_recall"]


def patch():
    import baseline_ifrowann_faithful as BF
    if getattr(BF, "_r020_patched", False):
        return
    orig = BF.preprocess_minmax

    def no_scale(df, types):
        out = orig(df, types)
        for c in out.columns:
            if types.get(c, "categorical") == "continuous":
                out[c] = pd.to_numeric(df[c], errors="coerce")       # raw values, no global scaling
        return out
    BF.preprocess_minmax = no_scale
    BF._r020_patched = True


def hits_of(arr, y, con):
    from r020_const_cols import bad_cols
    out = {}
    for seed in range(42, 47):
        for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(arr, y), 1):
            labs = ["outer"] if bad_cols(arr, tr, te, con) else []
            inner = StratifiedKFold(3, shuffle=True, random_state=seed * 100 + fold).split(arr[tr], y[tr])
            labs += [f"inner{i}" for i, (a, b) in enumerate(inner, 1) if bad_cols(arr, tr[a], tr[b], con)]
            if labs:
                out[(seed, fold)] = labs
    return out


def run_block(name, group, seed, fold, labs, scratch):
    warnings.filterwarnings("ignore")
    import e1_run as R                     # sets the import path for baseline_ifrowann_faithful
    patch()
    import e1b_baselines as Bl
    from e1b_data import all_loaders_b
    X, y, types = {n: ld for n, g, ld in all_loaders_b()}[name]()
    Xdf, arr, is_cat = R._prep(X, types)
    cols, yv, is_cat = list(Xdf.columns), np.asarray(y), np.array(is_cat)
    tr, te = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))[fold - 1]
    base = dict(dataset=name, group=group, seed=seed, fold=fold, hits="+".join(labs))
    rows = []
    Bl.MODELS = ["kNN_T", "SVM_T", "SVM_bal_T", "SMOTE_kNN_T", "SMOTE_SVM_T", "MICE_SMOTE_SVM_T",
                 "kNN_polar_T", "SVM_polar_T"]
    for r in Bl.run_fair_baselines(arr, yv, tr, te, is_cat, types, cols, seed, fold):
        rows.append(dict(base, src="e1b_out", **{k: r.get(k) for k in COLS}))
    p4src = HERE / ("e1b_out_full" if group == "D" else "e1_out") / f"{name}.csv"
    p4 = pd.read_csv(p4src)
    B = sorted(json.loads(p4[(p4.method == "P4") & (p4.seed == seed) & (p4.fold == fold)].reduct.iloc[0]))
    Bl.MODELS = ["SVM_bal_T", "SMOTE_SVM_T", "kNN_T"]
    for r in Bl.run_fair_baselines(arr[:, B], yv, tr, te, is_cat[B], {cols[i]: types[cols[i]] for i in B},
                                   [cols[i] for i in B], seed, fold):
        rows.append(dict(base, src="e1c_out", **dict({k: r.get(k) for k in COLS}, method=r["method"] + "@B4")))
    if "outer" in labs and group in ("A", "B", "C"):
        for r in R.run_baselines(Xdf, arr, yv, tr, te, is_cat, types, seed):
            rows.append(dict(base, src="e1_out", **{k: r.get(k) for k in COLS}))
    if group in ("A", "B"):
        jdir = Path(scratch) / "e1j" / f"{name}__s{seed}__f{fold}"
        jdir.mkdir(parents=True, exist_ok=True)
        os.environ["E1J_OUT"] = str(jdir)
        import e1j_run as J
        J.OUT = jdir                       # one folder per block: parallel blocks never share a file
        J.run_dataset(name, group, only_block=(seed, fold), seeds=[seed])
        jj = pd.read_csv(jdir / f"{name}__s{seed}.csv")
        for _, r in jj[jj.fold == fold].iterrows():
            rows.append(dict(base, src="e1j_out", method=r.method, config=f"{r.reducer_cfg}|{r.clf_cfg}",
                             gmean=r.gmean, worst_recall=r.worst_recall, reduct=r.reduct))
    return rows


def locked(src, name, seed, fold):
    d = HERE / src
    if src == "e1j_out":
        t = pd.read_csv(d / f"{name}__s{seed}.csv")
        t = t.assign(config=t.reducer_cfg.astype(str) + "|" + t.clf_cfg.astype(str))
    else:
        f = d / f"{name}.csv"
        if not f.exists():
            return None
        t = pd.read_csv(f)
    return t[(t.seed == seed) & (t.fold == fold)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scratch")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--compare-only", action="store_true", help="reuse <scratch>/r020_const_rerun_rows.csv")
    a = ap.parse_args()
    if a.compare_only:
        return compare(pd.read_csv(Path(a.scratch) / "r020_const_rerun_rows.csv"), a.scratch)
    Path(a.scratch, "e1j").mkdir(parents=True, exist_ok=True)
    import e1_run as R
    from e1b_data import all_loaders_b
    jobs = []
    for name, group, loader in all_loaders_b():
        X, y, types = loader()
        _, arr, is_cat = R._prep(X, types)
        for (seed, fold), labs in hits_of(arr, np.asarray(y), np.where(~np.asarray(is_cat))[0]).items():
            jobs.append((name, group, seed, fold, labs))
    print(len(jobs), "blocks to rerun", flush=True)
    patch()
    allrows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(run_block, *j, a.scratch): j for j in jobs}
        for fu in as_completed(futs):
            allrows += fu.result()
    new = pd.DataFrame(allrows)
    new.to_csv(Path(a.scratch) / "r020_const_rerun_rows.csv", index=False)
    return compare(pd.read_csv(Path(a.scratch) / "r020_const_rerun_rows.csv"), a.scratch)


def compare(new, scratch):
    out = []
    for (name, seed, fold, src), g in new.groupby(["dataset", "seed", "fold", "src"]):
        old = locked(src, name, seed, fold)
        for _, r in g.iterrows():
            o = old[old.method == r.method] if old is not None else pd.DataFrame()
            if len(o) != 1:
                out.append(dict(dataset=name, seed=seed, fold=fold, src=src, method=r.method, status="NO LOCKED ROW"))
                continue
            o = o.iloc[0]
            same_cfg = str(o.config) == str(r.config) if src != "e1_out" else True     # e1_out: untuned
            dg = float(r.gmean) - float(o.gmean) if pd.notna(r.gmean) and pd.notna(o.gmean) else np.nan
            dw = float(r.worst_recall) - float(o.worst_recall) if pd.notna(r.worst_recall) else np.nan
            out.append(dict(dataset=name, seed=seed, fold=fold, hits=r.hits, src=src, method=r.method,
                            same_config=same_cfg, dG=dg, dW=dw,
                            status="identical" if same_cfg and abs(dg) < 1e-12 and abs(dw) < 1e-12 else "DIFFERENT"))
    cmp_ = pd.DataFrame(out)
    cmp_.to_csv(Path(scratch) / "r020_const_rerun_compare.csv", index=False)
    pd.set_option("display.width", 220)
    print(cmp_.groupby(["src", "method"]).agg(n=("status", "size"),
                                               different=("status", lambda s: int((s != "identical").sum())),
                                               max_abs_dG=("dG", lambda s: float(np.nanmax(np.abs(s))) if len(s) else 0.0)))
    print(cmp_[cmp_.status != "identical"].to_string())


if __name__ == "__main__":
    sys.exit(main())
