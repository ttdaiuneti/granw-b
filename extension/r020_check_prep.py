"""Review check (global min-max before the folds): replace the global min-max of e1_run._prep by label encoding
only (continuous columns raw) and rerun four E1j blocks; compare with the locked e1j_out.
usage: python3 r020_check_prep.py <extension dir> <scratch output dir>   (log: r020_check_prep.log)"""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
EXT = sys.argv[1]; OUT = sys.argv[2]
os.environ["E1J_OUT"] = OUT
sys.path.insert(0, EXT); sys.path.insert(0, os.path.dirname(EXT))
import numpy as np, pandas as pd, warnings
sys.path.insert(0, os.path.dirname(EXT)); os.environ["GRANWB_OFFLINE"] = "1"; import netcache  # noqa: E402,F401  (shipped UCI copies)
warnings.filterwarnings("ignore")
import e1_run as R
import baseline_ifrowann_faithful as BF
orig = BF.preprocess_minmax
def no_scale(df, types):
    out = orig(df, types)
    for c in out.columns:
        if types.get(c, "categorical") == "continuous":
            out[c] = pd.to_numeric(df[c], errors="coerce")       # raw values, no global scaling
    return out
BF.preprocess_minmax = no_scale
import e1j_run as J
for name, seed, fold in [("Hepatitis", 42, 1), ("Pima", 43, 2), ("Credit", 44, 3), ("Heart_Hungarian", 45, 4)]:
    L = {n: g for n, g, l in J.all_loaders() if g in ("A", "B")}
    J.run_dataset(name, L[name], only_block=(seed, fold), seeds=[seed])
    a = pd.read_csv(f"{OUT}/{name}__s{seed}.csv"); a = a[a.fold == fold]
    b = pd.read_csv(f"{EXT}/e1j_out/{name}__s{seed}.csv"); b = b[b.fold == fold]
    cols = ["method", "reducer_cfg", "clf_cfg", "reduct", "gmean", "worst_recall"]
    same = (a[cols].astype(str).values == b[cols].astype(str).values).all()
    print(name, seed, fold, "identical" if same else "DIFFERENT", "| max |dG| =", float(np.abs(a.gmean.values - b.gmean.values).max()))
