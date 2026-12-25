"""Peak memory of one outer fold of the GranW-B pipeline (inner tuning of delta + similarity tensor +
backward search + prediction), seed 42 fold 1. usage: /usr/bin/time -l python3 e1m_peak_mem.py NAME  (macOS; output in e1m_peak_mem.log)"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.model_selection import StratifiedKFold
import e1_core as C, e1_run as R
from e1_data import all_loaders
name = sys.argv[1]
X, y, types = {n: l for n, g, l in all_loaders()}[name]()
tr, te = next(iter(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)))
Xdf, arr, is_cat = R._prep(X, types); yv = np.asarray(y)
t0 = time.perf_counter()
dstar = R.tune_deltas(arr, yv, tr, is_cat, Xdf, types, 42, 1)
sigma, _ = R._sigma(Xdf.iloc[tr], types)
S = C.build_S(arr[tr], is_cat, sigma)
B, *_ = C.backward_search(S, yv[tr], dstar["P4"], "w0")
pred = C.granule_predict(arr[tr], yv[tr], arr[te], B, is_cat, sigma, dstar["P4"], True)
print(name, "n_train", len(tr), "m", arr.shape[1], "S bytes", S.nbytes, "dtype", S.dtype, "B", sorted(B), "sec", round(time.perf_counter() - t0, 1))
