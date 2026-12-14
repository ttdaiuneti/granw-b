"""Gate: the fast E1 core must reproduce the locked raw_results.csv (seed 42, locked delta)
for the gamma_soft reduct size and the GranW / Gran-unw G-mean on every D-A fold, and the
G0 gamma_w0 reduct sizes."""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import e1_core as C
from e1_data import DA_LOADERS, HERE
from baseline_ifrowann_faithful import (preprocess_minmax, compute_sigma_and_range,
                                        greedy_reduct_JFRS_generic, compute_gamma_soft)
from pilot_granule_classifier import granule_predict as old_predict, cross_R_CO

raw = pd.read_csv(HERE.parent / "raw_results.csv")
g0 = pd.read_csv(HERE / "g0_results.csv")
lk = raw.set_index(["dataset", "fold", "method"])
bad = 0
tot_tie = tot_cmp = 0
for name, loader in DA_LOADERS:
    X, y, types = loader()
    X = preprocess_minmax(X, types)
    is_cat = [types[c] == "categorical" for c in X.columns]
    arr = X.values.astype(float)
    yv = y.values
    t0 = time.perf_counter()
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y), 1):
        delta = float(lk.loc[(name, fold, "GranW"), "delta"])
        sig, _ = compute_sigma_and_range(X.iloc[tr], types)
        sigma = [sig[c] for c in range(arr.shape[1])]
        S = C.build_S(arr[tr], is_cat, sigma)
        B, *_ = C.backward_search(S, yv[tr], delta, "soft")
        Bo, _ = greedy_reduct_JFRS_generic(X.iloc[tr], y.iloc[tr], sig, delta, types,
                                           compute_gamma_soft, value_ranges=_)
        Bw, *_ = C.backward_search(S, yv[tr], delta, "w0")
        g0_set = g0[(g0.dataset == name) & (g0.fold == fold) & (g0.criterion == "gamma_w0")].reduct.iloc[0]
        same_red = sorted(B) == sorted(Bo) and sorted(Bw) == [int(v) for v in str(g0_set).split()]
        # point-level agreement with the old classifier, excluding tie cases
        R = cross_R_CO(X.iloc[tr], X.iloc[te], B, sig, types, m_total=arr.shape[1])
        cls = np.unique(yv[tr])
        n_cmp = n_agree = n_tie = 0
        for wtd in (True, False):
            po = old_predict(X.iloc[tr], y.iloc[tr], X.iloc[te], Bo, sig, types, delta, weighted=wtd)
            pn = C.granule_predict(arr[tr], yv[tr], arr[te], B, is_cat, sigma, delta, wtd)
            for i in range(len(te)):
                g = np.where(R[i] >= delta)[0]
                w = {k: (1 / max(np.sum(yv[tr] == k), 5) if wtd else 1.0) for k in cls}
                ms = np.array([w[k] * R[i][g][yv[tr][g] == k].sum() for k in cls]) if len(g) else None
                tie = ms is None or np.sum(ms >= ms.max() * (1 - 1e-9)) > 1
                if tie:
                    n_tie += 1
                    continue
                n_cmp += 1
                n_agree += int(po[i] == pn[i])
        ok = same_red and n_agree == n_cmp
        bad += not ok
        tot_tie += n_tie; tot_cmp += n_cmp
        if not ok:
            print(f"MISMATCH {name} f{fold}: same_reduct={same_red} agree {n_agree}/{n_cmp}", flush=True)
    print(f"{name}: done in {time.perf_counter()-t0:.1f}s", flush=True)
print(f"compared {tot_cmp} non-tie test predictions; excluded {tot_tie} (empty granule or mass tie)")
print("GATE", "PASS" if bad == 0 else f"FAIL ({bad} folds)")
sys.exit(int(bad > 0))
