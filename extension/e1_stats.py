"""E1 analysis, fixed before looking at the full results (e1_config.md section 6).
Primary family: the 17 natural-missingness datasets (groups A+B). Secondary: group C by
missingness mechanism. Dataset-level score = mean over the 25 (seed, fold) blocks."""

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, spearmanr

from e1_data import HERE, all_loaders

OUT = HERE / "e1_out"
MAIN = ["P4", "P2", "SVM_bal", "SMOTE_SVM", "MICE_SMOTE_SVM", "IFROWANN", "kNN_polar",
        "SVM_polar", "SMOTE_kNN", "kNN", "SVM"]
ABL = ["P1", "P2", "P3", "P4", "A1", "A2", "SM_random", "SM_topk_soft"]
METRICS = ["gmean", "worst_recall"]


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def load():
    frames = [pd.read_csv(f) for f in sorted(OUT.glob("*.csv"))]
    d = pd.concat(frames, ignore_index=True)
    blocks = d.groupby("dataset").apply(lambda g: g[["seed", "fold"]].drop_duplicates().shape[0])
    return d, blocks


def table(d, methods, metric, datasets):
    t = d[d.method.isin(methods) & d.dataset.isin(datasets)].groupby(["dataset", "method"])[metric].mean().unstack()
    return t[methods]


def report(d, datasets, label):
    print(f"\n=== {label}: {len(datasets)} datasets ===")
    for metric in METRICS:
        t = table(d, MAIN, metric, datasets).dropna()
        ranks = t.rank(axis=1, ascending=False).mean().sort_values()
        fr = friedmanchisquare(*[t[c] for c in t.columns])
        print(f"\n[{metric}] Friedman chi2={fr.statistic:.2f} p={fr.pvalue:.4g} (n={len(t)})")
        print("avg rank:", ", ".join(f"{k} {v:.2f}" for k, v in ranks.items()))
        others = [c for c in MAIN if c != "P4"]
        ps = [wilcoxon(t["P4"], t[c], zero_method="zsplit").pvalue for c in others]
        for c, p, pa in zip(others, ps, holm(np.array(ps))):
            diff = t["P4"] - t[c]
            print(f"  P4 vs {c:15s} mean diff {diff.mean():+.4f} W/T/L {(diff>1e-9).sum()}/{(diff.abs()<=1e-9).sum()}/{(diff<-1e-9).sum()} p={p:.4f} Holm={pa:.4f}")
        a = table(d, ABL, metric, datasets).dropna()
        print(f"  ablation means: " + ", ".join(f"{c} {a[c].mean():.4f}" for c in ABL))
        for x, yv in (("P4", "P2"), ("P3", "P1"), ("P2", "P1"), ("P4", "P3"),
                      ("P4", "SM_random"), ("P4", "SM_topk_soft"), ("P4", "A1"), ("P4", "A2")):
            diff = a[x] - a[yv]
            p = wilcoxon(a[x], a[yv], zero_method="zsplit").pvalue
            print(f"  {x} vs {yv:13s} {diff.mean():+.4f} W/T/L {(diff>1e-9).sum()}/{(diff.abs()<=1e-9).sum()}/{(diff<-1e-9).sum()} p={p:.4f}")
    return


def extras(d, primary):
    ir = {}
    for n, g, l in all_loaders():
        if n in primary:
            y = l()[1]
            c = np.bincount(pd.factorize(y)[0])
            ir[n] = c.max() / c.min()
    for metric in METRICS:
        a = table(d, ["P2", "P4"], metric, primary)
        gain = a["P4"] - a["P2"]
        irs = pd.Series(ir)[gain.index]
        r = spearmanr(irs, gain)
        print(f"\n[{metric}] Spearman(IR, P4-P2) rho={r.statistic:.3f} p={r.pvalue:.4f}; "
              f"IR>=3 mean gain {gain[irs>=3].mean():+.4f} (n={(irs>=3).sum()}), IR<3 {gain[irs<3].mean():+.4f}")
        lodo = []
        for leave in a.index:
            b = a.drop(index=leave)
            lodo.append(wilcoxon(b["P4"], b["P2"], zero_method="zsplit").pvalue)
        print(f"  LODO P4 vs P2 p range [{min(lodo):.4f}, {max(lodo):.4f}]")
    w = d[d.method.isin(["P2", "P4", "A2"])]
    for col in ("bound_ber_ok", "bound_recall_ok", "bound_worst_ok", "guarantee_ok", "bound_informative"):
        v = w[col].dropna().astype(str)
        v = v[v != ""]
        print(f"  {col}: {(v=='True').sum()}/{len(v)} True")


def main():
    d, blocks = load()
    incomplete = blocks[blocks < 25]
    if len(incomplete):
        print("WARNING incomplete datasets:", incomplete.to_dict())
    groups = d.groupby("dataset").group.first()
    primary = sorted(groups[groups.isin(["A", "B"])].index)
    report(d, primary, "PRIMARY (natural missingness)")
    extras(d, primary)
    for mech in ("MCAR", "MAR"):
        sec = sorted(n for n in groups[groups == "C"].index if n.endswith(mech))
        if sec:
            report(d, sec, f"SECONDARY group C {mech}")


if __name__ == "__main__":
    main()
