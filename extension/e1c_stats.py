"""Phân tích E1c đúng theo e1_config.md §11.3 (viết trước khi xem kết quả)."""
import glob
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from e1_stats import holm
from e2b_tables import hodges_lehmann, tost
from e1_data import HERE


def load():
    e1 = pd.concat([pd.read_csv(f) for f in glob.glob(str(HERE / "e1_out" / "*.csv"))])
    full = pd.concat([pd.read_csv(f) for f in glob.glob(str(HERE / "e1b_out_full" / "*.csv"))])
    b = pd.concat([pd.read_csv(f) for f in glob.glob(str(HERE / "e1b_out" / "*.csv"))])
    c = pd.concat([pd.read_csv(f) for f in glob.glob(str(HERE / "e1c_out" / "*.csv"))])
    blk = c.groupby(["dataset", "method"]).apply(lambda g: g[["seed", "fold"]].drop_duplicates().shape[0])
    assert (blk == 25).all(), blk[blk != 25]
    return pd.concat([e1, full, b, c], ignore_index=True)


def ds_mean(d, m, metric, names):
    x = d[(d.method == m) & d.dataset.isin(names)].groupby("dataset")[metric].mean()
    assert len(x) == len(names), (m, len(x))
    return x.loc[names]


FAMILY = [("a", "SVM_bal_T@B4", "SVM_bal_T"), ("b", "P4", "SVM_bal_T@B4"),
          ("c1", "SMOTE_SVM_T@B4", "SMOTE_SVM_T"), ("c2", "kNN_T@B4", "kNN_T")]


def report(d, names, title):
    print(f"\n== {title} (N={len(names)})")
    for metric in ("gmean", "worst_recall"):
        res = []
        for tag, x, y in FAMILY:
            diff = ds_mean(d, x, metric, names) - ds_mean(d, y, metric, names)
            p = wilcoxon(diff, zero_method="zsplit").pvalue
            hl, lo, hi = hodges_lehmann(diff.values)
            res.append((tag, x, y, diff.mean(), (diff > 1e-9).sum(), (diff.abs() <= 1e-9).sum(), (diff < -1e-9).sum(),
                        p, hl, lo, hi, tost(diff.values, 0.02)))
        adj = holm(np.array([r[7] for r in res]))
        print(f"-- {metric}")
        for r, a in zip(res, adj):
            print(f"({r[0]}) {r[1]:>15} - {r[2]:<13} Δ={r[3]:+.3f} W/T/L={r[4]}/{r[5]}/{r[6]} p={r[7]:.4f} "
                  f"pHolm={a:.4f} HL={r[8]:+.3f} [{r[9]:+.3f},{r[10]:+.3f}] TOST={r[11]:.3f}")
    for m in ("P4", "SVM_bal_T", "SVM_bal_T@B4"):
        print(f"   mean G-mean {m}: {ds_mean(d, m, 'gmean', names).mean():.3f}")


if __name__ == "__main__":
    d = load()
    g = d.groupby("dataset").group.first()
    real = sorted(g[g.isin(["A", "B"])].index)
    report(d, real, "17 bộ thực (chính)")
    report(d, sorted(g[g == "C"].index), "nhóm C (phụ)")
    report(d, sorted(g[g == "D"].index), "nhóm D (phụ)")
