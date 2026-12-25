"""E1s numbers (e1s_config.md section 3): tightness of the bound with and without the fallback, the correlation of
the bound with the test error within and between datasets, the ranking of candidate subsets on the gamma^w search
path, and the size of the fallback neighbourhoods, at the locked delta* and B* of GranW-B on the 17 real-world
datasets. Writes manuscript_ai/numbers_s.tex and manuscript_ai/tables/bound_perds.tex.
Writes nothing if a block is missing or a control failed."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent
MS = HERE.parent / "manuscript_ai"
NUM = {}


def num(k, v, fmt="{:.3f}"):
    assert k not in NUM, k
    NUM[k] = v if isinstance(v, str) else fmt.format(v)


def rho(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return spearmanr(a, b).statistic


def cand_rho(c, q, target):
    """mean over datasets of mean over blocks of mean over rounds of Spearman(q, target) among candidates."""
    r = (c.groupby(["dataset", "seed", "fold", "round"])
         .apply(lambda g: rho(g[q].to_numpy(), g[target].to_numpy()) if len(g) >= 3 else np.nan)
         .rename("r").reset_index().dropna())
    return r.groupby(["dataset", "seed", "fold"]).r.mean().groupby("dataset").mean()


def main():
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(HERE / "e1s_out" / "*.csv")))], ignore_index=True)
    r = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(HERE / "e1r_out" / "*.csv")))], ignore_index=True)
    c = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(HERE / "e1s_cand" / "*.csv")))], ignore_index=True)
    ctrl = ["ctrl_B_ok", "ctrl_gw_ok", "ctrl_ber_ok", "ctrl_gmean_ok", "ctrl_pred_ok"]
    ok = (len(d) == 17 * 25 and d.dataset.nunique() == 17 and not d.duplicated(["dataset", "seed", "fold"]).any()
          and d[ctrl].all().all() and not c.duplicated(["dataset", "seed", "fold", "round", "a"]).any())
    if not ok:
        print("E1s incomplete or a control failed; nothing written")
        return
    d = d.merge(r[["dataset", "seed", "fold", "empty_loo"]], on=["dataset", "seed", "fold"], validate="1:1")
    num("sBlocks", str(len(d)))
    num("sBoundNViol", str(int((1 - d.boundN_ok).sum())))
    # tightness over folds
    gap, gapN = d.bound - d.ber_fb, d.boundN - d.ber_fb
    for k, x in (("Gap", gap), ("GapN", gapN)):
        num(f"s{k}Med", x.median(), "{:.2f}")
        num(f"s{k}Qlo", x.quantile(0.25), "{:.2f}")
        num(f"s{k}Qhi", x.quantile(0.75), "{:.2f}")
    g = d.groupby("dataset").mean(numeric_only=True)
    num("sBound", g.bound.mean())
    num("sBoundN", g.boundN.mean())
    num("sBerFb", g.ber_fb.mean())
    num("sTestBer", g.test_ber.mean())
    num("sDgwN", (g.gwN_B - g.gw_B).mean())
    num("sNonVacN", 100 * (d.boundN < 1).mean(), "{:.1f}")
    num("sRhoGapEmpty", rho((g.bound - g.ber_fb).to_numpy(), g.empty_loo.to_numpy()), "{:.2f}")  # post hoc, section 4
    # imbalance split (same threshold as section 4.5)
    import e2b_tables as E
    D, _, META = E.load()
    ir = META.IR.astype(float)
    hi = g.index[ir.loc[g.index] >= 3]
    lo = g.index[ir.loc[g.index] < 3]
    num("sNHi", str(len(hi)))
    for k, idx in (("Hi", hi), ("Lo", lo)):
        num(f"sGap{k}", (g.loc[idx].bound - g.loc[idx].ber_fb).mean(), "{:.2f}")
        num(f"sBound{k}", g.loc[idx].bound.mean(), "{:.2f}")
        num(f"sNonVac{k}", 100 * (d[d.dataset.isin(idx)].bound < 1).mean(), "{:.0f}")
    # correlation of the bound with 1 - test G-mean: pooled (control), within datasets, between datasets
    num("sRhoPooled", rho(d.bound, 1 - d.gmean_star), "{:.2f}")
    w = d.groupby("dataset").apply(lambda x: rho(x.bound.to_numpy(), (1 - x.gmean_star).to_numpy())).dropna()
    num("sRhoWithin", w.mean(), "{:.2f}")
    num("sRhoWithinPos", str(int((w > 0).sum())))
    num("sRhoWithinN", str(len(w)))
    num("sRhoBetween", rho(g.bound.to_numpy(), (1 - g.gmean_star).to_numpy()), "{:.2f}")
    # candidate subsets on the gamma^w path
    rw = cand_rho(c, "gw", "test_ba")
    rs = cand_rho(c, "gsoft", "test_ba")
    c = c.assign(loo_ba=1 - c.ber_loo_fb)
    rl = cand_rho(c, "loo_ba", "test_ba")
    rwl = cand_rho(c, "gw", "loo_ba")
    num("sCandN", str(len(c)))
    num("sCandRhoW", rw.mean(), "{:.2f}")
    num("sCandRhoS", rs.mean(), "{:.2f}")
    num("sCandRhoLoo", rl.mean(), "{:.2f}")
    num("sCandRhoWLoo", rwl.mean(), "{:.2f}")
    x = (rw - rs).dropna()
    num("sCandWtl", f"{(x > 0).sum()}/{(x == 0).sum()}/{(x < 0).sum()}")
    num("sCandP", wilcoxon(x, zero_method="zsplit").pvalue, "{:.3f}")
    num("sCandWpos", str(int((rw > 0).sum())))
    # fallback neighbourhood sizes, pooled over the points that use it
    for k, col in (("Test", "test"), ("Loo", "loo")):
        n = d[f"n_fb_{col}"]
        num(f"sFb{k}SizeMean", (d[f"fb_{col}_size_mean"].fillna(0) * n).sum() / n.sum(), "{:.1f}")
        num(f"sFb{k}SizeMax", str(int(d[f"fb_{col}_size_max"].max())))
        num(f"sFb{k}GtK", 100 * (d[f"fb_{col}_gt_k0"].fillna(0) * n).sum() / n.sum(), "{:.0f}")
    fz = pd.read_csv(HERE / "e1s_fbsize.csv")      # post hoc addendum, e1s_config.md section 4
    assert len(fz) == 425 and (fz.merge(d, on=["dataset", "seed", "fold"]).eval("n_fb == n_fb_test")).all()
    num("sFbZeroKth", 100 * fz.n_zero_kth.sum() / fz.n_fb.sum(), "{:.1f}")
    num("sFbPosMean", fz.pos_sum.sum() / fz.n_fb.sum(), "{:.0f}")
    num("sFbPosMax", str(int(fz.pos_max.max())))
    # time of SVM_bal on Sick (same quantity as the runtime table)
    sv = D[(D.dataset == "sick") & (D.method == "SVM_bal_T")] if "sick" in set(D.dataset) else \
        D[(D.dataset == "Sick") & (D.method == "SVM_bal_T")]
    num("sSvmSick", (sv.time_tune_s + sv.time_eval_s).mean(), "{:.2f}")
    # per-dataset table
    lines = []
    for n in sorted(g.index, key=lambda z: ir.loc[z]):
        x = g.loc[n]
        nv = 100 * (d[d.dataset == n].bound < 1).mean()
        lines.append(f"{E.pretty(n)} & {ir.loc[n]:.2f} & {x.gw_B:.3f} & {x.bound:.3f} & {x.boundN:.3f} & "
                     f"{x.ber_fb:.3f} & {x.test_ber:.3f} & {nv:.0f} & {100 * x.empty_loo:.1f} \\\\")
    (MS / "tables" / "bound_perds.tex").write_text(r"""\begin{table}[htbp]
\centering\footnotesize
\caption{The bound at $B^\ast$ by dataset, mean over the 25 blocks. Bound: $2(1-\gamma^w)$; with fallback:
$2(1-\gamma^{w,N})$ (Proposition~\ref{prop:fallback}); LOO and test: balanced error of GranW; $<1$: share of
blocks with a non-vacuous bound (\%); empty: training objects with an empty leave-one-out granule (\%).}
\label{tab:bound_perds}
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrr}
\toprule
Dataset & IR & $\gamma^w$ & Bound & With fallback & LOO & Test & $<1$ & Empty\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular*}
\end{table}
""")
    out = ["% generated by e1s_tables.py from e1s_out/, e1s_cand/, e1r_out/ -- do not edit"]
    out += [f"\\newcommand{{\\n{k}}}{{{v}}}" for k, v in sorted(NUM.items())]
    (MS / "numbers_s.tex").write_text("\n".join(out) + "\n")
    for k, v in sorted(NUM.items()):
        print(k, v)
    print("within-dataset rho:", w.round(2).to_dict())
    print("cand rho gw:", rw.round(2).to_dict())
    print("cand rho soft:", rs.round(2).to_dict())


if __name__ == "__main__":
    main()
