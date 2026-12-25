"""E1q tables and macros (e1q_config.md section 3): groups C and D over three realisations of the injected
missingness (injection seeds 2026 = locked runs as reported, 2027, 2028 = e1q_out).
Writes generated/tables/injected_pooled.tex (Table 17: average ranks pooled over the realisations),
tables/injected_real.tex (appendix: GranW-B's rank per realisation) and numbers_q.tex. Writes nothing if a block is
missing."""
import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import e2b_tables as E

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
MS = HERE.parent / "generated"
(MS / "tables").mkdir(parents=True, exist_ok=True)
(MS / "figures").mkdir(parents=True, exist_ok=True)
INJ = [2026, 2027, 2028]          # captions say "three versions"
FAM = E.FAMILY
NEED = FAM + ["P1", "P3"]
MECHS = E.MECHS
NUM = {}


def num(k, v, fmt="{:.3f}"):
    k = E.key(k)
    assert k not in NUM, k
    NUM[k] = v if isinstance(v, str) else fmt.format(v)


def realisation(inj, d26, meta):
    if inj == 2026:
        return d26
    base = HERE / "e1q_out" / f"r{inj}"
    fs = [f for f in sorted(glob.glob(str(base / "*__s*.csv"))) if Path(f).stat().st_size]
    lz = [f for f in sorted(glob.glob(str(base / "lenz" / "*.csv"))) if Path(f).stat().st_size]
    if not fs or not lz:
        return None
    d = pd.concat([pd.read_csv(f) for f in fs] + [pd.read_csv(f) for f in lz], ignore_index=True)
    return d


def complete(d, names):
    s = d[d.method.isin(NEED) & d.dataset.isin(names)]
    n = s.drop_duplicates(["dataset", "method", "seed", "fold"]).groupby(["dataset", "method"]).size()
    full = len(n) == len(names) * len(NEED) and (n == 25).all()
    dup = s.duplicated(["dataset", "method", "seed", "fold"]).any()
    return full and not dup and s.gmean.notna().all()


def main():
    d26, _, meta = E.load()
    inj_names = sorted(meta[meta.group.isin(["C", "D"])].index)
    R = {}
    for i in INJ:
        d = realisation(i, d26, meta)
        if d is None or not complete(d, inj_names):
            print(f"realisation {i}: incomplete; nothing written")
            return
        R[i] = d
    ranks = {}                       # (inj, mech, metric) -> Series over FAM
    diffs_svm, unw = [], {"P1": [], "P3": []}
    diffs_p2, diffs_oth = [], []             # GranW-B - GranW; GranW-B - each external method other than SVM_bal
    dcell = {}                                # (inj, mech) -> (GranW-B - GranW, GranW-B - SVM_bal), mean G-mean
    lenz0 = []
    for i, d in R.items():
        for grp, mech, suf in MECHS:
            names = [n for n in meta[meta.group == grp].index if n.endswith(suf)]
            assert len(names) == 6
            for metric in ("gmean", "worst_recall"):
                M, _ = E.by_ds(d, FAM, metric, names)
                ranks[(i, mech, metric)] = M.rank(axis=1, ascending=False).mean()
            G, _ = E.by_ds(d, FAM, "gmean", names)
            diffs_svm.append((G["P4"] - G["SVM_bal_T"]).mean())
            diffs_p2.append((G["P4"] - G["P2"]).mean())
            dcell[(i, mech)] = ((G["P4"] - G["P2"]).mean(), (G["P4"] - G["SVM_bal_T"]).mean())
            diffs_oth += [(G["P4"] - G[c]).mean() for c in FAM if c not in ("P4", "P2", "SVM_bal_T")]
            if mech == "MCAR":
                U, _ = E.by_ds(d, ["P1", "P3"], "gmean", names)
                for c in ("P1", "P3"):
                    unw[c].append(U[c].mean())
        L = d[(d.method == "LENZ_opt") & d.dataset.isin(inj_names)]
        lenz0.append(int((L.groupby("dataset").worst_recall.max() == 0).sum()))
    pooled = {(mech, metric): sum(ranks[(i, mech, metric)] for i in INJ) / len(INJ)
              for _, mech, _ in MECHS for metric in ("gmean", "worst_recall")}
    num("Nreal", str(len(INJ)))
    for _, mech, _ in MECHS:
        rg = pooled[(mech, "gmean")]
        for c in ("P4", "SVM_bal_T"):
            num(f"q{mech}Grank{c}", rg[c], "{:.2f}")
        others = [c for c in FAM if c != "P4"]
        num(f"q{mech}Gbest", "best" if rg["P4"] < rg[others].min() - 1e-9 else
            ("tied best" if abs(rg["P4"] - rg[others].min()) <= 1e-9 else "not best"))
        k_best = sum(ranks[(i, mech, "gmean")]["P4"] <= ranks[(i, mech, "gmean")][others].min() + 1e-9 for i in INJ)
        num(f"q{mech}GbestK", str(int(k_best)))
        num(f"q{mech}GrankPfourMin", min(ranks[(i, mech, "gmean")]["P4"] for i in INJ), "{:.2f}")
        num(f"q{mech}GrankPfourMax", max(ranks[(i, mech, "gmean")]["P4"] for i in INJ), "{:.2f}")
        top = rg[rg == rg.min()].index
        num(f"q{mech}Gtop", " and ".join(E.LABEL[c] for c in top))
    num("qSVMdiffMin", min(diffs_svm), "{:+.3f}")
    num("qSVMdiffMax", max(diffs_svm), "{:+.3f}")
    num("qSVMdiffNeg", str(sum(v < 0 for v in diffs_svm)))
    num("qNcases", str(len(diffs_svm)))
    num("qPtwoDiffMin", min(diffs_p2), "{:+.3f}")
    num("qPtwoDiffMax", max(diffs_p2), "{:+.3f}")
    num("qOtherDiffMin", min(diffs_oth), "{:+.3f}")
    for c in ("P1", "P3"):
        num(f"qMCARGmean{c}", float(np.mean(unw[c])))
        num(f"qMCARGmean{c}Min", min(unw[c]))
        num(f"qMCARGmean{c}Max", max(unw[c]))
    num("qLenzZeroMin", str(min(lenz0)))
    num("qLenzZeroMax", str(max(lenz0)))
    num("qLenzNcond", str(len(inj_names)))
    rows = [f"{E.LABEL[c]} & " + " & ".join(f"{pooled[(m, 'gmean')][c]:.2f} & {pooled[(m, 'worst_recall')][c]:.2f}"
                                            for _, m, _ in MECHS) + r" \\" for c in FAM]
    (MS / "tables" / "injected_pooled.tex").write_text(rf"""\begin{{table*}}[htbp]
\centering\footnotesize
\caption{{Average rank (lower is better) on the six benchmarks of groups C and D, per missingness mechanism,
averaged over three versions of each mechanism, injected with the seeds {INJ[0]}--{INJ[-1]}.}}
\label{{tab:injected}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lcccccccc@{{}}}}
\toprule
& \multicolumn{{2}}{{c}}{{MCAR 20\%}} & \multicolumn{{2}}{{c}}{{MAR 20\%}} & \multicolumn{{2}}{{c}}{{MNAR 20\%}} & \multicolumn{{2}}{{c}}{{MCAR 40\%}}\\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-5}}\cmidrule(lr){{6-7}}\cmidrule(lr){{8-9}}
Method & G-mean & Worst & G-mean & Worst & G-mean & Worst & G-mean & Worst\\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular*}}
\end{{table*}}
""")
    rr = []
    for _, mech, _ in MECHS:
        lab = {"MCAR": r"MCAR 20\%", "MAR": r"MAR 20\%", "MNAR": r"MNAR 20\%", "MCAR40": r"MCAR 40\%"}[mech]
        for k, i in enumerate(INJ):
            r = ranks[(i, mech, "gmean")]
            o = r.drop("P4")
            dp2, dsv = dcell[(i, mech)]
            rr.append(f"{lab if k == 0 else ''} & {i} & {r['P4']:.2f} & {o.min():.2f} & {E.LABEL[o.idxmin()]} & "
                      f"{dp2:+.3f} & {dsv:+.3f}" + r" \\")
        rr.append(r"\addlinespace")
    rr = rr[:-1]
    (MS / "tables" / "injected_real.tex").write_text(rf"""\begin{{table}}[htbp]
\centering\footnotesize
\caption{{Average G-mean rank of GranW-B and of the best other method of Table~\ref{{tab:injected}} on the six
benchmarks of each mechanism, for each version (injection seed) of the injected missingness, and the mean
G-mean difference of GranW-B from GranW and from SVM$_{{\mathrm{{bal}}}}$ over the six benchmarks.}}
\label{{tab:injected_real}}
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}@{{}}llcclcc@{{}}}}
\toprule
& & \multicolumn{{3}}{{c}}{{Average G-mean rank}} & \multicolumn{{2}}{{c}}{{$\Delta$ G-mean of GranW-B}}\\
\cmidrule(lr){{3-5}}\cmidrule(lr){{6-7}}
Mechanism & Seed & GranW-B & Best other & Best other method & vs GranW & vs SVM$_{{\mathrm{{bal}}}}$\\
\midrule
{chr(10).join(rr)}
\bottomrule
\end{{tabular*}}
\end{{table}}
""")
    lines = ["% generated by e1q_tables.py from the fold-level results -- do not edit"]
    lines += [f"\\newcommand{{\\n{k}}}{{{v}}}" for k, v in sorted(NUM.items())]
    (MS / "numbers_q.tex").write_text("\n".join(lines) + "\n")
    for k, v in sorted(NUM.items()):
        print(k, v)


if __name__ == "__main__":
    main()
