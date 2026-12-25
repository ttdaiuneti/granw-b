"""Numbers and tables for (i) the peak-memory / total-time sentence of the runtime section (e1m_peak_mem.log,
e1_out) and (ii) E1l, the readings of OEFRSI (e1l_config.md; e1l_out + e1j_out as V0), plus the per-dataset
table of the published-reducer comparison. Writes generated/numbers_l.tex, tables/oefrsi_readings.tex,
tables/reducers_perds.tex.   usage: python3 e1l_tables.py"""
import glob
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from e1_stats import holm

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
MS = HERE.parent / "generated"
(MS / "tables").mkdir(parents=True, exist_ok=True)
(MS / "figures").mkdir(parents=True, exist_ok=True)
NUM = {}
VARIANTS = ["literal", "kceil", "kfloor", "zz_inf", "kw1", "first_index", "finite_log", "log2", "nominal_ordinal"]
LABEL = {"literal": r"As run (Table~\ref{tab:reducers})",
         "kceil": r"$\lceil k/\mathrm{IR}\rceil$ neighbours",
         "kfloor": r"$\lfloor k/\mathrm{IR}\rfloor$ neighbours",
         "zz_inf": r"$0/0:=\infty$ in the overlap degree",
         "kw1": r"kernel width $1$, $\delta$ only stops",
         "first_index": r"first round: first finite attribute",
         "finite_log": r"finite logarithm",
         "log2": r"base-2 logarithm",
         "nominal_ordinal": r"nominal codes as numbers (stress test)"}


def num(k, v, fmt="{:.3f}"):
    assert k.isalpha() and k not in NUM, k
    NUM[k] = v if isinstance(v, str) else fmt.format(v)


def read(d):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(HERE / d / "*.csv")))], ignore_index=True)


def wtl(v):
    return f"{int((v > 1e-9).sum())}/{int((np.abs(v) <= 1e-9).sum())}/{int((v < -1e-9).sum())}"


def pretty(n):
    return n.replace("_", " ")


def memory(e1):
    txt = (HERE / "e1m_peak_mem.log").read_text()
    for name, key in (("Sick", "Sick"), ("Hypothyroid", "Hypo")):
        blk = re.search(rf"^{name} n_train (\d+) m (\d+) S bytes (\d+).*?\n\s*(\d+)\s+maximum resident set size",
                        txt, re.M | re.S)
        ntr, m, sb, rss = (int(blk.group(i)) for i in range(1, 5))
        num(f"mem{key}", rss / 1e9, "{:.1f}")
        num(f"memS{key}", sb / 1e9, "{:.2f}")
        num(f"memN{key}", str(ntr))
        s = e1[(e1.dataset == name) & (e1.method == "P4")]
        tot = s.time_tune_s + s.time_reduct_s + s.time_eval_s
        num(f"rtTot{key}", tot.mean(), "{:.0f}")
        num(f"rtTotSd{key}", tot.std(ddof=1), "{:.0f}")


def readings(e1, names):
    j = read("e1j_out")
    v0 = j[j.method == "OEFRSI+GranW"].assign(variant="literal")
    fs = sorted(glob.glob(str(HERE / "e1l_out" / "*.csv")))
    lo = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame(columns=v0.columns)
    fo = [f for f in sorted(glob.glob(str(HERE / "e1o_out" / "*__log2.csv"))) if Path(f).stat().st_size]  # V8
    l2 = pd.concat([pd.read_csv(f) for f in fo], ignore_index=True).assign(variant="log2") if fo else \
        pd.DataFrame(columns=v0.columns)
    d = pd.concat([v0, lo, l2], ignore_index=True)
    d = d[d.dataset.isin(names)]
    cnt = d.groupby(["variant", "dataset"]).apply(lambda g: g[["seed", "fold"]].drop_duplicates().shape[0])
    complete = all(cnt.get((v, n), 0) == 25 for v in VARIANTS for n in names)
    if not complete:
        print("E1l incomplete:", int(sum(cnt.get((v, n), 0) for v in VARIANTS for n in names)), "of",
              25 * len(VARIANTS) * 17, "blocks")
        return False
    assert not d.duplicated(["variant", "dataset", "seed", "fold"]).any() and d.gmean.notna().all()
    p4 = e1[(e1.method == "P4") & e1.dataset.isin(names)].groupby("dataset")
    g4, w4 = p4.gmean.mean().reindex(names), p4.worst_recall.mean().reindex(names)
    res = {}
    for metric, ref in (("gmean", g4), ("worst_recall", w4)):
        diffs = {v: (ref - d[d.variant == v].groupby("dataset")[metric].mean().reindex(names)).values
                 for v in VARIANTS}
        adj = holm(np.array([wilcoxon(diffs[v], zero_method="zsplit").pvalue for v in VARIANTS]))
        for v, a in zip(VARIANTS, adj):
            res[(v, metric)] = (diffs[v].mean(), wtl(diffs[v]), a,
                                wilcoxon(diffs[v], zero_method="zsplit").pvalue)
    rows = []
    for v in VARIANTS:
        s = d[d.variant == v]
        gm = s.groupby("dataset").gmean.mean().reindex(names).mean()
        size = s.groupby("dataset").reduct_size.mean().reindex(names).mean()
        emp = int(s.empty_reduct.astype(str).eq("True").sum())
        dg, wg, ag, _ = res[(v, "gmean")]
        dw, ww, aw, _ = res[(v, "worst_recall")]
        rows.append(f"{LABEL[v]} & {gm:.3f} & {size:.1f} & {emp} & {dg:+.3f} & {wg} & {ag:.4f} & {dw:+.3f} & "
                    f"{aw:.4f} \\\\")
    dd = {v: res[(v, "gmean")][0] for v in VARIANTS}
    num("rdNvar", str(len(VARIANTS) - 1))
    num("rdMinDiff", min(dd.values()), "{:+.3f}")
    num("rdMaxDiff", max(dd.values()), "{:+.3f}")
    num("rdMaxShift", max(abs(dd[v] - dd["literal"]) for v in VARIANTS), "{:.3f}")
    num("rdMinHolm", min(res[(v, "gmean")][2] for v in VARIANTS), "{:.4f}")
    best = max(VARIANTS, key=lambda v: d[d.variant == v].groupby("dataset").gmean.mean().reindex(names).mean())
    num("rdBest", LABEL[best].replace(r"\ref{tab:reducers}", r"\ref{tab:reducers}"))
    num("rdBestDiff", res[(best, "gmean")][0], "{:+.3f}")
    num("rdBestWtl", res[(best, "gmean")][1])
    num("rdBestP", res[(best, "gmean")][3], "{:.4f}")
    num("rdBestEmpty", str(int(d[d.variant == best].empty_reduct.astype(str).eq("True").sum())))
    alt = VARIANTS[1:]
    num("rdSameSign", str(int(sum(np.sign(dd[v]) == np.sign(dd["literal"]) for v in alt))))
    rest = [v for v in alt if v != best]
    num("rdRestN", str(len(rest)))
    num("rdRestMin", min(dd[v] for v in rest), "{:+.3f}")
    num("rdRestMax", max(dd[v] for v in rest), "{:+.3f}")
    num("rdBestWdiff", res[(best, "worst_recall")][0], "{:+.3f}")
    sz = {v: d[d.variant == v].groupby("dataset").reduct_size.mean().reindex(names) for v in VARIANTS}
    sz4 = e1[(e1.method == "P4") & e1.dataset.isin(names)].groupby("dataset").reduct_size.mean().reindex(names)
    num("rdSizeMin", min(sz[v].mean() for v in alt), "{:.1f}")
    num("rdSizeMax", max(sz[v].mean() for v in alt), "{:.1f}")
    num("rdBestSmaller", str(int((sz4 < sz[best] - 1e-9).sum())))
    cyl = d[(d.variant == best) & (d.dataset == "Cylinder_Bands")]
    num("rdBestCylSize", cyl.reduct_size.mean(), "{:.1f}")
    num("rdBestCylG", cyl.gmean.mean(), "{:.3f}")
    import json
    import e1_run as R
    from e1_data import all_loaders
    X, _, types = {n: ld for n, g, ld in all_loaders()}["Cylinder_Bands"]()
    ic = np.array(R._prep(X, types)[2])
    for v, key in (("literal", "rdCylNomShareVz"), (best, "rdBestCylNomShare")):
        rs = [json.loads(r) for r in d[(d.variant == v) & (d.dataset == "Cylinder_Bands")].reduct]
        num(key, float(np.mean([ic[b].mean() for b in rs if b])), "{:.2f}")
    na = pd.Series({n: int(e1[e1.dataset == n].n_attr.iloc[0]) for n in names}).reindex(names)
    wide = (na > 20).values
    gb = d[d.variant == best].groupby("dataset").gmean.mean().reindex(names).values
    num("rdBestWideWins", str(int(((g4.values - gb)[wide] > 1e-9).sum())))
    num("rdWideN", str(int(wide.sum())))
    (MS / "tables" / "oefrsi_readings.tex").write_text(rf"""\begin{{table}}[htbp]
\centering\footnotesize
\caption{{OEFRSI under the readings of Appendix~\ref{{app:reducers}}, each changing one choice and retuned on the
same folds, with GranW as the classifier on the {len(names)} real-world datasets. G-mean and $|B|$: means over
datasets; empty: outer runs with no selected attribute (of 425); $\Delta$: GranW-B minus OEFRSI, with W/T/L for
GranW-B; Holm adjustment over the {len(VARIANTS)} readings of each metric.}}
\label{{tab:oefrsi_readings}}
\setlength{{\tabcolsep}}{{1.5pt}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lcccccccc@{{}}}}
\toprule
& & & & \multicolumn{{3}}{{c}}{{G-mean}} & \multicolumn{{2}}{{c}}{{Worst-class recall}}\\
\cmidrule(lr){{5-7}}\cmidrule(lr){{8-9}}
Reading & G-mean & $|B|$ & Empty & $\Delta$ & W/T/L & $p_{{\mathrm{{Holm}}}}$ & $\Delta$ & $p_{{\mathrm{{Holm}}}}$\\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular*}}
\end{{table}}
""")
    return True


def perms(e1, names):
    """E1o rowperm / codeperm: identity (perm 0) reproduces the locked block; perms 1..3 permute row order (V0) or
    nominal codes (V7) with the configuration chosen for the block."""
    fs = [f for f in sorted(glob.glob(str(HERE / "e1o_out" / "*__rowperm.csv")) +
                            glob.glob(str(HERE / "e1o_out" / "*__codeperm.csv"))) if Path(f).stat().st_size]
    if not fs:
        print("E1o permutations: no output")
        return False
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d = d[d.dataset.isin(names)]
    need = 17 * 25 * 4
    for chk in ("rowperm", "codeperm"):
        n = len(d[d.check == chk].drop_duplicates(["dataset", "seed", "fold", "perm"]))
        if n != need:
            print(f"E1o {chk} incomplete: {n} of {need}")
            return False
    assert not d.duplicated(["check", "dataset", "seed", "fold", "perm"]).any()
    g4 = e1[(e1.method == "P4") & e1.dataset.isin(names)].groupby("dataset").gmean.mean().reindex(names)
    for chk, key in (("rowperm", "rp"), ("codeperm", "cp")):
        s = d[d.check == chk]
        ref = s[s.perm == 0].set_index(["dataset", "seed", "fold"]).reduct
        oth = s[s.perm > 0]
        same = (oth.reduct.values == ref.reindex(list(zip(oth.dataset, oth.seed, oth.fold))).values).mean()
        num(f"{key}SameReduct", 100 * same, "{:.0f}")
        if chk == "codeperm":
            import e1_run as R
            from e1_data import all_loaders
            ld = {n: f for n, g, f in all_loaders()}
            nom = []
            for n in names:
                X, _, types = ld[n]()
                if np.array(R._prep(X, types)[2]).any():
                    nom.append(n)
            on = oth[oth.dataset.isin(nom)]
            same_n = (on.reduct.values == ref.reindex(list(zip(on.dataset, on.seed, on.fold))).values).mean()
            num("cpSameReductNom", 100 * same_n, "{:.0f}")
            num("cpNomN", str(len(nom)))
        diffs = {r: (g4 - s[s.perm == r].groupby("dataset").gmean.mean().reindex(names)).values for r in range(4)}
        num(f"{key}DiffZero", diffs[0].mean(), "{:+.3f}")
        num(f"{key}DiffMin", min(diffs[r].mean() for r in (1, 2, 3)), "{:+.3f}")
        num(f"{key}DiffMax", max(diffs[r].mean() for r in (1, 2, 3)), "{:+.3f}")
        num(f"{key}Shift", max(abs(diffs[r].mean() - diffs[0].mean()) for r in (1, 2, 3)), "{:.3f}")
        wins = [int((diffs[r] > 1e-9).sum()) for r in (1, 2, 3)]
        num(f"{key}WinsMin", str(min(wins)))
        num(f"{key}WinsMax", str(max(wins)))
        ps = [wilcoxon(diffs[r], zero_method="zsplit").pvalue for r in (1, 2, 3)]
        num(f"{key}PMin", min(ps), "{:.4f}")
        gm = [s[s.perm == r].groupby("dataset").gmean.mean().reindex(names).mean() for r in (1, 2, 3)]
        num(f"{key}GMin", min(gm), "{:.3f}")
        num(f"{key}GMax", max(gm), "{:.3f}")
    return True


def global_check():
    """r020_global_check.py: internal pipelines rerun without the label-free global min-max."""
    c = pd.read_csv(HERE / "r020_global_compare.csv")
    ext = {"kNN", "SVM", "SVM_bal", "SMOTE_kNN", "SMOTE_SVM", "MICE_SMOTE_SVM", "IFROWANN", "kNN_polar", "SVM_polar"}
    internal = c[c.src.isin(["e1_out", "e1b_out_full", "e1j_out"]) & ~c.method.isin(ext)]
    changed = ((internal.dG.abs().fillna(0) > 1e-12) | (internal.dW.abs().fillna(0) > 1e-12)).sum()
    assert changed == 0, changed
    num("globalBlocks", str(internal[["dataset", "seed", "fold"]].drop_duplicates().shape[0]))
    num("globalRows", str(len(internal)))
    num("globalDatasets", str(internal.dataset.nunique()))


def per_dataset(e1, names):
    j = read("e1j_out")
    na = j.groupby("dataset").n_attr.first()
    order = sorted(names, key=lambda n: (na[n], n))
    cells = []
    src = {"P4": e1, "OEFRSI+GranW": j, "NDERR+GranW": j}
    for n in order:
        vals = []
        for m in ("P4", "OEFRSI+GranW", "NDERR+GranW"):
            s = src[m][(src[m].dataset == n) & (src[m].method == m)]
            vals.append((s.gmean.mean(), s.reduct_size.mean()))
        best = max(v[0] for v in vals)
        g = [(rf"\textbf{{{v[0]:.3f}}}" if abs(v[0] - best) < 5e-4 else f"{v[0]:.3f}") for v in vals]
        cells.append(f"{pretty(n)} & {int(na[n])} & " + " & ".join(f"{gg} & {v[1]:.1f}" for gg, v in zip(g, vals))
                     + r" \\")
    (MS / "tables" / "reducers_perds.tex").write_text(rf"""\begin{{table}}[htbp]
\centering\footnotesize
\caption{{Per-dataset G-mean and mean reduct size $|B|$ of the three reducers with GranW as the classifier,
mean over the 25 outer folds, datasets ordered by the number of attributes $|A|$. Bold: highest G-mean.}}
\label{{tab:reducers_perds}}
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lrcccccc@{{}}}}
\toprule
& & \multicolumn{{2}}{{c}}{{GranW-B ($\gamma^w$)}} & \multicolumn{{2}}{{c}}{{OEFRSI}} & \multicolumn{{2}}{{c}}{{SMOTE-NDERR}}\\
\cmidrule(lr){{3-4}}\cmidrule(lr){{5-6}}\cmidrule(lr){{7-8}}
Dataset & $|A|$ & G-mean & $|B|$ & G-mean & $|B|$ & G-mean & $|B|$\\
\midrule
{chr(10).join(cells)}
\bottomrule
\end{{tabular*}}
\end{{table}}
""")


def main():
    e1 = read("e1_out")
    names = sorted(e1[e1.group.isin(["A", "B"])].dataset.unique())
    assert len(names) == 17
    memory(e1)
    global_check()
    per_dataset(e1, names)
    ok = readings(e1, names)
    ok = perms(e1, names) and ok
    if not ok:                             # never write a partial macro file
        print("incomplete: numbers_l.tex not written")
        return
    lines = ["% generated by extension/e1l_tables.py -- do not edit"]
    lines += [f"\\newcommand{{\\n{k}}}{{{v}}}" for k, v in sorted(NUM.items())]
    (MS / "numbers_l.tex").write_text("\n".join(lines) + "\n")
    for k, v in sorted(NUM.items()):
        print(k, v)


if __name__ == "__main__":
    main()
