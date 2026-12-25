"""Tables and in-text numbers of the paper (E1 + E1b).
External baselines are the tuned, fairly encoded ones of E1b (suffix _T); the
default-hyper-parameter E1 baselines appear only in the sensitivity table. Group-D
conditions (MNAR 20%, MCAR 40%) come from e1b_out_full/. Equivalence: TOST with margin
+-0.02 fixed in e1_config.md section 10 before E1b was run."""
import glob

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, spearmanr

from e1_data import HERE
from e1b_data import all_loaders_b
import mar_avg
mar_avg.patch()
import foldwise_override as FO  # noqa: E402
from e1_stats import holm

MS = HERE.parent / "generated"
(MS / "tables").mkdir(parents=True, exist_ok=True)
(MS / "figures").mkdir(parents=True, exist_ok=True)
TAB = MS / "tables"
TAB.mkdir(parents=True, exist_ok=True)
MARGIN = 0.02
DIGITS = {str(i): w for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"])}
NUM = {}

LABEL = {"P4": r"\textbf{GranW-B}", "P2": "GranW", "P1": "Gran-unw", "P3": "Gran-unw-B",
         "A1": r"GranW-B$_{\mathrm{fb}}$", "A2": r"GranW-B$_{\mathrm{self}}$",
         "P2atP4delta": r"GranW at GranW-B's $\delta$",
         "SVM_bal_T": r"SVM$_{\mathrm{bal}}$", "SMOTE_SVM_T": "SMOTE-SVM",
         "MICE_SMOTE_SVM_T": "MICE-SMOTE-SVM", "IFROWANN": "IFROWANN", "LENZ_opt": "Lenz et al.",
         "LENZ_mean": r"Lenz et al.\ ($\lambda=0.5$)", "kNN_polar_T": "kNN-polar",
         "SVM_polar_T": "SVM-polar", "SMOTE_kNN_T": "SMOTE-kNN", "kNN_T": "kNN", "SVM_T": "SVM",
         "SM_random": "random-$k$", "SM_topk_soft": r"top-$k$ ($\gamma_{\mathrm{soft}}$)"}
FAMILY = ["P4", "P2", "SVM_bal_T", "SMOTE_SVM_T", "MICE_SMOTE_SVM_T", "IFROWANN", "LENZ_opt", "kNN_polar_T",
          "SVM_polar_T", "SMOTE_kNN_T", "kNN_T", "SVM_T"]
SHOWN = ["P4", "P2", "SVM_bal_T", "SMOTE_SVM_T", "MICE_SMOTE_SVM_T", "IFROWANN", "SVM_polar_T"]
DEFAULT_OF = {"SVM_bal_T": "SVM_bal", "SMOTE_SVM_T": "SMOTE_SVM", "MICE_SMOTE_SVM_T": "MICE_SMOTE_SVM",
              "kNN_polar_T": "kNN_polar", "SVM_polar_T": "SVM_polar", "SMOTE_kNN_T": "SMOTE_kNN",
              "kNN_T": "kNN", "SVM_T": "SVM"}


DDAG = r"$^{\ddagger}$"
E1C = ["SVM_bal_T@B4", "SMOTE_SVM_T@B4", "kNN_T@B4"]
E1C_FAM = [("a", "SVM_bal_T@B4", "SVM_bal_T", r"SVM$_{\mathrm{bal}}$ on $B^\ast$ vs.\ on all attributes"),
           ("b", "P4", "SVM_bal_T@B4", r"GranW-B vs.\ SVM$_{\mathrm{bal}}$, both on $B^\ast$"),
           ("c", "SMOTE_SVM_T@B4", "SMOTE_SVM_T", r"SMOTE-SVM on $B^\ast$ vs.\ on all attributes"),
           ("d", "kNN_T@B4", "kNN_T", r"kNN on $B^\ast$ vs.\ on all attributes")]


E1E_FAM = [("ex", "P5", "P4", r"Exact, empty granule $=$ error"),
           ("exfb", "P5fb", "P4", r"Exact, $k_0$ fallback")]


def e1e_table(d, names):
    """E1e (e1_config.md section 13): reduct criterion 1 - BER_LOO of GranW itself, same pipeline."""
    e = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(HERE / "e1e_out" / "*.csv")))], ignore_index=True)
    e = e[e.dataset.isin(names)]
    blocks = e.groupby(["dataset", "method"]).apply(lambda g: g[["seed", "fold"]].drop_duplicates().shape[0])
    assert (blocks == 25).all() and len(blocks) == 2 * len(names), blocks[blocks != 25]
    dd = pd.concat([d[d.method.isin(["P4", "P2"]) & d.dataset.isin(names)], e], ignore_index=True)
    rows, res = [], {}
    for metric, mk in (("gmean", "G"), ("worst_recall", "W")):
        t, _ = by_ds(dd, ["P5", "P5fb", "P4", "P2"], metric, names)
        diffs = {k: (t[x] - t[y]).values for k, x, y, _ in E1E_FAM}
        adj = holm(np.array([wilcoxon(v, zero_method="zsplit").pvalue for v in diffs.values()]))
        for (k, x, y, _), a in zip(E1E_FAM, adj):
            v = diffs[k]
            hl, lo, hi = hodges_lehmann(v)
            tp = tost(v, MARGIN)
            res[(k, metric)] = (v.mean(), wtl(pd.Series(v)), a, hl, lo, hi, tp)
            for nm, val, f in (("diff", v.mean(), "{:+.3f}"), ("holm", a, "{:.4f}"), ("hl", hl, "{:+.3f}"),
                               ("lo", lo, "{:+.3f}"), ("hi", hi, "{:+.3f}"), ("tost", tp, "{:.4f}")):
                num(f"ee{mk}{k}{nm}", val, f)
            num(f"ee{mk}{k}wtl", wtl(pd.Series(v)))
        for m in ("P5", "P5fb"):
            num(f"ee{mk}{m}mean", t[m].mean())
            v = (t[m] - t["P2"]).values
            num(f"ee{mk}{m}vsPtwodiff", v.mean(), "{:+.3f}")
            num(f"ee{mk}{m}vsPtwop", wilcoxon(v, zero_method="zsplit").pvalue, "{:.4f}")
    sz, _ = by_ds(dd, ["P5", "P5fb", "P4"], "reduct_size", names)
    tr, _ = by_ds(dd, ["P5", "P5fb", "P4"], "time_reduct_s", names)
    for m in ("P5", "P5fb", "P4"):
        num(f"eeSize{m}", sz[m].mean(), "{:.2f}")
        num(f"eeTime{m}", tr[m].mean(), "{:.2f}")
    sub = dd[dd.method.isin(["P5", "P5fb"])].copy()
    bar = np.ceil(sub.delta * sub.n_attr - 1e-12)
    for m in ("P5", "P5fb"):
        k = sub.method == m
        num(f"eeFloor{m}", 100 * (sub.reduct_size[k] == bar[k]).mean(), "{:.1f}")
        num(f"eeBelow{m}", 100 * (sub.reduct_size[k] < bar[k]).mean(), "{:.1f}")
    for k, _, _, lab in E1E_FAM:
        cells = []
        for metric in ("gmean", "worst_recall"):
            m, w, a, hl, lo, hi, tp = res[(k, metric)]
            cells += [f"{m:+.3f}", w, f"{a:.4f}", f"{hl:+.3f} [{lo:+.3f}, {hi:+.3f}]",
                      f"{tp:.3f}" + (DDAG if tp < 0.05 else "")]
        rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
    (TAB / "exactber.tex").write_text(rf"""\begin{{table*}}[htbp]
\centering\footnotesize
\caption{{The same pipeline with $\gamma^w$ replaced by the exact criterion $1-\mathrm{{BER}}_{{\mathrm{{LOO}}}}$ of GranW, on the {len(names)} real-world datasets. Differences are exact criterion minus GranW-B; columns as in Table~\ref{{tab:stats}}, Holm adjustment over the two rows.}}
\label{{tab:exactber}}
\setlength{{\tabcolsep}}{{2.5pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lcccccccccc}}
\toprule
& \multicolumn{{5}}{{c}}{{G-mean}} & \multicolumn{{5}}{{c}}{{Worst-class recall}}\\
\cmidrule(lr){{2-6}}\cmidrule(lr){{7-11}}
Comparison & $\Delta$ & W/T/L & $p_{{\mathrm{{Holm}}}}$ & HL [95\% CI] & $p_{{\mathrm{{TOST}}}}$ & $\Delta$ & W/T/L & $p_{{\mathrm{{Holm}}}}$ & HL [95\% CI] & $p_{{\mathrm{{TOST}}}}$\\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}
""")


def key(k):
    return "".join(DIGITS.get(c, c) for c in k.replace("_", ""))


def num(k, val, fmt="{:.3f}"):
    k = key(k)
    assert k not in NUM, k
    NUM[k] = val if isinstance(val, str) else fmt.format(val)


def pretty(n):
    for a, b in (("_MCAR40", " (MCAR 40\\%)"), ("_MCAR", " (MCAR)"), ("_MNAR", " (MNAR)"), ("_MAR", " (MAR)")):
        n = n.replace(a, b)
    return n.replace("_", " ")


def wtl(d):
    return f"{(d > 1e-9).sum()}/{(d.abs() <= 1e-9).sum()}/{(d < -1e-9).sum()}"


def partial_spearman(x, y, Z):
    """Spearman correlation of x and y after removing the linear effect of the ranks of the columns of Z."""
    from scipy.stats import rankdata
    rx, ry = rankdata(x), rankdata(y)
    D = np.column_stack([np.ones(len(rx))] + [rankdata(Z[c]) for c in Z])
    ex = rx - D @ np.linalg.lstsq(D, rx, rcond=None)[0]
    ey = ry - D @ np.linalg.lstsq(D, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def load():
    e1 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(HERE / "e1_out" / "*.csv")))])
    full = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(HERE / "e1b_out_full" / "*.csv")))])
    b = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(HERE / "e1b_out" / "*.csv")))])
    c1c = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(HERE / "e1c_out" / "*.csv")))])
    c1d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(HERE / "e1d_out" / "*.csv")))])  # Lenz et al. (section 12)
    # group-C MAR with average ranks (mar_avg.py): rows read from e1h/
    e1, b, c1c, c1d = (mar_avg.swap_mar(e1, "e1_out"), mar_avg.swap_mar(b, "e1b_out"),
                       mar_avg.swap_mar(c1c, "e1c_out"), mar_avg.swap_mar(c1d, "e1d_out"))
    # external methods with fold-wise scaling only (E1p, e1p_config.md) replace the locked rows
    e1, b, c1c, c1d = (FO.apply(e1, "e1_out"), FO.apply(b, "e1b_out"), FO.apply(c1c, "e1c_out"),
                       FO.apply(c1d, "e1d_out"))
    cof = pd.concat([e1, full, c1c, c1d], ignore_index=True)  # e1c: baseline trên B* của GranW-B (§11)
    tuned = b[b.method.str.endswith("_T") | b.method.isin(["P2atP4delta", "IFROWANN"])]  # IFROWANN: nhóm D (e1b_ifrowann_d.py)
    fb = b[b.method.str.endswith("_fallback")]
    d = pd.concat([cof, tuned], ignore_index=True)
    meta = {}
    for n, g, l in all_loaders_b():
        X, y, t = l()
        c = np.bincount(pd.factorize(y)[0])
        meta[n] = dict(group=g, n=len(X), m=X.shape[1], K=len(c), IR=c.max() / c.min(),
                       miss=100 * X.isna().values.mean(),
                       nom=sum(1 for col in X.columns if t[col] == "categorical"),
                       rowmiss=100 * X.isna().any(axis=1).mean())
    meta = pd.DataFrame(meta).T
    # completeness: every condition x method used must have 25 blocks
    blocks = d.groupby(["dataset", "method"]).apply(lambda g: g[["seed", "fold"]].drop_duplicates().shape[0])
    need = set(FAMILY + ["P1", "P3", "A1", "A2", "SM_random", "SM_topk_soft", "P2atP4delta", "LENZ_mean"] + E1C)
    bad = blocks[(blocks.index.get_level_values(1).isin(need)) & (blocks != 25)]
    assert bad.empty, f"incomplete: {bad.to_dict()}"
    missing = [(n, m) for n in meta.index for m in need if (n, m) not in blocks.index]
    assert not missing, f"missing method rows: {missing[:5]}"
    assert d[d.method.isin(need)].gmean.notna().all(), "NaN gmean"
    return d, fb, meta


def by_ds(d, methods, metric, names):
    g = d[d.method.isin(methods) & d.dataset.isin(names)].groupby(["dataset", "method"])[metric]
    return g.mean().unstack()[methods], g.std(ddof=1).unstack()[methods]


def hodges_lehmann(x):
    w = np.add.outer(x, x)[np.triu_indices(len(x))] / 2.0
    w.sort()
    n = len(x)
    # normal-approximation rank bounds for the 95% CI of the Walsh-average median
    m = len(w)
    z = 1.959963984540054
    c = n * (n + 1) / 4 - z * np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    lo = max(int(np.floor(c)) - 1, 0)   # 0-based index of the (T_crit+1)-th smallest Walsh average
    hi = m - 1 - lo
    return float(np.median(w)), float(w[lo]), float(w[hi])


def tost(x, margin):
    p_lo = wilcoxon(x + margin, alternative="greater", zero_method="zsplit").pvalue
    p_hi = wilcoxon(x - margin, alternative="less", zero_method="zsplit").pvalue
    return float(max(p_lo, p_hi))


def dataset_table(meta):
    src = {"Sick": "OpenML 38", "Anneal": "OpenML 2"}
    real = meta[meta.group.isin(["A", "B"])].sort_values("IR")
    mark = {n: "$^" + chr(97 + i) + "$" for i, n in enumerate(src)}
    cells = [f"{pretty(n)}{mark.get(n, '')} & {int(r.n)} & {int(r.nom)}/{int(r.m - r.nom)} & {int(r.K)} & "
             f"{r.IR:.2f} & {r.miss:.2f} & {r.rowmiss:.1f}" for n, r in real.iterrows()]
    ra = [c + r" \\" for c in cells]
    num("nNatMissDs", int((real.miss > 0).sum()), "{:d}")
    num("nNoMissDs", ", ".join(pretty(n) for n in real.index[real.miss == 0]))
    inj = meta[meta.group.isin(["C", "D"])].copy()
    inj["base"] = [n.rsplit("_", 1)[0] for n in inj.index]
    inj["mech"] = [n.rsplit("_", 1)[1] for n in inj.index]
    rb = []
    for base, g in sorted(inj.groupby("base"), key=lambda kv: kv[1].IR.iloc[0]):
        r = g.iloc[0]
        ms = g.set_index("mech").miss
        rb.append(f"{pretty(base)} & {int(r.n)} & {int(r.nom)}/{int(r.m - r.nom)} & {int(r.K)} & {r.IR:.2f} & "
                  + " & ".join(f"{ms[k]:.1f}" for k in ("MCAR", "MAR", "MNAR", "MCAR40")) + r" \\")
    (TAB / "datasets.tex").write_text(rf"""\begin{{table}}[htbp]
\centering\footnotesize
\caption{{Benchmark conditions. $m$: attributes after removing columns that are entirely missing or constant; IR: largest over smallest class size; Miss.: percentage of missing cells; Rows: percentage of objects with at least one missing value. Panel (a): all datasets from UCI except $^a${pretty(list(src)[0])} ({src[list(src)[0]]}) and $^b${pretty(list(src)[1])} ({src[list(src)[1]]}). Panel (b): realised percentage of missing cells under each injected mechanism.}}
\label{{tab:datasets}}
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{lrrrrrr}}
\multicolumn{{7}}{{@{{}}l}}{{\textit{{(a) Real-world datasets (groups A and B)}}}}\\[2pt]
\toprule
Dataset & $n$ & $m$ (nominal/numeric) & $K$ & IR & Miss.\ (\%) & Rows (\%) \\
\midrule
{chr(10).join(ra)}
\bottomrule
\end{{tabular}}

\vspace{{6pt}}
\begin{{tabular}}{{lrrrrrrrr}}
\multicolumn{{9}}{{@{{}}l}}{{\textit{{(b) Complete datasets with injected missing values (groups C and D)}}}}\\[2pt]
\toprule
& & & & & \multicolumn{{2}}{{c}}{{Group C}} & \multicolumn{{2}}{{c}}{{Group D}}\\
\cmidrule(lr){{6-7}}\cmidrule(lr){{8-9}}
Dataset & $n$ & $m$ (nom./num.) & $K$ & IR & MCAR & MAR & MNAR & MCAR \\
 & & & & & 20\% & 20\% & 20\% & 40\% \\
\midrule
{chr(10).join(rb)}
\bottomrule
\end{{tabular}}
\end{{table}}
""")

def main_table(d, meta, names, metric, label, caption):
    mu, sd = by_ds(d, SHOWN, metric, names)
    fam, _ = by_ds(d, FAMILY, metric, names)
    ranks = fam.rank(axis=1, ascending=False).mean()
    lines = []
    for n in sorted(names, key=lambda x: float(meta.loc[x, "IR"])):
        best = round(mu.loc[n].max(), 3)  # bold every shown cell that ties the best at the printed precision
        cells = [(rf"\textbf{{{mu.loc[n, m]:.3f}$\pm${sd.loc[n, m]:.3f}}}" if round(mu.loc[n, m], 3) >= best
                  else f"{mu.loc[n, m]:.3f}$\\pm${sd.loc[n, m]:.3f}") for m in SHOWN]
        lines.append(f"{pretty(n)} & " + " & ".join(cells) + r" \\")
    lines += [r"\midrule", r"\textit{Mean} & " + " & ".join(f"{mu[m].mean():.3f}" for m in SHOWN) + r" \\",
              r"\textit{Avg.\ rank}$^\dagger$ & " + " & ".join(f"{ranks[m]:.2f}" for m in SHOWN) + r" \\"]
    (TAB / f"{label}.tex").write_text(rf"""\begin{{table*}}[htbp]
\centering\footnotesize
\caption{{{caption} Mean$\pm$std over the 25 (seed, fold) blocks; \textbf{{bold}}: best of the {len(SHOWN)} methods shown, ties at three decimals included. $^\dagger$Average rank over the {len(FAMILY)} methods of Table~\ref{{tab:stats}} (lower is better).}}
\label{{tab:{label}}}
\setlength{{\tabcolsep}}{{3pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{l{'c' * len(SHOWN)}}}
\toprule
Dataset & {" & ".join(LABEL[m] for m in SHOWN)} \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}
""")
    return ranks


def stats_table(d, names, tag):
    rows = []
    res = {}
    for metric, mk in (("gmean", "G"), ("worst_recall", "W")):
        t, _ = by_ds(d, FAMILY, metric, names)
        fr = friedmanchisquare(*[t[c] for c in FAMILY])
        num(f"{tag}Fr{mk}chi", fr.statistic, "{:.2f}")
        num(f"{tag}Fr{mk}p", fr.pvalue, "{:.1e}" if fr.pvalue < 1e-3 else "{:.4f}")
        others = FAMILY[1:]
        ps = np.array([wilcoxon(t["P4"], t[c], zero_method="zsplit").pvalue for c in others])
        adj = holm(ps)
        for c, p, a in zip(others, ps, adj):
            x = (t["P4"] - t[c]).values
            hl, lo, hi = hodges_lehmann(x)
            tp = tost(x, MARGIN)
            res[(metric, c)] = (x.mean(), wtl(t["P4"] - t[c]), p, a, hl, lo, hi, tp)
            for nm, v, f in (("diff", x.mean(), "{:+.3f}"), ("p", p, "{:.4f}"), ("holm", a, "{:.4f}"),
                             ("hl", hl, "{:+.3f}"), ("lo", lo, "{:+.3f}"), ("hi", hi, "{:+.3f}"),
                             ("tost", tp, "{:.4f}")):
                num(f"{tag}{mk}{c}{nm}", v, f)
            num(f"{tag}{mk}{c}wtl", wtl(t["P4"] - t[c]))
            num(f"{tag}{mk}{c}wins", int((x > 1e-9).sum()), "{}")
            num(f"{tag}{mk}{c}losses", int((x < -1e-9).sum()), "{}")
        res[(metric, "fr")] = fr
    for c in FAMILY[1:]:
        cells = []
        for metric in ("gmean", "worst_recall"):
            m, w, p, a, hl, lo, hi, tp = res[(metric, c)]
            cells += [f"{m:+.3f}", w, f"{a:.4f}{'$^{*}$' if a < 0.05 else ''}", f"{hl:+.3f} [{lo:+.3f}, {hi:+.3f}]",
                      f"{tp:.3f}" + (DDAG if tp < 0.05 else "")]
        rows.append(f"{LABEL[c]} & " + " & ".join(cells) + r" \\")
    fg, fw = res[("gmean", "fr")], res[("worst_recall", "fr")]
    (TAB / "stats_pr.tex").write_text(rf"""\begin{{table*}}[htbp]
\centering\footnotesize
\caption{{GranW-B against each method on the {len(names)} real-world datasets. $\Delta$: mean paired difference; W/T/L: wins/ties/losses; $p_{{\mathrm{{Holm}}}}$: two-sided Wilcoxon, Holm-adjusted over {len(FAMILY)-1} comparisons ($^{{*}}$: $<0.05$); HL: Hodges--Lehmann difference with 95\% interval; $p_{{\mathrm{{TOST}}}}$: equivalence within $\pm{MARGIN}$ ($^{{\ddagger}}$: shown at $0.05$).}}
\label{{tab:stats}}
\setlength{{\tabcolsep}}{{2.5pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lcccccccccc}}
\toprule
& \multicolumn{{5}}{{c}}{{G-mean}} & \multicolumn{{5}}{{c}}{{Worst-class recall}}\\
\cmidrule(lr){{2-6}}\cmidrule(lr){{7-11}}
vs.\ & $\Delta$ & W/T/L & $p_{{\mathrm{{Holm}}}}$ & HL [95\% CI] & $p_{{\mathrm{{TOST}}}}$ & $\Delta$ & W/T/L & $p_{{\mathrm{{Holm}}}}$ & HL [95\% CI] & $p_{{\mathrm{{TOST}}}}$\\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}
""")


ABL_ROWS = [("P1", r"$\gamma_{\mathrm{soft}}$", "unweighted"), ("P2", r"$\gamma_{\mathrm{soft}}$", "weighted"),
            ("P3", r"$\gamma^w$", "unweighted"), ("P4", r"$\gamma^w$", "weighted"),
            ("A1", r"$\gamma^w$, $k_0$ fallback", "weighted"), ("A2", r"$\gamma^w$, self-term", "weighted")]
PAIRS = [("P4", "P2"), ("P3", "P1"), ("P2", "P1"), ("P4", "P3"), ("P4", "A1"), ("P4", "A2"),
         ("P2atP4delta", "P2"), ("P4", "P2atP4delta"), ("P4", "SM_random"), ("P4", "SM_topk_soft")]


def ablation_table(d, names):
    meth = [r[0] for r in ABL_ROWS] + ["P2atP4delta", "SM_random", "SM_topk_soft"]
    G, _ = by_ds(d, meth, "gmean", names)
    W, _ = by_ds(d, meth, "worst_recall", names)
    S, _ = by_ds(d, meth, "reduct_size", names)
    D, _ = by_ds(d, meth, "delta", names)
    rows = [f"{LABEL[c]} & {cr} & {cl} & {D[c].mean():.3f} & {G[c].mean():.3f} & {W[c].mean():.3f} & {S[c].mean():.2f} \\\\"
            for c, cr, cl in ABL_ROWS]
    rows.append(r"\midrule")
    rows.append(f"{LABEL['P2atP4delta']} & $\\gamma_{{\\mathrm{{soft}}}}$ & weighted & {D['P2atP4delta'].mean():.3f} & {G['P2atP4delta'].mean():.3f} & {W['P2atP4delta'].mean():.3f} & {S['P2atP4delta'].mean():.2f} \\\\")
    rows += [f"{LABEL[c]} & \\multicolumn{{2}}{{l}}{{size-matched to GranW-B}} & {D[c].mean():.3f} & {G[c].mean():.3f} & {W[c].mean():.3f} & {S[c].mean():.2f} \\\\"
             for c in ("SM_random", "SM_topk_soft")]
    for c in meth:
        num(f"abl{c}G", G[c].mean()); num(f"abl{c}size", S[c].mean(), "{:.2f}"); num(f"abl{c}delta", D[c].mean())
    prs = []
    # Holm adjustment over the ten ablation contrasts, separately for each metric
    padj = {}
    for T, mk in ((G, "G"), (W, "W")):
        ps = np.array([wilcoxon(T[a], T[b], zero_method="zsplit").pvalue for a, b in PAIRS])
        padj[mk] = dict(zip(PAIRS, holm(ps)))
    for a, b in PAIRS:
        cells = []
        for T, mk in ((G, "G"), (W, "W")):
            x = T[a] - T[b]
            p = wilcoxon(T[a], T[b], zero_method="zsplit").pvalue
            q = padj[mk][(a, b)]
            cells += [f"{x.mean():+.3f}", wtl(x), f"{q:.4f}"]
            num(f"abl{mk}{a}{b}diff", x.mean(), "{:+.3f}"); num(f"abl{mk}{a}{b}p", p, "{:.4f}")
            num(f"abl{mk}{a}{b}holm", q, "{:.4f}")
            num(f"abl{mk}{a}{b}wtl", wtl(x))
        prs.append(f"{LABEL[a]} vs {LABEL[b]} & " + " & ".join(cells) + r" \\")
    # post hoc (not pre-registered, review round 3 E-17): folds where GranW at GranW-B's delta returns
    # a reduct of the same size as GranW-B
    k = ["dataset", "seed", "fold"]
    j = (d[(d.method == "P4") & d.dataset.isin(names)].set_index(k)[["gmean", "reduct_size"]]
         .join(d[(d.method == "P2atP4delta") & d.dataset.isin(names)].set_index(k)[["gmean", "reduct_size"]],
               lsuffix="4", rsuffix="2").reset_index())
    eq = j.reduct_size4 == j.reduct_size2
    num("ablEqSizePct", 100 * eq.mean(), "{:.0f}")
    num("ablEqSizeLargerPct", 100 * (j.reduct_size2 > j.reduct_size4).mean(), "{:.0f}")
    num("ablEqSizeSmallerPct", 100 * (j.reduct_size2 < j.reduct_size4).mean(), "{:.0f}")
    x = (j[eq].gmean4 - j[eq].gmean2).groupby(j[eq].dataset).mean()
    num("ablEqSizeN", len(x), "{:d}")
    num("ablEqSizeDiff", x.mean(), "{:+.3f}"); num("ablEqSizeWtl", wtl(x))
    num("ablEqSizeP", wilcoxon(x, zero_method="zsplit").pvalue, "{:.3f}")
    num("ablEqSizeShare", 100 * (j[eq].gmean4 - j[eq].gmean2).sum() / (j.gmean4 - j.gmean2).sum(), "{:.0f}")
    (TAB / "ablation.tex").write_text(rf"""\begin{{table}}[htbp]
\caption{{Ablation on the {len(names)} real-world datasets. Top: mean selected $\delta$, G-mean, worst-class recall and $|B^\ast|$. Bottom: mean paired differences, W/T/L and Wilcoxon $p$ after Holm adjustment over the ten contrasts of each metric. The controls are defined in Section~\ref{{sec:ablation}}.}}
\label{{tab:ablation}}
\scriptsize\setlength{{\tabcolsep}}{{2.5pt}}
\begin{{tabular}}{{lllcccc}}
\toprule
Pipeline & Reduct criterion & Classifier & $\delta$ & G-mean & Worst rec. & $|B^\ast|$\\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}

\vspace{{4pt}}
\begin{{tabular}}{{lcccccc}}
\toprule
& \multicolumn{{3}}{{c}}{{G-mean}} & \multicolumn{{3}}{{c}}{{Worst-class recall}}\\
\cmidrule(lr){{2-4}}\cmidrule(lr){{5-7}}
Contrast & $\Delta$ & W/T/L & $p_{{\mathrm{{Holm}}}}$ & $\Delta$ & W/T/L & $p_{{\mathrm{{Holm}}}}$\\
\midrule
{chr(10).join(prs)}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


MECHS = [("C", "MCAR", "_MCAR"), ("C", "MAR", "_MAR"), ("D", "MNAR", "_MNAR"), ("D", "MCAR40", "_MCAR40")]


def injected_table(d, meta):
    cols = []
    for grp, mech, suf in MECHS:
        names = [n for n in meta[meta.group == grp].index if n.endswith(suf)]
        assert len(names) == 6, (mech, names)
        G, _ = by_ds(d, FAMILY, "gmean", names)
        W, _ = by_ds(d, FAMILY, "worst_recall", names)
        rg = G.rank(axis=1, ascending=False).mean()
        rw = W.rank(axis=1, ascending=False).mean()
        cols.append((rg, rw))
        for c in FAMILY:
            num(f"inj{mech}Grank{c}", rg[c], "{:.2f}"); num(f"inj{mech}Wrank{c}", rw[c], "{:.2f}")
        for c in FAMILY[1:]:
            num(f"inj{mech}G{c}wtl", wtl(G["P4"] - G[c])); num(f"inj{mech}G{c}diff", (G["P4"] - G[c]).mean(), "{:+.3f}")
        best_other = min(rg[c] for c in FAMILY[1:])
        num(f"inj{mech}Gbest", "best" if rg["P4"] < best_other - 1e-9 else ("tied best" if abs(rg["P4"] - best_other) <= 1e-9 else "not best"))
        U, _ = by_ds(d, ["P1", "P3", "P4"], "gmean", names)
        for c in ("P1", "P3", "P4"):
            num(f"inj{mech}Gmean{c}", U[c].mean())
        num(f"inj{mech}GmeanLENZopt", by_ds(d, ["LENZ_opt"], "gmean", names)[0]["LENZ_opt"].mean())
    # LENZ_opt (no class weighting) on all 24 injected conditions: conditions where the worst-class recall
    # is 0 on every fold, i.e. the minority class is never predicted correctly
    inj = [n for n in meta[meta.group.isin(["C", "D"])].index]
    L = d[(d.method == "LENZ_opt") & d.dataset.isin(inj)]
    num("injLenzNcond", len(inj), "{:d}")
    num("injLenzZeroRec", int((L.groupby("dataset").worst_recall.max() == 0).sum()), "{:d}")
    rows = [f"{LABEL[c]} & " + " & ".join(f"{rg[c]:.2f} & {rw[c]:.2f}" for rg, rw in cols) + r" \\" for c in FAMILY]
    (TAB / "injected.tex").write_text(rf"""\begin{{table*}}[htbp]
\centering\footnotesize
\caption{{Average rank (lower is better) on the six benchmarks of groups C and D, per missingness mechanism.}}
\label{{tab:injected}}
\begin{{tabular}}{{lcccccccc}}
\toprule
& \multicolumn{{2}}{{c}}{{MCAR 20\%}} & \multicolumn{{2}}{{c}}{{MAR 20\%}} & \multicolumn{{2}}{{c}}{{MNAR 20\%}} & \multicolumn{{2}}{{c}}{{MCAR 40\%}}\\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-5}}\cmidrule(lr){{6-7}}\cmidrule(lr){{8-9}}
Method & G-mean & Worst & G-mean & Worst & G-mean & Worst & G-mean & Worst\\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}
""")


def sensitivity_table(d, names):
    rows = []
    for t, dflt in DEFAULT_OF.items():
        G, _ = by_ds(d, [t, dflt], "gmean", names)
        x = G[t] - G[dflt]
        rows.append(f"{LABEL[t]} & {G[dflt].mean():.3f} & {G[t].mean():.3f} & {x.mean():+.3f} & {wtl(x)} \\\\")
        num(f"sens{t}def", G[dflt].mean()); num(f"sens{t}tuned", G[t].mean()); num(f"sens{t}diff", x.mean(), "{:+.3f}")
    (TAB / "baseline_sensitivity.tex").write_text(rf"""\begin{{table}}[htbp]
\centering\footnotesize
\caption{{Effect of tuning and one-hot encoding on the external baselines (mean G-mean over the {len(names)} real-world datasets). Default: fixed hyper-parameters and ordinal codes for nominal attributes; tuned: the protocol of Section~\ref{{sec:setup}}.}}
\label{{tab:baseline_sensitivity}}
\begin{{tabular}}{{lcccc}}
\toprule
Method & Default & Tuned & $\Delta$ & W/T/L\\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def harness_table(names):
    cols = ["acc_3nn", "acc_svm_rbf", "bacc_3nn", "bacc_svm_rbf"]
    # E1f (e1_config.md §14): imputation and scaling fitted on the training fold; the original
    # whole-dataset probe (e1_harness*.csv) is kept only to report the largest cell difference
    h = pd.read_csv(HERE / "e1f_harness_infold.csv")
    h = h[h.dataset.isin(names)]
    t = h.groupby(["dataset", "method"])[cols + ["n_features_reduced", "reduction_ratio"]].mean()
    old = pd.read_csv(HERE / "e1_harness.csv").merge(pd.read_csv(HERE / "e1_harness_bal.csv"),
                                                    on=["dataset", "seed", "fold", "method"])
    old = old[old.dataset.isin(names)].groupby(["dataset", "method"])[cols].mean()
    to = t[cols].groupby("method").mean().loc[["P2", "P4", "ALL"]]
    oo = old.groupby("method").mean().loc[["P2", "P4", "ALL"]]
    num("hWholeMaxDiff", float((to - oo).abs().values.max()), "{:.3f}")
    rows = []
    for m in ("P2", "P4", "ALL"):
        s = t.xs(m, level="method")
        rows.append(f"{'all attributes' if m == 'ALL' else LABEL[m]} & {s.bacc_3nn.mean():.3f} & {s.bacc_svm_rbf.mean():.3f} & {s.acc_3nn.mean():.3f} & {s.acc_svm_rbf.mean():.3f} & {s.n_features_reduced.mean():.2f} & {s.reduction_ratio.mean():.3f} \\\\")
        if m != "ALL":
            num(f"h{m}ratio", 100 * s.reduction_ratio.mean(), "{:.1f}")
    for a, b in (("P4", "P2"), ("P4", "ALL")):
        for col, k in (("bacc_3nn", "bknn"), ("bacc_svm_rbf", "bsvm"), ("acc_3nn", "knn"), ("acc_svm_rbf", "svm")):
            x, y = t.xs(a, level="method")[col], t.xs(b, level="method")[col]
            num(f"h{a}{b}{k}diff", (x - y).mean(), "{:+.3f}")
            num(f"h{a}{b}{k}p", wilcoxon(x, y, zero_method="zsplit").pvalue, "{:.4f}")
    (TAB / "harness.tex").write_text(rf"""\begin{{table}}[htbp]
\centering\footnotesize
\caption{{Selected attributes evaluated by two fixed classifiers, 3-NN and RBF-SVM with default hyper-parameters, after median/mode imputation and min-max scaling fitted on the training fold. Means over the {len(names)} real-world datasets.}}
\label{{tab:harness}}
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{lcccccc}}
\toprule
& \multicolumn{{2}}{{c}}{{Balanced acc.}} & \multicolumn{{2}}{{c}}{{Accuracy}} & & \\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-5}}
Attribute set & 3-NN & SVM & 3-NN & SVM & $|B|$ & $|B|/|A|$\\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def diagnostics(d, fb, meta, names):
    allw = d[d.method.isin(["P2", "P4", "A2"])]
    rows = []
    for col, lab in (("bound_ber_ok", r"BER bound \eqref{eq:ber_bound}"),
                     ("bound_recall_ok", r"per-class bound \eqref{eq:recall_bound}"),
                     ("bound_worst_ok", r"worst-class bound \eqref{eq:worst_bound}"),
                     ("guarantee_ok", r"search guarantee \eqref{eq:search_guarantee}")):
        v = allw[col].dropna().astype(str)
        v = v[v != ""]
        rows.append(f"{lab} & {(v == 'True').sum()}/{len(v)} \\\\")
    p4 = d[(d.method == "P4") & d.dataset.isin(names)].copy()
    p4["K"] = p4.dataset.map(meta.K).astype(float)
    p4["bound"] = 2 * (1 - p4.gw_B)
    nv = (p4.bound < 1).mean(); bc = (p4.bound < 1 - 1 / p4.K).mean()
    a4 = d[d.method == "P4"].copy(); a4["K"] = a4.dataset.map(meta.K).astype(float)
    bc_all = (2 * (1 - a4.gw_B) < 1 - 1 / a4.K).mean()
    rho = spearmanr(p4.bound, 1 - p4.gmean).statistic
    rows += [rf"bound non-vacuous, $2(1-\gamma^w)<1$ (GranW-B, real-world) & {100*nv:.1f}\% \\",
             rf"bound below chance, $2(1-\gamma^w)<1-\tfrac1K$ (GranW-B, real-world) & {100*bc:.1f}\% \\",
             rf"Spearman $\rho$(bound, $1-$test G-mean) over folds & {rho:.2f} \\"]
    num("diagNonVac", 100 * nv, "{:.1f}"); num("diagBelowChance", 100 * bc, "{:.1f}")
    num("diagBelowChanceAll", 100 * bc_all, "{:.1f}"); num("diagRho", rho, "{:.2f}")
    for c in ("bound_ber_ok", "guarantee_ok"):
        v = allw[c].dropna().astype(str); v = v[v != ""]
        num(f"diag{c}", f"{(v == 'True').sum()}/{len(v)}")
    for p in ("P2", "P4"):
        s = d[(d.method == p) & d.dataset.isin(names)]
        bar = np.ceil(s.delta * s.n_attr - 1e-12)
        num(f"floor{p}", 100 * (s.reduct_size == bar).mean(), "{:.1f}")
        num(f"floorOne{p}", 100 * (s.reduct_size <= bar + 1).mean(), "{:.1f}")
    num("gwIncrease", 100 * (p4.gw_B >= p4.gw_A).mean(), "{:.1f}")
    rows += [rf"$|B^\ast|=\lceil\delta|A|\rceil$ (GranW-B / GranW, real-world) & {NUM['floorPfour']}\% / {NUM['floorPtwo']}\% \\",
             rf"$\gamma^w(B^\ast)\geq\gamma^w(A)$ (GranW-B, real-world) & {NUM['gwIncrease']}\% \\"]
    f = fb[fb.dataset.isin(names)]
    for p in ("P2", "P4"):
        s = f[f.method == f"{p}_fallback"]
        num(f"fb{p}", 100 * s.frac_fallback.mean(), "{:.1f}")
        num(f"zero{p}", 100 * s.frac_zero_mass.mean(), "{:.2f}")
        num(f"fbsize{p}", s.mean_fallback_size[s.frac_fallback > 0].mean(), "{:.1f}")
        mx = s.groupby("dataset").frac_fallback.mean()
        num(f"fb{p}Max", 100 * mx.max(), "{:.1f}"); num(f"fb{p}MaxDs", pretty(mx.idxmax()))
    rows += [rf"test predictions via fallback (GranW / GranW-B) & {NUM['fbPtwo']}\% / {NUM['fbPfour']}\% \\",
             rf"test points with zero similarity to all training points (GranW / GranW-B) & {NUM['zeroPtwo']}\% / {NUM['zeroPfour']}\% \\"]
    (TAB / "diagnostics.tex").write_text(rf"""\begin{{table}}[htbp]
\centering\footnotesize
\caption{{Checks of the proved statements and behaviour of the bound. The first four rows count training folds that satisfy each statement over all 41 conditions (GranW, GranW-B and GranW-B$_{{\mathrm{{self}}}}$; the search guarantee concerns GranW-B only).}}
\label{{tab:diagnostics}}
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{lc}}
\toprule
Statement & Value\\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def ties_numbers(names):
    t = pd.read_csv(HERE / "e1_ties.csv")
    t = t[t.dataset.isin(names)]
    span = (t.groupby(["dataset", "method", "perm"]).old_gmean.mean()
            .groupby(["dataset", "method"]).agg(lambda s: s.max() - s.min()).unstack())
    num("spanPtwoMax", span["P2"].max(), "{:.4f}"); num("spanPtwoMaxDs", pretty(span["P2"].idxmax()))
    num("spanPfourMax", span["P4"].max(), "{:.4f}")
    blk = t.groupby(["dataset", "method", "perm"])[["old_gmean", "old_wr"]].mean()
    for col, mk in (("old_gmean", "G"), ("old_wr", "W")):
        ps = [wilcoxon(blk[col].xs(k, level="perm").unstack()["P4"], blk[col].xs(k, level="perm").unstack()["P2"],
                       zero_method="zsplit").pvalue for k in sorted(t.perm.unique())]
        num(f"tieMaxP{mk}", max(ps), "{:.4f}")


def runtime_table(d, meta, names):
    lines = []
    for n in sorted(names, key=lambda x: float(meta.loc[x, "IR"])):
        s = d[d.dataset == n]
        r2, r4 = s[s.method == "P2"].time_reduct_s, s[s.method == "P4"].time_reduct_s
        tu = s[s.method == "P4"].time_tune_s
        sv = s[s.method == "SVM_bal_T"]
        sv_t = sv.time_tune_s + sv.time_eval_s
        z2, z4 = s[s.method == "P2"].reduct_size, s[s.method == "P4"].reduct_size
        lines.append(f"{pretty(n)} & {int(meta.loc[n,'n'])} & {int(meta.loc[n,'m'])} & {z2.mean():.1f}$\\pm${z2.std():.1f} & {z4.mean():.1f}$\\pm${z4.std():.1f} & {r2.mean():.3f}$\\pm${r2.std():.3f} & {r4.mean():.3f}$\\pm${r4.std():.3f} & {tu.mean():.1f}$\\pm${tu.std():.1f} & {sv_t.mean():.2f} \\\\")
    s = d[d.dataset.isin(names)]
    g = s[s.method == "P4"].groupby("dataset").time_reduct_s.mean()
    nm = meta.loc[g.index]
    num("rtRhoNM", spearmanr(nm.n.astype(float) ** 2 * nm.m.astype(float) ** 2, g).statistic, "{:.3f}")
    num("rtPfourMax", g.max(), "{:.2f}"); num("rtPfourMaxDs", pretty(g.idxmax()))
    (TAB / "runtime.tex").write_text(rf"""\begin{{table*}}[htbp]
\centering\footnotesize
\caption{{Reduct size $|B^\ast|$ and wall-clock seconds per outer fold, mean$\pm$std over the 25 blocks. Search: one backward search at the selected $\delta$; tuning: the inner search over $\delta$, run once for the four COFRS criteria together; SVM$_{{\mathrm{{bal}}}}$: tuning, fit and prediction on all attributes.}}
\label{{tab:runtime}}
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{lrrcccccc}}
\toprule
& & & \multicolumn{{2}}{{c}}{{$|B^\ast|$}} & \multicolumn{{2}}{{c}}{{Search (s)}} & & \\
\cmidrule(lr){{4-5}}\cmidrule(lr){{6-7}}
Dataset & $n$ & $|A|$ & GranW & GranW-B & GranW & GranW-B & Tuning (s) & SVM$_{{\mathrm{{bal}}}}$ (s)\\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\end{{table*}}
""")


def extras(d, meta, names):
    pc = HERE / "e1i_float64_check.csv"   # single- vs double-precision storage of s_a (e1i_float64_check.py)
    if pc.exists():
        p = pd.read_csv(pc)
        num("precNsearch", len(p), "{}"); num("precNequal", int(p.equal.sum()), "{}")
        num("precFlips", int(p.pairs_flip_A.sum()), "{}")
    t, _ = by_ds(d, ["P2", "P4"], "gmean", names)
    w, _ = by_ds(d, ["P2", "P4"], "worst_recall", names)
    for T, mk in ((t, "G"), (w, "W")):
        gain = T["P4"] - T["P2"]
        ir = meta.loc[gain.index, "IR"].astype(float)
        r = spearmanr(ir, gain)
        num(f"irRho{mk}", r.statistic, "{:.2f}"); num(f"irP{mk}", r.pvalue, "{:.4f}")
        num(f"gainHi{mk}", gain[ir >= 3].mean(), "{:+.3f}"); num(f"gainLo{mk}", gain[ir < 3].mean(), "{:+.3f}")
        lodo = [wilcoxon(T.drop(index=k)["P4"], T.drop(index=k)["P2"], zero_method="zsplit").pvalue for k in T.index]
        num(f"lodoMax{mk}", max(lodo), "{:.4f}")
        if mk == "G":                    # other dataset characteristics: marginal and partial Spearman correlations
            ch = meta.loc[gain.index, ["n", "m", "K", "miss", "nom"]].astype(float)
            num("irOtherMaxAbs", max(abs(spearmanr(ch[c], gain).statistic) for c in ch), "{:.2f}")
            num("irOtherMinP", min(spearmanr(ch[c], gain).pvalue for c in ch), "{:.2f}")
            par = [partial_spearman(ir, gain, ch[[c]]) for c in ch]
            num("irPartialMin", min(par), "{:.2f}"); num("irPartialMax", max(par), "{:.2f}")
            num("irPartialAll", partial_spearman(ir, gain, ch[["n", "m", "K", "miss"]]), "{:.2f}")
    # Mushroom: simple random subsample of 1000 objects (pp2_extra_datasets.load_mushroom_fixed, seed 42)
    import pp2_extra_datasets as PX
    mfull = pd.read_csv(PX.MUSHROOM_CACHE, header=None, na_values="?")
    _, ysub, _ = PX.load_mushroom_fixed()
    num("mushPoisFull", 100 * (mfull.iloc[:, 0] == "p").mean(), "{:.1f}")
    num("mushPoisSub", 100 * ysub.mean(), "{:.1f}")
    gain = t["P4"] - t["P2"]
    lossir = meta.loc[gain.index[gain < -1e-9], "IR"].astype(float)
    num("nLossG", len(lossir), "{}"); num("lossMaxIRG", lossir.max(), "{:.2f}")
    num("nHi", int((meta.loc[gain.index, "IR"].astype(float) >= 3).sum()), "{}")
    num("gainsAbove", int((gain > 0.01).sum()), "{}")
    num("gainsTiny", int(((gain > 0) & (gain < 0.005)).sum()), "{}")
    f = d[d.method.isin(["P2", "P4"]) & d.dataset.isin(names)].pivot_table(index=["dataset", "seed", "fold"], columns="method", values="gmean")
    x = f["P4"] - f["P2"]
    num("foldWins", int((x > 1e-9).sum()), "{}"); num("foldLosses", int((x < -1e-9).sum()), "{}")
    num("foldTies", int((x.abs() <= 1e-9).sum()), "{}"); num("foldN", len(x), "{}")
    sc = pd.read_csv(HERE / "e1p_out" / "shared" / "shared.csv")   # fold-wise scaling only (E1p)
    sc = sc[sc.dataset.isin(names)]
    old = ["SVM_bal", "SMOTE_SVM", "MICE_SMOTE_SVM", "IFROWANN", "kNN_polar", "SVM_polar", "SMOTE_kNN", "kNN", "SVM"]
    full, _ = by_ds(d, ["P2"] + old, "gmean", names)
    atB = sc.groupby(["dataset", "method"]).gmean.mean().unstack()
    # polar encoding with min-max fitted on the training fold (e1n_polar_foldwise.py) replaces the two
    # untuned polar baselines of e1_out, which read the table scaled before the folds
    pf = pd.read_csv(HERE / "e1n_polar_foldwise.csv")
    pf = pf[pf.dataset.isin(names)].groupby(["dataset", "method"]).gmean.mean().unstack()
    full = full.copy()
    for c in ("kNN_polar", "SVM_polar"):
        full[c] = pf[c].reindex(full.index)
        atB[c + "@B"] = pf[c + "@B"].reindex(atB.index)
    drops = {c: (atB[c + "@B"] - full[c]).mean() for c in old}
    num("sharedDropSVMbal", drops["SVM_bal"], "{:+.3f}")
    num("sharedDropMin", min(drops.values()), "{:+.3f}"); num("sharedDropMax", max(drops.values()), "{:+.3f}")
    t1 = pd.concat([full[["P2"]], atB[[c + "@B" for c in old]]], axis=1)
    num("rankPtwoShared", t1.rank(axis=1, ascending=False).mean()["P2"], "{:.2f}")
    num("rankPtwoFull", full.rank(axis=1, ascending=False).mean()["P2"], "{:.2f}")
    pm = meta.loc[names]
    num("nPrimary", len(names), "{}"); num("irMinPrimary", float(pm.IR.min()), "{:.2f}")
    num("irMaxPrimary", float(pm.IR.max()), "{:.2f}"); num("missMaxPrimary", float(pm.miss.max()), "{:.2f}")
    num("nNatural", int((pm.miss > 0).sum()), "{}"); num("nOverTen", int((pm.miss > 10).sum()), "{}")
    num("nBinaryPrimary", int((pm.K == 2).sum()), "{}"); num("nGroupA", int((meta.group == "A").sum()), "{}")
    num("nConditions", len(meta), "{}"); num("nInjected", int(meta.group.isin(["C", "D"]).sum()), "{}")
    cm = meta[meta.group.isin(["C", "D"])]
    num("irMinC", float(cm.IR.min()), "{:.1f}"); num("irMaxC", float(cm.IR.max()), "{:.1f}")
    num("ablSizeAone", by_ds(d, ["A1"], "reduct_size", names)[0]["A1"].mean(), "{:.2f}")
    pts = pm[pm.K == 2].sort_values("IR")
    # threshold on the minority SHARE of local granule mass: ratio 1/IR  <=>  share 1/(1+IR)
    coords = " ".join(f"({float(r.IR):.2f},{1/(1+float(r.IR)):.3f})" for _, r in pts.iterrows())
    (TAB / "threshold_points.tex").write_text(
        "% generated: (IR, 1/(1+IR)) for the two-class real-world datasets\n"
        "\\addplot[forget plot, only marks, mark=*, mark size=1.3pt, blue!65!black]\n"
        f"  coordinates {{ {coords} }};\n")


def e1c_table(d, meta):
    """E1c (e1_config.md section 11): same tuned baselines restricted to GranW-B's reduct B*."""
    groups = [("pr", sorted(meta[meta.group.isin(["A", "B"])].index)),
              ("gc", sorted(meta[meta.group == "C"].index)), ("gd", sorted(meta[meta.group == "D"].index))]
    rows = []
    for tag, names in groups:
        res = {}
        for metric, mk in (("gmean", "G"), ("worst_recall", "W")):
            t, _ = by_ds(d, list(dict.fromkeys([m for _, x, y, _ in E1C_FAM for m in (x, y)])), metric, names)
            diffs = {k: (t[x] - t[y]).values for k, x, y, _ in E1C_FAM}
            adj = holm(np.array([wilcoxon(v, zero_method="zsplit").pvalue for v in diffs.values()]))
            for (k, x, y, _), a in zip(E1C_FAM, adj):
                v = diffs[k]
                hl, lo, hi = hodges_lehmann(v)
                tp = tost(v, MARGIN)
                res[(k, metric)] = (v.mean(), wtl(pd.Series(v)), a, hl, lo, hi, tp)
                for nm, val, f in (("diff", v.mean(), "{:+.3f}"), ("holm", a, "{:.4f}"), ("hl", hl, "{:+.3f}"),
                                   ("lo", lo, "{:+.3f}"), ("hi", hi, "{:+.3f}"), ("tost", tp, "{:.4f}")):
                    num(f"ec{tag}{mk}{k}{nm}", val, f)
                num(f"ec{tag}{mk}{k}wtl", wtl(pd.Series(v)))
                num(f"ec{tag}{mk}{k}tostten", tost(v, 0.01), "{:.4f}")  # sensitivity: half the pre-set margin
            for m, nm in (("SVM_bal_T@B4", "svmbalBstar"), ("SVM_bal_T", "svmbalAll"), ("P4", "granwb")):
                num(f"ec{tag}{mk}{nm}", t[m].mean())
            num(f"ec{tag}{mk}gapAll", t["SVM_bal_T"].mean() - t["P4"].mean())          # positive: SVM_bal ahead
            num(f"ec{tag}{mk}cost", t["SVM_bal_T"].mean() - t["SVM_bal_T@B4"].mean())  # positive: loss on B*
        if tag == "pr":
            for k, _, _, lab in E1C_FAM:
                cells = []
                for metric in ("gmean", "worst_recall"):
                    m, w, a, hl, lo, hi, tp = res[(k, metric)]
                    cells += [f"{m:+.3f}", w, f"{a:.4f}", f"{hl:+.3f} [{lo:+.3f}, {hi:+.3f}]",
                              f"{tp:.3f}" + (DDAG if tp < 0.05 else "")]
                rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
    (TAB / "bstar.tex").write_text(rf"""\begin{{table*}}[htbp]
\centering\footnotesize
\caption{{Tuned baselines trained and evaluated on GranW-B's reduct $B^\ast$ of each fold, on the {len(groups[0][1])} real-world datasets. Columns as in Table~\ref{{tab:stats}}; Holm adjustment over the four rows.}}
\label{{tab:bstar}}
\setlength{{\tabcolsep}}{{2.5pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lcccccccccc}}
\toprule
& \multicolumn{{5}}{{c}}{{G-mean}} & \multicolumn{{5}}{{c}}{{Worst-class recall}}\\
\cmidrule(lr){{2-6}}\cmidrule(lr){{7-11}}
Comparison & $\Delta$ & W/T/L & $p_{{\mathrm{{Holm}}}}$ & HL [95\% CI] & $p_{{\mathrm{{TOST}}}}$ & $\Delta$ & W/T/L & $p_{{\mathrm{{Holm}}}}$ & HL [95\% CI] & $p_{{\mathrm{{TOST}}}}$\\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}
""")


def write_numbers():
    lines = ["% generated from the fold-level results -- do not edit"]
    for k, v in sorted(NUM.items()):
        assert k.isalpha(), k
        lines.append(f"\\newcommand{{\\n{k}}}{{{v}}}")
    (MS / "numbers.tex").write_text("\n".join(lines) + "\n")


def widen_tables():
    """Stretch every tabular of the generated tables to the text width (tabular* with fill)."""
    key = r"\begin{tabular}{"
    for p in TAB.glob("*.tex"):
        t = p.read_text()
        if r"\resizebox" in t:  # already scaled to the text width
            continue
        out, i = [], 0
        while True:
            j = t.find(key, i)
            if j < 0:
                out.append(t[i:])
                break
            k, depth = j + len(key), 1
            while depth:
                depth += {"{": 1, "}": -1}.get(t[k], 0)
                k += 1
            out.append(t[i:j] + r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}" + t[j + len(key):k - 1] + "}")
            i = k
        p.write_text("".join(out).replace(r"\end{tabular}", r"\end{tabular*}"))


if __name__ == "__main__":
    D, FB, META = load()
    primary = sorted(META[META.group.isin(["A", "B"])].index)
    dataset_table(META)
    rg = main_table(D, META, primary, "gmean", "gmean", "G-mean on the real-world datasets.")
    rw = main_table(D, META, primary, "worst_recall", "worstrecall", "Worst-class recall on the real-world datasets.")
    for c in FAMILY:
        num(f"rankG{c}", rg[c], "{:.2f}"); num(f"rankW{c}", rw[c], "{:.2f}")
    stats_table(D, primary, "pr")
    ablation_table(D, primary)
    injected_table(D, META)
    sensitivity_table(D, primary)
    harness_table(primary)
    diagnostics(D, FB, META, primary)
    ties_numbers(primary)
    runtime_table(D, META, primary)
    extras(D, META, primary)
    e1c_table(D, META)
    if len(glob.glob(str(HERE / "e1e_out" / "*.csv"))) == 17:
        e1e_table(D, primary)
    write_numbers()
    widen_tables()
    print(f"{len(NUM)} numbers; tables:", sorted(p.name for p in TAB.glob('*.tex')))
