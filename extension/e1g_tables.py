"""Tables, figure and in-text numbers for the sensitivity study (e1g_config.md), computed
from e1g_out/. Writes generated/tables/sensitivity.tex, generated/figures/fig_sens_delta.pdf
and generated/numbers_sens.tex.  usage: python3 e1g_tables.py"""
import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
MS = HERE.parent / "generated"
(MS / "tables").mkdir(parents=True, exist_ok=True)
(MS / "figures").mkdir(parents=True, exist_ok=True)
matplotlib.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "cm",
                            "axes.unicode_minus": True, "font.size": 9, "pdf.fonttype": 42})
WORD = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
NUM = {}
DELTAS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]


def num(k, v, fmt="{:.3f}"):
    k = "".join(WORD[int(c)] if c.isdigit() else c for c in k)
    assert k.isalpha() and k not in NUM, k
    NUM[k] = v if isinstance(v, str) else fmt.format(v)


def wtl(x):
    return f"{(x > 1e-9).sum()}/{(x.abs() <= 1e-9).sum()}/{(x < -1e-9).sum()}"


def load():
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(HERE / "e1g_out" / "*.csv")))], ignore_index=True)
    d["value"] = d["value"].map(lambda v: "" if pd.isna(v) or v == "" else f"{float(v):g}")
    blocks = d.groupby("dataset").apply(lambda g: g[["seed", "fold"]].drop_duplicates().shape[0])
    assert len(blocks) == 17 and (blocks == 25).all(), blocks
    return d


def ds_means(d, param, value, col):
    s = d[(d.param == param) & (d.value == value)]
    return s.groupby(["dataset", "method"])[col].mean().unstack()


def main():
    d = load()
    base = {c: ds_means(d, "default", "", c) for c in ("gmean", "worst_recall", "reduct_size")}
    num("sensTunedGfour", base["gmean"]["P4"].mean()); num("sensTunedGtwo", base["gmean"]["P2"].mean())
    # delta sweep
    curve = {}
    for i, dv in enumerate(DELTAS, 1):
        v = f"{dv:g}"
        G, W, Z = (ds_means(d, "delta", v, c) for c in ("gmean", "worst_recall", "reduct_size"))
        curve[dv] = (G, W, Z)
        x = G["P4"] - G["P2"]
        num(f"sensDelta{i}diff", x.mean(), "{:+.3f}"); num(f"sensDelta{i}wtl", wtl(x))
        num(f"sensDelta{i}p", wilcoxon(G["P4"], G["P2"], zero_method="zsplit").pvalue, "{:.3f}")
        num(f"sensDelta{i}Gfour", G["P4"].mean()); num(f"sensDelta{i}Gtwo", G["P2"].mean())
    diffs = [curve[v][0]["P4"].mean() - curve[v][0]["P2"].mean() for v in DELTAS]
    num("sensDeltaPosCount", int(sum(x > 0 for x in diffs)), "{}")
    num("sensDeltaMinDiff", min(diffs), "{:+.3f}"); num("sensDeltaMaxDiff", max(diffs), "{:+.3f}")
    best4 = max(DELTAS, key=lambda v: curve[v][0]["P4"].mean())
    num("sensBestFixedGfour", curve[best4][0]["P4"].mean()); num("sensBestFixedDeltaFour", best4, "{:.2f}")
    num("sensWorstFixedGfour", min(curve[v][0]["P4"].mean() for v in DELTAS))

    # one-at-a-time constants
    rows, maxchg = [], {}
    grid = [("eps", ["0", "0.01"]), ("tau", ["0", "0.1"]), ("m0", ["1", "10"]), ("k0", ["1", "3", "10"])]
    sym = {"eps": r"\varepsilon", "tau": r"\tau", "m0": "m_0", "k0": "k_0"}
    dflt = {"eps": "0.001", "tau": "0.05", "m0": "5", "k0": "5"}
    for param, vals in grid:
        allv = sorted(vals + [dflt[param]], key=float)
        for v in allv:
            if v == dflt[param]:
                G, W, Z = base["gmean"], base["worst_recall"], base["reduct_size"]
            else:
                G, W, Z = (ds_means(d, param, v, c) for c in ("gmean", "worst_recall", "reduct_size"))
                for p in ("P4", "P2"):
                    ch = (G[p] - base["gmean"][p]).abs().max()
                    maxchg[(param, p)] = max(maxchg.get((param, p), 0.0), ch)
            x = G["P4"] - G["P2"]
            vv = f"{float(v):g}"
            mark = r"$^{\ast}$" if v == dflt[param] else ""
            rows.append(f"${sym[param]}={vv}${mark} & {G['P4'].mean():.3f} & {W['P4'].mean():.3f} & {Z['P4'].mean():.2f} & "
                        f"{G['P2'].mean():.3f} & {x.mean():+.3f} & {wtl(x)} \\\\")
        rows.append(r"\midrule")
        for p, k in (("P4", "four"), ("P2", "two")):
            num(f"sensMaxChg{param}{k}", maxchg[(param, p)])
    rows = rows[:-1]
    num("sensMaxChgAllfour", max(v for (pa, p), v in maxchg.items() if p == "P4"))
    num("sensMaxChgAlltwo", max(v for (pa, p), v in maxchg.items() if p == "P2"))
    (MS / "tables" / "sensitivity.tex").write_text(rf"""\begin{{table}}[htbp]
\centering\footnotesize
\caption{{Sensitivity to the fixed constants on the 17 real-world datasets, one constant at a time with
$\delta$ at the value selected in each fold. $^\ast$Default. $\Delta$, W/T/L: GranW-B minus GranW in G-mean.}}
\label{{tab:sensitivity}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lcccccc}}
\toprule
& \multicolumn{{3}}{{c}}{{GranW-B}} & GranW & & \\
\cmidrule(lr){{2-4}}\cmidrule(lr){{5-5}}
Setting & G-mean & Worst & $|B^\ast|$ & G-mean & $\Delta$ & W/T/L\\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular*}}
\end{{table}}
""")

    # figure: delta sweep
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8))
    for ax, k, title in ((axs[0], 0, "G-mean"), (axs[1], 1, "Worst-class recall")):
        col = "gmean" if k == 0 else "worst_recall"
        for p, lab, mk, c in (("P4", "GranW-B", "o", "C0"), ("P2", "GranW", "s", "C1")):
            ax.plot(DELTAS, [curve[v][k][p].mean() for v in DELTAS], marker=mk, color=c, label=f"{lab}, fixed $\\delta$")
            ax.axhline(base[col][p].mean(), color=c, ls="--", lw=0.9, label=f"{lab}, tuned $\\delta$")
        ax.set_xlabel(r"Threshold $\delta$"); ax.set_title(title, fontsize=9)
        ax.tick_params(direction="in", top=True, right=True)
    axs[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(MS / "figures" / "fig_sens_delta.pdf")

    lines = ["% generated from the fold-level results of the sensitivity study -- do not edit"]
    lines += [f"\\newcommand{{\\n{k}}}{{{v}}}" for k, v in sorted(NUM.items())]
    (MS / "numbers_sens.tex").write_text("\n".join(lines) + "\n")
    print(len(NUM), "numbers")
    for k, v in sorted(NUM.items()):
        print(k, v)


if __name__ == "__main__":
    main()
