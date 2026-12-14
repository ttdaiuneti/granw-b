"""Figures of the paper, computed from the same locked fold-level results as e2b_tables.py.
Writes generated/figures/{fig_forest,fig_gain_ir,fig_bound}.pdf.  usage: python3 e2b_figs.py"""
import warnings
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import e2b_tables as T

warnings.filterwarnings("ignore")
matplotlib.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "cm",
                            "axes.unicode_minus": True, "font.size": 9, "pdf.fonttype": 42})
OUT = Path(__file__).resolve().parent.parent / "generated" / "figures"
OUT.mkdir(exist_ok=True)
TXT = {
    "en": dict(titles=("G-mean", "Worst-class recall"),
               forest_x="Difference GranW-B minus method (Hodges-Lehmann median, 95% CI); grey band: $\\pm0.02$",
               ir_x="Imbalance ratio IR (log scale)", ir_y="G-mean, GranW-B minus GranW",
               b_x=r"Bound $2(1-\gamma^w(B^\ast))$", b_y="Leave-one-out balanced error",
               b_txt="region excluded\nby Theorem", lenz="Lenz et al.", size=(6.6, 3.4)),
    "vi": dict(titles=("G-mean", "Độ nhạy lớp kém nhất"),
               forest_x="GranW-B trừ phương pháp (trung vị Hodges-Lehmann, KTC 95%); dải xám: $\\pm0.02$", size=(5.6, 3.7),
               ir_x="Tỉ lệ mất cân bằng IR (thang log)", ir_y="G-mean, GranW-B trừ GranW",
               b_x=r"Cận $2(1-\gamma^w(B^\ast))$", b_y="Lỗi cân bằng bỏ một",
               b_txt="miền bị loại\ntheo định lý", lenz="Lenz và cs."),
}
MARGIN = 0.02
PLAIN = {k: v.replace(r"\textbf{", "").replace("}", "").replace("$_{\\mathrm{bal", "$_{\\mathrm{bal}}") for k, v in T.LABEL.items()}
PLAIN["SVM_bal_T"] = r"SVM$_{\mathrm{bal}}$"


def box(ax):
    ax.tick_params(direction="in", top=True, right=True, which="both")
    for s in ax.spines.values():
        s.set_visible(True)


def forest(d, names, lang="en", out=OUT):
    t = TXT[lang]
    lab = dict(PLAIN, LENZ_opt=t["lenz"])
    fig, axs = plt.subplots(1, 2, figsize=t["size"], sharey=True)
    others = T.FAMILY[1:]
    for ax, metric, title in zip(axs, ("gmean", "worst_recall"), t["titles"]):
        S, _ = T.by_ds(d, T.FAMILY, metric, names)
        rows = []
        for c in others:
            hl, lo, hi = T.hodges_lehmann((S["P4"] - S[c]).values)
            rows.append((c, hl, lo, hi))
        if metric == "gmean":
            order = [r[0] for r in sorted(rows, key=lambda r: r[1])]
        rows = sorted(rows, key=lambda r: order.index(r[0]))
        y = np.arange(len(rows))
        ax.axvspan(-MARGIN, MARGIN, color="0.88", zorder=0)
        ax.axvline(0, color="0.3", lw=0.8)
        for yi, (c, hl, lo, hi) in zip(y, rows):
            col = "#1f4e9c" if c == "P2" else "black"
            ax.plot([lo, hi], [yi, yi], color=col, lw=1.2)
            ax.plot(hl, yi, "o", color=col, ms=4)
        ax.set_yticks(y)
        ax.set_yticklabels([lab[r[0]] for r in rows])
        ax.set_title(title, fontsize=9)
        box(ax)
    fig.supxlabel(t["forest_x"], fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "fig_forest.pdf")
    plt.close(fig)


def gain_ir(d, meta, names, lang="en", out=OUT):
    t = TXT[lang]
    S, _ = T.by_ds(d, ["P2", "P4"], "gmean", names)
    gain = S["P4"] - S["P2"]
    ir = meta.loc[gain.index, "IR"].astype(float)
    r = spearmanr(ir, gain)
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    ax.axhline(0, color="0.4", lw=0.8)
    ax.scatter(ir, gain, s=22, color="#1f4e9c", edgecolor="black", linewidth=0.4, zorder=3)
    off = {"Primary_Tumor": (-4, 4, "right"), "Horse_Colic": (4, -9, "left")}
    for n in gain.index:
        if ir[n] >= 3 or gain[n] < -0.005:
            dx, dy, ha = off.get(n, (4, 3, "left"))
            ax.annotate(T.pretty(n), (ir[n], gain[n]), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=7)
    ax.axvline(3, color="0.6", lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.margins(x=0.08, y=0.15)
    ax.set_xlabel(t["ir_x"])
    ax.set_ylabel(t["ir_y"])
    ax.text(0.97, 0.05, rf"Spearman $\rho={r.statistic:.2f}$", transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
    box(ax)
    fig.tight_layout()
    fig.savefig(out / "fig_gain_ir.pdf")
    plt.close(fig)


def bound(d, names, lang="en", out=OUT):
    t = TXT[lang]
    p4 = d[(d.method == "P4") & d.dataset.isin(names)]
    b = 2 * (1 - p4.gw_B.values)
    e = p4.ber_loo.values
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    lim = max(b.max(), e.max()) * 1.05
    ax.fill_between([0, lim], [0, lim], lim, color="0.92", zorder=0)
    ax.plot([0, lim], [0, lim], color="0.3", lw=0.8)
    ax.axvline(1, color="0.5", lw=0.8, ls="--")
    ax.scatter(b, e, s=6, color="#1f4e9c", alpha=0.6, linewidth=0)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel(t["b_x"])
    ax.set_ylabel(t["b_y"])
    ax.text(0.05 * lim, 0.92 * lim, t["b_txt"], fontsize=7, va="top")
    box(ax)
    fig.tight_layout()
    fig.savefig(out / "fig_bound.pdf")
    plt.close(fig)
    return (e <= b + 1e-12).mean(), len(e)


if __name__ == "__main__":
    D, FB, META = T.load()
    primary = sorted(META[META.group.isin(["A", "B"])].index)
    forest(D, primary)
    gain_ir(D, META, primary)
    frac, n = bound(D, primary)
    print("figures written to", OUT, "| folds under the bound:", frac, "of", n)
