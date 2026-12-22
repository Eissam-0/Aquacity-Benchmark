# -*- coding: utf-8 -*-
"""Figures 6 and 7 of the paper: the ten-realisation replication, from replication_stats.py.

    fig21_replication_10       Figure 6: skill by model across realisations, and skill against demand
    fig22_ranking_stability_10 Figure 7: ranks, rank correlations, transfer, agreement against k
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # colour map and its centring

sys.stdout.reconfigure(encoding="utf-8")  # utf-8 output on any console
import replication_stats as R             # all numbers come from here

FIG = os.environ.get("FIG_DIR", os.path.join(R.ART, "figures"))  # output folder (FIG_DIR, or figures/)
DPI = int(os.environ.get("FIG_DPI", 600))  # dots per inch
VECTOR = os.environ.get("FIG_PDF", "1") == "1"  # PDF copies too, unless FIG_PDF=0
BLUE, ORANGE, RED = "#2a78d6", "#eb6834", "#d03b3b"  # blue, orange, red
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"  # text and grid greys
# font and colours for every panel
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#c3c2b7",
                     "savefig.bbox": "tight"})
# short labels for long model names
SHORT = {R.FUS: "Fusion (ours)", R.ATT: "Attention (ours)", "Spatial PINN only": "Spatial network",
         "Fusion without vision (A3)": "Fusion without vision"}
REFERENCE = {"Persistence", "Climatology"}  # reference forecasts, drawn in grey


def colour(m):  # orange for trees, grey for references, blue for networks
    return ORANGE if m in R.TREES else (MUTED if m in REFERENCE else BLUE)


def tidy(a):  # remove the top and right frame
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.set_axisbelow(True)


def save(fig, name):  # save PNG, and PDF if asked
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=DPI)
    if VECTOR:
        fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)
    print("wrote", name)


# ================================================================ Figure 6
# two panels side by side
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw=dict(width_ratios=[1.25, 1.0], wspace=0.32))
a = ax[0]  # (a) skill of each model in each realisation
shown = [m for m in R.ORDER if m != "Climatology"]                 # climatology sits near -3 throughout
for i, m in enumerate(shown[::-1]):  # one row per model, best at the top
    vals = R.v(m)                    # its skill in the ten realisations
    # one dot per realisation
    a.plot(vals, [i] * len(vals), "o", color=colour(m), ms=3.6, alpha=.7, mec="white", mew=.4)
    a.plot(vals[0], i, "D", color=INK, ms=3.2, mfc="none", mew=.8)            # realisation 0
    a.plot(vals.mean(), i, "|", color=INK, ms=11, mew=1.6)  # mean as a vertical tick
a.axvline(0, color=INK2, lw=.7)                             # zero = persistence
a.set_yticks(range(len(shown))); a.set_yticklabels([SHORT.get(m, m) for m in shown[::-1]], fontsize=7)
a.set_xlabel("persistence skill score (0 = persistence)")
a.grid(axis="x", color=GRID, lw=.5); tidy(a)
a.set_title("(a) Skill in each of the %d realisations" % R.N, fontsize=8.5, color=INK, loc="left")
# legend entries
a.plot([], [], "o", color=ORANGE, ms=4, label="tree ensembles")
a.plot([], [], "o", color=BLUE, ms=4, label="neural models")
a.plot([], [], "D", color=INK, mfc="none", ms=4, label="realisation 0")
a.plot([], [], "|", color=INK, ms=9, label="mean")
a.legend(fontsize=6.2, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=4,
         handletextpad=0.3, columnspacing=0.9)

b = ax[1]                                     # (b) family skill against extrapolation demand
d = np.array([R.DEMAND[r] for r in R.REALS])  # demand per realisation (%)
# family means
tr = np.array([R.FAM_TREES[r] for r in R.REALS]); nn = np.array([R.FAM_NETS[r] for r in R.REALS])
jit = np.where(d == 0, np.linspace(-0.12, 0.12, len(d)), 0)            # spread the stacked zero-demand points
b.plot(d + jit, tr, "o", color=ORANGE, ms=4.5, label="tree ensembles")
b.plot(d + jit, nn, "o", color=BLUE, ms=4.5, label="neural models")
xs = np.linspace(0, d.max(), 2)  # two points for each fitted line
for y, col in ((tr, ORANGE), (nn, BLUE)):
    k, c0 = np.polyfit(d, y, 1)  # straight line fit
    b.plot(xs, c0 + k * xs, "-", color=col, lw=.9, alpha=.8)
for r in R.WITH_DEMAND:  # label the realisations with demand
    b.annotate("R%d" % r, (R.DEMAND[r], R.FAM_TREES[r]), textcoords="offset points", xytext=(5, -3), fontsize=6.5, color=INK2)
b.axhline(0, color=INK2, lw=.7, ls=":")
b.set_xlabel("held-out targets above training maximum (%)")
b.set_ylabel("mean persistence skill score of the family")
# note under the zero demand points
b.text(0.35, -0.40, ("%s realisations with no demand\nsit at zero, spread apart\nso that each point shows"
                     % {7: "Seven"}.get(len(R.NO_DEMAND), str(len(R.NO_DEMAND)))), fontsize=6.2, color=INK2, va="top")
b.grid(color=GRID, lw=.5); tidy(b); b.legend(fontsize=6.5, frameon=False, loc="upper right")
b.set_title("(b) Skill against extrapolation demand", fontsize=8.5, color=INK, loc="left")
save(fig, "fig21_replication_10")

# ================================================================ Figure 7
fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.3), gridspec_kw=dict(hspace=0.78, wspace=0.42))  # 2 x 2 panels
a = axs[0, 0]  # (a) ranks
order = R.ORDER[::-1]  # best at the top
for i, m in enumerate(order):
    ranks = [R.RANK[r][m] for r in R.REALS]  # rank in each realisation
    a.plot(ranks, [i] * len(ranks), "o", color=colour(m), ms=3.4, alpha=.7, mec="white", mew=.4)
    a.plot(np.mean(ranks), i, "|", color=INK, ms=11, mew=1.6)  # mean rank
a.set_yticks(range(len(order))); a.set_yticklabels([SHORT.get(m, m) for m in order], fontsize=6.6)
a.set_xlabel("rank within a realisation (1 = best)", labelpad=2)
a.set_xlim(0.4, len(order) + 0.6); a.grid(axis="x", color=GRID, lw=.5); tidy(a)
a.set_title("(a) Rank in each realisation", fontsize=8.5, color=INK, loc="left")
# legend entries
for lab, col in (("tree ensembles", ORANGE), ("neural models", BLUE), ("reference forecasts", MUTED)):
    a.plot([], [], "o", color=col, ms=3.6, label=lab)
a.plot([], [], "|", color=INK, ms=8, label="mean rank")
a.legend(fontsize=6.0, frameon=False, loc="upper center", bbox_to_anchor=(0.42, -0.2), ncol=4,
         handletextpad=0.3, columnspacing=0.8)

b = axs[0, 1]                    # (b) rank correlation matrix
M = np.full((R.N, R.N), np.nan)  # start empty
for i, ra in enumerate(R.REALS):
    M[i, i] = 1.0  # diagonal = 1
    for j, rb in enumerate(R.REALS):
        k = "%d-%d" % (min(ra, rb), max(ra, rb))  # pair key, smaller number first
        if ra != rb:
            M[i, j] = R.CORR[k]  # correlation from stage H
# red for negative, blue for positive
cmap = LinearSegmentedColormap.from_list("bl_rd", [RED, "#f0efec", BLUE])
im = b.imshow(M, cmap=cmap, norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1))  # centred on 0
b.set_xticks(range(R.N)); b.set_yticks(range(R.N))
b.set_xticklabels(["R%d" % r for r in R.REALS], fontsize=6); b.set_yticklabels(["R%d" % r for r in R.REALS], fontsize=6)
# write each value in its cell, white on dark cells
for i in range(R.N):
    for j in range(R.N):
        if i != j:
            b.text(j, i, "%.1f" % M[i, j], ha="center", va="center", fontsize=4.6,
                   color=INK if abs(M[i, j]) < 0.6 else "white")
cb = fig.colorbar(im, ax=b, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=6)
b.set_title("(b) Rank correlation between realisations", fontsize=8.5, color=INK, loc="left")

c = axs[1, 0]                                           # (c) transfer
TR = R.REP["transfer"]                                  # transfer results from stage H
models = sorted({m for vv in TR.values() for m in vv})  # every model with transfer results
for m in models:
    vals = [vv[m] for vv in TR.values() if m in vv]     # skill on the other realisations
    x, y = R.STAB[m]["mean_pss"], float(np.mean(vals))  # own skill and mean transferred skill
    c.plot(x, y, "o", color=colour(m), ms=5, mec="white", mew=.5)
    off = {"XGBoost": (-5, 4)}.get(m, (5, -2))  # label offset; XGBoost goes to the left so it stays readable
    c.annotate(SHORT.get(m, m), (x, y), textcoords="offset points", xytext=off, fontsize=6.2, color=INK2,
               ha="right" if off[0] < 0 else "left")
lim = [-0.2, 0.25]  # axis range
c.plot(lim, lim, "--", color=MUTED, lw=.8); c.set_xlim(*lim); c.set_ylim(*lim)  # 1:1 line
c.axhline(0, color=INK2, lw=.6); c.axvline(0, color=INK2, lw=.6)
c.set_xlabel("skill on its own realisation"); c.set_ylabel("skill transferred, mean")
c.grid(color=GRID, lw=.5); tidy(c)
c.set_title("(c) Transfer to the other realisations", fontsize=8.5, color=INK, loc="left")

e = axs[1, 1]         # (d) agreement against k
ks = sorted(R.AGREE)  # k = 1 to 5
# median and 5th percentile of the rank correlation
med = [R.AGREE[k]["median"] for k in ks]; p5 = [R.AGREE[k]["p5"] for k in ks]
same = [R.AGREE[k]["same_winner"] for k in ks]            # share of splits naming the same winner
e.fill_between(ks, p5, med, color=BLUE, alpha=.15, lw=0)  # band between the two
e.plot(ks, med, "o-", color=BLUE, ms=4, lw=1.4, label="median rank correlation")
e.plot(ks, p5, "o--", color=BLUE, ms=3, lw=.9, alpha=.8, label="5th percentile")
e.plot(ks, same, "s-", color=ORANGE, ms=3.6, lw=1.2, label="same winner named")
e.set_xticks(ks); e.set_ylim(0, 1.02)
e.set_xlabel("realisations averaged on each side")
e.set_ylabel("agreement between disjoint sets")
e.grid(color=GRID, lw=.5); tidy(e); e.legend(fontsize=6.3, frameon=False, loc="lower right")
e.set_title("(d) Agreement against number of realisations", fontsize=8.5, color=INK, loc="left")
save(fig, "fig22_ranking_stability_10")
