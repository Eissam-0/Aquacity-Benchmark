# -*- coding: utf-8 -*-
"""Draw the schematic figures of the paper and the graphical abstract.

    fig01_pipeline         the whole framework (Figure 1)
    fig02_terrain          the generated city, from data/dem.npy and data/zone.npy (Figure 2)
    fig10_wca2d            one routing sub-step (not used in the paper)
    fig11_architecture     the three networks (Figure 4)
    graphical_abstract     the main finding, at the journal's print size

No titles on the figures: the journal puts them in the captions.
Colours: blue, orange and aqua for the boxes, dark greys for the text.
Settings: FIG_DIR (output folder), FIG_DPI (default 600), FIG_PDF=1 for PDF copies.
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
# boxes, arrows, legend patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Patch
from matplotlib.colors import ListedColormap, LightSource  # land use colours and hillshade

TOOLS = os.path.dirname(os.path.abspath(__file__))             # this folder (plotting/)
ART = os.path.dirname(TOOLS)                                   # repository root
RUN = os.path.join(ART, "run")                                 # run/ folder with the data
FIG = os.environ.get("FIG_DIR", os.path.join(ART, "figures"))  # output folder
DPI = int(os.environ.get("FIG_DPI", 600))                      # dots per inch
VECTOR = os.environ.get("FIG_PDF", "0") == "1"                 # PDF copies only if FIG_PDF=1
os.makedirs(FIG, exist_ok=True)                                # create it if needed
# title line of the graphical abstract
GA_TITLE = "One environment can invert the model ranking that ten agree on"
GA_NAME = "graphical_abstract"                   # its file name
ONLY_GA = os.environ.get("ONLY_GA", "0") == "1"  # ONLY_GA=1 draws the graphical abstract alone

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # main colours
BLUE_T, ORANGE_T, AQUA_T = "#e6f0fc", "#fdebe3", "#e2f5ee"      # light tints for box fills
# text, muted text, grid and axis greys
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
# font and colours for every figure
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.04})


def save(fig, name):  # save PNG, and PDF if asked
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=DPI)
    if VECTOR:
        fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)
    print("wrote", name)


# rounded box with centred text
def box(ax, x, y, w, h, text, edge, fill, fs=8.5, weight="normal", dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                linewidth=1.3, edgecolor=edge, facecolor=fill,
                                linestyle=(0, (3, 2)) if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight=weight, linespacing=1.3)


def arrow(ax, p, q, color=INK2, lw=1.1, dashed=False):  # arrow from p to q
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, linewidth=lw,
                                 color=color, linestyle=(0, (3, 2)) if dashed else "-",
                                 shrinkA=0, shrinkB=0))


# ================================================================ Figure 1: pipeline
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 2.0))                # 7.2 x 2.0 inches
    ax.set_xlim(0, 7.2); ax.set_ylim(0, 2.0); ax.axis("off")  # drawing area in inches, no axes
    stages = [                                                # six boxes: text, edge colour, fill
        ("One seed\nday of\nweather", BLUE, BLUE_T),
        ("City and\n41-year\nhourly climate", BLUE, BLUE_T),
        ("Solver:\nlabelled\nflood record", BLUE, BLUE_T),
        ("3 networks\nand 7\nbaselines", ORANGE, ORANGE_T),
        ("Fitted fusion:\nforecast and\nuncertainty", ORANGE, ORANGE_T),
        ("Dashboard\n(not\nevaluated)", MUTED, "#f4f3f0"),
    ]
    w, h, gap, y = 1.0, 0.95, 0.2, 0.78                      # box size, gap, height of the row
    xs = [0.04 + i * (w + gap) for i in range(len(stages))]  # left edge of each box
    for i, ((t, e, f), x) in enumerate(zip(stages, xs)):
        box(ax, x, y, w, h, t, e, f, fs=6.9, dashed=(i == 5))  # the last box is dashed (not evaluated)
        if i:
            # arrow from the previous box
            arrow(ax, (xs[i - 1] + w + 0.02, y + h / 2), (x - 0.02, y + h / 2), dashed=(i == 5))
    # spans: what is generated, what is learned
    for a_, b_, lab in ((0, 2, "generated"), (3, 4, "learned")):
        xa, xb = xs[a_] + 0.05, xs[b_] + w - 0.05
        ax.plot([xa, xb], [1.83, 1.83], color=MUTED, lw=0.7)
        ax.text((xa + xb) / 2, 1.88, lab, ha="center", va="bottom", fontsize=6.8, color=MUTED)
    # the replication bracket under the chain
    x0, x1 = xs[0] + 0.1, xs[4] + w - 0.1  # ends of the bracket
    ax.plot([x0, x0, x1, x1], [0.62, 0.52, 0.52, 0.62], color=INK2, lw=0.9)
    ax.text((x0 + x1) / 2, 0.30, "the whole chain is repeated for ten independently seeded cities "
            "(realisations 0 to 9)", ha="center", va="center", fontsize=6.9, color=INK2)
    ax.set_ylim(0.1, 2.12)  # room for the labels
    save(fig, "fig01_pipeline")


# ================================================================ Figure 2: the generated city
def fig_terrain():
    dem = np.load(os.path.join(RUN, "data", "dem.npy"))    # elevation of realisation 0
    zone = np.load(os.path.join(RUN, "data", "zone.npy"))  # land use of realisation 0
    n = dem.shape[0]                                       # 256
    ext = [0, n * 0.1, 0, n * 0.1]                      # kilometres (100 m cells)
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.42))  # three panels
    im = ax[0].imshow(dem, origin="lower", cmap="cividis", extent=ext)  # (a) elevation
    cb = fig.colorbar(im, ax=ax[0], fraction=0.046, pad=0.03)
    cb.ax.set_title("m", fontsize=7, color=INK2, pad=3); cb.ax.tick_params(labelsize=7)
    ax[0].set_title("(a) Elevation", fontsize=8.5, color=INK, loc="left")
    hs = LightSource(315, 45).hillshade(dem, vert_exag=3)  # (b) hillshade, light from the north west
    ax[1].imshow(hs, origin="lower", cmap="gray", extent=ext)
    ax[1].set_title("(b) Hillshade", fontsize=8.5, color=INK, loc="left")
    # land use: conventional colours, distinct in lightness; identity also carried by the legend
    # zone names in id order
    names = ["sea", "beach", "residential", "commercial", "industrial", "park", "road"]
    cols = ["#6fa8dc", "#f1dca7", "#e9e6df", "#e06666", "#8a8a8a", "#6aa84f", "#2b2b2b"]  # and their colours
    ax[2].imshow(zone, origin="lower", cmap=ListedColormap(cols), vmin=-0.5, vmax=6.5,
                 extent=ext, interpolation="nearest")
    ax[2].set_title("(c) Land use", fontsize=8.5, color=INK, loc="left")
    ax[2].legend(handles=[Patch(facecolor=c, edgecolor=AXIS, label=l) for l, c in zip(names, cols)],
                 loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=6.5, frameon=False,
                 handlelength=1.2, columnspacing=0.8)
    for a in ax:
        a.set_xlabel("x (km)", fontsize=7.5); a.tick_params(labelsize=7)
    ax[0].set_ylabel("y (km), sea at the bottom edge", fontsize=7.5)
    save(fig, "fig02_terrain")
    return float(dem.min()), float(dem.max()), n  # returned for the log: elevation range and grid size


# ================================================================ routing stencil (not in the paper)
def fig_stencil():
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    ax.set_xlim(0, 7.0); ax.set_ylim(-0.05, 3.3); ax.axis("off"); ax.set_aspect("equal")
    s, g = 0.78, 0.36                                           # cell size, gap between cells
    cx, cy = 1.62, 1.62  # centre cell
    # illustrative water-surface elevations eta = h + z_b (m)
    eta = {"C": 10.40, "N": 10.55, "E": 10.30, "S": 10.10, "W": 10.35}
    pos = {"C": (cx, cy), "N": (cx, cy + s + g), "S": (cx, cy - s - g),  # cell positions
           "E": (cx + s + g, cy), "W": (cx - s - g, cy)}
    d = {k: eta["C"] - eta[k] for k in "NESW"}             # drop toward each neighbour
    pos_d = {k: v for k, v in d.items() if v > 0}          # only the lower neighbours
    Sig = sum(pos_d.values()); dmax = max(pos_d.values())  # sum of drops and the largest one
    for k, (x, y) in pos.items():                          # draw the five cells
        centre = k == "C"
        ax.add_patch(Rectangle((x - s / 2, y - s / 2), s, s, linewidth=1.3,
                               edgecolor=ORANGE if centre else BLUE,
                               facecolor=ORANGE_T if centre else ("#f4f3f0" if k == "N" else BLUE_T)))
        ax.text(x, y + 0.14, "centre" if centre else k, ha="center", va="center", fontsize=6.8, color=INK2)
        ax.text(x, y - 0.12, r"$\eta$ = %.2f" % eta[k], ha="center", va="center", fontsize=6.8, color=INK)
    for k, dv in pos_d.items():  # one arrow per lower neighbour
        x0, y0 = pos["C"]; x1, y1 = pos[k]
        ux, uy = np.sign(x1 - x0), np.sign(y1 - y0)
        share = dv / Sig  # its share of the water
        arrow(ax, (x0 + ux * (s / 2 + 0.02), y0 + uy * (s / 2 + 0.02)),
              (x1 - ux * (s / 2 + 0.02), y1 - uy * (s / 2 + 0.02)), color=BLUE, lw=0.8 + 3 * share)
        # share label beside the arrow, in the gap between cells
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        ax.text(mx + (0.0 if ux else 0.18), my + (0.17 if ux else 0.0), "%d%%" % round(100 * share),
                fontsize=6.6, color=INK2, ha="left" if not ux else "center", va="center")
    ax.text(pos["N"][0] + s / 2 + 0.08, pos["N"][1], "higher: no flow", fontsize=6.6, color=MUTED, va="center")
    ax.text(3.55, 0.2, r"$\eta$ in metres; percentages are each neighbour's share of $M$", fontsize=6.4,
            color=MUTED, va="top")
    # the relations the kernel evaluates, in the paper's notation
    tx = 3.55
    lines = [
        (r"head deficit toward each neighbour $\nu$:", None),
        (r"$d^{(\nu)} = \eta_C - (h_\nu + z_{b,\nu})$, kept only where positive", None),
        (r"$\Sigma = \sum_\nu \max(d^{(\nu)},0) = %.2f$ m,   $d^{\max} = %.2f$ m" % (Sig, dmax), None),
        (r"depth displaced, capped twice:", None),
        (r"$M = \min(I^{\max}\,\Sigma/d^{\max},\ \Omega\,\Sigma,\ h_C)$,   $\Omega \leq 0.25$", None),
        (r"each lower neighbour receives $M\,d^{(\nu)}/\Sigma$;", None),
        (r"the centre loses exactly $M$, so mass is conserved", None),
    ]
    y = 2.95  # first text line
    for txt, _ in lines:
        head = txt.endswith(":")  # lines ending with ':' are headings
        ax.text(tx, y, txt, fontsize=7.0, color=INK2 if head else INK, va="top")
        y -= 0.33 if head else 0.42
    save(fig, "fig10_wca2d")
    return {k: round(v, 2) for k, v in pos_d.items()}, round(Sig, 2)  # returned for the log


# ================================================================ Figure 4: architecture
def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.2, 3.0))  # 7.2 x 3.0 inches
    ax.set_xlim(0, 7.2); ax.set_ylim(0, 3.0); ax.axis("off")
    box(ax, 0.05, 1.12, 1.1, 0.78, "Generated\ncorpus\n(per city)", BLUE, BLUE_T, fs=7.8)  # input box
    nets = [  # text and height of the three network boxes
        ("Spatial network\nresidual U-Net, 6 input channels\ndepth field at 1, 6 and 24 h\nHuber loss + continuity residual", 2.08),
        ("Temporal network\nencoder transformer\n30 hours x 9 inputs, 24 lead times\nMonte Carlo dropout", 1.12),
        ("Vision network\nResNet-18 encoder, U-Net decoder\nflooded extent from imagery\nDice + cross-entropy", 0.16),
    ]
    for txt, y in nets:
        box(ax, 1.55, y, 2.35, 0.78, txt, ORANGE, ORANGE_T, fs=6.4)  # network box
        arrow(ax, (1.17, 1.51), (1.53, y + 0.39))  # arrow from the input
        arrow(ax, (3.92, y + 0.39), (4.33, 1.51))  # arrow to the fusion
    # fusion box
    box(ax, 4.35, 1.12, 1.25, 0.78, "Fitted fusion\nridge regression\nper lead time", ORANGE, ORANGE_T, fs=7.4)
    box(ax, 6.0, 1.3, 1.15, 0.42, "24 h peak-depth\nforecast", BLUE, BLUE_T, fs=7.2)  # output box
    arrow(ax, (5.62, 1.51), (5.98, 1.51))
    # dashed box for the parts that are not evaluated
    box(ax, 4.35, 0.12, 2.8, 0.6, "risk tiers, evacuation routing and dashboard\n(documented, not evaluated)",
        MUTED, "#f4f3f0", fs=6.9, dashed=True)
    arrow(ax, (4.97, 1.1), (4.97, 0.74), dashed=True)
    save(fig, "fig11_architecture")


# ================================================================ graphical abstract
def graphical_abstract():
    """Ten realisations: one city inverts the consensus, and agreement grows with more cities."""
    import replication_stats as R10       # all numbers come from replication_stats.py
    FS, FT = 6.0, 6.6                     # font sizes: labels and panel titles
    fig = plt.figure(figsize=(5.2, 2.2))  # 5.2 x 2.2 inches
    # three panels
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.35, 1.1], wspace=0.5, left=0.015, right=0.985,
                          top=0.78, bottom=0.29)
    # (1) ten generated cities
    a0 = fig.add_subplot(gs[0]); a0.axis("off")
    for i, r in enumerate(R10.REALS):  # small hillshade of each city
        dem = np.load(os.path.join(RUN, "data" if r == 0 else "data_r%d" % r, "dem.npy"))
        hs = LightSource(315, 45).hillshade(dem, vert_exag=3)
        sub = a0.inset_axes([(i % 5) * 0.2, 0.52 - (i // 5) * 0.42, 0.18, 0.36])  # 2 rows of 5
        sub.imshow(hs, cmap="gray", origin="lower"); sub.set_xticks([]); sub.set_yticks([])
        for sp in sub.spines.values():  # orange frame for realisation 0
            sp.set_edgecolor(ORANGE if r == 0 else AXIS); sp.set_linewidth(1.2 if r == 0 else 0.6)
    ev = [R10.CORPUS[r]["events"] for r in R10.REALS]  # event count of each realisation
    a0.text(0.5, 0.02, "%d to %d flood events each" % (min(ev), max(ev)), fontsize=FS, color=INK2,
            ha="center", va="top", transform=a0.transAxes)
    a0.set_title("One generator,\nten seeds", fontsize=FT, color=INK, loc="left", pad=2)
    # (2) the family means across realisations; realisation 0 is the single-basin study
    a1 = fig.add_subplot(gs[1])
    x = np.arange(R10.N)
    a1.axvspan(-0.45, 0.45, color=ORANGE_T, lw=0)  # shade realisation 0
    a1.plot(x, [R10.FAM_TREES[r] for r in R10.REALS], "-o", color=ORANGE, lw=1.0, ms=2.4)  # tree family
    a1.plot(x, [R10.FAM_NETS[r] for r in R10.REALS], "-o", color=BLUE, lw=1.0, ms=2.4)  # network family
    a1.axhline(0, color=INK2, lw=0.6)
    a1.set_xticks(x); a1.set_xticklabels([str(r) for r in R10.REALS], fontsize=FS)
    a1.set_xlabel("realisation", fontsize=FS, labelpad=1.5)
    a1.set_ylabel("mean skill vs persistence", fontsize=FS); a1.tick_params(labelsize=FS, length=2)
    a1.text(0.55, 0.47, "trees lead only here", fontsize=FS, color=ORANGE, fontweight="bold", va="center")
    a1.text(6.0, 0.33, "neural", color=BLUE, fontsize=FS, fontweight="bold", ha="center")
    a1.text(9.3, R10.FAM_TREES[9] - 0.09, "trees", color=ORANGE, fontsize=FS, fontweight="bold", ha="right")
    a1.set_xlim(-0.6, 9.6); a1.set_ylim(-0.58, 0.52)
    for sp in ("top", "right"):
        a1.spines[sp].set_visible(False)
    a1.grid(axis="y", color=GRID, lw=0.4)
    a1.set_title("Trees win on city 0 and trail\nthe networks on the other nine", fontsize=FT, color=INK, loc="left", pad=2)
    # (3) agreement against the number of realisations
    a2 = fig.add_subplot(gs[2])
    ks = sorted(R10.AGREE)
    # median rank correlation
    a2.plot(ks, [R10.AGREE[k]["median"] for k in ks], "-o", color=BLUE, lw=1.1, ms=2.8)
    # share with the same winner
    a2.plot(ks, [R10.AGREE[k]["same_winner"] for k in ks], "-s", color=ORANGE, lw=1.1, ms=2.6)
    a2.set_xticks(ks); a2.set_ylim(0, 1.02); a2.tick_params(labelsize=FS, length=2)
    a2.set_xlabel("realisations per comparison", fontsize=FS, labelpad=1.5)
    a2.set_ylabel("agreement", fontsize=FS)
    a2.text(2.15, 0.60, "rank correlation", color=BLUE, fontsize=FS, fontweight="bold", va="top")
    a2.text(1.35, R10.AGREE[1]["same_winner"] - 0.06, "same winner", color=ORANGE, fontsize=FS, fontweight="bold", va="top")
    for sp in ("top", "right"):
        a2.spines[sp].set_visible(False)
    a2.grid(axis="y", color=GRID, lw=0.4)
    a2.set_title("Rankings agree only when\naveraged over several cities", fontsize=FT, color=INK, loc="left", pad=2)
    fig.text(0.015, 0.975, GA_TITLE, fontsize=7.6, color=INK, fontweight="bold", va="top")  # title line
    fig.text(0.015, 0.03, "Rank models over several environmental realisations: one basin is one draw.",
             fontsize=FS, color=INK2)
    # PNG, TIFF (LZW compressed) and PDF
    fig.savefig(os.path.join(FIG, GA_NAME + ".png"), dpi=DPI)
    fig.savefig(os.path.join(FIG, GA_NAME + ".tif"), dpi=DPI, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(os.path.join(FIG, GA_NAME + ".pdf"))
    plt.close(fig)
    print("wrote", GA_NAME)


if __name__ == "__main__":
    if not ONLY_GA:  # skip these when ONLY_GA=1
        fig_pipeline()
        print("terrain range and grid:", fig_terrain())
        print("stencil deficits and sum:", fig_stencil())
        fig_architecture()
    graphical_abstract()
