"""Compute-vs-quality bubble plots (FLOP figures), grayscale-friendly.

Standalone port of the plotting cells in playgrounds/test_flop_counter.ipynb
(cells 47/50 -> flop_count, cells 53/54 -> flop_count_chime). Each model family
gets its own hatch pattern inside the bubble so the families stay distinguishable
when printed in grayscale. Marker area scales linearly with wall time.

    python plot_flop_figures.py [--outdir .] [--suffix ""] [--figures flop_count]
                                [--formats png] [--exclude UNIVERSE++]
"""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple

plt.rcParams["hatch.linewidth"] = 1.0

FONT = 20

# --- Colors ---
C_DSB = "#4C72B0"
C_BUDDY = "#DD8452"
C_GFB = "#55A868"
C_A2ASB = "#C44E52"
C_SGMSE = "#8172B3"
C_UNIVERSE = "#E377C2"
C_SEPFORMER = "#D62728"

# --- Hatches (same family -> same hatch in both figures) ---
H_DSB = None  # ours: solid fill + inner dot
H_BUDDY = "///"
H_GFB = "\\\\\\"
H_A2ASB = "xxx"
H_SGMSE = "---"
H_UNIVERSE = "ooo"
H_SEPFORMER = "+++"

# --- Styling ---
STYLE = {"edgecolors": "black", "linewidths": 1.5, "zorder": 2, "alpha": 0.9}
STYLE_PAIRED = {"edgecolors": "black", "linewidths": 1.5, "linestyles": "--", "zorder": 2, "alpha": 0.4}
LINE = {"linewidth": 2, "zorder": 1, "c": "k", "alpha": 0.9}
LINE_PAIRED = {"linewidth": 2, "zorder": 1, "c": "k", "linestyle": "--", "alpha": 0.4}


def size_from_time(ms):
    """Marker area (pt^2) scales linearly with wall time."""
    return ms


# ---------------------------------------------------------------------------
# Data, dataset 1 (notebook cell 47). Coordinates are [FAD, SI-SDRi], sizes in GFLOP,
# times in ms.
# ---------------------------------------------------------------------------
dsb = [[0.32208, 2.09332], [0.31766, 2.07953], [0.31202, 2.07074], [0.31007, 2.06529], [0.3055, 2.06041]]
buddy = [[0.86144, -8.74615], [0.30779, -0.035964], [0.23368, 0.70489], [0.2279, 1.15005]]
gfb = [[0.54138, -0.89591], [0.39837, 0.16218], [0.36275, -0.02698], [0.35681, -0.27561], [0.35594, -0.48099]]
wpe = [0.44841, 1.24228]
a2asb = [[0.2717, 7.14532], [0.26624, 7.039], [0.26103, 6.9927], [0.25357, 6.96735], [0.25021, 6.94675]]
sgmse = [[0.24893, 2.27099], [0.16987, 2.266756], [0.16361, 2.1847], [0.16087, 2.09096], [0.15921, 2.01117]]
universe = [0.26688, 2.35409]

dsb10_size = 2393.74
dsb_size = [dsb10_size, dsb10_size * 2, dsb10_size * 3, dsb10_size * 4, 11968.70]
buddy10_size = 19212.73
buddy_size = [buddy10_size, buddy10_size * 5, buddy10_size * 7.5, 192127.31]
gfb_size = [2426.54, 5122.69, 7818.85, 10515.00, 13211.16]
a2asb_size = dsb_size
sgmse_size = [13333.80, 13333.80 * 2, 13333.80 * 3, 13333.80 * 4, 66669.01]
universe_size = 146.19

dsb_time = [214.18575, 392.86526, 581.3678, 772.5415, 1042.28723]
buddy_time = [2481.45239, 2481.45239 * 5, 15401.09375, 22135.40234]
gfb_time = [314.67224, 608.00391, 923.561, 1246.94312, 1713.99402]
a2asb_time = [214.9979, 386.56503, 574.6427, 764.98145, 1031.55676]
sgmse_time = [1253.27856, 2385.75024, 3579.00537, 4773.10547, 6276.24561]
universe_time = 124.95

# ---------------------------------------------------------------------------
# Data, dataset 2 / CHiME (notebook cell 53). Coordinates are [FAD, DNSMOS].
# ---------------------------------------------------------------------------
dsb10_ds2 = [0.48, 2.25]
dsb50_ds2 = [0.46, 2.27]
buddy100_ds2 = [0.45, 2.16]
sepformer_ds2 = [0.90, 1.19]
sepformer_size = 472.15486848
sepformer_time_ds2 = 55.21
sgmse10_ds2 = [0.64, 1.76]
universe_ds2 = [0.66, 1.87]
universe_size_ds2 = 146.61
universe_time_ds2 = 124.95


def fam(name, color, hatch, style, line, coords, sizes, times, ours=False):
    return {
        "name": name, "color": color, "hatch": hatch, "style": style, "line": line,
        "ours": ours, "points": list(zip(coords, sizes, times)),
    }


def draw_families(ax1, ax2, families, always_line=True):
    """ax1: metric index 1 (SI-SDRi / DNSMOS); ax2: metric index 0 (FAD)."""
    for f in families:
        pts = f["points"]
        xs = [p[1] / 1000.0 for p in pts]
        if always_line or len(pts) > 1:
            ax1.plot(xs, [p[0][1] for p in pts], **f["line"])
            ax2.plot(xs, [p[0][0] for p in pts], **f["line"])
        zorder = f["style"].get("zorder", 2)
        for i, (coord, flops, t) in enumerate(pts):
            lbl = f["name"] if i == len(pts) - 1 else None
            s = size_from_time(t)
            x = flops / 1000.0
            for ax, y in ((ax1, coord[1]), (ax2, coord[0])):
                ax.scatter(x, y, s=s, color=f["color"], hatch=f["hatch"], label=lbl, **f["style"])
                if f["ours"]:
                    ax.scatter(x, y, s=s * 0.15, color="k", alpha=0.6, zorder=zorder)


def xlim_for(families, upper=500):
    """Lower x-limit snaps to the decade below the smallest compute value (TFLOP)."""
    xmin = min(p[1] / 1000.0 for f in families for p in f["points"])
    return 10 ** math.floor(math.log10(xmin)), upper


def style_axes(ax1, ax2, ylabel1, ylim1, ylim2, xlim=(0.1, 500)):
    for ax, yl, lim in ((ax1, ylabel1, ylim1), (ax2, r"FAD $(\downarrow)$", ylim2)):
        ax.set_ylabel(yl, fontsize=FONT)
        ax.set_xlabel("Compute (TFLOP)", fontsize=FONT)
        ax.set_xscale("log")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.tick_params(axis="both", which="major", labelsize=FONT)
        ax.set_xlim(*xlim)
        ax.set_ylim(*lim)


def legend(fig, ax, marker_size=400, **kw):
    handles, labels = ax.get_legend_handles_labels()
    if "SE-MSB" in labels:
        idx = labels.index("SE-MSB")
        main = plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=C_DSB,
                          markeredgecolor="black", markeredgewidth=1.5, markersize=15,
                          linestyle="None", alpha=0.9)
        dot = plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="k",
                         markeredgecolor="none", markersize=6, linestyle="None", alpha=0.6)
        handles[idx] = (main, dot)
        labels[idx] = "SE-MSB (Ours)"
    leg = fig.legend(handles, labels, loc="lower center",
                     handler_map={tuple: HandlerTuple(ndivide=1)}, **kw)
    for h in leg.legend_handles:
        if not isinstance(h, tuple) and hasattr(h, "set_sizes"):
            h.set_sizes([marker_size])
    return leg


def figure_dataset1(exclude=()):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 5.4))
    families = [
        fam("SE-MSB", C_DSB, H_DSB, STYLE, LINE, dsb, dsb_size, dsb_time, ours=True),
        fam("BUDDy", C_BUDDY, H_BUDDY, STYLE, LINE, buddy, buddy_size, buddy_time),
        fam("GFB", C_GFB, H_GFB, STYLE, LINE, gfb, gfb_size, gfb_time),
        fam("Paired SE-MSB", C_A2ASB, H_A2ASB, STYLE_PAIRED, LINE_PAIRED, a2asb, a2asb_size, a2asb_time),
        fam("SGMSE", C_SGMSE, H_SGMSE, STYLE_PAIRED, LINE_PAIRED, sgmse, sgmse_size, sgmse_time),
        fam("UNIVERSE++", C_UNIVERSE, H_UNIVERSE, STYLE_PAIRED, LINE_PAIRED,
            [universe], [universe_size], [universe_time]),
    ]
    families = [f for f in families if f["name"] not in exclude]
    draw_families(ax1, ax2, families, always_line=True)

    identity = {"color": "gray", "linestyle": "-.", "linewidth": 2, "alpha": 1, "zorder": 1}
    ax1.axhline(y=0.00, label="Identity", **identity)
    ax2.axhline(y=0.53, **identity)
    wpe_style = {"color": "gray", "linestyle": ":", "linewidth": 2, "alpha": 1, "zorder": 1}
    ax1.axhline(y=wpe[1], label="WPE", **wpe_style)
    ax2.axhline(y=wpe[0], **wpe_style)

    style_axes(ax1, ax2, r"SISDRi $(\uparrow)$", (-12, 12), (0, 1), xlim_for(families))
    legend(fig, ax1, marker_size=200, bbox_to_anchor=(0.5, -0.16), ncol=8, fontsize=FONT)
    plt.tight_layout(rect=[0, 0, 1, 1])
    return fig


def figure_dataset2(exclude=()):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6.2))
    families = [
        fam("SE-MSB", C_DSB, H_DSB, STYLE, LINE, [dsb10_ds2, dsb50_ds2],
            [dsb_size[0], dsb_size[4]], [dsb_time[0], dsb_time[4]], ours=True),
        fam("BUDDy", C_BUDDY, H_BUDDY, STYLE, LINE, [buddy100_ds2], [buddy_size[3]], [buddy_time[3]]),
        fam("Sepformer", C_SEPFORMER, H_SEPFORMER, STYLE_PAIRED, LINE_PAIRED,
            [sepformer_ds2], [sepformer_size], [sepformer_time_ds2]),
        fam("SGMSE+", C_SGMSE, H_SGMSE, STYLE_PAIRED, LINE_PAIRED,
            [sgmse10_ds2], [sgmse_size[0]], [sgmse_time[0]]),
        fam("UNIVERSE++", C_UNIVERSE, H_UNIVERSE, STYLE_PAIRED, LINE_PAIRED,
            [universe_ds2], [universe_size_ds2], [universe_time_ds2]),
    ]
    families = [f for f in families if f["name"] not in exclude]
    draw_families(ax1, ax2, families, always_line=False)
    style_axes(ax1, ax2, r"DNSMOS $(\uparrow)$", (1.0, 5.0), (0, 1.2), xlim_for(families))
    legend(fig, ax1, bbox_to_anchor=(0.5, -0.05), ncol=5, fontsize=FONT)
    plt.tight_layout(rect=[0, 0.1, 1, 1])
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", default=".")
    p.add_argument("--suffix", default="_hatched")
    p.add_argument("--figures", nargs="+", default=["flop_count", "flop_count_chime"],
                   choices=["flop_count", "flop_count_chime"])
    p.add_argument("--formats", nargs="+", default=["png", "pdf"])
    p.add_argument("--exclude", nargs="*", default=[], help="family names to omit, e.g. UNIVERSE++")
    args = p.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    makers = {"flop_count": figure_dataset1, "flop_count_chime": figure_dataset2}
    for name in args.figures:
        fig = makers[name](exclude=set(args.exclude))
        for ext in args.formats:
            path = out / f"{name}{args.suffix}.{ext}"
            fig.savefig(path, bbox_inches="tight", dpi=300)
            print(path)
        plt.close(fig)


if __name__ == "__main__":
    main()
