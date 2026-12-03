"""Draws the eight result charts of the paper from the final pooled CSVs.

Style follows the Nature / Springer Nature figure guide (used for all Springer Nature journals):
Arial or Helvetica, 5-7 pt text, no background grid lines, no patterns, black text in legends
with coloured keys, panels labelled a, b, c; colour-blind-safe palette: heat-map blues for the Lab techniques,
ColorBrewer Dark2 for the others. Width 135 mm, the text width of the sn-jnl template, so the figures are placed at 1:1.

Encoding, the same in every chart:
    colour        = technique (lab, lab3, rgb, dct, pv_rgb)
    open bar / open marker / dashed line, in the parent's colour = reduced-visibility variant (dct_p, pv_rgb_p),
    always after the five main techniques, separated by a gap (bars) or a dashed rule
    dark / light tint of the colour (bars) or circle / triangle (points) = white-box / black-box row
    one panel per target model

Usage (from the analysis folder):
    .\\.venv\\Scripts\\python.exe notebooks\\make_charts.py
Reads (searched anywhere under outputs\\hq_server):
    pooled_n100_uncompressed_final.csv, pooled_n100_jpeg_kept_final.csv, cross_block_final.csv
Writes PDF (for Overleaf) and PNG to outputs\\hq_server\\charts\\ and then shows the charts.
"""
import os, sys
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import to_rgb
from scipy.stats import spearmanr

ROOT = sys.argv[1] if len(sys.argv) > 1 else "../results/final"
OUT = os.path.join(ROOT, "charts"); os.makedirs(OUT, exist_ok=True)

def find(name):
    for d, _, files in os.walk(ROOT):
        if name in files: return os.path.join(d, name)
    sys.exit(f"Not found under {ROOT}: {name}  (unzip final_pooled_csvs.zip into that folder)")

P = pd.read_csv(find("pooled_n100_uncompressed_final.csv"))
J = pd.read_csv(find("pooled_n100_jpeg_kept_final.csv"))
C = pd.read_csv(find("cross_block_final.csv"))

# ------------------------------------------------------------------ style
MM = 1 / 25.4; W2 = 135 * MM                        # text width of the sn-jnl template (figures placed at 1:1)
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 6.5, "axes.titlesize": 7, "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "axes.titleweight": "normal",
    "legend.frameon": False, "legend.handlelength": 1.2, "legend.handletextpad": 0.4, "legend.columnspacing": 1.0,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "lines.linewidth": 1.0,
    "axes.edgecolor": "black", "xtick.color": "black", "ytick.color": "black", "text.color": "black",
})
MAIN = ["lab", "lab3", "rgb", "dct", "pv_rgb"]; VAR = ["dct_p", "pv_rgb_p"]; ALL = MAIN + VAR
PARENT = {"dct_p": "dct", "pv_rgb_p": "pv_rgb"}
# Lab-space techniques in the heat-map blues; the others from ColorBrewer Dark2 (muted, colour-blind safe)
OKABE = {"lab": "#2166ac", "lab3": "#67a9e0", "rgb": "#1b9e77", "dct": "#e6ab02", "pv_rgb": "#d95f02"}
COL = {**OKABE, **{v: OKABE[p] for v, p in PARENT.items()}}
def tint(c, a=0.45): return tuple(1 - a * (1 - x) for x in to_rgb(c))   # lighter version of a colour
SW = ["simswap", "inswapper", "ghost"]; ED = ["stargan", "aggan", "fpgan"]
NAME = {"simswap": "SimSwap", "inswapper": "InSwapper", "ghost": "GHOST",
        "stargan": "StarGAN", "aggan": "AGGAN", "fpgan": "FPGAN"}
GREY = "#7f7f7f"

def row(m, t): return P[(P.model == m) & (P.tech == t)].iloc[0]
OFF = {t: k for k, t in enumerate(MAIN)}; OFF.update({"dct_p": 5.6, "pv_rgb_p": 6.6})   # bar slots, gap before the variants
def techbar(ax, x, y, w, t):
    if t in VAR: ax.bar(x, y, w * 0.86, facecolor="white", edgecolor=COL[t], lw=0.8)
    else: ax.bar(x, y, w * 0.86, color=COL[t], lw=0)
def letter(ax, s, x=-0.16, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")
def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf")); fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    print("saved", os.path.join(OUT, name + ".pdf"))
def tech_handles(techs, kind="patch"):
    if kind == "patch": return [Patch(facecolor="white" if t in VAR else COL[t], edgecolor=COL[t],
                                      lw=0.9 if t in VAR else 0, label=t) for t in techs]
    if kind == "line": return [Line2D([], [], color=COL[t], ls="--" if t in VAR else "-", lw=1.1,
                                      marker="o", ms=2.5, mfc="white" if t in VAR else COL[t], label=t) for t in techs]
    return [Line2D([], [], ls="", marker="o", ms=4, mec=COL[t], mew=0.9,
                   mfc="white" if t in VAR else COL[t], label=t) for t in techs]

# ------------------------------------------------------------------ Fig. technique
def fig_technique():
    fig, axs = plt.subplots(1, 2, figsize=(W2, 53 * MM), sharey=True)
    w = 0.105; gap = 0.7
    for ax, col, title, L in zip(axs, ["wh_minus_noise", "bl_minus_noise"],
                                 ["White-box row", "Black-box row"], "ab"):
        x0 = 0; ticks = []
        for gi, fam in enumerate([SW, ED]):
            start = x0
            for m in fam:
                best = max(row(m, t)[col] for t in MAIN)        # best of the five main techniques
                for t in ALL:
                    y = 100 * row(m, t)[col] / best; x = x0 + (OFF[t] - 3.3) * w
                    techbar(ax, x, y, w, t)
                    if y < 0: ax.text(x + w * 0.6, y - 2, f"{y:.0f}", fontsize=5, va="top", ha="center")
                ticks.append(x0); x0 += 1
            ax.text((start + x0 - 1) / 2, 108, ["Face swappers (Δℓ)", "Attribute editors (r$_f$)"][gi],
                    ha="center", va="bottom", fontsize=6, color=GREY)
            if gi == 0: x0 += gap
        ax.axhline(0, color="black", lw=0.6)
        ax.axvline(2.5 + gap / 2, color="#d0d0d0", lw=0.6, ls=(0, (2, 2)))
        ax.set_xticks(ticks, [NAME[m] for m in SW + ED], rotation=30, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="x", length=0)
        ax.spines["bottom"].set_visible(False)
        ax.set_title(title, pad=12); letter(ax, L, -0.1)
    axs[0].set_ylabel("Gain over noise\n(% of best technique)")
    axs[0].set_ylim(-100, 112); axs[0].set_yticks([-75, -50, -25, 0, 25, 50, 75, 100])
    fig.legend(handles=tech_handles(ALL), loc="lower center", ncol=7, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.1, right=0.995, top=0.85, bottom=0.25, wspace=0.08)
    save(fig, "fig_technique")

# ------------------------------------------------------------------ Fig. encoder
WBC, BBC = "#2171b5", "#9ecae1"        # white-box / black-box row, blues of the heat-map scale
def fig_encoder():
    fig, axs = plt.subplots(1, 3, figsize=(W2, 50 * MM), sharey=True)
    w = 0.36
    for ax, m, L in zip(axs, SW, "abc"):
        for t in ALL:
            r = row(m, t); k = OFF[t]
            ax.bar(k - w / 2, 1 - r.enc_wb, w * 0.92, color=WBC, lw=0)
            ax.bar(k + w / 2, 1 - r.enc_bb, w * 0.92, color=BBC, lw=0)
        ax.axvline(5.05, color="#d0d0d0", lw=0.6, ls=(0, (2, 2)))
        ax.set_xticks([OFF[t] for t in ALL], ALL, rotation=45, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="x", length=0)
        ax.set_title(NAME[m] + ("*" if m == "inswapper" else "")); letter(ax, L, -0.2 if L == "a" else -0.06)
    axs[0].set_ylabel("Displacement, 1 \u2212 $d_{\\mathrm{enc}}$"); axs[0].set_ylim(0, 1)
    h = [Patch(facecolor=WBC, label="White-box row"), Patch(facecolor=BBC, label="Black-box row")]
    fig.legend(handles=h, loc="lower left", ncol=2, bbox_to_anchor=(0.07, 0.0))
    fig.text(0.995, 0.03, "*On the 39\u201342 sources detected without the fallback", ha="right", fontsize=5.5, color=GREY)
    fig.subplots_adjust(left=0.08, right=0.995, top=0.88, bottom=0.3, wspace=0.08)
    save(fig, "fig_encoder")

# ------------------------------------------------------------------ Fig. encblock
SWC = {"simswap": ("#000000", "o"), "inswapper": ("#D55E00", "s"), "ghost": ("#999999", "^")}
def fig_encblock():
    fig, ax = plt.subplots(figsize=(89 * MM, 66 * MM))           # single column
    xs, ys, h = [], [], []
    for m in SW:
        px = [1 - row(m, t)[f"enc_{c}"] for t in ALL for c in ("wb", "bb")]
        py = [100 * row(m, t)[f"block_{c}"] for t in ALL for c in ("wb", "bb")]
        xs += px; ys += py; c, mk = SWC[m]; rho = spearmanr(px, py).correlation
        ax.scatter(px, py, s=14, marker=mk, color=c, lw=0, alpha=0.9, zorder=3)
        h.append(Line2D([], [], ls="", marker=mk, ms=4, color=c,
                        label=f"{NAME[m]}{'*' if m == 'inswapper' else ''} (\u03c1 = {rho:.2f})"))
        print(f"  Spearman {NAME[m]}: {rho:.3f}")
    rho = spearmanr(xs, ys).correlation
    print(f"  Spearman all swappers: {rho:.3f}  (put this in the caption)")
    ax.text(0.97, 0.04, f"All: \u03c1 = {rho:.2f}", transform=ax.transAxes, ha="right", va="bottom")
    ax.set_xlabel("Own-encoder displacement, 1 \u2212 $d_{\\mathrm{enc}}$"); ax.set_ylabel("Block rate (%)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 100)
    ax.legend(handles=h, loc="upper left")
    fig.text(0.99, 0.01, "*Displacement on the 39\u201342 sources detected without the fallback",
             ha="right", fontsize=5, color=GREY)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.97, bottom=0.2)
    save(fig, "fig_encblock")

# ------------------------------------------------------------------ Fig. crossmap
def fig_crossmap():
    batches = ["SimSwap", "InSwapper", "GHOST"]; cols = ["sim", "insw", "ghost"]
    rows = [(b, c) for b in batches for c in ["blackbox", "whitebox"]]
    # column swapper's encoder in the crafting set (netArc, SimSwap's encoder, is in every row except SimSwap BB)
    star = {("SimSwap", "whitebox", "sim"), ("InSwapper", "blackbox", "sim"), ("InSwapper", "whitebox", "sim"),
            ("InSwapper", "whitebox", "insw"), ("GHOST", "blackbox", "sim"), ("GHOST", "whitebox", "sim"),
            ("GHOST", "whitebox", "ghost")}
    cmap = mpl.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"])
    norm = mpl.colors.Normalize(0, 100)
    fig, axs = plt.subplots(1, 7, figsize=(W2, 53 * MM), sharey=True)
    heads = []
    for ax, t, L in zip(axs, ALL, "abcdefg"):
        M = np.array([[C[(C.batch == b) & (C.cond == c) & (C.tech == t)][k].item() for k in cols] for b, c in rows])
        ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
        for i, (b, c) in enumerate(rows):
            for j, k in enumerate(cols):
                v = M[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=5.5, color="white" if v > 55 else "black")
                if (b, c, k) in star:
                    ax.add_patch(mpl.patches.Rectangle((j - 0.42, i - 0.40), 0.84, 0.80, fill=False,
                                                       ec="black", lw=0.9, zorder=4))
        ax.set_xticks(range(3), ["SimSwap", "InSwapper", "GHOST"], rotation=60, ha="left", rotation_mode="anchor", fontsize=5.5)
        ax.xaxis.tick_top(); ax.tick_params(length=0)
        heads.append((ax, t, L))
        for x in np.arange(-.5, 3.5, 1): ax.axvline(x, color="white", lw=1.0)
        for y in np.arange(-.5, 6.5, 1): ax.axhline(y, color="white", lw=2.5 if y in (1.5, 3.5) else 1.0)
        for sp in ax.spines.values(): sp.set_visible(False)
    axs[0].set_yticks(range(6), [f'{b} {"WB" if c == "whitebox" else "BB"}' for b, c in rows])
    cax = fig.add_axes([0.925, 0.06, 0.011, 0.62]); cb = fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), cax=cax)
    cb.set_label("Block rate (%)"); cb.outline.set_linewidth(0.4); cb.ax.tick_params(width=0.4, length=2)
    fig.subplots_adjust(left=0.125, right=0.91, top=0.68, bottom=0.06, wspace=0.06)
    # panel heading: technique name centred over its panel, bold letter just left of the name, same baseline
    rend = fig.canvas.get_renderer()
    for ax, t, L in heads:
        tt = ax.text(0.5, 1.36, t, transform=ax.transAxes, ha="center", va="baseline", fontsize=6.5)
        x0 = tt.get_window_extent(rend).transformed(ax.transAxes.inverted()).x0
        ax.text(x0 - 0.05, 1.36, L, transform=ax.transAxes, ha="right", va="baseline", fontsize=8, fontweight="bold")
    save(fig, "fig_crossmap")

# ------------------------------------------------------------------ Fig. tradeoff
def fig_tradeoff():
    fig, axs = plt.subplots(2, 3, figsize=(W2, 85 * MM), sharex=True, sharey=True)
    for ax, m, L in zip(axs.flat, SW + ED, "abcdef"):
        best = max(row(m, t).wh_minus_noise for t in MAIN)
        pt = {t: (row(m, t).lpips_wb, 100 * row(m, t).wh_minus_noise / best) for t in ALL}
        for v, p in PARENT.items():
            ax.annotate("", xy=pt[v], xytext=pt[p], arrowprops=dict(arrowstyle="-|>", color=COL[p], lw=0.7,
                        shrinkA=3.5, shrinkB=3.5, mutation_scale=6, alpha=0.8))
        for t in ALL:
            ax.scatter(*pt[t], s=20, marker="o", edgecolors=COL[t], linewidths=0.9,
                       facecolors="white" if t in VAR else COL[t], zorder=3)
        ax.set_title(NAME[m]); letter(ax, L, -0.28 if L in "ad" else -0.07)
    for ax in axs[:, 0]: ax.set_ylabel("White-box gain over noise\n(% of best technique)")
    for ax in axs[1]: ax.set_xlabel("LPIPS of the protected image")
    axs[0, 0].set_ylim(0, 105); axs[0, 0].set_xlim(0.010, 0.040); axs[0, 0].set_xticks([0.015, 0.025, 0.035])
    fig.legend(handles=tech_handles(ALL, "point"), loc="lower center", ncol=7, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.11, right=0.99, top=0.94, bottom=0.17, hspace=0.38, wspace=0.08)
    save(fig, "fig_tradeoff")

# ------------------------------------------------------------------ Fig. jpeg
def fig_jpeg():
    qs = ["none", "q90", "q75", "q50"]; xl = ["None", "90", "75", "50"]
    Wb = J[J.cond == "whitebox"]
    fig, axs = plt.subplots(2, 3, figsize=(W2, 85 * MM), sharex=True, sharey=True)
    for ax, m, L in zip(axs.flat, SW + ED, "abcdef"):
        for t in ALL:
            s = Wb[(Wb.model == m) & (Wb.tech == t)].set_index("q").kept
            y = [100.0] + [s.get(q, np.nan) for q in qs[1:]]
            ax.plot(range(4), y, color=COL[t], ls="--" if t in VAR else "-", lw=1.0, marker="o", ms=2.5,
                    mfc="white" if t in VAR else COL[t], mew=0.8)
        ax.axhline(100, color="#d0d0d0", lw=0.5, zorder=0)
        ax.set_title(NAME[m]); ax.set_xticks(range(4), xl); letter(ax, L, -0.28 if L in "ad" else -0.07)
    for ax in axs[:, 0]: ax.set_ylabel("White-box gain kept (%)")
    for ax in axs[1]: ax.set_xlabel("JPEG quality")
    axs[0, 0].set_ylim(0, 110); axs[0, 0].set_yticks([0, 25, 50, 75, 100])
    fig.legend(handles=tech_handles(ALL, "line"), loc="lower center", ncol=7, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.11, right=0.99, top=0.94, bottom=0.17, hspace=0.38, wspace=0.08)
    save(fig, "fig_jpeg")

# ------------------------------------------------------------------ Fig. editors (white-box vs black-box row)
NZC = "#d9d9d9"                          # noise control
def fig_editors():
    fig, axs = plt.subplots(1, 3, figsize=(W2, 50 * MM), sharey=True)
    w = 0.27
    for ax, m, L in zip(axs, ED, "abc"):
        for t in ALL:
            r = row(m, t); k = OFF[t]
            ax.bar(k - w, r.whitebox, w * 0.92, color=WBC, lw=0)
            ax.bar(k, r.blackbox, w * 0.92, color=BBC, lw=0)
            ax.bar(k + w, r.noise, w * 0.92, color=NZC, lw=0)
        ax.axvline(5.05, color="#d0d0d0", lw=0.6, ls=(0, (2, 2)))
        ax.set_xticks([OFF[t] for t in ALL], ALL, rotation=45, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="x", length=0)
        sub = {"stargan": "black-box: identity encoders only", "aggan": "black-box: via StarGAN", "fpgan": "black-box: via StarGAN"}[m]
        ax.set_title(NAME[m], pad=10); letter(ax, L, -0.2 if L == "a" else -0.06)
        ax.text(0.5, 1.01, sub, transform=ax.transAxes, ha="center", va="bottom", fontsize=5.5, color=GREY)
    axs[0].set_ylabel("Relative disruption, $r_f$"); axs[0].set_ylim(0, 10)
    h = [Patch(facecolor=WBC, label="White-box row"), Patch(facecolor=BBC, label="Black-box row"),
         Patch(facecolor=NZC, label="Noise control")]
    fig.legend(handles=h, loc="lower left", ncol=3, bbox_to_anchor=(0.07, 0.0))
    fig.subplots_adjust(left=0.08, right=0.995, top=0.86, bottom=0.3, wspace=0.08)
    save(fig, "fig_editors")

# ------------------------------------------------------------------ Fig. kappa
def fig_kappa():
    fig, ax = plt.subplots(figsize=(W2, 55 * MM))
    w = 0.105; gap = 0.7; x0 = 0; ticks = []
    for gi, fam in enumerate([SW, ED]):
        start = x0
        for m in fam:
            for t in ALL:
                y = row(m, t)["kappa%"]; x = x0 + (OFF[t] - 3.3) * w
                if pd.isna(y): continue
                techbar(ax, x, y, w, t)
                if y < 0: ax.text(x, y - 1, f"{y:.0f}", fontsize=5, ha="center", va="top")
            ticks.append(x0); x0 += 1
        ax.text((start + x0 - 1) / 2, 101, ["Face swappers (own encoder not attacked)",
                "Attribute editors (generator not attacked)"][gi], ha="center", va="bottom", fontsize=6, color=GREY)
        if gi == 0: x0 += gap
    ax.axhline(0, color="black", lw=0.6)
    ax.axvline(2.5 + gap / 2, color="#d0d0d0", lw=0.6, ls=(0, (2, 2)))
    labs = [NAME[m] for m in SW] + ["StarGAN\n(encoders only)", "AGGAN\n(via StarGAN)", "FPGAN\n(via StarGAN)"]
    ax.set_xticks(ticks, labs); ax.tick_params(axis="x", length=0)
    ax.spines["bottom"].set_visible(False)
    ax.set_ylim(-14, 100); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("White-box gain kept\nin the black-box row, \u03ba (%)")
    fig.legend(handles=tech_handles(ALL), loc="lower center", ncol=7, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.1, right=0.995, top=0.9, bottom=0.25)
    save(fig, "fig_kappa")

for f in (fig_technique, fig_encoder, fig_encblock, fig_crossmap, fig_editors, fig_kappa, fig_tradeoff, fig_jpeg):
    f()
print("\nAll charts in", OUT)
plt.show()
