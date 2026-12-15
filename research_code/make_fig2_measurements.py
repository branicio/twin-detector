"""Figure 2 of the manuscript: what the tool measures on the in-house micrographs.

Reads the outputs of measure_inhouse.py (run with --save_labels) and draws the figure.
Requires matplotlib in addition to requirements.txt.

  python research_code/make_fig2_measurements.py outputs/inhouse_measure . fig2.png
"""
import csv, json, sys
from pathlib import Path
import numpy as np, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D

MEAS = Path(sys.argv[1]); PKG = Path(sys.argv[2]); OUT = Path(sys.argv[3])
meta = json.load(open(PKG / "data/inhouse_metadata.json"))["images"]
imgs = list(csv.DictReader(open(MEAS / "per_image.csv")))
cols = list(csv.DictReader(open(MEAS / "per_column.csv")))

plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.linewidth": 0.8,
                     "xtick.major.width": 0.8, "ytick.major.width": 0.8,
                     "xtick.direction": "in", "ytick.direction": "in",
                     "axes.labelsize": 9.5, "legend.fontsize": 8.2})
PAL = np.array([[230, 159, 0], [86, 180, 233], [0, 158, 115], [240, 228, 66], [0, 114, 178],
                [213, 94, 0], [204, 121, 167]], np.uint8)
GCOL = {"Inconel 725, as sputtered": "#0072B2", "Inconel 725, heat treated": "#D55E00",
        "CuNi and CuNi(Al)": "#009E73"}
GSHORT = {"Inconel 725, as sputtered": "Inconel 725\nas sputtered",
          "Inconel 725, heat treated": "Inconel 725\nheat treated", "CuNi and CuNi(Al)": "CuNi and\nCuNi(Al)"}


def group_of(m):
    if m["material"] == "Inconel 725":
        return f"Inconel 725, {m['condition']}"
    if m["material"].startswith("CuNi"):
        return "CuNi and CuNi(Al)"
    return None


def overlay(i, variant="merged"):
    img = cv2.imread(str(PKG / f"data/images/{i}.jpg"), 0)
    L = np.load(MEAS / f"labels/{i}.npz")
    a = L[variant]; g = L["manual"]
    rgb = np.stack([img] * 3, -1).astype(float)
    m = a > 0
    rgb[m] = 0.55 * rgb[m] + 0.45 * PAL[(a - 1) % 7][m]
    edge = np.zeros(img.shape, bool)
    for k in np.unique(g)[1:]:
        edge |= cv2.morphologyEx((g == k).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    rgb[edge] = 255
    return rgb.astype(np.uint8), img


FW, FH = 7.2, 5.05
fig = plt.figure(figsize=(FW, FH), dpi=600)
def axin(x, y, w, h):          # inches from the lower left corner
    return fig.add_axes([x / FW, y / FH, w / FW, h / FH])
IMG = 2.14
TOP = [axin(0.28 + k * (IMG + 0.2), 2.66, IMG, IMG) for k in range(3)]
BOT = [axin(0.80, 0.55, 1.70, 1.70), axin(3.12, 0.55, 1.70, 1.70), axin(5.36, 0.55, 1.70, 1.70)]
TAG_W, TAG_GAP = 0.19, 0.05  # width of a bold 10 pt "(b)" and the space before a title (inches)
def plabel(ax, s, column=None, lift=0.045):
    # panel tag just above the top edge of the frame; left edge flush with the frame, or with the
    # panel above it (column) so that the tags of the two rows line up
    pos = ax.get_position()
    x0 = (column if column is not None else ax).get_position().x0
    fig.text(x0, pos.y1 + lift / FH, s, fontsize=10, fontweight="bold", ha="left", va="baseline")
BOT_LIFT = 0.11  # inches; clears the top tick labels of (e) and (f)
def ptitle(ax, s):
    # title of an image panel, centred in the space to the right of the tag, on the tag's baseline
    pos = ax.get_position()
    x = (pos.x0 * FW + TAG_W + TAG_GAP + pos.x1 * FW) / 2
    fig.text(x / FW, pos.y1 + 0.045 / FH, s, fontsize=8.5, ha="center", va="baseline")

# ---- (a), (b): same Inconel 725 film before and after heat treatment
for col, (iid, title) in enumerate([("H10", "Inconel 725 film 024, as sputtered"),
                                    ("H11", "Same film, heat treated")]):
    ax = TOP[col]
    rgb, _ = overlay(iid)
    ax.imshow(rgb); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ptitle(ax, title)
    r = {x["source"]: x for x in imgs if x["id"] == iid}
    txt = (f"median width, manual {float(r['manual']['width_median']):.0f} nm\n"
           f"tool {float(r['automated+merge']['width_median']):.0f} nm")
    ax.text(0.985, 0.985, txt, transform=ax.transAxes, ha="right", va="top", fontsize=7.6,
            color="white", bbox=dict(boxstyle="round,pad=0.25", fc=(0, 0, 0, 0.62), ec="none"))
    plabel(ax, "(a)" if col == 0 else "(b)")

# ---- (c): zoom on one column: what is measured and what is not
ax = TOP[2]
_, img = overlay("H11")
L = np.load(MEAS / "labels/H11.npz")["manual"]
y0, y1, x0, x1 = 430, 650, 430, 650          # crop in px (1.24 px/nm)
crop = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(img)[y0:y1, x0:x1]
ax.imshow(crop, cmap="gray", vmin=np.percentile(crop, 0.5), vmax=np.percentile(crop, 99.8))
lab = L[y0:y1, x0:x1]
k = 7
ys, xs = np.nonzero(lab == k)
cm = np.zeros_like(lab, np.uint8); cm[lab == k] = 1
cs, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
for c in cs:
    c = c[:, 0, :]
    ax.plot(c[:, 0], c[:, 1], color="#56B4E9", lw=1.6)
# caliper across the column at mid height
yy = 92
row = np.nonzero(lab[yy] == k)[0]
xa, xb = row.min(), row.max()
for lw, cc in [(3.2, "black"), (1.5, "white")]:
    ax.plot([xa, xb], [yy, yy], color=cc, lw=lw, solid_capstyle="butt")
    ax.plot([xa, xa], [yy - 7, yy + 7], color=cc, lw=lw); ax.plot([xb, xb], [yy - 7, yy + 7], color=cc, lw=lw)
ax.text((xa + xb) / 2, yy - 11, "column width\n(measured)", ha="center", va="bottom",
        fontsize=7.6, color="white", fontweight="bold",
        path_effects=[matplotlib.patheffects.withStroke(linewidth=2.2, foreground="black")])
ax.annotate("stacked nanotwins,\na few nm thick\n(not measured)", xy=((xa + xb) / 2 + 10, 160), xytext=(4, 214),
            fontsize=7.6, color="white", fontweight="bold", ha="left", va="bottom",
            path_effects=[matplotlib.patheffects.withStroke(linewidth=2.2, foreground="black")],
            arrowprops=dict(arrowstyle="-|>", color="white", lw=1.2, shrinkA=0, shrinkB=0))
# 20 nm scale bar
sb = 20 * meta["H11.jpg"]["px_per_nm"]
ax.add_patch(Rectangle((crop.shape[1] - sb - 8, crop.shape[0] - 12), sb, 3.5, color="white", ec="black", lw=0.5))
ax.text(crop.shape[1] - sb / 2 - 8, crop.shape[0] - 15, "20 nm", ha="center", va="bottom", color="white", fontsize=7.6,
        fontweight="bold", path_effects=[matplotlib.patheffects.withStroke(linewidth=2.2, foreground="black")])
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)
ptitle(ax, "Enlarged region of (b)")
plabel(ax, "(c)")

# ---- (d): width distributions per specimen group
ax = BOT[0]
groups = list(GCOL)
pos, data, faces = [], [], []
for gi, gname in enumerate(groups):
    ids = [m["id"] for m in meta.values() if group_of(m) == gname]
    for si, src in enumerate(["manual", "automated", "automated+merge"]):
        w = [float(c["width"]) for c in cols if c["id"] in ids and c["source"] == src]
        data.append(w); pos.append(gi * 4 + si); faces.append(src)
bp = ax.boxplot(data, positions=pos, widths=0.8, showfliers=False, patch_artist=True,
                medianprops=dict(color="black", lw=1.2), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8))
for patch, src, p in zip(bp["boxes"], faces, pos):
    gname = groups[p // 4]
    c = GCOL[gname]
    patch.set_edgecolor(c if src != "manual" else "black")
    patch.set_linewidth(1.0)
    patch.set_facecolor({"manual": "white", "automated": matplotlib.colors.to_rgba(c, 0.35),
                         "automated+merge": matplotlib.colors.to_rgba(c, 0.85)}[src])
ax.set_xticks([gi * 4 + 1 for gi in range(3)])
ax.set_xticklabels([GSHORT[g] for g in groups], fontsize=8)
ax.set_ylabel("Column width (nm)")
ax.set_ylim(0, 150)
ax.tick_params(axis="x", length=0)
handles = [Rectangle((0, 0), 1, 1, fc="white", ec="black", label="manual"),
           Rectangle((0, 0), 1, 1, fc=(0.5, 0.5, 0.5, 0.35), ec="0.4", label="tool"),
           Rectangle((0, 0), 1, 1, fc=(0.35, 0.35, 0.35, 0.85), ec="0.3", label="tool, joined")]
ax.legend(handles=handles, loc="upper left", frameon=False, handlelength=1.0, borderaxespad=0.15,
          ncol=3, columnspacing=0.6, handletextpad=0.3, fontsize=7.2)
plabel(ax, "(d)", column=TOP[0], lift=BOT_LIFT)

# ---- (e): per-image mean width, tool vs manual (calibrated images)
ax = BOT[1]
for m in meta.values():
    g = group_of(m)
    if not g or not m["px_per_nm"]:
        continue
    r = {x["source"]: x for x in imgs if x["id"] == m["id"]}
    xm = float(r["manual"]["width_mean"])
    ax.scatter(xm, float(r["automated"]["width_mean"]), s=22, facecolor="none", edgecolor=GCOL[g], lw=1.0, zorder=3)
    ax.scatter(xm, float(r["automated+merge"]["width_mean"]), s=22, color=GCOL[g], edgecolor="white", lw=0.4, zorder=4)
lim = (0, 140)
ax.plot(lim, lim, ls="--", color="0.45", lw=0.9, zorder=1)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
ax.set_xticks(range(0, 141, 40)); ax.set_yticks(range(0, 141, 40))
ax.set_xlabel("Manual mean width (nm)"); ax.set_ylabel("Tool mean width (nm)")
hl = [Line2D([], [], marker="o", ls="", color=GCOL[g], label=GSHORT[g].replace("\n", " ")) for g in groups]
leg = ax.legend(handles=hl, loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.2, fontsize=7.4)
ax.add_artist(leg)
ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="none", mec="0.3", label="tool"),
                   Line2D([], [], marker="o", ls="", color="0.3", label="tool, fragments joined")],
          loc="lower right", frameon=False, handletextpad=0.2, borderaxespad=0.2, fontsize=7.4)
plabel(ax, "(e)", column=TOP[1], lift=BOT_LIFT)

# ---- (f): per-image nanotwinned area fraction, all 24 images
ax = BOT[2]
xs_, ys_ = [], []
for m in meta.values():
    g = group_of(m)
    r = {x["source"]: x for x in imgs if x["id"] == m["id"]}
    xm, ya = float(r["manual"]["area_fraction"]), float(r["automated"]["area_fraction"])
    xs_.append(xm); ys_.append(ya)
    if g:
        ax.scatter(xm, ya, s=22, color=GCOL[g], edgecolor="white", lw=0.4, zorder=3)
    else:
        ax.scatter(xm, ya, s=22, marker="s", color="0.55", edgecolor="white", lw=0.4, zorder=3)
ax.plot((0, 0.8), (0, 0.8), ls="--", color="0.45", lw=0.9, zorder=1)
ax.set_xlim(0, 0.8); ax.set_ylim(0, 0.8); ax.set_aspect("equal")
ax.set_xlabel("Manual area fraction"); ax.set_ylabel("Tool area fraction")
r = np.corrcoef(xs_, ys_)[0, 1]; bias = np.mean(np.array(ys_) - np.array(xs_))
ax.text(0.97, 0.04, f"r = {r:.2f}\nbias {bias:+.3f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
ax.legend(handles=[Line2D([], [], marker="s", ls="", color="0.55", label="Ni–23.8 at.% Cr (no scale bar)")],
          loc="upper left", frameon=False, handletextpad=0.1, borderaxespad=0.1, fontsize=7.4)
plabel(ax, "(f)", column=TOP[2], lift=BOT_LIFT)

fig.savefig(OUT, dpi=600)
print("saved", OUT, "r_af=%.3f bias=%.3f" % (r, bias))
