from pathlib import Path
import hashlib
import json
from PIL import Image
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, PathPatch
from matplotlib.path import Path as MplPath
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from matplotlib import font_manager

family = next(
    (
        name
        for name in ("Times New Roman", "Liberation Serif", "Nimbus Roman", "STIXGeneral")
        if name in {t.name for t in font_manager.fontManager.ttflist}
    ),
    "STIXGeneral",
)
plt.rcParams.update(
    {
        "font.family": family,
        "mathtext.fontset": "stix",
        "font.size": 7.6,
        "pdf.fonttype": 42,
    }
)

INK, LINE = "#1a1a1a", "#4a4a4a"
ORANGE = "#df692d"
SYN, EXCL = "#77766f", "#343C44"
BLUE = "#1768BA"
BLUE_DARK = "#124F91"
BLUE_OUTER_BG = "#F2F7FD"
BLUE_INNER_BG = "#E4EFFB"
BLUE_BORDER = "#3B82C4"
RED = "#b54026"
BASE_BG = "#FAF6F4"
BASE_EC = "#C99A8E"
OP_FC, OP_EC = "#eceae4", "#5d5c57"
OP_FC_IN, OP_EC_IN = "#ffffff", "#5d6d7e"
T_SIZE, S_SIZE = 8.75, 7.35

import sys
BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
_args = [a for a in sys.argv[1:] if not a.startswith("--")]
VERIFY_ARCHIVED = "--verify-archived" in sys.argv
USE_ARCHIVED = "--archived-geometry" in sys.argv or not (BASE / "data/case10.npz").exists()
data = Path(_args[0]) if len(_args) > 0 else ((BASE / "archived_case") if USE_ARCHIVED else (BASE / "data"))
OUT_DIR = Path(_args[1]) if len(_args) > 1 else (BASE / "output")
OUT_DIR.mkdir(parents=True, exist_ok=True)
_meta_file = (data / "case.json") if (data / "case.json").exists() else (data / "case_meta.json")
meta = json.loads(_meta_file.read_text(encoding="utf8"))
assert (meta["category"], meta["seed"], meta["pool"]) == ("dumplings", 0, 0)
with np.load(data / "case10.npz", allow_pickle=False) as r:
    food_real, food_pool = r["real"], r["edits"]
    clip, mask = r["scores"], r["gate"]
    saved_m, saved_f = r["mtg"], r["farthest"]
assert food_real.shape == (10, 50) and food_pool.shape == (100, 50)
assert mask.sum() == 90 and clip[mask].min() >= clip[~mask].max()
B = 5


def image(key):
    p = data / (key + ".png")
    if not p.exists():
        grid = np.full((224, 224, 3), 238, dtype=np.uint8)
        grid[::28, :] = 215
        grid[:, ::28] = 215
        return grid
    with Image.open(p) as f:
        array = np.array(f)
    assert array.shape == (224, 224, 3)
    if "pixels" in meta and key in meta["pixels"]:
        assert hashlib.sha256(array.tobytes()).hexdigest() == meta["pixels"][key]
    return array


template, cname = meta["template"], meta["category"]


def run_food():
    current = cdist(food_pool, food_real).min(1)
    d = cdist(food_pool, food_pool)
    results = []
    for greedy, stored in ((True, saved_m), (False, saved_f)):
        near = current.copy()
        eligible = mask.copy()
        choices = []
        for step in range(B):
            value = np.maximum(near[:, None] - d, 0).sum(0) if greedy else near
            j = int(np.argmax(np.where(eligible, value, -np.inf)))
            assert j == stored[step]
            choices.append(j)
            eligible[j] = False
            near = np.minimum(near, d[:, j])
        results.append(choices)
    return results


selected, control = run_food()
assert len(set(selected)) == B and (not VERIFY_ARCHIVED or selected == [33, 14, 90, 98, 29])
rimg = [image(f"r10_{i}") for i in range(3)]
gimg = [image(f"e{i:02d}") for i in range(4)]
kimg = [image(f"e{i:02d}") for i in selected]


def assignment(indices):
    centres = np.vstack([food_real, food_pool[indices]])
    distance = cdist(food_pool, centres)
    closest = distance.argmin(axis=1)
    return closest, float(distance.min(axis=1).sum())


initial, c0 = assignment([])
take, c1 = assignment(selected)
far, c2 = assignment(control)
assert len(set(control)) == B and (not VERIFY_ARCHIVED or (control == [82, 31, 99, 7, 68] and [sum(t >= 10) for t in (take, far)] == [58, 17]))

MAP_W = 1.475
TOP_H = 0.924


def compute_layout():
    points = np.vstack([food_real, food_pool]).astype(float)
    points -= points.mean(0)
    _, _, v = np.linalg.svd(points, full_matrices=False)
    axes = v[:2].copy()
    axes *= np.sign(axes[np.arange(2), np.abs(axes).argmax(1)])[:, None]
    pos = points @ axes.T
    width, height = 72 * MAP_W, 72 * TOP_H
    dims = np.array([width, height])
    margin = 5.2
    pos = margin + (pos - pos.min(0)) / np.ptp(pos, axis=0) * (dims - 2 * margin)
    n = len(pos)
    radii = np.r_[np.full(10, 4.15), np.full(100, 2.94)]
    required = radii[:, None] + radii[None, :]

    def cost(flat):
        p = flat.reshape(n, 2)
        u = p[:, None, :] - p[None, :, :]
        dist = np.sqrt((u * u).sum(2) + 1e-14)
        deficit = np.minimum(0, dist - required)
        np.fill_diagonal(deficit, 0)
        terms = (deficit / dist)[:, :, None] * u
        loss = 0.5 * np.sum((p - pos) ** 2) + 65 * np.sum(deficit**2)
        grad = p - pos + 260 * terms.sum(1)
        return loss, grad.ravel()

    result = minimize(
        cost,
        pos.ravel(),
        jac=True,
        method="L-BFGS-B",
        bounds=[(4, width - 4), (4, height - 4)] * n,
        options={"maxiter": 2500, "ftol": 1e-12},
    )
    assert result.success, result.message
    return result.x.reshape(n, 2)


xy = compute_layout()
real_xy, G_xy = xy[:10], xy[10:]


def rounded_ortho_path(pts, r=0.07):
    k = 0.55228475
    n = len(pts)
    verts = []
    codes = []
    for i in range(n):
        p_prev = np.array(pts[(i - 1) % n], dtype=float)
        p_curr = np.array(pts[i], dtype=float)
        p_next = np.array(pts[(i + 1) % n], dtype=float)
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
        u1, u2 = v1 / l1, v2 / l2
        ri = min(r, l1 * 0.45, l2 * 0.45)
        a = p_curr + ri * u1
        b = p_curr + ri * u2
        c1 = a - (ri * k) * u1
        c2 = b - (ri * k) * u2
        if i == 0:
            verts.append(a)
            codes.append(MplPath.MOVETO)
        else:
            verts.append(a)
            codes.append(MplPath.LINETO)
        verts.extend([c1, c2, b])
        codes.extend([MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
    verts.append(verts[0])
    codes.append(MplPath.CLOSEPOLY)
    return MplPath(verts, codes)


def render(variant="A"):
    W, H = 7.16, 3.26
    fig = plt.figure(figsize=(W, H))
    ov = fig.add_axes([0, 0, 1, 1])
    ov.set_xlim(0, W)
    ov.set_ylim(0, H)
    ov.axis("off")

    def inset(x, y, w, h, z=3):
        a = fig.add_axes([x / W, y / H, w / W, h / H], zorder=z)
        a.set_xticks([])
        a.set_yticks([])
        return a

    def thumb(x, y, size, im, ec, z=3):
        a = inset(x, y, size, size, z)
        a.imshow(im, interpolation="none")
        for s in a.spines.values():
            s.set_color(ec)
            s.set_linewidth(0.95)
        return a

    def arrow(pts, color=LINE, lw=0.9, head=True, ls="-", z=2):
        xs, ys = zip(*pts)
        if len(pts) > 2:
            ov.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=z)
        ov.add_patch(
            FancyArrowPatch(
                pts[-2],
                pts[-1],
                arrowstyle="-|>" if head else "-",
                mutation_scale=7.2,
                lw=lw,
                color=color,
                ls=ls,
                shrinkA=0,
                shrinkB=0,
                zorder=z,
            )
        )

    def operator(x, y, w, h, label, fc=OP_FC, ec=OP_EC):
        d = 0.16 * h
        ov.add_patch(
            Polygon(
                [(x, y), (x, y + h), (x + w, y + h - d), (x + w, y + d)],
                closed=True,
                fc=fc,
                ec=ec,
                lw=0.9,
                zorder=3,
            )
        )
        ov.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=7.65, color=INK, zorder=4)
        ov.plot(
            [x + w - 0.07],
            [y + h - d - 0.10],
            marker=(6, 2, 0),
            ms=5.5,
            color=BLUE,
            mew=0.9,
            zorder=4,
        )

    def title_txt(x, y, s, color=INK):
        ov.text(x, y, s, ha="left", va="baseline", fontsize=T_SIZE, fontweight="bold", color=color, zorder=4)

    def bottom_note(x, y, txt, col):
        ov.text(
            x + MAP_W / 2,
            y,
            txt,
            ha="center",
            va="baseline",
            fontsize=8.0,
            color=col,
            fontweight="bold" if col != LINE else "normal",
            zorder=4,
        )

    def class_symbol(x, y, letter, size, color=INK):
        ov.text(x, y, "$" + letter + "$", ha="left", va="baseline", fontsize=size, color=color, zorder=4)
        shift = 0.67 if letter == "K" else 0.51
        ov.text(x + size * shift / 72, y - 0.023, "$c$", ha="left", va="baseline", fontsize=7.08, color=color, zorder=4)

    def plot_map(ax, choice, owner, method):
        ax.set_xlim(0, MAP_W * 72)
        ax.set_ylim(0, TOP_H * 72)
        ax.set_facecolor("white")
        for spine in ax.spines.values():
            spine.set_color("#b8cde0" if method == "mtg" else ("#d8bdb6" if method == "far" else "#c9d2dc"))
            spine.set_linewidth(0.75 if method == "mtg" else 0.68)
        anchors = np.vstack([real_xy, G_xy[choice]])
        if len(choice):
            for i, target in enumerate(owner):
                if target < 10 or choice[target - 10] == i:
                    continue
                p, q = G_xy[i], anchors[target]
                ax.plot(
                    [p[0], q[0]],
                    [p[1], q[1]],
                    lw=0.60,
                    color=("#7faee1" if method == "mtg" else "#da8c7b"),
                    zorder=1,
                )
        else:
            for i in selected:
                p, q = G_xy[i], anchors[owner[i]]
                ax.plot([p[0], q[0]], [p[1], q[1]], lw=0.79, color=BLUE, ls=(0, (2.8, 1.25)), zorder=1)
        ax.scatter(G_xy[:, 0], G_xy[:, 1], s=4.6, c=SYN, lw=0, zorder=2)
        if len(choice):
            ax.scatter(G_xy[~mask, 0], G_xy[~mask, 1], s=9.55, marker="x", c=EXCL, lw=0.80, zorder=3)
        ax.scatter(real_xy[:, 0], real_xy[:, 1], s=35, marker="*", c=ORANGE, ec="white", lw=0.32, zorder=4)
        if method == "mtg":
            ax.scatter(*G_xy[choice].T, s=29, c=BLUE, ec="white", lw=0.65, zorder=6)
        elif method == "far":
            ax.scatter(*G_xy[choice].T, s=22, marker="s", facecolors="none", edgecolors=RED, lw=1, zorder=6)

    Y_T = 2.88
    TOP_Y = 1.865
    BOT_Y, BOT_H = 0.34, 1.00
    X_MAP = 2.08
    X_MTG = X_MAP + MAP_W + 0.42
    X_OUT = X_MTG + MAP_W + 0.40
    MID_T = TOP_Y + TOP_H * 0.31
    MID_B = 0.78
    ALT_Y = 0.425

    OUT_LEFT = 1.98 if variant == "A" else 1.21
    OUT_RIGHT = X_MTG + MAP_W + 0.115
    OUT_TOP = 3.16
    OUT_BOT = 0.23
    NOTCH_X = X_MAP + MAP_W + 0.165
    NOTCH_Y = 1.625

    mtg_verts = [
        (OUT_LEFT, OUT_BOT),
        (NOTCH_X, OUT_BOT),
        (NOTCH_X, NOTCH_Y),
        (OUT_RIGHT, NOTCH_Y),
        (OUT_RIGHT, OUT_TOP),
        (OUT_LEFT, OUT_TOP),
    ]
    mtg_path = rounded_ortho_path(mtg_verts, r=0.075)
    ov.add_patch(
        PathPatch(
            mtg_path,
            facecolor=BLUE_OUTER_BG,
            edgecolor=BLUE_BORDER,
            linewidth=1.05,
            linestyle="-",
            zorder=0.5,
        )
    )

    pill_txt = "Map-the-Gap (MtG)" if variant == "A" else "Map-the-Gap (MtG) Framework"
    pill_w = 1.38 if variant == "A" else 1.92
    pill_h = 0.195
    pill_x = OUT_LEFT + 0.12
    pill_y = OUT_TOP - pill_h / 2
    ov.add_patch(
        FancyBboxPatch(
            (pill_x, pill_y),
            pill_w,
            pill_h,
            boxstyle="round,pad=0,rounding_size=0.055",
            fc=BLUE_DARK,
            ec="none",
            zorder=5,
        )
    )
    ov.text(
        pill_x + pill_w / 2,
        pill_y + pill_h / 2 - 0.005,
        pill_txt,
        ha="center",
        va="center",
        fontsize=7.75,
        fontweight="bold",
        color="white",
        zorder=6,
    )

    BX0, BX1 = X_MTG - 0.085, X_MTG + MAP_W + 0.085
    BY0, BY1 = 1.665, 3.015
    ov.add_patch(
        FancyBboxPatch(
            (BX0, BY0),
            BX1 - BX0,
            BY1 - BY0,
            boxstyle="round,pad=0,rounding_size=0.055",
            fc=BLUE_INNER_BG,
            ec=BLUE,
            lw=1.05,
            ls="-",
            zorder=1.0,
        )
    )

    FX0, FX1 = X_MTG - 0.085, OUT_RIGHT
    FY0, FY1 = OUT_BOT, 1.545
    ov.add_patch(
        FancyBboxPatch(
            (FX0, FY0),
            FX1 - FX0,
            FY1 - FY0,
            boxstyle="round,pad=0,rounding_size=0.055",
            fc=BASE_BG,
            ec=BASE_EC,
            lw=0.80,
            ls=(0, (3.0, 2.2)),
            zorder=0.8,
        )
    )
    ov.text(
        FX1 - 0.075,
        FY1 - 0.072,
        "baseline",
        ha="right",
        va="center",
        fontsize=6.7,
        style="italic",
        color="#8a5a4e",
        zorder=4,
    )

    title_txt(0.06, Y_T, "Real images $D$")
    for k, im in enumerate(rimg):
        thumb(0.10 + 0.13 * k, 2.24 - 0.10 * k, 0.50, im, ORANGE, z=3 + k)
    title_txt(0.06, 1.72, "Synthetic pool $G$")
    for k, im in enumerate(gimg):
        thumb(0.08 + 0.105 * k, 1.13 - 0.075 * k, 0.46, im, SYN, z=3 + k)
    ov.add_patch(
        FancyBboxPatch(
            (0.08, 0.36),
            0.92,
            0.30,
            boxstyle="round,pad=0.02,rounding_size=0.03",
            fc="white",
            ec=OP_EC,
            lw=0.8,
            zorder=3,
        )
    )
    ov.text(
        0.54,
        0.51,
        "\u201c" + template.format(cname).replace(", ", ",\n") + "\u201d",
        ha="center",
        va="center",
        fontsize=7.05,
        style="italic",
        linespacing=1.05,
        color=INK,
        zorder=4,
    )
    ov.text(0.54, 0.20, "class prompt", ha="center", va="baseline", fontsize=S_SIZE, color=LINE)

    OPX, OPW, OPH = (1.28 if variant == "A" else 1.30), 0.56, 0.80
    op_fc = OP_FC if variant == "A" else OP_FC_IN
    op_ec = OP_EC if variant == "A" else OP_EC_IN
    operator(OPX, MID_T - OPH / 2, OPW, OPH, "ResNet-50", fc=op_fc, ec=op_ec)
    operator(OPX, MID_B + 0.02 - OPH / 2, OPW, OPH, "Zero-shot\nCLIP", fc=op_fc, ec=op_ec)
    JX = 1.11
    arrow([(0.88, MID_T + 0.22), (OPX, MID_T + 0.22)])
    arrow([(0.86, 1.24), (JX, 1.24), (JX, MID_T - 0.18), (OPX, MID_T - 0.18)])
    arrow([(JX, 1.24), (JX, MID_B + 0.20), (OPX, MID_B + 0.20)])
    ov.plot([JX], [1.24], marker="o", ms=2.2, color=LINE, zorder=3)
    arrow([(1.02, 0.51), (OPX, 0.51)])

    title_txt(X_MAP, Y_T, "(1) Joint PCA map (50D)", color=INK)
    m1 = inset(X_MAP, TOP_Y, MAP_W, TOP_H)
    plot_map(m1, [], initial, "initial")
    bottom_note(X_MAP, 1.71, f"Initial total gap  {c0:.2f}", LINE)
    arrow([(OPX + OPW, MID_T), (X_MAP, MID_T)], color=BLUE_DARK if variant == "B" else LINE, lw=0.95)

    title_txt(X_MAP, BOT_Y + BOT_H + 0.12, "(2) CLIP filter", color=INK)
    GX = X_MAP + 0.25
    g2 = inset(GX, BOT_Y + 0.11, X_MAP + MAP_W - GX, BOT_H - 0.29)
    g2.set_facecolor("none")
    order = np.argsort(clip)
    g2.bar(
        np.arange(len(clip)),
        clip[order],
        width=1.00,
        color=[EXCL if not mask[i] else "#929089" for i in order],
        lw=0,
    )
    n_cut = int((~mask).sum())
    g2.axvline(n_cut - 0.5, color=EXCL, lw=0.78, ls=(0, (3, 2)))
    g2.set_xlim(-0.8, len(clip) - 0.2)
    g2.set_ylim(0, 1.03)
    for side in ("top", "right"):
        g2.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        g2.spines[side].set_color(LINE)
        g2.spines[side].set_linewidth(0.65)
    g2.set_yticks([0, 1])
    g2.tick_params(axis="y", labelsize=7.2, length=2, width=0.6, pad=1.4, colors=LINE)
    g2.set_ylabel(r"Score $s(g)$", fontsize=7.4, labelpad=1, color=INK)
    ov.text(X_MAP + 0.01, BOT_Y + BOT_H - 0.025, "Bottom 10% ineligible", fontsize=7.65, color=EXCL, ha="left", va="baseline", zorder=4)
    ov.text((GX + X_MAP + MAP_W) / 2, BOT_Y - 0.035, "100 edits, sorted by score", ha="center", va="baseline", fontsize=S_SIZE, color=LINE, zorder=4)
    arrow([(OPX + OPW, MID_B + 0.02), (X_MAP - 0.015, MID_B + 0.02)], color=BLUE_DARK if variant == "B" else LINE, lw=0.95)

    title_txt(X_MTG, Y_T, "(3) Gap-aware $k$-median", color=BLUE_DARK)
    m3 = inset(X_MTG, TOP_Y, MAP_W, TOP_H)
    plot_map(m3, selected, take, "mtg")
    bottom_note(X_MTG, 1.71, f"Total gap  {c1:.2f}  (−{100*(1-c1/c0):.1f}%)", BLUE_DARK)

    xm = X_MAP + MAP_W
    xl = xm + 0.095
    xr = (NOTCH_X + FX0) / 2.0
    ym_main = 1.855
    yb = MID_B + 0.02

    ov.plot([xm, xl, xl, xm], [MID_T, MID_T, yb, yb], c=BLUE_DARK, lw=1.0, zorder=2)
    ov.plot([xl], [ym_main], marker="o", ms=2.4, c=BLUE_DARK, zorder=3)
    arrow([(xl, ym_main), (xr, ym_main), (xr, MID_T), (BX0, MID_T)], color=BLUE_DARK, lw=1.05, z=2.5)
    ov.plot([xr], [ym_main], marker="o", ms=2.1, c="#7a7a7a", zorder=3)
    arrow([(xr, ym_main), (xr, yb), (FX0, yb)], color="#7a7a7a", lw=0.85, ls=(0, (2.6, 2.0)), z=2.2)

    class_symbol(xm + 0.018, 0.656, "K", 8.2, color=INK)

    title_txt(X_MTG, 1.445, "Farthest first", color=RED)
    ma = inset(X_MTG, ALT_Y, MAP_W, TOP_H)
    plot_map(ma, control, far, "far")
    bottom_note(X_MTG, 0.275, f"Total gap  {c2:.2f}  (−{100*(1-c2/c0):.1f}%)", RED)

    title_txt(X_OUT, Y_T, "Selected edits")
    class_symbol(X_OUT + 0.75, Y_T, "S", 8.9)
    TS, TG = 0.53, 0.04
    ox = X_OUT + 0.02
    oy = 1.715
    for k, im in enumerate(kimg):
        edge = 0.53 if k < 2 else 0.342
        x = ox + (k if k < 2 else k - 2) * (edge + (0.04 if k < 2 else 0.037))
        y = oy + 0.382 if k < 2 else oy
        thumb(x, y, edge, im, BLUE)
    arrow([(OUT_RIGHT, MID_T), (ox - 0.03, MID_T)], color=BLUE_DARK, lw=1.1, z=2.5)
    ov.text(ox + 0.55, oy - 0.15, "$B=5$ per class", ha="center", va="baseline", fontsize=7.9, color=LINE)

    CW, CH = 2 * TS + TG, 0.42
    cy = 0.424
    ov.add_patch(
        FancyBboxPatch(
            (ox, cy),
            CW,
            CH,
            boxstyle="round,pad=0,rounding_size=0.04",
            fc=OP_FC,
            ec=OP_EC,
            lw=0.9,
            zorder=3,
        )
    )
    ov.text(ox + CW / 2, cy + CH / 2, "Train classifier\non $D\\cup S$", ha="center", va="center", fontsize=7.9, color=INK, zorder=4)

    sx = ox + 0.85
    dx = ox + 0.248
    arrow([(sx, oy - 0.19), (sx, cy + CH)], color=BLUE_DARK, lw=1.0)
    ov.text(dx, 1.18, "Real set $D$", ha="center", va="baseline", fontsize=7.9, color=INK)
    arrow([(dx, 1.14), (dx, cy + CH)], color=LINE, lw=0.9)

    h = [
        plt.Line2D([], [], marker="*", ls="", color=ORANGE, ms=7.6, label="real centre"),
        plt.Line2D([], [], marker="o", ls="", color=SYN, ms=3.1, label="synthetic edit"),
        plt.Line2D([], [], marker="x", ls="", color=EXCL, ms=4.4, mew=1, label="ineligible as a centre"),
        plt.Line2D([], [], marker="o", ls="", color=BLUE, mec="white", ms=5.8, label="MtG pick"),
        plt.Line2D([], [], marker="s", ls="", mfc="none", mec=RED, ms=4.8, mew=1, label="farthest-first pick"),
        plt.Line2D([], [], marker=(6, 2, 0), ls="", color=BLUE, ms=5.4, mew=0.9, label="frozen"),
    ]
    ov.legend(
        handles=h,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.002),
        ncol=6,
        frameon=False,
        fontsize=7.65,
        handletextpad=0.04,
        columnspacing=1.75,
        borderaxespad=0,
    )

    out_pdf = OUT_DIR / "Figure_1.pdf"
    fig.savefig(out_pdf, metadata={"Author": "", "Title": "Map-the-Gap for one class", "CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(f"Saved {out_pdf} ({W}x{H} in)")


if __name__ == "__main__":
    render("A")
