import json
import statistics as st
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
RES_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else (ROOT / "results")
OUT_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else (BASE_DIR / "output")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DS = ["cifar10", "eurosat", "pets", "dtd", "food101", "cifar100"]
TM = {
    "cifar10": (5, 10, 25, 50),
    "eurosat": (5, 10, 25, 50),
    "pets": (2, 5, 10, 25),
    "dtd": (2, 5, 10, 25),
    "food101": (2, 5, 10, 25),
    "cifar100": (2, 5, 10, 25),
}
BASELINES = [
    "random", "entropy", "margin", "badge", "ccs", "moderate", "herding",
    "kmeans", "typiclust", "probcover", "actgen", "tada", "mtg",
    "clipfilter", "conf", "libags",
]

rows = []
for d in DS:
    recs = [
        json.loads(l)
        for l in (RES_DIR / d / "syn5_p0_test.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    for tier, b in enumerate(TM[d], 1):
        means = {
            m: 100.0 * st.mean(r["acc"] for r in recs if r["method"] == m and r["budget"] == b)
            for m in BASELINES + ["mtg_k"]
        }
        rows.append({"dataset": d, "tier": tier, "budget": b, "difference": means["mtg_k"] - max(means[m] for m in BASELINES)})

assert len(rows) == 24
try:
    font_manager.findfont("Arial", fallback_to_default=False)
    family = "Arial"
except ValueError:
    family = "Liberation Sans"

plt.rcParams.update({
    "font.family": family,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "text.color": "#132E43",
    "axes.unicode_minus": True,
    "pdf.compression": 8,
})
navy = "#102F44"
teal = "#00766C"
rust = "#A14318"
grey = "#576F7B"


def tx(fig, x, y, t, sz=9, color=navy, bold=False, **kw):
    return fig.text(x, y, t, fontsize=sz, fontweight="bold" if bold else "normal", color=color, va="center", **kw)


def separator(fig, x0, y0, x1, y1, width=0.6):
    fig.add_artist(Line2D([x0, x1], [y0, y1], color="#CCD7DA", lw=width, transform=fig.transFigure))


fig = plt.figure(figsize=(7.5, 3))
tx(fig, 0.026, 0.900, "Map-the-Gap", 17.3, navy, True)
tx(fig, 0.026, 0.750, "Select edits to cover gaps", 11.25, navy)
tx(fig, 0.026, 0.643, "left by real training images.", 11.25, navy)
separator(fig, 0.027, 0.539, 0.355, 0.539, 0.9)
tx(fig, 0.026, 0.427, "5 real images per class", 11.35, teal, True)
tx(fig, 0.026, 0.305, "Source images come from", 10.7, grey)
tx(fig, 0.026, 0.199, "a separate labelled set.", 10.7, grey)
separator(fig, 0.385, 0.095, 0.385, 0.928, 0.88)
tx(fig, 0.421, 0.906, "Accuracy minus best of 16 baselines", 11.5, navy, True)
tx(fig, 0.421, 0.805, "Percentage points across six datasets", 10.3, grey)
ax = fig.add_axes([0.490, 0.249, 0.482, 0.481])
ax.set_xlim(-0.48, 4.48)
ax.set_ylim(-1.52, 1.15)
ax.set_yticks([-1, 0, 1], ["\u22121", "0", "+1"])
ax.set_xticks(np.arange(5), ["2", "5", "10", "25", "50"])
ax.tick_params(length=0, labelsize=9.1, colors=navy, pad=3)
for s in ax.spines.values():
    s.set_visible(False)
for y in [-1, 0, 1]:
    ax.axhline(y, c="#8BA0A9" if y == 0 else "#D5E1E5", lw=1.04 if y == 0 else 0.7, zorder=0)

all_offsets = [
    [-0.28, 0.11, 0.27, -0.09],
    [-0.22, 0.06, 0.30, -0.08, 0.18, -0.31],
    [-0.2, 0.07, 0.27, -0.04, 0.2, -0.32],
    [-0.07, 0.07, -0.22, 0.22, -0.33, 0.33],
    [-0.12, 0.12],
]
for j, budget in enumerate((2, 5, 10, 25, 50)):
    q = [float(v["difference"]) for v in rows if int(v["budget"]) == budget]
    offsets = all_offsets[j]
    assert len(q) == len(offsets)
    for offset, h in zip(offsets, q):
        ax.scatter(j + offset, h, s=33, marker="o" if h > 0 else "v",
                   c=teal if h > 0 else rust, ec="white", lw=0.55, zorder=2)

tx(fig, 0.73, 0.057, "Synthetic images selected per class", 10.25, navy, True, ha="center")
out_pdf = OUT_DIR / "GraphicalAbstract.pdf"
fig.savefig(out_pdf, metadata={"Title": "Synthetic training image selection at four budgets", "CreationDate": None, "ModDate": None})
plt.close(fig)
print("Saved", out_pdf, flush=True)
