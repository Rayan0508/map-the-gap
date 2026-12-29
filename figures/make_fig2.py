import collections
import json
import statistics as st
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib import rcParams

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
RES_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else (ROOT / "results")
OUT_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else (BASE_DIR / "output")
OUT_DIR.mkdir(parents=True, exist_ok=True)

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

vs_best = collections.defaultdict(dict)
vs_rand = collections.defaultdict(dict)
vs_km = collections.defaultdict(dict)
vs_nc = collections.defaultdict(dict)

for d, budgets in TM.items():
    rows_main = [
        json.loads(l)
        for l in (RES_DIR / d / "syn5_p0_test.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    rows_abl = [
        json.loads(l)
        for l in (RES_DIR / d / "synabl5_test.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    for tier, b in enumerate(budgets, 1):
        means = {
            m: 100.0 * st.mean(r["acc"] for r in rows_main if r["method"] == m and r["budget"] == b)
            for m in BASELINES + ["mtg_k"]
        }
        vs_rand[tier][d] = means["mtg_k"] - means["random"]
        vs_best[tier][d] = means["mtg_k"] - max(means[m] for m in BASELINES)
        vs_km[tier][d] = means["mtg_k"] - means["kmeans"]
        a = [r["acc"] for r in rows_abl if r["method"] == "mtg_k" and r["budget"] == b]
        c = [r["acc"] for r in rows_abl if r["method"] == "kmed_nogap" and r["budget"] == b]
        assert a and c
        vs_nc[tier][d] = 100.0 * (st.mean(a) - st.mean(c))


def summarise(D):
    m, se = {}, {}
    for t in (1, 2, 3, 4):
        v = [D[t][d] for d in TM]
        m[t] = st.mean(v)
        se[t] = st.stdev(v) / len(v) ** 0.5
    return m, se


S = [
    ("Random", vs_rand, "#0072B2", "o"),
    ("Strongest baseline in cell", vs_best, "#D55E00", "s"),
    ("$k$-means prototypes", vs_km, "#009E73", "^"),
    ("No fixed real centres", vs_nc, "#CC79A7", "D"),
]
stats_map = {name: summarise(D) for name, D, _, _ in S}

COLW = 253.6 / 72
rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.pad": 2.5,
    "ytick.major.pad": 2.5,
    "axes.labelpad": 2.0,
})
fig, ax = plt.subplots(figsize=(COLW, 2.10))
x = [1, 2, 3, 4]
for name, _, col, mk in S:
    m, se = stats_map[name]
    y = [m[t] for t in x]
    e = [se[t] for t in x]
    ax.fill_between(x, [a - b for a, b in zip(y, e)], [a + b for a, b in zip(y, e)],
                    color=col, alpha=0.14, lw=0, zorder=1)
    ax.plot(x, y, color=col, marker=mk, ms=3.6, lw=1.05, mew=0.0, label=name, zorder=3, clip_on=False)
ax.axhline(0, color="0.25", lw=0.6, ls=(0, (3.2, 2.2)), zorder=2)
ax.set_xticks(x)
ax.set_xticklabels(["$B_1$", "$B_2$", "$B_3$", "$B_4$"])
ax.set_xlim(0.72, 4.28)
ax.set_ylim(-0.75, 3.35)
ax.yaxis.set_major_locator(MultipleLocator(0.5))
ax.set_ylabel("MtG $-$ comparator (pp)")
ax.set_xlabel("Budget tier (small $\\rightarrow$ large)")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, fontsize=6.4, loc="upper right", handlelength=1.7,
          handletextpad=0.5, labelspacing=0.3, borderaxespad=0.35, borderpad=0.2)
fig.tight_layout(pad=0.25)
out_pdf = OUT_DIR / "Figure_2.pdf"
fig.savefig(out_pdf)
plt.close(fig)
print("Saved", out_pdf, flush=True)
