import argparse
import numpy as np, pandas as pd
from scipy import stats
from common import RESULTS, save_json

p = argparse.ArgumentParser()
p.add_argument("--tag", default="syn_p0")
p.add_argument("--out", default="syn_analysis.json")
a = p.parse_args()
DS = ["cifar10", "eurosat", "pets", "dtd", "food101", "cifar100"]
BASE = [
    "random",
    "entropy",
    "margin",
    "badge",
    "ccs",
    "moderate",
    "herding",
    "kmeans",
    "typiclust",
    "probcover",
    "actgen",
    "tada",
    "mtg",
    "clipfilter",
    "conf",
    "libags",
]
OURS = ["mtg_r", "mtg_k", "auto_cv"]


def paired(d):
    d = d.dropna()
    n = len(d)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.975, n - 1) * se
    return dict(
        diff=float(m),
        lo=float(m - h),
        hi=float(m + h),
        p=float(2 * stats.t.sf(abs(m / se), n - 1)) if se > 0 else 1.0,
        n=int(n),
    )


def holm(items):
    keys = sorted(items, key=lambda k: items[k]["p"])
    prev = 0
    for i, k in enumerate(keys):
        prev = max(prev, min(1.0, items[k]["p"] * (len(keys) - i)))
        items[k]["p_holm"] = prev
        items[k]["win"] = bool(prev < 0.05 and items[k]["diff"] > 0)
        items[k]["loss"] = bool(prev < 0.05 and items[k]["diff"] < 0)


res = {}
for t in DS:
    f = RESULTS / t / f"{a.tag}_test.jsonl"
    if not f.exists():
        continue
    d = pd.read_json(f, lines=True).drop_duplicates(["seed", "pool", "method", "budget"])
    d["acc"] *= 100
    if d.seed.nunique() < 2:
        continue
    sel = d[d.budget > 0]
    sel = sel[~sel.method.isin(["erm", "all"])]
    avg = sel.groupby(["method", "seed"]).acc.mean().unstack(0)
    r = dict(
        n_seeds=int(avg.shape[0]),
        erm=float(d[d.method == "erm"].acc.mean()),
        all=float(d[d.method == "all"].acc.mean()) if (d.method == "all").any() else None,
        libags_knee=(
            float(d[d.method == "libags_knee"].acc.mean()) if (d.method == "libags_knee").any() else None
        ),
        libags_knee_n=(
            float(d[d.method == "libags_knee"].n_sel.mean()) if (d.method == "libags_knee").any() else None
        ),
        mean={m: float(avg[m].mean()) for m in avg},
        per_budget={
            m: {int(b): float(g.acc.mean()) for b, g in sel[sel.method == m].groupby("budget")} for m in avg
        },
    )
    for o in OURS:
        if o not in avg:
            continue
        r["vs_" + o] = {b: paired(avg[o] - avg[b]) for b in BASE if b in avg}
        holm(r["vs_" + o])
    if "auto_cv" in avg:
        ch = d[d.method == "auto_cv"].drop_duplicates(["seed", "pool"]).choice
        r["cv_choice_k_share"] = float((ch == "mtg_k").mean())
    M = avg[[m for m in BASE + ["mtg_r", "mtg_k"] if m in avg]].mean()
    r["rank_among_baselines_plus"] = {
        o: int((M[[b for b in BASE if b in M]] > avg[o].mean()).sum()) + 1 for o in OURS if o in avg
    }
    res[t] = r
    order = sorted(r["mean"], key=lambda m: -r["mean"][m])
    print(
        f"{t:10s} n={r['n_seeds']} ERM {r['erm']:.2f} all {r['all']} knee {r['libags_knee']} | "
        + " ".join(f"{m}:{r['mean'][m]:.2f}" for m in order)
    )
    for o in OURS:
        if "vs_" + o in r:
            v = r["vs_" + o]
            print(
                f"   {o:8s} wins {sum(x['win'] for x in v.values())}/{len(v)} losses {sum(x['loss'] for x in v.values())} | "
                + " ".join(
                    f"{b}:{x['diff']:+.2f}{'*' if x['win'] else ('-' if x['loss'] else '')}"
                    for b, x in v.items()
                )
            )
    if "cv_choice_k_share" in r:
        print(f"   CV chose K in {100 * r['cv_choice_k_share']:.0f}% of seed-pools")
if res:
    T = [t for t in DS if t in res]
    allm = sorted(set.intersection(*[set(res[t]["mean"]) for t in T]))
    R = pd.DataFrame({t: res[t]["mean"] for t in T}).loc[allm]
    for o in OURS:
        if o in R.index:
            rr = (
                R.drop([x for x in OURS if x != o and x in R.index])
                .rank(ascending=False)
                .mean(1)
                .sort_values()
            )
            print(
                f"mean rank with {o} (excluding other ours):",
                " ".join(f"{k}:{v:.2f}" for k, v in rr.head(6).items()),
            )
save_json(res, RESULTS / a.out)
