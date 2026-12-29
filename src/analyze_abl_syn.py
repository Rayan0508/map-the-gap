import numpy as np, pandas as pd
from scipy import stats
from common import RESULTS, save_json

DS = ["cifar10", "eurosat", "pets", "dtd", "food101", "cifar100"]


def analyze(abl_tag, main_tag, out_name):
    out = {}
    for t in DS:
        fa = RESULTS / t / f"{abl_tag}_test.jsonl"
        if not fa.exists():
            continue
        a = pd.read_json(fa, lines=True)
        m = pd.read_json(RESULTS / t / f"{main_tag}_test.jsonl", lines=True)
        d = pd.concat([m[m.method.isin(["mtg_k", "kmeans"])], a]).drop_duplicates(
            ["seed", "pool", "method", "budget"]
        )
        d = d[d.budget > 0]
        d["acc"] *= 100
        c = d.groupby(["method", "seed"]).acc.mean().unstack(0)
        c = c[c.notna().all(axis=1)]
        if len(c) < 2:
            continue
        r = {"n": int(len(c)), "mean": {k: float(v) for k, v in c.mean().items()}, "diff": {}}
        for k in c:
            if k == "mtg_k":
                continue
            x = c[k] - c["mtg_k"]
            h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
            r["diff"][k] = dict(diff=float(x.mean()), lo=float(x.mean() - h), hi=float(x.mean() + h))
        out[t] = r
        print(
            f"{t:10s} n={r['n']} K={r['mean']['mtg_k']:.2f} "
            + " ".join(
                f"{k}:{v['diff']:+.2f}{'*' if v['hi'] < 0 or v['lo'] > 0 else ''}"
                for k, v in r["diff"].items()
            )
        )
    if out:
        save_json(out, RESULTS / out_name)


print("== 默认设定")
analyze("synabl", "syn_p0", "abl_syn.json")
print("== 每类 5 张真实图")
analyze("synabl5", "syn5_p0", "abl_syn5.json")
