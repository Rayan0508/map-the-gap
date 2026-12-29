import numpy as np, pandas as pd
from common import RESULTS, save_json

DS = ["cifar10", "eurosat", "pets", "dtd", "food101", "cifar100"]
A = {}
for t in DS:
    d = pd.read_json(RESULTS / t / "syn_p0_test.jsonl", lines=True).drop_duplicates(
        ["seed", "pool", "method", "budget"]
    )
    d = d[(d.budget > 0) & ~d.method.isin(["erm", "all", "auto_cv"])]
    A[t] = d.groupby(["method", "seed"]).acc.mean().unstack(0) * 100
rng = np.random.default_rng(0)
R = 2000
methods = list(A[DS[0]].columns)
reg = {m: [] for m in methods}
for _ in range(R):
    sh = {m: [] for m in methods}
    for t in DS:
        idx = rng.integers(0, len(A[t]), len(A[t]))
        mu = A[t].iloc[idx].mean()
        best = mu.max()
        for m in methods:
            sh[m].append(best - mu[m])
    for m in methods:
        reg[m].append(max(sh[m]))
out = {
    m: dict(mean=float(np.mean(v)), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)))
    for m, v in reg.items()
}
k = np.array(reg["mtg_k"])
out["p_mtgk_smaller"] = {m: float((k < np.array(reg[m])).mean()) for m in methods if m != "mtg_k"}
for m in sorted(methods, key=lambda m: out[m]["mean"])[:6]:
    print(
        f"{m:10s} worst-case shortfall {out[m]['mean']:.2f} [{out[m]['lo']:.2f}, {out[m]['hi']:.2f}]  P(MtG-K smaller)={out['p_mtgk_smaller'].get(m, float('nan')):.3f}"
    )
save_json(out, RESULTS / "regret_bootstrap.json")
