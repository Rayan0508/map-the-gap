from pathlib import Path
import os, sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/paired_and_external"
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

rows = []
raw_masks = []
for start in [0, 5, 10, 15]:
    df = pd.read_json(ROOT / f"results/cifar10/external{start}_test.jsonl", lines=True, precise_float=True)
    assert df.shape[0] == 245 and sorted(df.seed.unique()) == list(range(start, start + 5))
    ok = np.unpackbits(np.fromfile(OUT / f"external{start}.bin", dtype=np.uint8)).reshape(-1, 2000)
    assert np.allclose(ok.mean(1), df.acc)
    rows.append(pd.DataFrame(ok, index=pd.MultiIndex.from_frame(df[["seed", "method", "pool", "budget"]])))
    for k, r in enumerate(df.itertuples()):
        raw_masks.append((r.seed, r.method, r.pool, r.budget, ok[k]))

y = np.load(ROOT / "data/cifar101_labels.npy")
assert np.array_equal(np.bincount(y), [200] * 10)
rng = np.random.default_rng(1612)
st_mult = rng.multinomial(20, np.ones(20) / 20, 10000)
wt_mult = np.zeros((10000, 2000), np.int16)
for label in range(10):
    wt_mult[:, y == label] = rng.multinomial(200, np.ones(200) / 200, 10000)


def outcomes(method_key):
    arr = []
    for i in range(20):
        q = [r for r in raw_masks if r[0] == i and r[1] == method_key]
        arr.append(np.mean([r[4] for r in q], axis=0))
    return np.stack(arr) * 100.0


base = outcomes("mtg_k")
csv_lines = []
for k in ["random", "kmeans", "probcover", "kmed_nogap", "kmed_notrim", "erm"]:
    b = outcomes(k)
    d = base - b
    t_res = stats.ttest_rel(base.mean(1), b.mean(1))
    r_boot = np.empty(10000)
    for i in range(0, 10000, 100):
        r_boot[i : i + 100] = np.einsum("ij,ij->i", st_mult[i : i + 100] @ d, wt_mult[i : i + 100]) / (20 * 2000)
    csv_lines.append([k, b.mean(), d.mean(), *t_res.confidence_interval(0.95), *np.quantile(r_boot, [0.025, 0.975])])

dt = pd.DataFrame(csv_lines, columns="comparator pct delta lower upper joint_low joint_high".split())
dt.to_csv(OUT / "cifar101.csv", index=False)
print(dt.round(4).to_string(index=False), flush=True)
