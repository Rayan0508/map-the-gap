import os, re, sys, glob
import numpy as np
from common import CACHE, save_json

task = sys.argv[1]
d = CACHE / task / (sys.argv[2] if len(sys.argv) > 2 else "gen")
n_req = int(sys.argv[3]) if len(sys.argv) > 3 else None
files = sorted(glob.glob(str(d / "shard*of*.npz")))
if not files:
    raise FileNotFoundError(f"No shard files in {d}")
groups = {}
for f in files:
    m = re.search(r"shard(\d+)of(\d+)\.npz$", os.path.basename(f))
    if not m:
        continue
    k_i, n_i = int(m.group(1)), int(m.group(2))
    groups.setdefault(n_i, {})[k_i] = f
if n_req is not None:
    if n_req not in groups:
        raise ValueError(f"Requested {n_req} shards, available groups: {sorted(groups)}")
    chosen_n = n_req
else:
    if len(groups) != 1:
        raise ValueError(f"Ambiguous shard denominators {sorted(groups)} in {d}; remove stale shards or pass shard count explicitly.")
    chosen_n = next(iter(groups))
chosen_map = groups[chosen_n]
if set(chosen_map) != set(range(chosen_n)):
    raise ValueError(f"Incomplete shards for denominator {chosen_n}: got {sorted(chosen_map)}")
ordered = [chosen_map[k] for k in range(chosen_n)]
parts = [np.load(f) for f in ordered]
try:
    cat = {
        k: np.concatenate([p[k] for p in parts])
        for k in ["src", "var", "im32", "im128", "sec_per_img"]
        if k in parts[0].files
    }
finally:
    for p in parts:
        p.close()
pairs = list(zip(cat["src"].tolist(), cat["var"].tolist()))
if len(set(pairs)) != len(pairs):
    raise ValueError(f"Duplicate (src, var) entries found when merging {d}")
uniq_vars = sorted(set(cat["var"].tolist()))
base_srcs = set(cat["src"][cat["var"] == uniq_vars[0]].tolist())
for v_chk in uniq_vars[1:]:
    if set(cat["src"][cat["var"] == v_chk].tolist()) != base_srcs:
        raise ValueError(f"Inconsistent source coverage across variants {uniq_vars} in {d}; clean stale shards and regenerate.")
tmp_all = d / f"all.{os.getpid()}.tmp.npz"
np.savez(tmp_all, **cat)
os.replace(tmp_all, d / "all.npz")
save_json(dict(n=int(len(cat["src"])), mean_sec_per_img=float(cat["sec_per_img"].mean())), d / "timing.json")
print(len(cat["src"]), cat["sec_per_img"].mean())
