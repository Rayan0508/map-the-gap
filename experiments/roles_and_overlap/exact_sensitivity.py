from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/roles_and_overlap"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_ROOT)
import sys, runpy, json, hashlib
import numpy as np, pandas as pd, torch
import common
import select_lib as S, baselines as BL
from clf import fit, predict_proba

BASE16 = [
    "random", "conf", "entropy", "margin", "clipfilter",
    "ccs", "mtg", "moderate", "typiclust", "probcover", "herding", "kmeans",
    "actgen", "tada", "libags", "badge",
]

d = sys.argv[1]
keep_file = _OUT / f"keep_{d}.npy"
if not keep_file.exists():
    raise FileNotFoundError(f"Missing {keep_file}; run experiments/roles_and_overlap/audit_reserve.py first.")
keep = np.load(keep_file)
x, y, t, l = common.load_data(d)
h = lambda img: hashlib.sha256(np.ascontiguousarray(img).tobytes()).digest()
tr = {}
for i, img in enumerate(x):
    tr.setdefault(h(img), []).append(i)
sp, _ = common.splits(d)
chk = []
for j in sp["test"]:
    rows = tr.get(h(t[j]), [])
    chk.append(not rows)
    if rows:
        assert all(np.array_equal(x[i], t[j]) for i in rows)
chk = np.asarray(chk, dtype=bool)
assert np.array_equal(keep, chk)
print(d, len(keep), int((~keep).sum()), flush=True)
if bool(keep.all()):
    raise SystemExit(0)

syn5_path = _ROOT / "results" / d / "syn5_p0_test.jsonl"
if syn5_path.exists():
    raw_rows = [json.loads(line) for line in syn5_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    dedup = {}
    for r_item in raw_rows:
        dedup[(r_item["method"], r_item["seed"], r_item.get("pool", 0), r_item["budget"])] = r_item
    syn_df = pd.DataFrame(list(dedup.values()))
    leader = str(syn_df[syn_df.method.isin(BASE16)].groupby("method").acc.mean().idxmax())
else:
    leader = "kmeans" if d == "cifar100" else "herding"

sys.argv = ["run_syn.py", d, "--seeds", "1-0", "--tag", "unused"]
a = runpy.run_path(str(_ROOT / "src/run_syn.py"))
torch.set_num_threads(2)
F, aux, yc, C = [a[k] for k in ("F", "aux", "yc", "C")]
out_path = _OUT / f"clean_{d}.jsonl"
tmp_path = out_path.with_suffix(f".jsonl.{_os.getpid()}.tmp")
lines = []
for seed in range(20):
    r = common.real_subset(d, 5, seed)
    Xr = F[r]
    yr = np.array([a["remap"][int(c)] for c in y[r]])
    need_base = leader in ("conf", "entropy", "margin", "ccs", "actgen", "tada", "libags", "badge")
    base = fit(Xr, yr, C, wd=0.01) if need_base else None
    for v, (fg, cg) in a["POOLS"].items():
        er, ec, _ = S.embed("pca50", Xr, fg, seed)
        gate = a["keep_top"](cg, 0.9)
        ctx = dict(yc=yc, yr=yr)
        if base is not None:
            ctx["prob_c"] = predict_proba(base, fg)
            ctx["prob_r"] = predict_proba(base, Xr)
        delta = BL.probcover_delta(ec, C, seed) if leader == "probcover" else None
        for B in a["BUDGETS"]:
            methods = {"mtg_k": BL.sel_gap_kmedian(ctx, B, er, ec, gate)}
            if leader == "random":
                methods[leader] = S.sel_random(ctx, B, np.random.default_rng(seed * 1000 + B + 17 * v))
            elif leader == "entropy":
                ent = -(ctx["prob_c"] * np.log(ctx["prob_c"] + 1e-12)).sum(1)
                methods[leader] = S.sel_score(ctx, B, ent)
            elif leader == "margin":
                methods[leader] = BL.sel_margin(ctx, B)
            elif leader == "badge":
                methods[leader] = BL.sel_badge(ctx, B, ec, seed)
            elif leader == "typiclust":
                methods[leader] = S.sel_typiclust(ctx, B, ec, seed)
            elif leader == "probcover":
                methods[leader] = BL.sel_probcover(ctx, B, er, ec, delta)
            elif leader == "herding":
                methods[leader] = BL.sel_herding(ctx, B, ec)
            elif leader == "kmeans":
                methods[leader] = BL.sel_kmeans(ctx, B, ec, seed)
            elif leader == "moderate":
                methods[leader] = BL.sel_moderate(ctx, B, ec)
            elif leader == "ccs":
                methods[leader] = BL.sel_ccs(ctx, B, seed)
            elif leader == "actgen":
                methods[leader] = BL.sel_hard(ctx, B)
            elif leader == "tada":
                methods[leader] = BL.sel_tada(ctx, B, seed)
            elif leader == "mtg":
                methods[leader] = a["kcenter"](yr, B, er, ec, np.ones(len(yc), bool))
            elif leader == "clipfilter":
                methods[leader] = S.sel_score(ctx, B, cg)
            elif leader == "conf":
                conf = ctx["prob_c"][np.arange(len(yc)), yc]
                methods[leader] = S.sel_score(ctx, B, conf)
            elif leader == "libags":
                methods[leader] = S.sel_libags(ctx, fg, Xr, budget_cap=B)[0]
            else:
                raise ValueError(leader)
            for key, s in methods.items():
                model = fit(np.vstack([Xr, fg[s]]), np.r_[yr, yc[s]], C, wd=0.01)
                ok = predict_proba(model, a["Xe"]).argmax(1) == a["ye"]
                lines.append(json.dumps(dict(seed=seed, pool=v, method=key, budget=B, acc=float(ok.mean()), clean=float(ok[keep].mean()))))
    print(seed, flush=True)
tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
_os.replace(tmp_path, out_path)
print("done", out_path, flush=True)
