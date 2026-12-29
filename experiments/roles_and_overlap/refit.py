from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/roles_and_overlap"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_OUT)
from role_inputs import common, tasks, build, features_for_scoring
from pathlib import Path as P
from types import SimpleNamespace
import sys, inspect, ast, json, time
import numpy as np, pandas as pd, torch
from scipy.spatial.distance import cdist
from clf import fit, predict_proba, prep
import baselines as BL, select_lib as S

torch.set_num_threads(1)
BASE16 = [
    "random", "conf", "entropy", "margin", "clipfilter",
    "ccs", "mtg", "moderate", "typiclust", "probcover", "herding", "kmeans",
    "actgen", "tada", "libags", "badge",
]

stage, task = sys.argv[1:3]
first, last = map(int, sys.argv[3:])
assert stage in ("select", "score") and task in tasks and 0 <= first < last <= 20

syn5_file = _ROOT / "results" / task / "syn5_p0_test.jsonl"
if syn5_file.exists():
    raw_rows = [json.loads(line) for line in syn5_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    dedup = {}
    for r in raw_rows:
        dedup[(r["method"], r["seed"], r.get("pool", 0), r["budget"])] = r
    df_main = pd.DataFrame(list(dedup.values()))
    sub_main = df_main[df_main.method.isin(BASE16)].groupby("method").acc.mean()
    assert len(sub_main) == 16
    best = str(sub_main.idxmax())
else:
    best = dict(zip(tasks, ["kmeans", "probcover", "mtg", "herding", "herding", "kmeans"]))[task]

params, C, y, sp, lab, xtrain, pools = build(task)
yc = lab["aux"]
budgets = params["budgets"]
clip_scores = {}

if stage == "select":
    source = inspect.getsource(BL.sel_kmeans)
    assert source.count("n_init=1,") == 1
    scope = vars(BL).copy()
    exec(source.replace("n_init=1,", "n_init=10,"), scope)
    k10 = scope["sel_kmeans"]
    old = ast.parse((_ROOT / "src/run_syn.py").read_text(encoding="utf-8"))
    helper = [n for n in old.body if isinstance(n, ast.FunctionDef) and n.name == "kcenter"]
    assert len(helper) == 1
    exec(compile(ast.Module(body=helper, type_ignores=[]), "src/run_syn.py", "exec"))
    if best == "clipfilter":
        p_defs = [n for n in old.body if isinstance(n, ast.FunctionDef) and n.name == "pool"]
        assert len(p_defs) == 1
        p_frame = dict(a=SimpleNamespace(task=task, gen="gen"), aux=sp["aux"], C=C, yc=yc, CACHE=common.CACHE, np=np, prep=prep)
        exec(compile(ast.Module(body=p_defs, type_ignores=[]), "src/run_syn.py", "exec"), p_frame)
        for v in (0, 1):
            clip_scores[v] = p_frame["pool"](v)[1]
    dest = P("refit_picks")
else:
    assert len(list(P("refit_picks").glob("*.npz"))) > 0
    t, yt = features_for_scoring(task, sp, lab)
    dest = P("refit_correct")

dest.mkdir(exist_ok=True)
start = time.monotonic()
expected_keys = 16 if best == "random" else 24
need_base = best in ("conf", "entropy", "margin", "ccs", "actgen", "tada", "libags", "badge")

for seed in range(first, last):
    name = f"{task}-{seed:02}.npz"
    with np.load(P("choices") / name) as z:
        support = z["support"]
        assert np.array_equal(support, common.real_subset(task, 5, seed))
        out = {}
        yr = y[support]
        if stage == "select":
            Xr = xtrain[support]
            base = fit(Xr, yr, C, wd=0.01, device="cpu") if need_base else None
            for v, (pool_feat, gate) in pools.items():
                assert np.array_equal(gate, z[f"gate{v}"])
                er, ec, _ = S.embed("pca50", Xr, pool_feat, seed)
                ctx = dict(yc=yc, yr=yr)
                if base is not None:
                    ctx["prob_c"] = predict_proba(base, pool_feat)
                    ctx["prob_r"] = predict_proba(base, Xr)
                delta = BL.probcover_delta(ec, C, seed) if best == "probcover" else None
                ig = np.flatnonzero(gate)
                for b in budgets:
                    rng = np.random.default_rng(seed * 1000 + b + 17 * v)
                    selection = {"random": S.sel_random(ctx, b, rng)}
                    if best != "random":
                        if best == "kmeans":
                            s = BL.sel_kmeans(ctx, b, ec, seed)
                        elif best == "probcover":
                            s = BL.sel_probcover(ctx, b, er, ec, delta)
                        elif best == "herding":
                            s = BL.sel_herding(ctx, b, ec)
                        elif best == "mtg":
                            s = kcenter(yr, b, er, ec, np.ones(len(yc), bool))
                        elif best == "typiclust":
                            s = S.sel_typiclust(ctx, b, ec, seed)
                        elif best == "moderate":
                            s = BL.sel_moderate(ctx, b, ec)
                        elif best == "clipfilter":
                            s = S.sel_score(ctx, b, clip_scores[v])
                        elif best == "entropy":
                            ent = -(ctx["prob_c"] * np.log(ctx["prob_c"] + 1e-12)).sum(1)
                            s = S.sel_score(ctx, b, ent)
                        elif best == "conf":
                            conf = ctx["prob_c"][np.arange(len(yc)), yc]
                            s = S.sel_score(ctx, b, conf)
                        elif best == "margin":
                            s = BL.sel_margin(ctx, b)
                        elif best == "badge":
                            s = BL.sel_badge(ctx, b, ec, seed)
                        elif best == "ccs":
                            s = BL.sel_ccs(ctx, b, seed)
                        elif best == "actgen":
                            s = BL.sel_hard(ctx, b)
                        elif best == "tada":
                            s = BL.sel_tada(ctx, b, seed)
                        elif best == "libags":
                            s = S.sel_libags(ctx, pool_feat, Xr, budget_cap=b)[0]
                        else:
                            raise ValueError(best)
                        selection[best] = s
                    if b in budgets[:2]:
                        selection["kmeans10"] = k10(ctx, b, ec, seed)
                        selection["kmeans10_gate"] = ig[k10(dict(yc=yc[ig], yr=yr), b, ec[ig], seed)]
                        assert gate[selection["kmeans10_gate"]].all()
                    for m, p in selection.items():
                        assert len(set(p)) == len(p) == b * C and (np.bincount(yc[p]) == b).all()
                        assert np.min(p) >= 0 and np.max(p) < 65536
                        out[f"{v}_{m}_{b}"] = np.asarray(p, dtype=np.uint16)
        else:
            with np.load(P("refit_picks") / name) as w:
                for k, idx in w.items():
                    poolno, _ = k.split("_", 1)
                    pool_feat = pools[int(poolno)][0]
                    x = np.vstack([xtrain[support], pool_feat[idx]])
                    target = np.r_[yr, yc[idx]]
                    assert (np.bincount(target) == int(k.rsplit("_", 1)[1]) + 5).all()
                    fitted = fit(x, target, C, wd=0.01, device="cpu")
                    pred = predict_proba(fitted, t)
                    assert np.isfinite(pred).all() and pred.shape == (len(t), C)
                    out[k] = np.packbits(pred.argmax(1) == yt)
        assert len(out) == expected_keys
        tmp_out = dest / f"{name}.{_os.getpid()}.tmp.npz"
        np.savez_compressed(tmp_out, **out)
        _os.replace(tmp_out, dest / name)
    print(stage, task, seed, len(out), round(time.monotonic() - start, 2), flush=True)
