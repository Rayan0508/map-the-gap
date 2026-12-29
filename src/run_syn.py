import os
import argparse, json, time
import numpy as np, torch
from scipy.spatial.distance import cdist
from common import CACHE, RESULTS, TASKS, splits, real_subset, load_data, feat_path
from clf import prep, fit as _fit, accuracy, predict_proba
import select_lib as S, baselines as BL

torch.set_num_threads(4)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def fit(*x, **k):
    return _fit(*x, device=DEV, **k)


p = argparse.ArgumentParser()
p.add_argument("task")
p.add_argument("--seeds", default="0-19")
p.add_argument("--tag", required=True)
p.add_argument("--split", default="test")
p.add_argument("--gen", default="gen")
p.add_argument("--only", default="")
p.add_argument("--no_cv", action="store_true")
p.add_argument("--n_real", type=int, default=0)
p.add_argument(
    "--perseed", action="store_true"
)
a = p.parse_args()
lo, hi = map(int, a.seeds.split("-"))

cfg = TASKS[a.task]
C = len(cfg["classes"])
remap = {c: i for i, c in enumerate(cfg["classes"])}
BUDGETS, WD = cfg["budgets"], 1e-2
F = prep(np.load(feat_path(a.task, "train")))
Ft = prep(np.load(feat_path(a.task, "test")))
_, ytr, _, _ = load_data(a.task)
sp, lab = splits(a.task)
Xe, ye = (F[sp["val"]], lab["val"]) if a.split == "val" else (Ft[sp["test"]], lab["test"])
aux, yc = sp["aux"], lab["aux"]


def pool(v):
    for sub in [a.gen, f"{a.gen}_v{v}"]:
        d = CACHE / a.task / sub
        if not (d / "all.npz").exists():
            continue
        G = np.load(d / "all.npz", mmap_mode="r")
        row = {(int(s), int(vv)): i for i, (s, vv) in enumerate(zip(G["src"], G["var"]))}
        if (int(aux[0]), v) not in row:
            continue
        idx = np.array([row[(int(s), v)] for s in aux])
        return prep(np.load(d / "feat.npy"))[idx], np.load(d / "clip.npy")[idx][
            np.arange(len(aux)), yc
        ].astype(np.float32)
    return None


POOLS = {} if a.perseed else {v: r for v in [0, 1] if (r := pool(v)) is not None}
if not a.perseed:
    _exp_pools = {0} if "turbo" in a.gen else {0, 1}
    if not POOLS or (a.gen in ("gen", "gen_turbo") and set(POOLS) != _exp_pools):
        raise FileNotFoundError(f"Missing required generated pools {_exp_pools} under {CACHE / a.task / a.gen} (found {sorted(POOLS)})")
if a.perseed:
    _d = CACHE / a.task / a.gen
    _G = np.load(_d / "all.npz", mmap_mode="r")
    _GF = prep(np.load(_d / "feat.npy"))
    _GC = np.load(_d / "clip.npy")
    _src = _G["src"] if "src" in _G.files else None
    _seed = _G["seed"] if "seed" in _G.files else None
    _cls = _G["cls"] if "cls" in _G.files else None


def seed_pool(r, seed):
    if _seed is not None:
        rows = np.flatnonzero(_seed == seed)
        cl = _cls[rows].astype(int)
    else:
        rows = np.flatnonzero(np.isin(_src, r))
        cl = np.array([remap[int(ytr[i])] for i in _src[rows]])
    if len(rows) == 0:
        raise ValueError(f'Empty per-seed pool for seed {seed}')
    return _GF[rows], _GC[rows][np.arange(len(rows)), cl].astype(np.float32), cl


def keep_top(score, q):
    k = np.zeros(len(yc), bool)
    for c in range(C):
        ids = np.flatnonzero(yc == c)
        k[ids[np.argsort(-score[ids])[: max(1, int(round(q * len(ids))))]]] = True
    return k


def kcenter(yr, B, ER, EC, mask):
    out = []
    for c in range(C):
        ids = np.flatnonzero((yc == c) & mask)
        q = EC[ids]
        near = cdist(q, ER[yr == c]).min(1)
        sel = []
        for _ in range(min(B, len(ids))):
            j = int(np.argmax(near))
            sel.append(j)
            near = np.minimum(near, cdist(q, q[j : j + 1]).ravel())
            near[sel] = -np.inf
        out += list(ids[sel])
    return np.array(out, int)


def build(Xr, FG, cG, seed):
    ER, EC, _ = S.embed("pca50", Xr, FG, seed)
    dens = np.zeros(len(yc))
    for c in range(C):
        ids = np.flatnonzero(yc == c)
        dens[ids] = -S.knn_dist(EC[ids], EC[ids], k=min(10, len(ids) - 1), exclude_self=True)
    kc = keep_top(cG, 0.9)
    return ER, EC, kc, keep_top(dens, 0.9) & kc


def ours(yr, mp, B):
    ER, EC, kc, trim = mp
    return dict(
        mtg_r=kcenter(yr, B, ER, EC, trim), mtg_k=BL.sel_gap_kmedian(dict(yc=yc, yr=yr), B, ER, EC, kc)
    )


def cv_choice(r_idx, yr, FG, cG, seed):
    rng = np.random.default_rng(seed + 555)
    fold = np.zeros(len(yr), int)
    for c in range(C):
        ids = np.flatnonzero(yr == c)
        fold[rng.permutation(ids)] = np.arange(len(ids)) % 5
    score = {"mtg_r": [], "mtg_k": []}
    for k in range(5):
        tr, ho = fold != k, fold == k
        mp = build(F[r_idx][tr], FG, cG, seed)
        for B in BUDGETS:
            sel = ours(yr[tr], mp, B)
            for m, s in sel.items():
                mdl = fit(np.vstack([F[r_idx][tr], FG[s]]), np.concatenate([yr[tr], yc[s]]), C, wd=WD)
                score[m].append(accuracy(mdl, F[r_idx][ho], yr[ho]))
    return max(score, key=lambda m: np.mean(score[m])), {m: float(np.mean(v)) for m, v in score.items()}


out = RESULTS / a.task / f"{a.tag}_{a.split}.jsonl"
ONLY = set(a.only.split(",")) if a.only else None
for seed in range(lo, hi + 1):
    r = real_subset(a.task, a.n_real or cfg["n_real"], seed)
    Xr = F[r]
    yr = np.array([remap[int(c)] for c in ytr[r]])
    if a.perseed:
        _fg, _cg, yc = seed_pool(r, seed)
        POOLS = {0: (_fg, _cg)}
    base = fit(Xr, yr, C, wd=WD)
    recs = [dict(seed=seed, pool=-1, method="erm", budget=0, acc=accuracy(base, Xe, ye))]
    tr = lambda Xs, ys: accuracy(fit(np.vstack([Xr, Xs]), np.concatenate([yr, ys]), C, wd=WD), Xe, ye)
    for v, (FG, cG) in POOLS.items():
        if not a.no_cv and (ONLY is None or "auto_cv" in ONLY):
            choice, cvs = cv_choice(r, yr, FG, cG, seed)
        ctx = dict(yc=yc, yr=yr, prob_c=predict_proba(base, FG), prob_r=predict_proba(base, Xr))
        ent = -(ctx["prob_c"] * np.log(ctx["prob_c"] + 1e-12)).sum(1)
        conf = ctx["prob_c"][np.arange(len(yc)), yc]
        mp = build(Xr, FG, cG, seed)
        ER, EC = mp[0], mp[1]
        delta = BL.probcover_delta(EC, C, seed) if (ONLY is None or "probcover" in ONLY) else None
        for B in BUDGETS:
            mine = ours(yr, mp, B)
            sel = dict(
                random=lambda: S.sel_random(ctx, B, np.random.default_rng(seed * 1000 + B + 17 * v)),
                entropy=lambda: S.sel_score(ctx, B, ent),
                margin=lambda: BL.sel_margin(ctx, B),
                badge=lambda: BL.sel_badge(ctx, B, EC, seed),
                typiclust=lambda: S.sel_typiclust(ctx, B, EC, seed),
                probcover=lambda: BL.sel_probcover(ctx, B, ER, EC, delta),
                herding=lambda: BL.sel_herding(ctx, B, EC),
                kmeans=lambda: BL.sel_kmeans(ctx, B, EC, seed),
                moderate=lambda: BL.sel_moderate(ctx, B, EC),
                ccs=lambda: BL.sel_ccs(ctx, B, seed),
                actgen=lambda: BL.sel_hard(ctx, B),
                tada=lambda: BL.sel_tada(ctx, B, seed),
                mtg=lambda: kcenter(yr, B, ER, EC, np.ones(len(yc), bool)),
                clipfilter=lambda: S.sel_score(ctx, B, cG),
                conf=lambda: S.sel_score(ctx, B, conf),
                libags=lambda: S.sel_libags(ctx, FG, Xr, budget_cap=B)[0],
                mtg_r=lambda: mine["mtg_r"],
                mtg_k=lambda: mine["mtg_k"],
                kmed_nogap=lambda: BL.sel_gap_kmedian(ctx, B, ER, EC, mp[2], real_precover=False),
                kmed_notrim=lambda: BL.sel_gap_kmedian(ctx, B, ER, EC, None),
                kmed_r=lambda: BL.sel_gap_kmedian(ctx, B, ER, EC, mp[3]),
                kmed_c05=lambda: BL.sel_gap_kmedian(ctx, B, ER, EC, keep_top(cG, 0.95)),
                kmed_c20=lambda: BL.sel_gap_kmedian(ctx, B, ER, EC, keep_top(cG, 0.80)),
            )
            if ONLY is None:
                for _m in ["kmed_nogap", "kmed_notrim", "kmed_r", "kmed_c05", "kmed_c20"]:
                    sel.pop(_m)
            _cv_done = False
            for m, f in sel.items():
                if ONLY is not None and m not in ONLY:
                    continue
                t0 = time.perf_counter()
                s = f()
                dt = time.perf_counter() - t0
                acc = tr(FG[s], yc[s])
                recs.append(dict(seed=seed, pool=v, method=m, budget=B, acc=acc, sel_sec=dt))
                if (
                    m in ("mtg_r", "mtg_k")
                    and not a.no_cv
                    and (ONLY is None or "auto_cv" in ONLY)
                    and m == choice
                ):
                    recs.append(
                        dict(seed=seed, pool=v, method="auto_cv", budget=B, acc=acc, choice=choice, cv=cvs)
                    )
                    _cv_done = True
            if not _cv_done and not a.no_cv and ONLY is not None and "auto_cv" in ONLY:
                _s_cv = mine[choice]
                recs.append(
                    dict(seed=seed, pool=v, method="auto_cv", budget=B, acc=tr(FG[_s_cv], yc[_s_cv]), choice=choice, cv=cvs)
                )
        if ONLY is None or "all" in ONLY:
            recs.append(
                dict(seed=seed, pool=v, method="all", budget=int(np.bincount(yc).max()), acc=tr(FG, yc))
            )
        if ONLY is None or "libags_knee" in ONLY:
            ch = S.sel_libags(ctx, FG, Xr)[0]
            recs.append(
                dict(
                    seed=seed,
                    pool=v,
                    method="libags_knee",
                    budget=-1,
                    acc=tr(FG[ch], yc[ch]),
                    n_sel=int(len(ch)),
                )
            )
    if not POOLS:
        raise RuntimeError(f'POOLS is empty for seed {seed}; refusing to overwrite {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_recs = [d for d in recs if not (ONLY is not None and d["method"] == "erm" and "erm" not in ONLY)]
    if ONLY is not None and out.exists():
        _has_erm = any(json.loads(l).get("seed") == seed and json.loads(l).get("method") == "erm" for l in out.read_text(encoding="utf-8").splitlines() if l.strip())
        if not _has_erm and "erm" not in {d["method"] for d in _write_recs}:
            _write_recs = [recs[0]] + _write_recs
    elif ONLY is not None and not out.exists() and "erm" not in {d["method"] for d in _write_recs}:
        _write_recs = [recs[0]] + _write_recs
    _new_keys = {(d["seed"], d.get("pool", 0), d["method"], d["budget"]) for d in _write_recs}
    _prev = []
    if out.exists():
        for _l in out.read_text(encoding="utf-8").splitlines():
            if not _l.strip():
                continue
            _row = json.loads(_l)
            if ONLY is None and _row.get("seed") == seed:
                continue
            if (_row.get("seed"), _row.get("pool", 0), _row.get("method"), _row.get("budget")) in _new_keys:
                continue
            _prev.append(_l)
    _tmp = out.with_suffix(f".jsonl.{os.getpid()}.tmp")
    _tmp.write_text("\n".join(_prev + [json.dumps(d) for d in _write_recs]) + "\n", encoding="utf-8")
    os.replace(_tmp, out)
    print("seed", seed, flush=True)
