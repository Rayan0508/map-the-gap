import sys
import json
import numpy as np, torch
from common import RESULTS, TASKS, CACHE, splits, real_subset, load_data, feat_path, save_json
from clf import prep, fit, predict_proba
from scipy.spatial.distance import cdist
import select_lib as S, baselines as BL

DEV = "cuda" if torch.cuda.is_available() else "cpu"

SYN = "--syn" in sys.argv
OUTF = RESULTS / ("mechanism_syn.json" if SYN else "mechanism_r.json")
out = json.load(open(OUTF)) if OUTF.exists() else {}
for task in [x for x in sys.argv[1:] if not x.startswith("--")]:
    cfg = TASKS[task]
    C = len(cfg["classes"])
    remap = {c: i for i, c in enumerate(cfg["classes"])}
    F = prep(np.load(feat_path(task, "train")))
    _, ytr, _, _ = load_data(task)
    sp, lab = splits(task)
    aux, yaux = sp["aux"], lab["aux"]
    FA = F[aux]
    pT = np.load(CACHE / task / "clip_zs_aux.npy")[np.arange(len(aux)), yaux]
    if SYN:
        G = np.load(CACHE / task / "gen" / "all.npz", mmap_mode="r")
        row = {(int(s_), int(v)): i for i, (s_, v) in enumerate(zip(G["src"], G["var"]))}
        gi = np.array([row[(int(s_), 0)] for s_ in aux])
        FA = prep(np.load(CACHE / task / "gen" / "feat.npy"))[gi]
        pT = np.load(CACHE / task / "gen" / "clip.npy")[gi][np.arange(len(aux)), yaux].astype(np.float32)
    probe = fit(F[sp["pool"]], lab["pool"], C, wd=1e-3, device=DEV)
    agree = predict_proba(probe, FA).argmax(1) == yaux
    B = cfg["budgets"][1]
    rows = {m: [] for m in ["random", "mtg", "mtg_r", "mtg_k", "kmeans", "removed"]}
    for seed in range(20):
        r = real_subset(task, cfg["n_real"], seed)
        Xr = F[r]
        yr = np.array([remap[int(c)] for c in ytr[r]])
        ER, EC, _ = S.embed("pca50", Xr, FA, seed)
        nov = np.zeros(len(aux))
        keepd = np.zeros(len(aux), bool)
        keepc = np.zeros(len(aux), bool)
        for c in range(C):
            ids = np.flatnonzero(yaux == c)
            d = cdist(EC[ids], ER[yr == c]).min(1)
            nov[ids] = d.argsort().argsort() / (len(ids) - 1)
            kd = S.knn_dist(EC[ids], EC[ids], k=min(10, len(ids) - 1), exclude_self=True)
            n = int(round(0.9 * len(ids)))
            keepd[ids[np.argsort(kd)[:n]]] = True
            keepc[ids[np.argsort(-pT[ids])[:n]]] = True
        mask = keepd & keepc

        def kc(m):
            o = []
            for c in range(C):
                ids = np.flatnonzero((yaux == c) & m)
                q = EC[ids]
                near = cdist(q, ER[yr == c]).min(1)
                sel = []
                for _ in range(min(B, len(ids))):
                    j = int(np.argmax(near))
                    sel.append(j)
                    near = np.minimum(near, cdist(q, q[j : j + 1]).ravel())
                    near[sel] = -np.inf
                o += list(ids[sel])
            return np.array(o)

        ctx = dict(yc=yaux, yr=yr)
        sels = dict(
            random=S.sel_random(dict(yc=yaux), B, np.random.default_rng(seed * 1000 + B)),
            mtg=kc(np.ones(len(aux), bool)),
            mtg_r=kc(mask),
            mtg_k=BL.sel_gap_kmedian(ctx, B, ER, EC, keepc),
            kmeans=BL.sel_kmeans(ctx, B, EC, seed),
            removed=np.flatnonzero(~mask),
        )
        for m, s in sels.items():
            rows[m].append(
                dict(
                    probe=agree[s].mean(),
                    clip=pT[s].mean(),
                    novelty=nov[s].mean(),
                    in_removed=float((~mask[s]).mean()),
                )
            )
    out[task] = {m: {k: float(np.mean([x[k] for x in v])) for k in v[0]} for m, v in rows.items()}
    out[task]["B"] = B
    out[task]["pool_probe_agreement"] = float(agree.mean())
    print(task, "B", B, "pool probe agr %.3f" % agree.mean())
    for m in ["random", "mtg", "mtg_r", "mtg_k", "kmeans", "removed"]:
        print(f"  {m:8s}", "  ".join(f"{k}={v:.3f}" for k, v in out[task][m].items()))
save_json(out, OUTF)
