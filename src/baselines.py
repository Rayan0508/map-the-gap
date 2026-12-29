import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from select_lib import per_class


def sel_margin(ctx, budget):
    s = np.sort(ctx["prob_c"], 1)
    score = -(s[:, -1] - s[:, -2])
    out = []
    for c, ids, n in per_class(ctx["yc"], budget):
        out += list(ids[np.argsort(-score[ids], kind="stable")[:n]])
    return np.array(out, int)


def sel_badge(ctx, budget, EC, seed):
    rng = np.random.default_rng(seed)
    P = ctx["prob_c"].copy()
    P[np.arange(len(P)), ctx["yc"]] -= 1.0
    out = []
    for c, ids, n in per_class(ctx["yc"], budget):
        G = (P[ids][:, :, None] * EC[ids][:, None, :]).reshape(len(ids), -1)
        n = min(n, len(ids))
        sel = [int(np.argmax((G**2).sum(1)))]
        d2 = ((G - G[sel[0]]) ** 2).sum(1)
        while len(sel) < n:
            pr = d2 / d2.sum() if d2.sum() > 0 else np.ones(len(ids)) / len(ids)
            j = int(rng.choice(len(ids), p=pr))
            sel.append(j)
            d2 = np.minimum(d2, ((G - G[j]) ** 2).sum(1))
            d2[sel] = 0
        out += list(ids[sel])
    return np.array(out, int)


def probcover_delta(EC, n_clusters, seed, alpha=0.95):
    lab = KMeans(n_clusters=n_clusters, n_init=1, random_state=seed).fit_predict(EC)
    sub = np.random.default_rng(seed).choice(len(EC), min(3000, len(EC)), replace=False)
    D = cdist(EC[sub], EC)
    same = lab[sub][:, None] == lab[None, :]
    best = None
    for q in np.linspace(0.01, 0.5, 50):
        delta = float(np.quantile(D, q))
        ball = D <= delta
        pure = np.all(~ball | same, axis=1).mean()
        if pure >= alpha:
            best = delta
        else:
            break
    return best if best is not None else float(np.quantile(D, 0.01))


def sel_probcover(ctx, budget, ER, EC, delta):
    out = []
    for c, ids, n in per_class(ctx["yc"], budget):
        q = EC[ids]
        A = cdist(q, q) <= delta
        covered = (cdist(q, ER[ctx["yr"] == c]) <= delta).any(1)
        sel = []
        for _ in range(min(n, len(ids))):
            gain = (A & ~covered[None, :]).sum(1).astype(float)
            gain[sel] = -1
            j = int(np.argmax(gain))
            sel.append(j)
            covered |= A[j]
        out += list(ids[sel])
    return np.array(out, int)


def sel_herding(ctx, budget, EC):
    out = []
    for c, ids, n in per_class(ctx["yc"], budget):
        q = EC[ids]
        mu = q.mean(0)
        s = np.zeros_like(mu)
        sel = []
        for k in range(min(n, len(ids))):
            d = np.linalg.norm(mu - (s + q) / (k + 1), axis=1)
            d[sel] = np.inf
            j = int(np.argmin(d))
            sel.append(j)
            s += q[j]
        out += list(ids[sel])
    return np.array(out, int)


def sel_kmeans(ctx, budget, EC, seed):
    out = []
    for c, ids, n in per_class(ctx["yc"], budget):
        q = EC[ids]
        n = min(n, len(ids))
        km = KMeans(n_clusters=n, n_init=1, random_state=seed).fit(q)
        D = cdist(km.cluster_centers_, q)
        sel = []
        for k in range(n):
            d = D[k].copy()
            d[sel] = np.inf
            sel.append(int(np.argmin(d)))
        out += list(ids[sel])
    return np.array(out, int)


def sel_moderate(ctx, budget, EC):
    out = []
    for c, ids, n in per_class(ctx["yc"], budget):
        d = np.linalg.norm(EC[ids] - EC[ids].mean(0), axis=1)
        out += list(ids[np.argsort(np.abs(d - np.median(d)), kind="stable")[:n]])
    return np.array(out, int)


def sel_ccs(ctx, budget, seed, beta=0.1, strata=10):
    rng = np.random.default_rng(seed)
    P = ctx["prob_c"].copy()
    P[np.arange(len(P)), ctx["yc"]] -= 1.0
    score = np.linalg.norm(P, axis=1)
    out = []
    for c, ids, n in per_class(ctx["yc"], budget):
        keep = ids[np.argsort(score[ids])[: int(np.ceil((1 - beta) * len(ids)))]]
        s = score[keep]
        edges = np.linspace(s.min(), s.max() + 1e-12, strata + 1)
        bins = [list(keep[(s >= edges[k]) & (s < edges[k + 1])]) for k in range(strata)]
        bins = [b for b in bins if b]
        n = min(n, len(keep))
        sel = []
        while len(sel) < n:
            bins.sort(key=len)
            share = (n - len(sel)) // len(bins) or 1
            b = bins.pop(0)
            take = rng.choice(len(b), min(share, len(b)), replace=False)
            sel += [b[i] for i in take]
            rest = [b[i] for i in range(len(b)) if i not in set(take)]
            if rest:
                bins.append(rest)
        out += sel[:n]
    return np.array(out, int)


def post_top(yc_pool, budget, score):
    out = []
    for c in np.unique(yc_pool):
        ids = np.flatnonzero(yc_pool == c)
        out += list(ids[np.argsort(-score[ids], kind="stable")[:budget]])
    return np.array(out, int)


def sel_gap_kmedian(ctx, budget, ER, EC, cand=None, real_precover=True):
    out = []
    for c, ids, n in per_class(ctx["yc"], budget):
        q = EC[ids]
        D = cdist(q, q)
        cur = cdist(q, ER[ctx["yr"] == c]).min(1) if real_precover else np.full(len(ids), D.max() + 1.0)
        ok = np.ones(len(ids), bool) if cand is None else cand[ids].copy()
        sel = []
        for _ in range(min(n, int(ok.sum()))):
            gain = np.maximum(cur[:, None] - D, 0).sum(0)
            gain[~ok] = -np.inf
            j = int(np.argmax(gain))
            sel.append(j)
            ok[j] = False
            cur = np.minimum(cur, D[:, j])
        out += list(ids[sel])
    return np.array(out, int)


def sel_hard(ctx, budget):
    p = ctx["prob_c"][np.arange(len(ctx["yc"])), ctx["yc"]]
    out = []
    for c, ids, n in per_class(ctx["yc"], budget):
        out += list(ids[np.argsort(p[ids], kind="stable")[:n]])
    return np.array(out, int)


def sel_tada(ctx, budget, seed):
    rng = np.random.default_rng(seed)
    P = ctx["prob_c"]
    loss = -np.log(P[np.arange(len(P)), ctx["yc"]] + 1e-12)
    out = []
    for c, ids, n in per_class(ctx["yc"], budget):
        lab = (
            KMeans(n_clusters=2, n_init=3, random_state=seed).fit_predict(P[ids])
            if len(ids) > 2
            else np.zeros(len(ids), int)
        )
        hard = int(np.argmax([loss[ids][lab == k].mean() if (lab == k).any() else -1 for k in (0, 1)]))
        a, b = ids[lab == hard], ids[lab != hard]
        n = min(n, len(ids))
        pick = list(rng.choice(a, min(n, len(a)), replace=False))
        if len(pick) < n:
            pick += list(rng.choice(b, n - len(pick), replace=False))
        out += pick
    return np.array(out, int)
