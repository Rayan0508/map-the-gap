import time
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans


def embed(space, R, C, seed):
    t0 = time.perf_counter()
    X = np.vstack([R, C])
    if space == "raw":
        E = X
    elif space.startswith("pca"):
        d = int(space[3:] or 50)
        E = PCA(n_components=min(d, len(X) - 1), random_state=seed).fit_transform(X)
    else:
        raise ValueError(space)
    return E[: len(R)], E[len(R) :], time.perf_counter() - t0


def bandwidth(P, k=10):
    k = min(k, len(P) - 1)
    d, _ = NearestNeighbors(n_neighbors=k + 1).fit(P).kneighbors(P)
    return float(np.median(d[:, k])) + 1e-12


def coverage_greedy(K_uc, K_ur, w, budget):
    cov = K_ur.max(1) if K_ur.shape[1] else np.zeros(len(w))
    cov = cov.astype(np.float64)
    chosen, avail = [], np.ones(K_uc.shape[1], bool)
    for _ in range(min(budget, K_uc.shape[1])):
        gain = (np.maximum(K_uc - cov[:, None], 0) * w[:, None]).sum(0)
        gain[~avail] = -np.inf
        j = int(np.argmax(gain))
        chosen.append(j)
        avail[j] = False
        cov = np.maximum(cov, K_uc[:, j])
    return np.array(chosen, int)


def gauss(A, B, s):
    return np.exp(-cdist(A, B, "sqeuclidean") / (2 * s * s))


def boundary_weight(prob, prob_real):
    srt = np.sort(prob, 1)
    margin = srt[:, -1] - srt[:, -2]
    tau = max(0.05, float(np.quantile(margin, 0.25)))
    a = np.exp(-(margin**2) / (2 * tau**2))
    ent = -(prob * np.log(prob + 1e-12)).sum(1) / np.log(prob.shape[1])
    return a * ent, a


def per_class(yc, budget):
    for c in np.unique(yc):
        yield c, np.flatnonzero(yc == c), (budget if np.isscalar(budget) else budget[int(c)])


def sel_random(ctx, budget, rng):
    out = []
    for c, ids, n in per_class(ctx["yc"], budget):
        out += list(rng.choice(ids, min(n, len(ids)), replace=False))
    return np.array(out, int)


def sel_score(ctx, budget, score):
    out = []
    for c, ids, n in per_class(ctx["yc"], budget):
        out += list(ids[np.argsort(-score[ids], kind="stable")[:n]])
    return np.array(out, int)


def knn_dist(E_q, E_ref, k=10, exclude_self=False):
    k = min(k, len(E_ref) - int(exclude_self))
    d, _ = NearestNeighbors(n_neighbors=k + int(exclude_self)).fit(E_ref).kneighbors(E_q)
    return d[:, int(exclude_self) :].mean(1)


def sel_typiclust(ctx, budget, EC, seed):
    out = []
    for c, ids, n in per_class(ctx["yc"], budget):
        q = EC[ids]
        n = min(n, len(ids))
        lab = KMeans(n_clusters=n, n_init=1, random_state=seed).fit_predict(q)
        typ = 1.0 / (knn_dist(q, q, k=min(20, len(q) - 1), exclude_self=True) + 1e-12)
        for k in range(n):
            m = np.flatnonzero(lab == k)
            out.append(ids[m[np.argmax(typ[m])]])
    return np.array(out, int)


def sel_libags(ctx, EC_feat, ER_feat, budget_cap=None):
    prob, yc, yr = ctx["prob_c"], ctx["yc"], ctx["yr"]
    B, a = boundary_weight(prob, ctx["prob_r"])
    chosen, counts = [], {}
    for c in np.unique(yc):
        ids = np.flatnonzero(yc == c)
        q = EC_feat[ids]
        t = ER_feat[yr == c]
        rad = knn_dist(t, t, k=min(10, len(t) - 1), exclude_self=True)
        s_real = float(np.median(rad)) + 1e-12
        bsup = np.exp(
            -np.maximum(knn_dist(q, t, k=min(10, len(t))) / (np.quantile(rad, 0.95) + 1e-12) - 1, 0) ** 2
        )
        cover = gauss(q, t, s_real).sum(1)
        r = B[ids] * bsup
        nreal = len(t)
        lo, hi = 1e-15, 1e6
        for _ in range(80):
            mid = np.sqrt(lo * hi)
            if np.maximum(np.sqrt(r / mid) - cover, 0).sum() > nreal:
                lo = mid
            else:
                hi = mid
        v = np.maximum(np.sqrt(r / hi) - cover, 0) * bsup
        s = bandwidth(q)
        K = gauss(q, q, s)
        order = coverage_greedy(K, np.zeros((len(q), 0)), v, len(q))
        cov = np.zeros(len(q))
        gains = []
        for j in order:
            gains.append(float((np.maximum(K[:, j] - cov, 0) * v).sum()))
            cov = np.maximum(cov, K[:, j])
        gains = np.array(gains)
        if budget_cap is not None:
            cnt = min(budget_cap, len(q))
        elif gains[0] <= 1e-12:
            cnt = 0
        else:
            yy = (gains - gains[-1]) / (gains[0] - gains[-1] + 1e-12)
            xx = np.linspace(0, 1, len(q))
            dev = (1 - xx) - yy
            cnt = len(q) if dev.max() < 1e-8 else int(np.argmax(dev)) + 1
            cnt = max(1, min(cnt, int((gains > 1e-12).sum())))
        chosen += list(ids[order[:cnt]])
        counts[int(c)] = cnt
    chosen = np.array(chosen, int)
    soft = (1 - a[:, None]) * np.eye(prob.shape[1])[yc] + a[:, None] * prob
    return chosen, soft, counts
