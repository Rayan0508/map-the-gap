import os
import argparse, json, time
import numpy as np, torch, timm, torch.nn.functional as Fnn
from scipy.spatial.distance import cdist
from common import CACHE, RESULTS, TASKS, splits, real_subset, load_data, feat_path
from clf import prep, fit, predict_proba
import select_lib as S, baselines as BL

p = argparse.ArgumentParser()
p.add_argument("task")
p.add_argument("--seeds", default="0-4")
p.add_argument("--budget", type=int, required=True)
p.add_argument("--tag", required=True)
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--syn", action="store_true")
p.add_argument("--n_real", type=int, default=0)
p.add_argument("--methods", default="erm,random,typiclust,probcover,kmeans,herding,mtg,mtg_r,mtg_k,clipfilter")
a = p.parse_args()
lo, hi = map(int, a.seeds.split("-"))
B = a.budget

cfg = TASKS[a.task]
C = len(cfg["classes"])
remap = {c: i for i, c in enumerate(cfg["classes"])}
F = prep(np.load(feat_path(a.task, "train")))
xtr, ytr, xte, yte_raw = load_data(a.task)
sp, lab = splits(a.task)
aux, yaux = sp["aux"], lab["aux"]
FA = F[aux]
pT = np.load(CACHE / a.task / "clip_zs_aux.npy")[np.arange(len(aux)), yaux]
G = np.load(CACHE / a.task / "gen" / "all.npz")
row = {(int(s), int(v)): i for i, (s, v) in enumerate(zip(G["src"], G["var"]))}
gidx = np.array([row[(int(s), 0)] for s in aux])
GI = G["im32"]
GF = prep(np.load(CACHE / a.task / "gen" / "feat.npy"))[gidx]
gclip = np.load(CACHE / a.task / "gen" / "clip.npy")[gidx][np.arange(len(aux)), yaux].astype(np.float32)
Xte, yte = xte[sp["test"]], lab["test"]
if a.syn:
    FA, pT = GF, gclip
dev = "cuda"
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def keep_top(score, q):
    k = np.zeros(len(aux), bool)
    for c in range(C):
        ids = np.flatnonzero(yaux == c)
        k[ids[np.argsort(-score[ids])[: max(1, int(round(q * len(ids))))]]] = True
    return k


def kcenter(yr, ER, EC, mask):
    out = []
    for c in range(C):
        ids = np.flatnonzero((yaux == c) & mask)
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


def to_t(x, train):
    t = torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float() / 255
    if train:
        s = np.random.uniform(0.5, 1.0)
        h = int(t.shape[2] * np.sqrt(s))
        w = int(t.shape[3] * np.sqrt(s))
        i = np.random.randint(0, t.shape[2] - h + 1)
        j = np.random.randint(0, t.shape[3] - w + 1)
        t = t[:, :, i : i + h, j : j + w]
        if np.random.rand() < 0.5:
            t = t.flip(3)
    t = Fnn.interpolate(t, size=224, mode="bilinear", align_corners=False)
    return (t - MEAN) / STD


def train_eval(X, y, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = (
        timm.create_model("resnet50", pretrained=True, num_classes=C)
        .to(dev)
        .to(memory_format=torch.channels_last)
    )
    head = [p_ for n, p_ in m.named_parameters() if n.startswith("fc")]
    body = [p_ for n, p_ in m.named_parameters() if not n.startswith("fc")]
    opt = torch.optim.SGD(
        [dict(params=body, lr=0.01), dict(params=head, lr=0.1)], momentum=0.9, weight_decay=1e-4
    )
    bs = 64
    steps = a.epochs * int(np.ceil(len(X) / bs))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[0.01, 0.1], total_steps=steps, pct_start=0.1)
    m.train()
    for ep in range(a.epochs):
        perm = np.random.permutation(len(X))
        for b in range(0, len(X), bs):
            idx = np.sort(perm[b : b + bs])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = Fnn.cross_entropy(
                    m(to_t(X[idx], True).contiguous(memory_format=torch.channels_last)),
                    torch.from_numpy(y[idx]).to(dev),
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sch.step()
    m.eval()
    correct = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for b in range(0, len(Xte), 256):
            correct += (m(to_t(Xte[b : b + 256], False)).argmax(1).cpu().numpy() == yte[b : b + 256]).sum()
    return correct / len(Xte)


def resize_like(G_, ref):
    if G_.shape[1:] == ref.shape[1:]:
        return G_
    t = torch.from_numpy(G_).permute(0, 3, 1, 2).float()
    return (
        Fnn.interpolate(t, size=ref.shape[1:3], mode="bilinear", align_corners=False)
        .round()
        .clamp(0, 255)
        .byte()
        .permute(0, 2, 3, 1)
        .numpy()
    )


out = RESULTS / a.task / f"{a.tag}_test.jsonl"
for seed in range(lo, hi + 1):
    r = real_subset(a.task, a.n_real or cfg["n_real"], seed)
    Xr = xtr[r]
    yr = np.array([remap[int(c)] for c in ytr[r]])
    base = fit(F[r], yr, C, wd=1e-2, device=dev)
    ctx = dict(yc=yaux, yr=yr, prob_c=predict_proba(base, FA))
    ER, EC, _ = S.embed("pca50", F[r], FA, seed)
    dens = np.zeros(len(aux))
    for c in range(C):
        ids = np.flatnonzero(yaux == c)
        dens[ids] = -S.knn_dist(EC[ids], EC[ids], k=min(10, len(ids) - 1), exclude_self=True)
    kc = keep_top(pT, 0.9)
    trim = keep_top(dens, 0.9) & kc
    prng = np.random.default_rng(seed * 7 + 13)
    pool = np.concatenate(
        [prng.choice(np.flatnonzero(yaux == c), cfg["post_n"], replace=False) for c in range(C)]
    )
    sels = dict(
        random=lambda: S.sel_random(ctx, B, np.random.default_rng(seed * 1000 + B)),
        typiclust=lambda: S.sel_typiclust(ctx, B, EC, seed),
        probcover=lambda: BL.sel_probcover(ctx, B, ER, EC, BL.probcover_delta(EC, C, seed)),
        kmeans=lambda: BL.sel_kmeans(ctx, B, EC, seed),
        mtg_k=lambda: BL.sel_gap_kmedian(ctx, B, ER, EC, kc),
        mtg=lambda: kcenter(yr, ER, EC, np.ones(len(aux), bool)),
        mtg_r=lambda: kcenter(yr, ER, EC, trim),
        clipfilter=lambda: pool[BL.post_top(yaux[pool], B, gclip[pool])],
        all=lambda: pool,
        herding=lambda: BL.sel_herding(ctx, B, EC),
    )
    if a.syn:
        sels["clipfilter"] = lambda: S.sel_score(ctx, B, gclip)
    for mth in a.methods.split(","):
        t0 = time.time()
        if mth == "erm":
            X, y = Xr, yr
        elif mth.endswith("_src"):
            s = sels[mth[:-4]]()
            X = np.concatenate([Xr, resize_like(xtr[aux[s]], Xr)])
            y = np.concatenate([yr, yaux[s]])
        else:
            s = sels[mth]()
            X = np.concatenate([Xr, resize_like(GI[gidx[s]], Xr)])
            y = np.concatenate([yr, yaux[s]])
        acc = train_eval(X, y, seed)
        out.parent.mkdir(parents=True, exist_ok=True)
        _rec = dict(seed=seed, method=mth, budget=B, acc=float(acc), n=int(len(X)), sec=time.time() - t0)
        _prev = []
        if out.exists():
            for _l in out.read_text(encoding="utf-8").splitlines():
                if not _l.strip():
                    continue
                _row = json.loads(_l)
                if (_row.get("seed"), _row.get("method"), _row.get("budget")) == (seed, mth, B):
                    continue
                _prev.append(_l)
        _tmp = out.with_suffix(f".jsonl.{os.getpid()}.tmp")
        _tmp.write_text("\n".join(_prev + [json.dumps(_rec)]) + "\n", encoding="utf-8")
        os.replace(_tmp, out)
        print(seed, mth, f"{acc:.4f}", f"{time.time() - t0:.0f}s", flush=True)
