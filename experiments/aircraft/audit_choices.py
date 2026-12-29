from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/aircraft"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_OUT)
from pathlib import Path as P
import sys,hashlib,json,collections
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
hashes = {f"selected/draw{k:02d}.npz": hashlib.sha256(P(f"selected/draw{k:02d}.npz").read_bytes()).hexdigest() for k in range(20)}
base = _ROOT / "cache/aircraft"
out=P("choice_audit")
out.mkdir(exist_ok=True)
with np.load(str(_ROOT / "data/aircraft.npz")) as z: labels=z["ytr"]
def unit(x):
    return np.asarray(x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12),dtype="float32")
real=unit(np.load(base/"feat_train.npy"))
emb=np.load(base/"gen/feat.npy")
scores=np.load(base/"gen/clip.npy")
with np.load(base/"gen/all.npz") as z:source=z["src"];variant=z["var"]
def dist(a,b):
    return np.linalg.norm(a[:,None,:].astype(np.float64)-b[None,:,:].astype(np.float64),axis=-1)
def check_greedy(p,r,centres,can,mode):
    initial=dist(p,r).min(1) if mode!="no_real" else np.full(len(p),np.inf)
    dis=dist(p,p)
    assert np.isfinite(dis).all()
    avail=can.copy()
    excess=0.
    for j,x in enumerate(centres):
        assert avail[x]
        prior=initial if not j else np.minimum(initial,dis[:,centres[:j]].min(1))
        if mode=="farthest_gate":
            regret=float(prior[avail].max()-prior[x])
        else:
            raw=np.minimum(prior[:,None],dis).sum(axis=0)
            regret=float(raw[x]-raw[avail].min())
        assert regret<1e-9,(mode,j,x,regret)
        excess=max(regret,excess)
        avail[x]=False
    return excess
def check_herd(p,centres,can):
    remaining=can.copy()
    target=np.mean(p[can],axis=0,dtype=np.float64)
    q=p.astype(np.float64)
    worst=0.
    for i,j in enumerate(centres):
        err=np.linalg.norm((q+q[centres[:i]].sum(axis=0))/(i+1)-target,axis=1)
        assert remaining[j]
        worst=max(worst,float(err[j]-err[remaining].min()))
        remaining[j]=False
    assert worst<1.e-5,worst
    return worst
def check_cluster(p,can,centres,seed):
    fit=KMeans(n_clusters=len(centres),n_init=10,random_state=seed).fit(p[can])
    remaining=can.copy()
    for j,x in enumerate(centres):
        distances=np.linalg.norm(p.astype(np.float64)-fit.cluster_centers_[j].astype(np.float64),axis=1)
        assert remaining[x]
        assert distances[x]-distances[remaining].min()<1.e-9
        remaining[x]=False
def audit(i):
    fn=P(f"selected/draw{i:02d}.npz")
    with np.load(fn)as a:pick={key:a[key] for key in a.files}
    r=pick["support"];aux=pick["auxiliary"]
    assert np.array_equal(labels[r],np.repeat(np.arange(100),5))
    assert np.array_equal(labels[aux],np.repeat(np.arange(100),50))
    assert len(set(aux)|set(r))==5500
    checks=collections.Counter()
    ties=[];max_greedy=max_herd=0.
    for v in (0,1):
        rows=pick[f"rows{v}"]
        assert np.array_equal(source[rows],aux) and (variant[rows]==v).all()
        X=np.concatenate([real[r],unit(emb[rows])])
        Y=PCA(n_components=50,random_state=i).fit_transform(X)
        s=scores[rows,labels[aux]].reshape(100,50).astype("float32")
        gate=pick[f"gate{v}"].reshape(100,50)
        ties.append(int((np.sort(s)[:,4]==np.sort(s)[:,5]).sum()))
        rngs={b:np.random.default_rng(i*1000+b+17*v)for b in (2,5,10,25)}
        for c in range(100):
            p=Y[500+c*50:550+c*50]
            re=Y[c*5:c*5+5]
            g=gate[c]
            full=np.ones(50,dtype=bool)
            assert g.sum()==45 and min(s[c][g])>=max(s[c][~g])
            assert set(np.argsort(-s[c])[:45])==set(np.where(g)[0])
            def selection(b,m):
                seq=pick[f"{v}_{b}_{m}"].reshape(100,b)[c]-50*c
                assert (seq>=0).all()and(seq<50).all()and len(set(seq))==b
                checks[m]+=1
                return seq
            for m in ["mtg","no_real","no_gate","farthest_gate","herding_gate","clip"]:
                seq=selection(25,m)
                for b in [2,5,10]:assert np.array_equal(selection(b,m),seq[:b])
                if m=="clip":assert np.array_equal(seq,np.argsort(-s[c],kind="stable")[:25])
                elif m=="herding_gate":max_herd=max(max_herd,check_herd(p,seq,g))
                else:max_greedy=max(max_greedy,check_greedy(p,re,seq,full if m=="no_gate"else g,m))
            for b,rng in rngs.items():
                assert np.array_equal(selection(b,"random"),rng.choice(50,b,replace=False))
                check_cluster(p,full,selection(b,"kmeans10"),i)
                check_cluster(p,g,selection(b,"kmeans10_gate"),i)
    assert len(checks)==9 and all(x==800 for x in checks.values())
    result=dict(draw=i,selection_sha256=hashes[fn.as_posix()],verified_subsets=dict(checks),
                clip_boundary_ties_by_pool=ties,max_absolute_greedy_regret=max_greedy,
                max_absolute_herding_regret=max_herd)
    with (out/f"draw{i:02d}.json").open("w")as f:json.dump(result,f,indent=2)
    print(i, sum(checks.values()),ties,max_greedy,max_herd,flush=True)
for i in map(int,sys.argv[1:]):
    assert 0<=i<=19
    audit(i)
