from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/aircraft"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_OUT)
from air_config import common,task,C,B
import ast,inspect,json,sys,time,csv,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
import select_lib as S, baselines as BL
from clf import prep
base = _ROOT / "cache" / task
g=base/"gen"
with np.load(str(_ROOT / "data/aircraft.npz")) as z:
    tr_labels=z["ytr"]
    te_labels=z["yte"]
common._CACHE_DATA[task]=None,tr_labels,None,te_labels
sp,lab=common.splits(task)
yc=lab["aux"]
aux=sp["aux"]
assert len(yc)==C*50 and len(np.unique(aux))==C*50
assert not set(aux)&set(sp["pool"]) and set(aux)|set(sp["pool"])==set(range(len(tr_labels)))
f=prep(np.load(base/"feat_train.npy"))
fg=np.load(g/"feat.npy"); scores=np.load(g/"clip.npy")
with np.load(g/"all.npz") as z:
    lookup={(int(i),int(j)):k for k,(i,j) in enumerate(zip(z["src"],z["var"]))}
assert len(lookup)==10000==len(fg)==len(scores)
assert scores.shape==(10000,100)
assert np.isfinite(scores).all() and np.isfinite(fg).all()
program=ast.parse((_ROOT / "src/run_syn.py").read_text())
helpers=[a for a in program.body if isinstance(a,ast.FunctionDef) and a.name in ("keep_top","kcenter")]
assert len(helpers)==2
exec(compile(ast.Module(body=helpers,type_ignores=[]),"src/run_syn.py","exec"))
src=inspect.getsource(BL.sel_kmeans)
assert src.count("n_init=1,")==1
scope=vars(BL).copy()
exec(src.replace("n_init=1,","n_init=10,"),scope)
k10=scope["sel_kmeans"]
dest=Path("selected")
dest.mkdir(exist_ok=True)
t0=time.monotonic()
for seed in map(int,sys.argv[1:]):
    out=dest/f"draw{seed:02}.npz"
    assert 0<=seed<20
    r=common.real_subset(task,5,seed)
    yr=tr_labels[r];x=f[r]
    assert not set(r)&set(aux) and len(np.unique(r))==len(r)==5*C
    assert np.all(np.bincount(yr)==5)
    ctx=dict(yc=yc,yr=yr)
    saved={"support":r,"auxiliary":aux}
    for v in (0,1):
        j=np.array([lookup[int(i),v] for i in aux],dtype=int)
        pool=prep(fg[j])
        s=scores[j,yc].astype("float32")
        er,ec,_=S.embed("pca50",x,pool,seed)
        gate=keep_top(s,.90)
        ix=np.flatnonzero(gate)
        assert np.all(np.bincount(yc[ix])==45)
        saved[f"rows{v}"]=j
        saved[f"gate{v}"]=gate
        ctx_g=dict(yc=yc[ix],yr=yr)
        for b in B:
            choices={
                "mtg":BL.sel_gap_kmedian(ctx,b,er,ec,gate),
                "random":S.sel_random(ctx,b,np.random.default_rng(seed*1000+b+17*v)),
                "kmeans10":k10(ctx,b,ec,seed),
                "kmeans10_gate":ix[k10(ctx_g,b,ec[ix],seed)],
                "herding_gate":ix[BL.sel_herding(ctx_g,b,ec[ix])],
                "no_real":BL.sel_gap_kmedian(ctx,b,er,ec,gate,real_precover=False),
                "clip":S.sel_score(ctx,b,s),
                "farthest_gate":kcenter(yr,b,er,ec,gate),
                "no_gate":BL.sel_gap_kmedian(ctx,b,er,ec,None)}
            for m,index in choices.items():
                assert len(index)==len(set(index))==b*C
                assert index.min()>=0 and index.max()<len(aux)
                assert np.all(np.bincount(yc[index])==b)
                if m in ("mtg","no_real") or m.endswith("_gate") and m!="no_gate":
                    assert gate[index].all()
                saved[f"{v}_{b}_{m}"]=index
    np.savez_compressed(out,**saved)
    print(seed,len(saved),round(time.monotonic()-t0,2),flush=True)
