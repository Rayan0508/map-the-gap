from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/aircraft"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_OUT)
import numpy as np, csv,hashlib,json
from pathlib import Path
from scipy.stats import ttest_rel,t
with open("image_manifest.csv",newline="") as f:rr=list(csv.DictReader(f))
with open("screen.csv",newline="") as f:screen=list(csv.DictReader(f))
tr=[r for r in rr if r["split"]=="trainval"]
te=[r for r in rr if r["split"]=="test"]
assert len(rr)==len({r["image_id"] for r in rr})==10000 and len(tr)==6667 and len(te)==3333
assert np.all(np.array([int(r["row"]) for r in te])==np.arange(3333))
train=np.array([int(r["class_id"]) for r in tr])
y=np.array([int(r["class_id"]) for r in te])
assert np.all(np.bincount(y)+np.bincount(train)==100)
assert np.all(np.array([int(r["test_row"]) for r in screen])==np.arange(3333))
ok=np.array([not int(r["flag"]) for r in screen])
exact=np.array([not (int(r["same_pixels_real"]) or int(r["same_pixels_edit"])) for r in screen])
assert np.all((ok & ~exact)==False)
methods="mtg random kmeans10 kmeans10_gate herding_gate no_real clip farthest_gate no_gate".split()
primary=methods[1:6]
budgets=[2,5,10,25]
seeds=20
N=len(te)
all_hits={k:np.empty((seeds,2,4,N),np.uint8) for k in methods}
full=np.empty((seeds,2,N),np.uint8)
only=np.empty((seeds,N),np.uint8)
def hits(a):
    assert len(a)==(N+7)//8 and a.dtype==np.uint8
    b=np.unpackbits(a)
    assert not b[N:].any()
    return b[:N]
def adjusted(ps):
    j=np.argsort(ps)
    v=np.minimum(1,np.maximum.accumulate(np.array(ps)[j]*np.arange(len(j),0,-1)))
    return v[np.argsort(j)]
rng=np.random.default_rng(0)
aux=[];pool=[]
for c in range(100):
    a=rng.permutation(np.flatnonzero(train==c))
    aux.extend(a[:50]);pool.append(a[50:])
    rng.permutation(np.flatnonzero(y==c))
aux=np.array(aux)
gates={}
dest=Path("report")
dest.mkdir(exist_ok=True)
with open(dest/"trials.csv","w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["seed","pool","budget","method","accuracy_pct"])
    for i in range(seeds):
        rng=np.random.default_rng(10000+i)
        r=np.concatenate([rng.choice(group,5,replace=False) for group in pool])
        with np.load(f"selected/draw{i:02}.npz") as a, np.load(f"scored/draw{i:02}.npz") as h:
            assert np.array_equal(a["support"],r)
            assert np.array_equal(a["auxiliary"],aux)
            assert len(np.unique(r))==500 and not set(r)&set(aux)
            assert len(a.files)==78 and len(h.files)==75
            assert np.array_equal(np.sort(np.r_[a["rows0"],a["rows1"]]),np.arange(10000))
            only[i]=hits(h["real"])
            w.writerow([i,-1,0,"real",100*only[i].mean()])
            for v in (0,1):
                gate=a[f"gate{v}"]
                assert gate.shape==(5000,) and np.all(gate.reshape(100,50).sum(1)==45)
                if v not in gates:gates[v]=gate
                assert np.array_equal(gates[v],gate)
                full[i,v]=hits(h[f"{v}_50_all"])
                w.writerow([i,v,50,"all",100*full[i,v].mean()])
                for jj,b in enumerate(budgets):
                    for m in methods:
                        key=f"{v}_{b}_{m}"
                        ix=a[key]
                        assert len(ix)==len(set(ix))==b*100
                        assert np.all(np.bincount(ix//50)==b)
                        if m in ("mtg","kmeans10_gate","herding_gate","no_real","farthest_gate"):assert gate[ix].all()
                        if m=="random":
                            random=np.random.default_rng(i*1000+b+17*v)
                            assert np.array_equal(ix,np.concatenate([random.choice(np.arange(c*50,(c+1)*50),b,replace=False) for c in range(100)]))
                        if m in ("mtg","no_real","no_gate","farthest_gate","clip"):
                            big=a[f"{v}_25_{m}"].reshape(100,25)
                            assert np.array_equal(ix,big[:,:b].ravel())
                        all_hits[m][i,v,jj]=hits(h[key])
                        w.writerow([i,v,b,m,100*all_hits[m][i,v,jj].mean()])
small={m:x[:,:,:2].mean((1,2)) for m,x in all_hits.items()}
deltas=np.stack([small["mtg"]-small[m] for m in primary])*100.
D=deltas.mean(2)
mean=D.mean(1)
se=D.std(1,ddof=1)/np.sqrt(seeds)
h=t.ppf(.975,seeds-1)*se
pv=ttest_rel(D,np.zeros_like(D),axis=1).pvalue
adj=adjusted(pv)
rng=np.random.default_rng(20261217)
boot=np.empty((5000,len(primary)))
groups=[np.flatnonzero(y==c)for c in range(100)]
for j in range(0,5000,100):
    r=rng.multinomial(20,[.05]*20,size=100)
    w=np.zeros((100,N),dtype=np.int64)
    for g in groups:w[:,g]=rng.multinomial(len(g),np.full(len(g),1/len(g)),size=100)
    assert np.all(w.sum(1)==N) and np.all(r.sum(1)==20)
    for i,a in enumerate(deltas):
        boot[j:j+100,i]=((r@a)*w).sum(1)/(20*N)
bl,bh=np.percentile(boot,[2.5,97.5],axis=0)
with open(dest/"contrasts.csv","w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["baseline","mtg_pp","t_low","t_high","p","p_holm5","joint_low","joint_high","no_exact_pp","screened_pp","pool0_pp","pool1_pp"])
    for i,m in enumerate(primary):
        bypool=100*(all_hits["mtg"][:,:,:2].mean((0,2,3))-all_hits[m][:,:,:2].mean((0,2,3)))
        w.writerow([m,mean[i],mean[i]-h[i],mean[i]+h[i],pv[i],adj[i],bl[i],bh[i],
                    deltas[i][:,exact].mean(),deltas[i][:,ok].mean(),*bypool])
        print(m,*(round(float(x),5)for x in [mean[i],mean[i]-h[i],mean[i]+h[i],adj[i],bl[i],bh[i],deltas[i][:,ok].mean()]))
with open(dest/"means.csv","w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["method","B2","B5","B10","B25","small_pct","large_pct","all_four_pct"])
    for m,a in all_hits.items():
        b=100*a.mean((0,1,3))
        w.writerow([m,*b,b[:2].mean(),b[2:].mean(),b.mean()])
        print(m,b.round(3),round(b[:2].mean(),4))
print("real and full",100*only.mean(),100*full.mean(),"excluded (exact; screen)",sum(~exact),sum(~ok))
(dest/"references.json").write_text(json.dumps(dict(real_pct=100*only.mean(),full_pct=100*full.mean(),n_test=N,screen_count=int((~ok).sum()),exact_count=int((~exact).sum())),indent=2))
print("all checks passed")
