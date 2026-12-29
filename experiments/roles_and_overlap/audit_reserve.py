from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/roles_and_overlap"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_OUT)
from pathlib import Path as P
import numpy as np,sys,hashlib,json,gc
import common as c
out=P("reserve_overlap.json")
def digest(x):
    assert x.dtype==np.uint8
    return hashlib.sha256(x.tobytes()).hexdigest()
def inspect(d):
    x,y,t,yt=c.load_data(d)
    sp,lab=c.splits(d)
    assert x.shape[1:]==t.shape[1:] and x.shape[0]==len(y)
    assert len(set(np.concatenate([sp[k] for k in ("aux","pool","val")])))==len(x)
    a=[digest(row) for row in x]
    te=[digest(row) for row in t]
    assert len(te)==len(sp["test"])
    aux_set={a[i] for i in sp["aux"]}
    aux_pool=aux_set.intersection(a[i] for i in sp["pool"])
    tr_test=set(a).intersection(te)
    exact_test=[int(i) for i in sp["test"] if te[i] in tr_test]
    np.save(_OUT / f"keep_{d}.npy", ~np.isin(sp["test"], exact_test))
    record={"reserve_range":[int(f(lab["pool"])) for f in (lambda z:np.bincount(z).min(),lambda z:np.bincount(z).max())],
            "ntrain":len(a),"ntest":len(te),"naux":len(sp["aux"]),"nshared":len(aux_pool)}
    shared={}
    for h in sorted(aux_pool|tr_test):
        shared[h]={k:[int(i)for i in sp[k] if a[i]==h] for k in ("aux","pool","val")}
        shared[h]["test"]=[int(i) for i in sp["test"] if te[i]==h]
    record["matches"]=shared
    exposures={}
    for n in (5,c.TASKS[d]["n_real"]):
        rows={}
        for i in range(20):
            r=c.real_subset(d,n,i)
            if n==5 and P(f"choices/{d}-{i:02d}.npz").exists():
                with np.load(f"choices/{d}-{i:02d}.npz")as z:
                    assert np.array_equal(z["support"],r)
            hit=[int(u)for u in r if a[u] in aux_pool]
            if hit:rows[i]=hit
        exposures[n]=rows
    record["draws_with_aux_pixels"]=exposures
    edited=set()
    for v in (0,1):
        for name in ("gen",f"gen_v{v}"):
            g=c.CACHE/d/name/"all.npz"
            if not g.exists():continue
            with np.load(g)as z:
                mapping={(int(j),int(k)):i for i,(j,k) in enumerate(zip(z["src"],z["var"]))}
                if (int(sp["aux"][0]),v)not in mapping:continue
                rows=[mapping[(int(j),v)]for j in sp["aux"]]
                assert len(rows)==len(set(rows))
                images=z["im32"]
                assert images.shape[1:]==x.shape[1:]
                edited.update(digest(images[i])for i in rows)
                del images
                break
        else:raise RuntimeError(d)
    record.update(edits=2*len(sp["aux"]),
                  distinct_edits=len(edited),train_edit_shared=len(edited.intersection(a)),
                  edit_test=[int(i)for i in sp["test"] if te[i] in edited])
    print(d,record["reserve_range"],len(aux_pool),len(tr_test),{k:len(v)for k,v in exposures.items()},record["distinct_edits"],record["train_edit_shared"],len(record["edit_test"]),flush=True)
    return record
body={}
for d in "cifar10 eurosat pets dtd cifar100 food101".split():
    body[d]=inspect(d)
    c._CACHE_DATA.clear()
    gc.collect()
with out.open("w",encoding="utf8")as f:json.dump(body,f,indent=2)
print("FINISHED",flush=True)
