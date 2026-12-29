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
import hashlib,json,sys
import numpy as np
from scipy.fft import dctn
from PIL import Image
import common as c

def ph(x):
    tiny=Image.fromarray(x).convert("L").resize((32,32),Image.Resampling.LANCZOS)
    v=dctn(np.asarray(tiny,dtype=float),type=2,norm="ortho")[:8,:8].ravel()
    return int.from_bytes(np.packbits(v>np.median(v)),"big")
def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def unit(x):
    a=x.astype(np.float32)
    return a/np.linalg.norm(a,axis=1,keepdims=True)
d=sys.argv[1]
dest=P("screen")
dest.mkdir(exist_ok=True)
train,_,test,_=c.load_data(d)
sp,lab=c.splits(d)
n=len(test)
assert len(sp["test"])==n
aux=sp["aux"]
info=json.loads(P("reserve_overlap.json").read_text())[d]
exact={j for rec in info["matches"].values() for j in rec["test"]}
matched=np.isin(sp["test"],list(exact))
hashes=[ph(x) for x in train]
testph=np.array([ph(test[i]) for i in sp["test"]],dtype=np.uint64)
for v in (0,1):
    for name in ("gen",f"gen_v{v}"):
        g=c.CACHE/d/name/"all.npz"
        if not g.exists():continue
        with np.load(g)as a:
            rev={(int(i),int(j)):k for k,(i,j)in enumerate(zip(a["src"],a["var"]))}
            if (int(aux[0]),v)not in rev:continue
            im=a["im32"]
            hashes.extend(ph(im[rev[(int(i),v)]]) for i in aux)
            del im
            break
    else:raise RuntimeError(d)
hashes=np.array(hashes,dtype=np.uint64)
assert len(hashes)==len(train)+2*len(aux)
mind=np.empty(n,np.uint8)
near_ph=np.empty(n,np.int32)
for i in range(0,n,64):
    dist=np.bitwise_count(testph[i:i+64,None]^hashes[None,:])
    nearest=dist.argmin(axis=1)
    near_ph[i:i+64]=nearest
    mind[i:i+64]=dist[np.arange(len(nearest)),nearest]
assert np.all(mind[matched]==0)
f=(_ROOT / "results/transfer_and_source") / (d + "-features.npz")
with np.load(f) as z:
    ix=np.unique(np.concatenate([c.real_subset(d,5,i)for i in range(20)]))
    assert np.array_equal(ix,z["realidx"]) and np.array_equal(z["yt"],lab["test"])
    refs=unit(np.vstack([z["real"],z["pool0"],z["pool1"]]))
    t=unit(z["test"])
    assert t.shape==(n,384) and refs.shape==(len(ix)+2*len(aux),384)
assert np.isfinite(t).all() and np.isfinite(refs).all()
maxcos=np.empty(n,np.float32)
near_cos=np.empty(n,np.int32)
for i in range(0,n,192):
    sim=t[i:i+192]@refs.T
    nearest=sim.argmax(axis=1)
    near_cos[i:i+192]=nearest
    maxcos[i:i+192]=sim[np.arange(len(nearest)),nearest]
bad=matched|(mind<=4)|(maxcos>=.98)
print(d,n,matched.sum(),(mind<=4).sum(),(maxcos>=.98).sum(),bad.sum(),flush=True)
np.savez_compressed(dest/(d+".npz"),train_n=len(train),testlabels=lab["test"].astype(np.int16),
    exact=matched,ph_distance=mind,max_cosine=maxcos,flag=np.packbits(bad),feature_file=digest(f),
    training_union=ix.astype(np.int32),test_indices=sp["test"][bad].astype(np.int32),
    nearest_ph=near_ph[bad],nearest_cos=near_cos[bad],
    hash_reference=hashes[near_ph[bad]],hash_query=testph[bad])
