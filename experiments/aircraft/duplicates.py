from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/aircraft"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_OUT)
from air_config import common,task
from pathlib import Path
import csv,hashlib,json
import numpy as np
import torch,timm
from torch.nn import functional as F
from clf import prep
model=timm.create_model("vit_small_patch14_dinov2.lvd142m",pretrained=True,num_classes=0,img_size=224).cuda().eval()
cfg=model.pretrained_cfg
mu=torch.tensor(cfg["mean"],device="cuda")[None,:,None,None]
sd=torch.tensor(cfg["std"],device="cuda")[None,:,None,None]
@torch.inference_mode()
def embed(x):
    out=[]
    for i in range(0,len(x),128):
        t=torch.as_tensor(np.ascontiguousarray(x[i:i+128]),device="cuda").permute(0,3,1,2).float()/255
        with torch.autocast("cuda",dtype=torch.float16):
            f=model((t-mu)/sd)
        out.append(f.float().cpu().numpy())
    r=prep(np.concatenate(out))
    assert r.shape==(len(x),384) and np.isfinite(r).all()
    return r
a,y,t,yt=common.load_data(task)
s,lab=common.splits(task)
with open("image_manifest.csv") as f:r=list(csv.DictReader(f))
assert len(a)==6667 and len(t)==3333 and len(r)==10000
def h(x):return hashlib.sha256(x.tobytes()).hexdigest()
assert [h(i) for i in a]==[v["pixels_sha256"] for v in r[:len(a)]]
assert [h(i) for i in t]==[v["pixels_sha256"] for v in r[len(a):]]
aux=s["aux"]; other=s["pool"]
assert not set(aux)&set(other) and len(set(aux)|set(other))==len(a)
p=np.array([int(v["phash64"],16) for v in r],np.uint64)
x=embed(a);z=embed(t)
def screen(p1,p2,x1,x2):
    bits=np.array([n.bit_count() for n in range(256)],np.uint8)
    out=[]
    for start in range(0,len(p1),192):
        d=(p1[start:start+192,None]^p2[None,:]).view(np.uint8).reshape(-1,len(p2),8)
        m=bits[d].sum(axis=-1)
        sc=x1[start:start+192]@x2.T
        out.extend(zip(m.min(axis=1),m.argmin(axis=1),sc.max(axis=1),sc.argmax(axis=1)))
    return out
hits=screen(p[len(a):],p[:len(a)],z,x)
otherhits=screen(p[other],p[aux],x[other],x[aux])
with np.load(str(_ROOT / "cache/aircraft/gen/all.npz")) as pool:
    synthetic={h(i) for i in pool["im32"]}
real={h(i) for i in a}
with open("screen.csv","w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["test_row","nearest_phash_distance","phash_trainval_row","nearest_cosine","cosine_trainval_row","same_pixels_real","same_pixels_edit","flag"])
    for i,(dd,ii,sim,jj) in enumerate(hits):
        same=h(t[i]) in real
        sameg=h(t[i]) in synthetic
        w.writerow([i,dd,ii,float(sim),jj,int(same),int(sameg),int(dd<=4 or sim>=.98 or same or sameg)])
with open("screen_support.csv","w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["support_pool_row","nearest_phash_distance","phash_aux_row","nearest_cosine","cosine_aux_row"])
    for i,(dd,ii,sim,jj) in enumerate(otherhits):w.writerow([other[i],dd,aux[ii],float(sim),aux[jj]])
def describe(hits):
    return dict(phash=sum(int(t[0]<=4) for t in hits),cosine=sum(int(t[2]>=.98) for t in hits),
                union=sum(int(t[0]<=4 or t[2]>=.98) for t in hits))
report=dict(test_trainval=describe(hits),support_aux=describe(otherhits),
            test_trainval_exact=sum(h(i) in real for i in t),test_edit_exact=sum(h(i) in synthetic for i in t),
            source_support_exact=len({h(a[i]) for i in other}&{h(a[i]) for i in aux}),
            distinct_edits=len(synthetic),trainval_edit_exact=len(synthetic&real))
Path("screen_summary.json").write_text(json.dumps(report,indent=2))
print(report)
