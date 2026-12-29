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
from pathlib import Path
import numpy as np, torch
from clf import fit,predict_proba,prep
import time,csv,sys
assert len(list(Path("selected").glob("draw*.npz"))) == 20
torch.set_num_threads(1)
base = _ROOT / "cache" / task
g=base/"gen"
tr=prep(np.load(base/"feat_train.npy")); te=prep(np.load(base/"feat_test.npy"))
with np.load(str(_ROOT / "data/aircraft.npz")) as z:
    train_labels=z["ytr"];test_labels=z["yte"]
synthetic=prep(np.load(g/"feat.npy"))
assert len(test_labels)==len(te)==3333 and np.isfinite(te).all()
dest=Path("scored")
dest.mkdir(exist_ok=True)
def score(x,y):
    w=fit(x,y,C,wd=.01,device="cpu")
    p=predict_proba(w,te)
    assert p.shape==(3333,C) and np.isfinite(p).all()
    hit=p.argmax(1)==test_labels
    return np.packbits(hit)
tic=time.monotonic()
for i in map(int,sys.argv[1:]):
    path=dest/f"draw{i:02}.npz"
    with np.load(f"selected/draw{i:02}.npz") as sel:
        r=sel["support"];yr=train_labels[r];xr=tr[r]
        y=np.repeat(np.arange(C),50)
        results=dict(real=score(xr,yr))
        for v in (0,1):
            pool=synthetic[sel[f"rows{v}"]]
            results[f"{v}_50_all"]=score(np.vstack((xr,pool)),np.r_[yr,y])
            for key in sel.files:
                if key.startswith(f"{v}_"):
                    idx=sel[key]
                    results[key]=score(np.vstack((xr,pool[idx])),np.r_[yr,y[idx]])
    assert len(results)==75
    np.savez_compressed(path,**results)
    print("scored draw",i,len(results),round(time.monotonic()-tic,2),flush=True)
