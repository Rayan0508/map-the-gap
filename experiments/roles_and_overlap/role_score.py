from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/roles_and_overlap"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_OUT)
from role_inputs import tasks,build,features_for_scoring
from role_methods import NAMES
from pathlib import Path
import sys,time,hashlib
import numpy as np
import torch
from clf import fit,predict_proba
torch.set_num_threads(1)
task=sys.argv[1]
first,stop=map(int,sys.argv[2:])
assert task in tasks and 0<=first<stop<=20
assert len(list(Path("choices").glob("*.npz")))==120
cfg,C,ytr,sp,lab,f,pools=build(task)
xe,ye=features_for_scoring(task,sp,lab)
yc=lab["aux"]
assert len(xe)==len(ye)
dest=Path("correct")
dest.mkdir(exist_ok=True)
t=time.monotonic()
for seed in range(first,stop):
    path=dest/f"{task}-{seed:02}.npz"
    with np.load(Path("choices")/path.name) as z:
        r=z["support"]
        hits={}
        for variant,(pool,gate) in pools.items():
            assert np.array_equal(gate,z[f"gate{variant}"])
            for name in NAMES:
                ix=z[f"{variant}_{name}"]
                for b in cfg["budgets"]:
                    j=ix[:,:b].ravel()
                    assert gate[j].all() and len(set(j))==b*C
                    X=np.vstack([f[r],pool[j]])
                    Y=np.r_[ytr[r],yc[j]]
                    assert np.all(np.bincount(Y)==5+b)
                    w=fit(X,Y,C,wd=.01,device="cpu")
                    proba=predict_proba(w,xe)
                    assert proba.shape==(len(ye),C) and np.isfinite(proba).all()
                    hits[f"{variant}_{name}_{b}"]=np.packbits(proba.argmax(1)==ye)
        assert len(hits)==40
        np.savez_compressed(path,**hits)
    print(task,seed,len(hits),round(time.monotonic()-t,2),flush=True)
