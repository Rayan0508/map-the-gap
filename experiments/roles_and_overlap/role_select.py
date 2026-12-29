from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/roles_and_overlap"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_OUT)
from role_inputs import tasks,build,common
from role_methods import select,NAMES
from pathlib import Path
import numpy as np
import sys,time
import torch
import select_lib as S
import baselines as BL
torch.set_num_threads(1)
task=sys.argv[1]
first,stop=map(int,sys.argv[2:])
assert task in tasks and 0<=first<stop<=20
cfg,C,ytr,sp,lab,f,pools=build(task)
b=max(cfg["budgets"])
yc=lab["aux"]
dest=Path("choices")
dest.mkdir(exist_ok=True)
t=time.monotonic()
for seed in range(first,stop):
    path=dest/f"{task}-{seed:02}.npz"
    r=common.real_subset(task,5,seed)
    assert len(r)==5*C==len(set(r)) and set(r)<=set(sp["pool"])
    yr=ytr[r]
    assert np.all(np.bincount(yr)==5)
    out=dict(support=r)
    ctx=dict(yc=yc,yr=yr)
    for variant,(pool,gate) in pools.items():
        er,ec,_=S.embed("pca50",f[r],pool,seed)
        _,h,_=S.embed("pca50",f[:0],pool,seed)
        out[f"gate{variant}"]=gate
        choices={k:[] for k in NAMES}
        for c in range(C):
            ids=np.flatnonzero(yc==c)
            z=select(er[yr==c],ec[ids],h[ids],gate[ids],b)
            for k,ix in z.items():choices[k].append(ids[ix])
        for k,ix in choices.items():
            allix=np.stack(ix)
            assert allix.shape==(C,b) and len(np.unique(allix))==C*b
            assert gate[allix].all() and np.all(yc[allix]==np.arange(C)[:,None])
            out[f"{variant}_{k}"]=allix.astype(np.int32)
        for k,pre in (("fixed",True),("synthetic",False)):
            expected=BL.sel_gap_kmedian(ctx,b,er,ec,gate,real_precover=pre)
            assert np.array_equal(out[f"{variant}_{k}"].ravel(),expected)
    np.savez_compressed(path,**out)
    print(task,seed,len(out),round(time.monotonic()-t,2),flush=True)
