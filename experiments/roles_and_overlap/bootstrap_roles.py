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
import numpy as np
import pandas as pd
datasets = ["cifar10", "eurosat", "pets", "dtd", "food101", "cifar100"]
N=5000
seed=20261218
batch=100
pairs=pd.read_csv(str(_OUT / "summary/paired.csv"))
output=[]
for pos,d in enumerate(datasets):
    rand=np.random.default_rng(seed+pos)
    with np.load(str(_ROOT / f"results/transfer_and_source/{d}-test.npz"))as z:y=z["labels"]
    assert np.array_equal(y,np.sort(y)) and y.min()==0
    groups=[np.flatnonzero(y==c)for c in np.unique(y)]
    keep=_OUT / f"keep_{d}.npy"
    assert keep.is_file(), f"Missing {keep}; run audit_reserve.py first"
    ok=np.load(keep)
    assert ok.dtype==bool and ok.shape==y.shape
    X=np.zeros((len(y),20,3),dtype=np.float64)
    bs=[5,10,25,50] if pos<2 else [2,5,10,25]
    for s in range(20):
        with np.load(str(_OUT / f"correct/{d}-{s:02}.npz"))as z:
            for i,m in enumerate(("fixed","reference","balanced")):
                for b in bs:
                    for v in (0,1):X[:,s,i]+=np.unpackbits(z[f"{v}_{m}_{b}"])[:len(y)]*(100./8.)
    diff=X[:,:,:1]-X[:,:,1:]
    pop=diff.mean((0,1))
    q=pairs[(pairs.dataset==d)&pairs.holm_12.notna()].set_index("second_method")
    np.testing.assert_allclose(q.loc[["reference","balanced"],"diff_pp"],pop,atol=1e-10)
    samples=np.zeros((N,2))
    for i in range(0,N,batch):
        r=rand.multinomial(20,np.full(20,.05),size=batch)
        w=np.zeros((batch,len(y)),dtype=np.float64)
        for g in groups:
            local=rand.integers(0,len(g),size=(batch,len(g)))
            keys=local+np.arange(batch)[:,None]*len(g)
            w[:,g]=np.bincount(keys.ravel(),minlength=batch*len(g)).reshape(batch,len(g))
        assert np.all(w.sum(1)==len(y)) and np.all(r.sum(1)==20)
        for j in range(2):samples[i:i+batch,j]=((w@diff[:,:,j])*r).sum(1)/(20*len(y))
    lo,hi=np.percentile(samples,[2.5,97.5],axis=0)
    for j,m in enumerate(("reference","balanced")):
        output.append([d,m,pop[j],lo[j],hi[j],np.sum(~ok),diff[ok,:,j].mean()])
a=pd.DataFrame(output,columns="dataset comparison mean_pp joint_low joint_high duplicates_removed screened_mean".split())
a.to_csv(_OUT / "role_sensitivity.csv", index=False)
print(a.round(4).to_string(index=False))
print("Pointwise percentile intervals. The primary within-dataset t tests and the family of 12 remain unchanged.")
