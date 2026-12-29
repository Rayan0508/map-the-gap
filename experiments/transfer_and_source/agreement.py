from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/transfer_and_source"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_OUT)
import sys,json,time,numpy as np,torch
from clf import prep,fit,predict_proba
torch.set_num_threads(1)
d=sys.argv[1]
data=np.load(d+'-features.npz')
picks=np.load(d+'-picks.npz')
ys=np.load(str(_ROOT / 'data' / (d + '.npz')))['ytr'] if d!='cifar10' else np.load(str(_ROOT / 'data/train_y.npy'))
C=int(ys.max())+1
from common import TASKS
y=np.repeat(np.arange(C),TASKS[d]['n_aux'])
pool=[prep(data['pool0']),prep(data['pool1'])]
assert len(y)==len(pool[0])==len(pool[1])
methods=[t[4:] for t in picks.files if t.startswith('0_0_')]
indices=data['realidx'];real=prep(data['real'])
with open(d+'-agreement.jsonl','w') as o:
 for seed in range(20):
  r=picks['support_'+str(seed)]
  er=np.searchsorted(indices,r)
  assert np.array_equal(indices[er],r) and (np.bincount(ys[r])==5).all()
  ref=fit(real[er],ys[r],C,wd=.01,device='cpu')
  for v,fg in enumerate(pool):
   labels=predict_proba(ref,fg).argmax(1)
   assert labels.shape==y.shape
   for k in ['all',*methods]:
    pick=np.arange(len(y)) if k=='all' else picks[f'{seed}_{v}_{k}']
    assert len(set(pick))==len(pick) and (np.bincount(y[pick])==len(pick)//C).all()
    print(json.dumps(dict(seed=seed,pool=v,method=k,n=len(pick),agree=int((labels[pick]==y[pick]).sum()))),file=o,flush=True)
print('done')
