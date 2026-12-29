from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/transfer_and_source"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_OUT)
import sys,runpy,time,json,inspect,numpy as np,torch
import common,baselines as BL,select_lib as S
from clf import fit,accuracy
d=sys.argv[1];j=int(sys.argv[2]);assert j in (0,10)
if d!='cifar10':
 z=np.load(str(_ROOT / 'data' / (d + '.npz')))
 common._CACHE_DATA[d]=None,z['ytr'],None,z['yte']
sys.argv=['run_syn.py',d,'--seeds','1-0','--tag','unused']
a=runpy.run_path(str(_ROOT / 'src/run_syn.py'))
torch.set_num_threads(1)
F,yc,C,sp=[a[k] for k in ('F','yc','C','sp')]
src=inspect.getsource(BL.sel_kmeans)
assert src.count('n_init=1,')==1
scope=vars(BL).copy()
exec(src.replace('n_init=1,','n_init=10,'),scope)
k10=scope['sel_kmeans']
t=time.time()
with open(f'{d}-restarts-{j}.jsonl','w') as file:
 for seed in range(j,j+10):
  r=common.real_subset(d,5,seed)
  yr=a['ytr'][r]; X=F[r]
  ctx=dict(yc=yc,yr=yr)
  for v,(fg,cg) in a['POOLS'].items():
   er,ec,_=S.embed('pca50',X,fg,seed)
   gate=a['keep_top'](cg,.9)
   ix=np.flatnonzero(gate)
   for b in a['BUDGETS'][:2]:
    choices={'mtg_k':BL.sel_gap_kmedian(ctx,b,er,ec,gate),
      'kmeans':BL.sel_kmeans(ctx,b,ec,seed),
      'kmeans10':k10(ctx,b,ec,seed),
      'kmeans10_gate':ix[k10(dict(yc=yc[ix],yr=yr),b,ec[ix],seed)]}
    for m,sel in choices.items():
     assert len(set(sel))==b*C and (np.bincount(yc[sel])==b).all()
     if m in ('mtg_k','kmeans10_gate'):assert gate[sel].all()
     model=fit(np.vstack([X,fg[sel]]),np.r_[yr,yc[sel]],C,wd=.01,device='cpu')
     hit=accuracy(model,a['Xe'],a['ye'])
     print(json.dumps(dict(seed=seed,pool=v,method=m,budget=b,acc=hit)),file=file,flush=True)
  print(d,seed,round(time.time()-t,2),flush=True)
print('done')
