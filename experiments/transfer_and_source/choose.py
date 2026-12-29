from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/transfer_and_source"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_OUT)
from pathlib import Path
import sys,runpy,time,numpy as np,torch
import common, select_lib as S,baselines as BL
d=sys.argv[1]
if d!='cifar10':
 z=np.load(str(_ROOT / 'data' / (d + '.npz')))
 common._CACHE_DATA[d]=None,z['ytr'],None,z['yte']
sys.argv=['run_syn.py',d,'--seeds','1-0','--tag','unused']
a=runpy.run_path(str(_ROOT / 'src/run_syn.py'))
torch.set_num_threads(1)
F,aux,yc,C,sp,lab=[a[k] for k in ('F','aux','yc','C','sp','lab')]
assert set(a['POOLS'])=={0,1}
sels={}; t=time.time()
for seed in range(20):
 r=common.real_subset(d,5,seed)
 yr=a['ytr'][r]
 assert np.all(np.bincount(yr)==5)
 sels['support_'+str(seed)]=r
 ctx=dict(yc=yc,yr=yr)
 for v,(fg,cg) in a['POOLS'].items():
  er,ec,pt=S.embed('pca50',F[r],fg,seed)
  gate=a['keep_top'](cg,0.9)
  idx=np.where(gate)[0]
  eg=ec[idx]
  ctg=dict(yc=yc[idx],yr=yr)
  selected={
   'mtg_k':BL.sel_gap_kmedian(ctx,5,er,ec,gate),
   'random':S.sel_random(ctx,5,np.random.default_rng(seed*1000+5+17*v)),
   'kmeans':BL.sel_kmeans(ctx,5,ec,seed),
   'herding':BL.sel_herding(ctx,5,ec),
   'clipfilter':S.sel_score(ctx,5,cg),
   'kmeans_gate':idx[BL.sel_kmeans(ctg,5,eg,seed)],
   'herding_gate':idx[BL.sel_herding(ctg,5,eg)],
   'kcenter_gate':a['kcenter'](yr,5,er,ec,gate),
   'kmed_nogap':BL.sel_gap_kmedian(ctx,5,er,ec,gate,real_precover=False),
   'kmed_notrim':BL.sel_gap_kmedian(ctx,5,er,ec,None)}
  for name,sel in selected.items():
   assert len(set(sel))==C*5 and np.all(np.bincount(yc[sel])==5)
   if name in ['mtg_k','kmeans_gate','herding_gate','kcenter_gate','kmed_nogap']: assert gate[sel].all()
   sels[f'{seed}_{v}_{name}']=sel
 print(seed,round(time.time()-t,2),flush=True)
assert len(sels)==420
np.savez_compressed(d+'-picks.npz',**sels)
print('done')
