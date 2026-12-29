from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/transfer_and_source"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_OUT)
import sys,runpy,json
from pathlib import Path
import numpy as np,torch,common
from clf import fit,accuracy
import select_lib as S,baselines as BL
d=sys.argv[1]
start=int(sys.argv[2])
z=np.load(str(_ROOT / 'data' / (d + '.npz')))
common._CACHE_DATA[d]=None,z['ytr'],None,z['yte']
sys.argv=['run_text.py',d,'--seeds','1-0','--tag','unused']
a=runpy.run_path(str(_ROOT / 'src/run_text.py'))
torch.set_num_threads(2)
F,yc,C=a['F'],a['yc'],a['C']
with open(f'{d}-gate-{start}.jsonl','w') as file:
 for seed in range(start,start+5):
  r=common.real_subset(d,5,seed)
  yr=a['ytr'][r]
  ctx=dict(yc=yc,yr=yr)
  for v,(fg,cg) in a['POOLS'].items():
   er,ec,_=S.embed('pca50',F[r],fg,seed)
   for B in [2,5,10,25]:
    clip=S.sel_score(ctx,B,cg)
    for key in ['clip',10,30,50]:
     if key=='clip':sel=clip
     else:
      mask=a['keep_top'](cg,1-key/100)
      sel=BL.sel_gap_kmedian(ctx,B,er,ec,mask)
      assert mask[sel].all()
     assert len(set(sel))==B*C and np.all(np.bincount(yc[sel])==B)
     model=fit(np.vstack([F[r],fg[sel]]),np.r_[yr,yc[sel]],C,wd=.01)
     acc=accuracy(model,a['Xe'],a['ye'])
     print(json.dumps(dict(seed=seed,pool=v,budget=B,method=str(key),acc=acc,overlap=len(set(sel)&set(clip))/len(sel))),file=file,flush=True)
  print(seed,flush=True)
print('done')
