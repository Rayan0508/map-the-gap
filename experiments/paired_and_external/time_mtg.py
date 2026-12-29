from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/paired_and_external"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_ROOT)
import os,sys,runpy,time,json,torch,numpy as np,common,select_lib as S,baselines as BL
from threadpoolctl import threadpool_limits
sys.argv=['run_syn.py','cifar10','--seeds','1-0','--tag','unused']
a=runpy.run_path('src/run_syn.py')
torch.set_num_threads(1)
F,yc=a['F'],a['yc']
fg,cg=a['POOLS'][0]
clock=time.perf_counter
with threadpool_limits(limits=1):
 for seed in [-1,0,1,2,3,4]:
  r=common.real_subset('cifar10',25,seed if seed>=0 else 42)
  ctx=dict(yc=yc,yr=a['ytr'][r])
  t=clock()
  er,ec,_=S.embed('pca50',F[r],fg,max(0,seed))
  gate=a['keep_top'](cg,.9)
  overhead=clock()-t
  for B in [5,10,25,50]:
   t=clock()
   s=BL.sel_gap_kmedian(ctx,B,er,ec,gate)
   elapsed=clock()-t
   assert len(set(s))==10*B and gate[s].all()
   print(json.dumps(dict(seed=seed,budget=B,pca_gate=overhead,select=elapsed,total=overhead+elapsed)),flush=True)
