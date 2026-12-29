from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/paired_and_external"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_ROOT)
import sys,runpy,time,json,numpy as np,common,torch
from pathlib import Path
import select_lib as S, baselines as BL
from clf import prep,fit,accuracy
torch.set_num_threads(2)
d=sys.argv[1]
if d!='cifar10':
 z=np.load('data/'+d+'.npz')
 common._CACHE_DATA[d]=None,z['ytr'],None,z['yte']
sys.argv=['run_syn.py',d,'--seeds','1-0','--tag','unused']
a=runpy.run_path('src/run_syn.py')
torch.set_num_threads(2)
F,aux,yc,C,sp,lab=[a[k] for k in ('F','aux','yc','C','sp','lab')]
assert set(a['POOLS'])=={0,1}
assert len(set(np.concatenate([sp[k] for k in ['aux','val','pool']])))==len(F)
for v in (0,1):
 _found=False
 for _sub in ('gen', f'gen_v{v}'):
  _gp=Path('cache')/d/_sub/'all.npz'
  if not _gp.exists(): continue
  g=np.load(_gp); src=g['src'][g['var']==v]
  if len(src): assert sorted(src)==sorted(aux); _found=True; break
 assert _found
if d in ['pets','dtd']:
 g=np.load('cache/'+d+'/genreal_s0.5/all.npz')
 assert set(g['src'])==set(sp['pool']) and len(set(zip(g['src'],g['var'])))==10*len(sp['pool'])==len(g['src'])
print(d,'split ok',len(aux),len(sp['pool']),len(sp['test']),flush=True)
with open(_OUT / (d + '.jsonl'), 'w') as out:
 for seed in range(20):
  r=common.real_subset(d,5,seed)
  yr=a['ytr'][r]
  ctx=dict(yc=yc,yr=yr)
  for v,(fg,cg) in a['POOLS'].items():
   t=time.perf_counter()
   er,ec,pt=S.embed('pca50',F[r],fg,seed)
   gate=a['keep_top'](cg,0.9)
   for gap,mask,key in [(True,gate,'mtg_k'),(False,None,'plain'),(False,gate,'kmed_nogap'),(True,None,'kmed_notrim')]:
    t0=time.perf_counter()
    s=BL.sel_gap_kmedian(ctx,5,er,ec,mask,real_precover=gap)
    sel=time.perf_counter()-t0
    assert len(set(s))==5*C and (np.bincount(yc[s])==5).all()
    if mask is not None: assert mask[s].all()
    def evaluate(k,features,idx):
     model=fit(np.vstack([F[r],features]),np.r_[yr,yc[idx]],C,wd=0.01)
     score=accuracy(model,a['Xe'],a['ye'])
     print(json.dumps(dict(seed=seed,pool=v,method=k,acc=score,pca=pt,selection=sel)),file=out,flush=True)
    evaluate(key,fg[s],s)
    if key=='mtg_k':
     evaluate('paired_source',F[aux[s]],s)
     j=S.sel_random(ctx,5,np.random.default_rng(seed*1000+5+17*v))
     evaluate('random_source',F[aux[j]],j)
     evaluate('random',fg[j],j)
  print(seed,flush=True)
print('done')
