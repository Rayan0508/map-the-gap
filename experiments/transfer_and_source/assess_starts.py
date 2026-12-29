from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/transfer_and_source"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_OUT)
from assess import ds,holm,contrast
import pandas as pd,numpy as np
from pathlib import Path
out=[];rep=[]
for d in ds:
 x=pd.concat([pd.read_json(f'{d}-restarts-{i}.jsonl',lines=True) for i in (0,10)],ignore_index=True)
 assert len(x)==320 and set(x.pool)=={0,1} and set(x.seed)==set(range(20))
 u=x.pivot(index=['seed','pool','budget'],columns='method',values='acc')*100
 assert u.shape==(80,4) and np.isfinite(u).all().all()
 ref=_ROOT / 'results' / d / 'syn5_p0_test.jsonl'
 if ref.exists():
  ref_df=pd.read_json(ref,lines=True).pivot(index=['seed','pool','budget'],columns='method',values='acc')*100
  for m in ('mtg_k','kmeans'):
   z=u[m]-ref_df[m].reindex(u.index)
   assert len(z)==80 and not z.isna().any()
   rep.append([d,m,z.mean(),z.abs().mean(),z.abs().max()])
 for b,g in u.groupby(level='budget'):
  p=g.groupby(level='seed').mean()
  assert len(g)==40 and len(p)==20
  for m in ['kmeans','kmeans10','kmeans10_gate']:
   out.append([d,b,m,p.mtg_k.mean(),p[m].mean(),*contrast(p.mtg_k,p[m])])
t=pd.DataFrame(out,columns='dataset budget comparison mtg other diff lo hi p'.split())
key=t.comparison!='kmeans'
assert key.sum()==24
t.loc[key,'holm_primary']=holm(t.loc[key,'p'])
t.to_csv('starts.csv',index=False)
pd.DataFrame(rep,columns='dataset method mean_shift mae max'.split()).to_csv('starts_replay.csv',index=False)
print(t[key].round(5).to_string(index=False))
print(t.groupby('comparison')['diff'].agg(['mean','min','max']))
print(t.groupby('comparison')['diff'].agg(lambda v:sum(v>0)))
print(t[key].groupby('comparison')['holm_primary'].agg(lambda v:sum(v<.05)))
