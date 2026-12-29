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
import numpy as np,pandas as pd,json
from assess import contrast,holm
methods='mtg_k random kmeans herding clipfilter kmed_nogap'.split()
def run():
 records=[]; rows=[]; byseed=[]; summaries=[]; replay=[]
 for d,n in [('pets',37),('dtd',47)]:
  ids=sum([[json.loads(x) for x in Path(f'{d}-pairs-{b}.jsonl').read_text().splitlines()] for b in [0,5,10,15]],[])
  assert [s['seed'] for s in ids]==list(range(20))
  assert all(len(r['A'])==len(r['B'])==5*n and len(set(r['A']+r['B']))==n*10 for r in ids)
  f=pd.concat([pd.read_json(f'{d}-overlap-{b}.jsonl',lines=True) for b in [0,5,10,15]],ignore_index=True)
  assert len(f)==2040 and set(f.seed)==set(range(20))
  assert not f.duplicated(['seed','train','edited','method','budget']).any()
  f.acc*=100
  assert f.acc.between(0,100).all()
  real=f[f.method=='erm'].groupby('seed').acc.mean()
  t=f[f.method!='erm'].copy()
  assert len(t)==2000 and t.sources_per_class.between(1,5).all()
  t['condition']=np.where(t.train==t.edited,'same','different')
  assert (t.groupby(['seed','condition','budget','method']).size()==2).all()
  ref=_ROOT / 'results' / d / 'strict5_test.jsonl'
  if ref.exists():
   old=pd.read_json(ref,lines=True).set_index(['seed','method','budget']).acc*100
   rebuilt=f[(f.train=='A')&(f.edited!='B')].set_index(['seed','method','budget']).acc
   overlap=old.index.intersection(rebuilt.index)
   diff=old.reindex(overlap)-rebuilt.reindex(overlap)
   for k,g in diff.groupby(level='method'):replay.append([d,k,len(g),g.mean(),g.abs().mean(),g.abs().max()])
  p=t.pivot_table(index=['seed','condition'],columns='method',values='acc')
  assert p.shape==(40,7) and not p.isna().any().any()
  s=p.xs('same',level=1)
  q=p.xs('different',level=1)
  for name,x in [('same',s),('different',q)]:
   for m in ['erm','all',*methods]:
    a=real if m=='erm' else x[m]
    records.append([d,name,m,a.mean(),(a-real).mean(),(a-x['random']).mean(),(x.mtg_k-a).mean()])
   for b,g in t[t.condition==name].groupby(['method','budget']):
    summaries.append([d,name,*b,g.acc.mean(),g.sources_per_class.mean()])
   for k in methods+['all']:
    if k!='mtg_k':rows.append([d,name,'mtg_minus_'+k,*contrast(x.mtg_k,x[k])])
   rows.append([d,name,'mtg_minus_real',*contrast(x.mtg_k,real)])
  for k in s.columns:rows.append([d,'different_minus_same',k,*contrast(q[k],s[k])])
  rows.append([d,'different_minus_same','interaction',*contrast(q.mtg_k-q.random,s.mtg_k-s.random)])
  byseed.append(pd.DataFrame({'dataset':d,'seed':s.index,'same_mtg':s.mtg_k,'same_random':s.random,'different_mtg':q.mtg_k,'different_random':q.random,'real':real}))
 out=pd.DataFrame(rows,columns='dataset condition target diff lo hi p'.split())
 key=(out.condition=='different_minus_same')&out.target.isin(['mtg_k','random','interaction'])
 assert key.sum()==6
 out.loc[key,'holm_primary']=holm(out.loc[key,'p'])
 out.to_csv('source_effects.csv',index=False)
 tab=pd.DataFrame(records,columns='dataset condition method acc vs_real vs_random mtg_minus_method'.split())
 tab.to_csv('source_means.csv',index=False)
 pd.DataFrame(summaries,columns='dataset condition method budget acc sources'.split()).to_csv('source_budgets.csv',index=False)
 pd.concat(byseed).to_csv('source_pairs.csv',index=False)
 rep=pd.DataFrame(replay,columns='dataset method n original_minus_rerun mae max'.split())
 rep.to_csv('source_replay.csv',index=False)
 print('primary tests')
 print(out[key].round(6).to_string(index=False))
 print(tab.round(4).to_string(index=False))
 print(rep.round(4).to_string(index=False))
 print('secondary')
 print(out[(out.target.isin(['mtg_minus_random','mtg_minus_kmed_nogap','mtg_minus_kmeans']))].round(5).to_string(index=False))
if __name__=='__main__':run()
