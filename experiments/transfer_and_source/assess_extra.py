from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/transfer_and_source"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_OUT)
import numpy as np,pandas as pd
from assess import ds,contrast,holm
def duplicates():
 results=[]
 for d in ds:
  df=pd.read_json(d+'-transfer.jsonl',lines=True)
  f=np.load(d+'-test.npz')
  ok=np.unpackbits(f['ok'],axis=1)[:,:len(f['labels'])]
  assert np.allclose(ok.mean(1),df.acc)
  _kp = _ROOT / f'results/roles_and_overlap/keep_{d}.npy'
  assert _kp.is_file()
  keep = np.load(_kp)
  assert (~keep).sum()=={'dtd':7,'cifar100':10,'food101':13}.get(d,0)
  df['clean']=ok[:,keep].mean(1)
  df=df[df.model=='dino']
  for col in ('acc','clean'):
   t=df.pivot_table(index='seed',columns='method',values=col)*100
   for name in ['random','kmeans']:results.append([d,col,name,*contrast(t.mtg_k,t[name])])
 t=pd.DataFrame(results,columns='dataset data comparator diff lo hi p'.split())
 t['holm']=t.groupby('data').p.transform(holm)
 t.to_csv('transfer_clean.csv',index=False)
 print(t[t.data=='clean'].round(4).to_string(index=False))
def agreement():
 rows=[];diff=[]
 for d in ds:
  t=pd.read_json(d+'-agreement.jsonl',lines=True)
  assert len(t)==440 and not t.duplicated(['seed','pool','method']).any()
  t['rate']=100*t.agree/t.n
  s=t.pivot_table(index='seed',columns='method',values='rate')
  assert s.shape==(20,11) and s.notna().all().all()
  for name in s.columns:rows.append([d,name,s[name].mean()])
  diff.append([d,*contrast(s.mtg_k,s.kcenter_gate)])
 table=pd.DataFrame(rows,columns=['dataset','method','rate']).pivot(index='dataset',columns='method',values='rate')
 table.to_csv('agreement_means.csv')
 dif=pd.DataFrame(diff,columns='dataset diff lo hi p'.split())
 dif.to_csv('agreement_comparison.csv',index=False)
 print(table.round(2),table.mean(axis=0).round(3))
 print(dif.round(3))
def check_source():
 test=pd.concat([pd.read_json(f'dtd-sensitivity-{b}.jsonl',lines=True) for b in [0,5,10,15]],ignore_index=True)
 assert len(test)==640 and not test.duplicated(['seed','train','edited','budget','method']).any()
 test['condition']=np.where(test.train==test.edited,'same','different')
 rows=[]
 for col in ['acc','clean']:
  p=test.pivot_table(index='seed',columns=['condition','method'],values=col)*100.
  assert p.shape==(20,4) and p.notna().all().all()
  for m in ('mtg_k','random'):rows.append([col,m,p['same'][m].mean(),p['different'][m].mean(),*contrast(p['different'][m],p['same'][m])])
  same=p['same'].mtg_k-p['same'].random
  dif=p['different'].mtg_k-p['different'].random
  rows.append([col,'interaction',same.mean(),dif.mean(),*contrast(dif,same)])
 t=pd.DataFrame(rows,columns='test comparison same different diff lo hi p'.split())
 t.to_csv('dtd_source_clean.csv',index=False)
 print(t.round(4).to_string(index=False))
if __name__=='__main__':
 duplicates()
 agreement()
 check_source()
