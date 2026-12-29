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
from scipy import stats
import numpy as np,pandas as pd
def holm(p):
 p=np.array(p); i=np.argsort(p)
 return np.minimum(1,np.maximum.accumulate(p[i]*np.arange(len(p),0,-1)))[i.argsort()]
ds='cifar10 eurosat pets dtd food101 cifar100'.split()
def contrast(u,v):
 z=u-v
 lo,hi=stats.t.interval(.95,len(z)-1,loc=z.mean(),scale=stats.sem(z))
 return [z.mean(),lo,hi,stats.ttest_1samp(z,0).pvalue]
def transfer():
 rows=[]; table=[];replay=[]
 for d in ds:
  df=pd.read_json(d+'-transfer.jsonl',lines=True)
  mask=np.load(d+'-test.npz')
  ok=np.unpackbits(mask['ok'],axis=1)[:,:len(mask['labels'])]
  assert len(df)==840 and np.allclose(ok.mean(1),df.acc)
  assert all((df.groupby(['seed','model']).size()==21))
  assert not df.duplicated(['seed','model','pool','method']).any()
  assert set(df.seed)==set(range(20))
  x=df.pivot(index=['seed','pool','method'],columns='model',values='acc')*100
  assert not x.isna().any().any()
  _op = _ROOT / 'results' / d / 'syn5_p0_test.jsonl'
  if _op.exists():
   orig=pd.read_json(_op,lines=True)
   ref=orig.query('budget==5').set_index(['seed','pool','method']).acc*100
   for k in ['mtg_k','random','kmeans','herding','clipfilter']:
    dif=x.resnet.xs(k,level='method')-ref.xs(k,level='method')
    assert len(dif)==40 and not dif.isna().any()
    replay.append([d,k,dif.mean(),dif.abs().mean(),dif.abs().max()])
  for enc in ['resnet','dino']:
   p=x[enc].unstack().groupby('seed').mean()
   assert p.shape==(20,11) and not p.isna().any().any()
   for k in p.columns:
    table.append([d,enc,k,p[k].mean()])
    if k!='mtg_k':rows.append([d,enc,k,*contrast(p.mtg_k,p[k])])
 out=pd.DataFrame(rows,columns='dataset encoder comparison diff lo hi p'.split())
 key=(out.encoder=='dino')&out.comparison.isin(['kmeans','random'])
 assert key.sum()==12
 out.loc[key,'holm_primary']=holm(out.loc[key,'p'])
 out.to_csv('contrasts.csv',index=False)
 t=pd.DataFrame(table,columns=['dataset','encoder','method','acc']).pivot(index=['dataset','encoder'],columns='method',values='acc')
 t.to_csv('means.csv')
 pd.DataFrame(replay,columns=['dataset','method','mean_shift','mae','max']).to_csv('replay.csv',index=False)
 print(out[key].round(5).to_string(index=False))
 print(t.round(3).to_string())
 print('Average over datasets, MtG minus comparator, pp')
 print(out.pivot_table(index='comparison',columns='encoder',values='diff').round(4))
def gates():
 rows=[]
 for d in ['pets','dtd']:
  t=pd.concat([pd.read_json(f'{d}-gate-{i}.jsonl',lines=True) for i in (0,5,10,15)])
  assert len(t)==640
  g=t.pivot(index=['seed','pool','budget'],columns='method',values='acc')*100
  assert g.shape==(160,4) and not g.isna().any().any()
  table=g.groupby('budget').mean()
  print(d,table.round(4))
  print('B25 overlap, gate 50', t[(t.budget==25)&(t.method=='50')].overlap.mean())
  for label,buds in [('all',[2,5,10,25]),('slack',[2,5,10]),('2',[2]),('5',[5]),('10',[10]),('25',[25])]:
   p=g.loc[g.index.get_level_values('budget').isin(buds)].groupby('seed').mean()
   for k in ['10','30','50']:
    rows.append([d,label,k,p[k].mean(),p['clip'].mean(),*contrast(p[k],p['clip'])])
 result=pd.DataFrame(rows,columns='dataset group exclusion MtG CLIP diff lo hi p'.split())
 result.to_csv('exclusion.csv',index=False)
 print(result[result.group.isin(['all','slack'])].round(4))
if __name__=='__main__':
 gates()
 transfer()
