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
from assess import ds
from pathlib import Path
def primary_masks(d):
 f=pd.read_json(d+'-transfer.jsonl',lines=True)
 primary=f[(f.model=='dino')&f.method.isin(['mtg_k','kmeans','random'])]
 assert len(primary)==120 and not primary.duplicated(['seed','pool','method']).any()
 subset=Path(d+'-primary.npz')
 with np.load(d+'-test.npz') as m:
  y=m['labels']; ok=m['ok'][primary.index.to_numpy()]
 np.savez_compressed(subset,rows=primary.index.to_numpy(),labels=y,ok=ok)
 correct=np.unpackbits(ok,axis=1)[:,:len(y)]
 assert np.allclose(correct.mean(1),primary.acc)
 table=pd.DataFrame(correct,index=pd.MultiIndex.from_frame(primary[['seed','method','pool']]))
 a=table.groupby(level=['seed','method']).mean()*100.
 return a,y
def run(draws=5000,batch=125):
 out=[]
 for n,d in enumerate(ds):
  a,y=primary_masks(d)
  rng=np.random.default_rng(84137+n)
  cks=['random','kmeans']
  z=np.stack([(a.xs('mtg_k',level=1)-a.xs(k,level=1)).to_numpy() for k in cks]).astype('float32')
  assert z.shape==(2,20,len(y))
  idx=[np.flatnonzero(y==k) for k in np.unique(y)]
  boot=[]
  for b in range(0,draws,batch):
   n=min(batch,draws-b)
   seeds=rng.multinomial(20,[.05]*20,n).astype('float32')/20.
   cases=np.empty((n,len(y)),dtype='float32')
   for ix in idx:
    cases[:,ix]=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),n)
   boot.append(np.sum((seeds@z)*cases[None,:,:],axis=2,dtype=np.float64)/len(y))
  v=np.hstack(boot)
  assert v.shape==(2,draws)
  for i,k in enumerate(cks):
   out.append([d,k,len(y),z[i].mean(dtype=np.float64),*np.quantile(v[i],[.025,.975])])
 df=pd.DataFrame(out,columns='dataset comparison n_test diff lower upper'.split())
 orig=pd.read_csv('contrasts.csv').query('encoder=="dino" and comparison in ["random","kmeans"]')
 both=df.merge(orig,on=['dataset','comparison'],validate='1:1')
 assert len(both)==12 and np.allclose(both.diff_x,both.diff_y)
 df.to_csv('transfer_twosample.csv',index=False)
 print(df.round(4).to_string(index=False))
if __name__=='__main__':run()
