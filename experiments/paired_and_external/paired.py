from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/paired_and_external"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_ROOT)
from pathlib import Path
import numpy as np,pandas as pd
from scipy import stats
series=[]
for d in 'cifar10 eurosat pets dtd food101 cifar100'.split():
 a=pd.concat([pd.read_json(_OUT / (d + '.jsonl'), lines=True), pd.read_json(_OUT / ('matched_' + d + '.jsonl'), lines=True)])
 p=a.pivot(index=['seed','pool'],columns='method',values='acc')
 assert p.shape==(40,11) and not p.isna().any().any()
 m=p.groupby('seed').mean()*100
 for name in ['kmeans_gate','herding_gate','plain','paired_source']:
  z=m.mtg_k-m[name]
  lo,hi=stats.t.interval(.95,19,loc=z.mean(),scale=stats.sem(z))
  series.append(dict(data=d,baseline=name,MtG=m.mtg_k.mean(),ref=m[name].mean(),delta=z.mean(),low=lo,high=hi,p=stats.ttest_1samp(z,0).pvalue))
df=pd.DataFrame(series)
for f in [['kmeans_gate','herding_gate'],['plain'],['paired_source']]:
 s=df[df.baseline.isin(f)].sort_values('p')
 df.loc[s.index,'holm']=np.minimum(1,np.maximum.accumulate(s.p.values*np.arange(len(s),0,-1)))
df.to_csv(_OUT / 'paired.csv', index=False)
print(df[['data','baseline','delta','holm']].round(5).to_string(index=False))
print(df.groupby('baseline').delta.mean())
