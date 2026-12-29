from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/transfer_and_source"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_OUT)
import sys,runpy,json,time
import numpy as np,torch,common
from pathlib import Path
from clf import prep,fit,predict_proba
def evaluate(d):
 if d!='cifar10':
  z=np.load(str(_ROOT / 'data' / (d + '.npz')))
  common._CACHE_DATA[d]=None,z['ytr'],None,z['yte']
 sys.argv=['run_syn.py',d,'--seeds','1-0','--tag','unused']
 a=runpy.run_path(str(_ROOT / 'src/run_syn.py'))
 torch.set_num_threads(2)
 picks=np.load(d+'-picks.npz')
 di=np.load(d+'-features.npz')
 assert np.array_equal(di['yt'],a['ye'])
 dinoreal=prep(di['real'])
 dinotest=prep(di['test'])
 dinopool=[prep(di['pool0']),prep(di['pool1'])]
 y=a['yc']; C=a['C']
 ids=di['realidx']
 masks=[]
 methods=[key[4:] for key in picks.files if key.startswith("0_0_")]
 assert len(methods)==10
 t=time.time()
 with open(d+'-transfer.jsonl','w') as f:
  for seed in range(20):
   r=picks['support_'+str(seed)]
   assert np.array_equal(common.real_subset(d,5,seed),r)
   tr=np.searchsorted(ids,r)
   assert np.array_equal(ids[tr],r)
   yr=a['ytr'][r]
   for enc,real,test,pool in [('resnet',a['F'][r],a['Xe'],[a['POOLS'][i][0] for i in [0,1]]),('dino',dinoreal[tr],dinotest,dinopool)]:
    for v in [-1,0,1]:
     for method in (['erm'] if v==-1 else methods):
      if v==-1:
       X,Y=real,yr
      else:
       ix=picks[f'{seed}_{v}_{method}']
       assert np.all(np.bincount(y[ix])==5)
       X,Y=np.vstack([real,pool[v][ix]]),np.r_[yr,y[ix]]
      model=fit(X,Y,C,wd=0.01,device='cuda')
      probs=predict_proba(model,test)
      assert np.isfinite(probs).all()
      ok=probs.argmax(1)==a['ye']
      masks.append(np.packbits(ok))
      print(json.dumps(dict(seed=seed,pool=v,model=enc,method=method,acc=float(ok.mean()))),file=f,flush=True)
   print(d,seed,round(time.time()-t,1),flush=True)
 assert len(masks)==840
 np.savez_compressed(d+'-test.npz',ok=np.stack(masks),labels=a['ye'])
 common._CACHE_DATA.clear()
for d in sys.argv[1:]:evaluate(d)
print('done')
