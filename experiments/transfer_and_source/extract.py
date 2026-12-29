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
import sys, time, json
import numpy as np, torch, timm
from torch.nn import functional as F
import common
model=timm.create_model('vit_small_patch14_dinov2.lvd142m',pretrained=True,num_classes=0,img_size=224).cuda().eval()
cfg=model.pretrained_cfg
print(cfg,flush=True)
mean=torch.tensor(cfg['mean'],device='cuda')[None,:,None,None]
sd=torch.tensor(cfg['std'],device='cuda')[None,:,None,None]
@torch.inference_mode()
def embed(x):
 arr=[]
 for b in range(0,len(x),128):
  t=torch.as_tensor(np.ascontiguousarray(x[b:b+128]),device='cuda').permute(0,3,1,2).float()/255
  if t.shape[-2:]!=(224,224):
   t=F.interpolate(t,size=(224,224),mode='bicubic',align_corners=False).clamp(0,1)
  with torch.autocast('cuda',dtype=torch.float16): o=model((t-mean)/sd)
  arr.append(o.float().cpu().numpy())
 x=np.concatenate(arr)
 assert x.shape==(len(x),384) and np.isfinite(x).all() and x.std()>0
 return x
def task(d):
 t=time.time()
 train,y,test,yt=common.load_data(d)
 sp,lab=common.splits(d)
 indices=np.unique(np.concatenate([common.real_subset(d,5,s) for s in range(20)]))
 assert set(indices)<=set(sp['pool']) and not set(indices)&set(sp['aux'])
 results={'realidx':indices,'real':embed(train[indices]),'test':embed(test[sp['test']]),'yt':lab['test']}
 for sub in ['gen','gen_v1']:
  _gp=(_ROOT / 'cache')/d/sub/'all.npz'
  if not _gp.exists(): continue
  with np.load(_gp) as g:
   variants=g['var'];src=g['src']
   images=g['im32']
   for v in (0,1):
    if 'pool'+str(v) in results: continue
    rows=np.where(variants==v)[0]
    if not rows.size: continue
    rev={src[j]:j for j in rows}
    assert sorted(src[rows])==sorted(sp['aux'])
    results['pool'+str(v)]=embed(images[[rev[k] for k in sp['aux']]])
 assert 'pool0' in results and 'pool1' in results
 np.savez(d+'-features.npz',**results)
 print(d,{k:v.shape for k,v in results.items()},round(time.time()-t,1),flush=True)
 common._CACHE_DATA.clear()
for d in sys.argv[1:]:
 task(d)
print('done')
