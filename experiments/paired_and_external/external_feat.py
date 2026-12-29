from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/paired_and_external"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_ROOT)
import numpy as np,common
from features import embed
x=np.load(_ROOT / 'data/cifar101_data.npy')
y=np.load(_ROOT / 'data/cifar101_labels.npy')
assert x.shape==(2000,32,32,3) and y.shape==(2000,) and set(y)==set(range(10))
print(np.bincount(y),flush=True)
a,b,c,d=common.load_cifar()
for t in (a,c):
 print('overlap',len(set(map(bytes,x))&set(map(bytes,t))))
f=embed(c[:500])
ref=np.load(common.feat_path('cifar10','test'),mmap_mode='r')[:500]
cos=np.sum(f*ref,axis=1)/(np.linalg.norm(f,axis=1)*np.linalg.norm(ref,axis=1))
print('check',cos.min(),cos.mean(),np.max(abs(f-ref)),flush=True)
assert cos.min()>.999
np.save(_OUT / 'external_feat.npy', embed(x))
