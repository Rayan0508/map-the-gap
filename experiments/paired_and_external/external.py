from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/paired_and_external"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_ROOT)
import sys,numpy as np,runpy,clf,os,torch
lo,hi=map(int,sys.argv[1:])
tag='external'+str(lo)
for _old in [_ROOT / f'results/cifar10/{tag}_test.jsonl', _OUT / f'{tag}.bin']:
 if _old.exists(): _old.unlink()
X=clf.prep(np.load(_OUT / 'external_feat.npy'))
labels=np.load(_ROOT / 'data/cifar101_labels.npy')
def score(model,unused_x,unused_y):
 ok=clf.predict_proba(model,X).argmax(1)==labels
 with open(_OUT / (tag + '.bin'), 'ab') as f:
  f.write(np.packbits(ok).tobytes())
 return float(ok.mean())
clf.accuracy=score
sys.argv=['run_syn.py','cifar10','--seeds',f'{lo}-{hi}','--tag',tag,'--no_cv','--n_real','5','--only','random,mtg_k,kmeans,probcover,kmed_nogap,kmed_notrim']
runpy.run_path('src/run_syn.py')
print('done')
