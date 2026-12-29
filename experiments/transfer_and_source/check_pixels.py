from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/transfer_and_source"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_OUT)
import hashlib,json,numpy as np,common
def hh(a):
 return [hashlib.sha256(x.tobytes()).digest() for x in a]
for d in ('pets','dtd'):
 grid,_,test,_=common.load_data(d)
 sp,_=common.splits(d)
 x=set(hh(grid[sp['pool']]))
 print(d,'training pool indexed',len(sp['pool']),'unique pixels',len(x),'overlap with test',len(x.intersection(hh(test[sp['test']]))))
 g=np.load(str(_ROOT / 'cache' / d / 'genreal_s0.5/all.npz'))
 edits=hh(g['im32'])
 pix=set(edits)
 print('edits',len(edits),'unique',len(pix),'training picture matches',len(pix & x),'test picture matches',len(pix.intersection(hh(test[sp['test']]))))
 common._CACHE_DATA.clear()
