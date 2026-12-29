from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/aircraft"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_OUT)
from pathlib import Path
from collections import Counter
import hashlib,json,csv
import numpy as np
with open("image_manifest.csv",newline="") as f:
    group=np.asarray([int(r["class_id"]) for r in csv.DictReader(f) if r["split"]=="test"])
n=np.bincount(group)
assert Counter(n)=={33:67,34:33} and len(group)==3333
weights=1/(n[group]*100.0)
assert np.isclose(weights.sum(),1.0)
methods="mtg random kmeans10 kmeans10_gate herding_gate no_real".split()
rows=[]
cell={}
for m in methods:cell[m]=np.empty((20,2,2,2))
for i in range(20):
    with np.load(f"scored/draw{i:02d}.npz") as a:
        for m in methods:
            for v in range(2):
                for j,b in enumerate((2,5)):
                    hit=np.unpackbits(a[f"{v}_{b}_{m}"])[:len(group)]
                    bal=np.mean(np.bincount(group,weights=hit)/n)
                    assert abs(bal-np.dot(hit,weights))<1.e-10
                    cell[m][i,v,j]=[100*hit.mean(),100*bal]
with open("report/contrasts.csv",newline="") as f:
    raw={r["baseline"]:float(r["mtg_pp"])for r in csv.DictReader(f)}
for m in methods:
    means=cell[m].mean((0,1,2))
    dif=(cell["mtg"]-cell[m]).mean((0,1,2))
    if m!="mtg":assert abs(raw[m]-dif[0])<1.e-8
    rows.append([m,*means,*dif])
with open("balanced_accuracy.csv","w",newline="")as f:
    w=csv.writer(f)
    w.writerow(["method","image_pct","class_pct","image_diff_pp","class_diff_pp"])
    w.writerows(rows)
print("Per-class sensitivity computed from 480 frozen outcomes.")
