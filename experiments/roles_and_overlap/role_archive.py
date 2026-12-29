from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/roles_and_overlap"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_OUT)
import json,sys,csv
from pathlib import Path
rows=[]
for d in "cifar10 eurosat pets dtd food101 cifar100".split():
    path=(_P(sys.argv[1]) if len(sys.argv) > 1 else (_ROOT / "results")) / d / "syn5_p0_test.jsonl"
    for r in map(json.loads,path.read_text().splitlines()):
        if r["method"]=="mtg_k":
            rows.append((d,r["seed"],r["pool"],r["budget"],r["acc"]))
assert len(rows)==len({k[:4]for k in rows})==960
with open("original_mtg.csv","w",newline="")as f:
    w=csv.writer(f)
    w.writerow(["task","seed","pool","budget","acc"])
    w.writerows(sorted(rows))
