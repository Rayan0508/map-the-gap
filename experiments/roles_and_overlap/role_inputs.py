import ast
import sys
import numpy as np
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src"))
import common
from clf import prep
tasks="cifar10 eurosat pets dtd food101 cifar100".split()
def read_labels(task):
    if task=='cifar10':
        ytr,yte=[np.load(str(common.DATA / (s + "_y.npy")))for s in ("train","test")]
        common.load_cifar=lambda: (None,ytr,None,yte)
    else:
        with np.load(str(common.DATA / (task + ".npz")))as f:
            ytr,yte=f['ytr'],f['yte']
        common._CACHE_DATA[task]=None,ytr,None,yte
    return ytr,yte

def build(task):
    assert task in tasks
    cfg=common.TASKS[task]
    C=len(cfg["classes"])
    ytr,yte=read_labels(task)
    sp,lab=common.splits(task)
    aux=sp["aux"];yc=lab["aux"]
    assert np.array_equal(yc,np.repeat(np.arange(C),cfg['n_aux']))
    assert len(set(np.r_[sp['aux'],sp['val'],sp['pool']]))==len(ytr)
    assert len(set(sp["test"]))==len(yte)
    program=ast.parse((common.ROOT / "src/run_syn.py").read_text(encoding="utf8"))
    defs=[n for n in program.body if isinstance(n,ast.FunctionDef) and n.name in ("pool","keep_top")]
    assert len(defs)==2
    frame=dict(a=SimpleNamespace(task=task,gen="gen"),aux=aux,C=C,yc=yc,CACHE=common.CACHE,np=np,prep=prep)
    exec(compile(ast.Module(body=defs,type_ignores=[]),"src/run_syn.py","exec"),frame)
    pools={}
    for v in (0,1):
        f,s=frame["pool"](v)
        assert len(f)==len(yc)==len(s)
        gate=frame["keep_top"](s,.9)
        assert np.all(np.bincount(yc[gate])==round(cfg["n_aux"]*.9))
        assert np.isfinite(f).all() and np.isfinite(s).all()
        pools[v]=(f,gate)
    xtrain=prep(np.load(common.feat_path(task,"train")))
    assert len(xtrain)==len(ytr)
    return cfg,C,ytr,sp,lab,xtrain,pools

def features_for_scoring(task,sp,lab):
    return prep(np.load(common.feat_path(task,"test")))[sp["test"]],lab["test"]

if __name__=="__main__":
    for task in tasks:
        cfg,C,ytr,sp,lab,xtrain,pools=build(task)
        print(task,C,len(ytr),len(lab["test"]),cfg["budgets"],len(lab["aux"]),flush=True)
