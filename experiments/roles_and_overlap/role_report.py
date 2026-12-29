from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/roles_and_overlap"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_OUT)
import numpy as np,json,csv,hashlib
from pathlib import Path
from scipy import stats
from role_methods import NAMES
tasks="cifar10 eurosat pets dtd food101 cifar100".split()
cfg=[(10,1000,10000),(10,1000,5000),(37,60,3669),(47,50,1880),(101,100,25250),(100,100,10000)]
out=Path("summary")
out.mkdir(exist_ok=True)
if (_ROOT / "results/cifar10/syn5_p0_test.jsonl").exists():
    import subprocess
    subprocess.run([_sys.executable, str(_HERE / "role_archive.py")], check=True)
with open("original_mtg.csv",newline="")as f:
    original={(r["task"],int(r["seed"]),int(r["pool"]),int(r["budget"])):float(r["acc"]) for r in csv.DictReader(f)}
assert len(original)==960
def table(filename,cols,rows):
    with open(out/filename,"w",newline="")as f:
        w=csv.writer(f)
        w.writerow(cols.split())
        w.writerows(rows)
def contrast(delta):
    assert delta.shape==(20,)
    mu=delta.mean()
    se=stats.sem(delta)
    extra=stats.t.ppf(.975,19)*se
    p=stats.ttest_1samp(delta,0).pvalue if se else float(mu==0)
    return (mu,mu-extra,mu+extra,p)
samples=[];rows=[];results=[];indices=[];replay=[];checks=[]
pairs=[(0,1),(0,2),(0,3),(0,4),(1,3),(2,3),(3,4)]
for di,d in enumerate(tasks):
    C,n,N=cfg[di]
    bs=[5,10,25,50] if di<2 else [2,5,10,25]
    metrics=np.empty((5,20,2,4))
    match=np.empty((len(pairs),20,2,4))
    archived=np.empty((20,2,4))
    masks={}
    for seed in range(20):
        file=f"{d}-{seed:02}.npz"
        with np.load(Path("choices")/file)as z, np.load(Path("correct")/file)as y:
            assert len(z.files)==13 and len(y.files)==40
            assert len(z["support"])==len(set(z["support"]))==5*C
            for v in (0,1):
                gate=z[f"gate{v}"]
                assert gate.shape==(C*n,) and np.all(gate.reshape(C,n).sum(1)==round(.9*n))
                if v not in masks:masks[v]=gate
                assert np.array_equal(gate,masks[v])
                picks=[]
                for i,m in enumerate(NAMES):
                    a=z[f"{v}_{m}"]
                    assert a.shape==(C,max(bs)) and np.all(a//n==np.arange(C)[:,None])
                    assert len(set(a.ravel()))==C*max(bs) and gate[a].all()
                    picks.append(a)
                    for j,b in enumerate(bs):
                        hit=y[f"{v}_{m}_{b}"]
                        assert hit.dtype==np.uint8 and hit.shape==((N+7)//8,)
                        q=np.unpackbits(hit)
                        assert not q[N:].any()
                        pct=100.*q[:N].mean()
                        metrics[i,seed,v,j]=pct
                        samples.append([d,seed,v,b,m,pct])
                for j,b in enumerate(bs):
                    archived[seed,v,j]=100*original[d,seed,v,b]
                    for h,(k,l)in enumerate(pairs):
                        match[h,seed,v,j]=np.isin(picks[k][:,:b],picks[l][:,:b]).mean()
    miss=metrics[0]-archived
    checks.append([d,np.count_nonzero(np.abs(miss)>1e-8),miss.mean(),np.abs(miss).mean(),np.abs(miss).max()])
    for v in (0,1):
        for seed in range(20):
            for k,b in enumerate(bs):
                replay.append([d,seed,v,b,metrics[0,seed,v,k],archived[seed,v,k],miss[seed,v,k]])
    for i,m in enumerate(NAMES):
        each=metrics[i].mean((0,1))
        rows.append([d,m,metrics[i].mean(),each[:2].mean(),each[2:].mean(),*each])
    for h,(i,j)in enumerate(pairs):
        delta=metrics[i]-metrics[j]
        vals=contrast(delta.mean((1,2)))
        x=match[h]
        indices.append([d,NAMES[i],NAMES[j],x.mean(),*x.mean((0,1))])
        results.append([d,NAMES[i],NAMES[j],*vals,None,delta[:,:,:2].mean(),delta[:,:,2:].mean(),
                        *delta.mean((0,1))])
primary=[r for r in results if r[1]=="fixed" and r[2] in ("reference","balanced")]
assert len(primary)==12
def correct(r):
    return r[6]
ranked=sorted(primary,key=correct)
prev=0
for i,row in enumerate(ranked):
    prev=max(prev,min(1,row[6]*(12-i)))
    row[7]=prev
table("accuracy.csv","dataset draw pool budget method top1_pct",samples)
table("means.csv","dataset method mean_pct small_pct large_pct first second third fourth",rows)
table("paired.csv","dataset first_method second_method diff_pp lower upper unadjusted_p holm_12 small_pp large_pp B1 B2 B3 B4",results)
table("set_overlap.csv","dataset first_method second_method mean_fraction B1 B2 B3 B4",indices)
table("replay.csv","dataset draw pool budget replay_pct original_pct change_pp",replay)
table("replay_by_dataset.csv","dataset changed_of_160 mean_change mean_abs_change max_abs_change",checks)
for d in tasks:
    q=[r for r in results if r[0]==d and r[1]=="fixed"]
    print(d," ".join(f"{r[2]} {r[3]:+.4f}"+(f" q={r[7]:.5g}" if r[7]!=None else "") for r in q))
for i,j in pairs:
    a=[r for r in results if (r[1],r[2])==(NAMES[i],NAMES[j])]
    relative=[r[3]for r in a]
    print(NAMES[i],"-",NAMES[j],"all %.5f small %.5f" % (np.mean(relative),np.mean([r[8]for r in a])), "positive",sum(v>0 for v in relative))
print("max abs dataset change, max abs cell change",max(abs(r[2])for r in checks),max(abs(r[4])for r in checks))
print("verified",len(samples),"scores and",len(results),"paired contrasts")
