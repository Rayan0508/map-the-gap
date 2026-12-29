from pathlib import Path
import sys, hashlib, zipfile, ast, os, json, platform
os.environ.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
import numpy as np
import scipy, sklearn
from scipy.spatial.distance import cdist
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import CACHE, TASKS, class_names, splits, real_subset, feat_path
import common
from clf import prep
import baselines as BL, select_lib as S
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pixels(path,member):
    with zipfile.ZipFile(path)as z:
        entry=z.getinfo(member+".npy")
        assert entry.compress_type==zipfile.ZIP_STORED
        with open(path,'rb')as f:
            f.seek(entry.header_offset)
            assert f.read(4)==b"PK\x03\x04"
            f.seek(entry.header_offset+26)
            l1=int.from_bytes(f.read(2),"little")
            l2=int.from_bytes(f.read(2),"little")
            f.seek(l1+l2,1)
            version=np.lib.format.read_magic(f)
            assert version in [(1,0),(2,0)]
            read=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
            shape,fortran,dtype=read(f)
            assert not fortran and dtype==np.uint8 and shape[1:]==(224,224,3)
            offset=f.tell()
    return np.memmap(path,dtype=dtype,mode="r",offset=offset,shape=shape)
def dist_metric(G,R,chosen):
    cur=cdist(G,R).min(1)
    vals=[cur.sum()]
    for i in chosen:
        cur=np.minimum(cur,cdist(G,G[i:i+1]).ravel())
        vals.append(cur.sum())
    return list(map(float,vals))
def main(out,frozen=None):
    out.mkdir(parents=True, exist_ok=True)
    task="food101"
    taskdir=CACHE/task/"gen"
    n,v,seed=5,0,0
    cfg=TASKS[task]
    C=len(cfg["classes"])
    assert cfg['n_real']==10
    names,template=class_names(task)
    cls=names.index("dumplings")
    assert cls==32 and C==101
    with np.load(str(ROOT / "data/food101.npz"))as f:
        ytr,yte=f["ytr"],f["yte"]
    common._CACHE_DATA[task]=(None,ytr,None,yte)
    sp,lab=splits(task)
    aux=sp["aux"];yc=lab["aux"]
    ids=np.flatnonzero(yc==cls)
    with np.load(taskdir/"all.npz")as p:
        row={(int(s),int(t)):i for i,(s,t)in enumerate(zip(p["src"],p["var"]))}
    gi=np.array([row[int(s),v]for s in aux])
    real_pix=pixels(str(ROOT / "data/food101.npz"),'xtr')
    edit_pix=pixels(taskdir/'all.npz','im32')
    train=prep(np.load(feat_path(task,"train")))
    edits=prep(np.load(taskdir/'feat.npy'))[gi]
    scores=np.load(taskdir/'clip.npy')[gi][np.arange(len(aux)),yc].astype(np.float32)
    gate=np.zeros(len(aux),bool)
    for c in range(C):
        ix=np.flatnonzero(yc==c)
        gate[ix[np.argsort(-scores[ix])[:round(.9*len(ix))]]]=True
    assert len(ids)==100 and gate[ids].sum()==90
    fn=[q for q in ast.parse((ROOT / "src/run_syn.py").read_text(encoding="utf8")).body if isinstance(q,ast.FunctionDef)and q.name=="kcenter"]
    assert len(fn)==1
    runtime=dict(yc=yc,C=C,np=np,cdist=cdist)
    exec(compile(ast.Module(body=fn,type_ignores=[]),"src/run_syn.py","exec"),runtime)
    files=["common","clf","baselines","select_lib","run_syn"]
    facts=dict(task=task,cls=cls,category=names[cls],seed=seed,pool=v,template=template,versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),codes={f:digest((ROOT / "src")/(f+".py"))for f in files},pixels={})
    def keep_image(label,x):
        file=out/(label+".png")
        assert x.shape==(224,224,3)
        Image.fromarray(np.array(x,copy=True)).save(file)
        with Image.open(file) as img:assert np.array_equal(np.asarray(img),x)
        facts["pixels"][label]=hashlib.sha256(x.tobytes()).hexdigest()
    for n in (5,10):
        train_ix=real_subset(task,n,seed); yr=ytr[train_ix]
        er,eg,_=S.embed("pca50",train[train_ix],edits,seed)
        train_rows=train_ix[yr==cls]
        su=er[yr==cls]
        ed=eg[ids]
        budget=25 if n==5 else 5
        s=np.asarray(BL.sel_gap_kmedian(dict(yc=yc,yr=yr),budget,er,eg,gate))
        k=np.asarray(runtime["kcenter"](yr,budget,er,eg,gate))
        s=s[yc[s]==cls]-ids[0]; k=k[yc[k]==cls]-ids[0]
        assert len(s)==len(k)==budget and np.all(gate[ids[s]])and np.all(gate[ids[k]])
        if n==10:
            original_scores=scores.astype(np.float16)
            original=np.argsort(-original_scores[ids])[:90]
            assert np.array_equal(np.sort(original),np.flatnonzero(gate[ids]))
        if n==5 and frozen:
            with np.load(frozen)as z:
                assert np.array_equal(train_ix,z["support"]) and np.array_equal(gate,z["gate0"])
                assert np.array_equal(ids[s],z["0_fixed"][cls])
                facts["drawing_matches_published_record"]=True
        facts[str(n)]=dict(mtg=s.tolist(),farthest=k.tolist(),real_rows=train_rows.tolist(),cost_M=dist_metric(ed,su,s),cost_F=dist_metric(ed,su,k))
        np.savez(out/f"case{n}.npz",real=su,edits=ed,scores=scores[ids],gate=gate[ids],mtg=s,farthest=k,real_rows=train_rows,aux=aux[ids],gen=gi[ids],global_rows=ids)
        for j,r in enumerate(train_rows[:5 if n==5 else 3]):keep_image(f"r{n}_{j}",real_pix[r])
    picks=set(range(6))|set(facts["5"]["mtg"][:5])|set(facts["5"]["farthest"][:5])|set(facts["10"]["mtg"])
    for j in sorted(picks):
        keep_image(f"e{j:02}",edit_pix[gi[ids[j]]])
    (out/"case.json").write_text(json.dumps(facts,indent=2))
    print({n:(facts[n]["mtg"][:5],facts[n]["farthest"][:5])for n in ("5","10")})
    print("Label",cls,"images",len(facts["pixels"]),"archived support, gate and MtG prefix",facts.get("drawing_matches_published_record"))
if __name__=="__main__":main(Path(sys.argv[1]) if len(sys.argv)>1 else (ROOT / "figures/data"), sys.argv[2] if len(sys.argv)>2 else None)
