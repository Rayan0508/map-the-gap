from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/transfer_and_source"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_OUT)
import numpy as np,sys,torch,runpy,json,time
import common, select_lib as S,baselines as BL
from clf import fit,accuracy,predict_proba
d=sys.argv[1]; start=int(sys.argv[2]); assert start in [0,5,10,15]
z=np.load(str(_ROOT / 'data' / (d + '.npz')))
common._CACHE_DATA[d]=None,z['ytr'],None,z['yte']
sys.argv=['run_syn.py',d,'--seeds','1-0','--tag','unused','--gen','genreal_s0.5','--perseed']
a=runpy.run_path(str(_ROOT / 'src/run_syn.py'))
torch.set_num_threads(1)
F,C,sp,ytr,src=[a[k] for k in ('F','C','sp','ytr','_src')]
assert np.array_equal(np.unique(src),np.sort(sp['pool']))
assert set(src).isdisjoint(sp['val']) and set(src).isdisjoint(sp['aux'])
assert (np.unique(src,return_counts=True)[1]==10).all()
t=time.time()
assert d=='dtd'
_kp = _ROOT / 'results/roles_and_overlap/keep_dtd.npy'
assert _kp.is_file()
keep = np.load(_kp)
assert len(keep)==len(a['ye']) and int(keep.sum())==1873
with open(f'{d}-sensitivity-{start}.jsonl','w') as out,open(f'{d}-recheck-{start}.jsonl','w') as ids:
 for seed in range(start,start+5):
  A=common.real_subset(d,5,seed)
  left=sp['pool'][~np.isin(sp['pool'],A)]
  rng=np.random.default_rng(831070+seed)
  B=np.concatenate([rng.choice(left[ytr[left]==i],5,replace=False) for i in range(C)])
  assert len(set(A)|set(B))==C*10 and set(B)<=set(sp['pool'])
  assert np.array_equal(ytr[A],ytr[B]) and (np.bincount(ytr[B])==5).all()
  print(json.dumps(dict(seed=seed,A=A.tolist(),B=B.tolist())),file=ids,flush=True)
  for side,r in zip('AB',[A,B]):
   yr=ytr[r]; real=F[r]
   def record(edited,method,budget,X,Y,k=None):
    if method not in ('mtg_k','random'):return
    model=fit(X,Y,C,wd=.01,device='cpu')
    hit=predict_proba(model,a['Xe']).argmax(1)==a['ye']
    acc=float(hit.mean()); clean=float(hit[keep].mean())
    assert np.isfinite(acc)
    print(json.dumps(dict(seed=seed,train=side,edited=edited,budget=budget,method=method,acc=acc,clean=clean,sources_per_class=k)),file=out,flush=True)
   record('-', 'erm',0,real,yr)
   for other,q in zip('AB',[A,B]):
    fg,cg,yc=a['seed_pool'](q,seed)
    js=src[np.isin(src,q)]
    assert len(js)==50*C and np.array_equal(yc,ytr[js]) and (np.bincount(yc)==50).all()
    assert set(js)==set(q)
    assert (len(set(js)&set(r))==(len(r) if side==other else 0))
    ctx=dict(yr=yr,yc=yc)
    er,ec,_=S.embed('pca50',real,fg,seed)
    a['keep_top'].__globals__['yc']=yc
    mask=a['keep_top'](cg,.9)
    assert (np.bincount(yc[mask])==45).all()
    for b in [2,5,10,25]:
     choices=dict(mtg_k=BL.sel_gap_kmedian(ctx,b,er,ec,mask),
          random=S.sel_random(ctx,b,np.random.default_rng(seed*1000+b)))
     for method,sel in choices.items():
      assert len(set(sel))==b*C and np.all(np.bincount(yc[sel])==b)
      if method in ('mtg_k','kmed_nogap'):assert mask[sel].all()
      record(other,method,b,np.vstack([real,fg[sel]]),np.r_[yr,yc[sel]],len(set(js[sel]))/C)
  print(d,seed,round(time.time()-t,1),flush=True)
print('done')
