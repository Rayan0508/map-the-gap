import numpy as np
from scipy.spatial.distance import cdist
NAMES=('fixed','reference','balanced','synthetic','pool_map')
def greedy(d,valid,b,initial,extra=0,weight=1.):
    remaining=valid.copy()
    z=initial.copy()
    out=[]
    for _ in range(b):
        gain=np.maximum(z[:,None]-d,0)
        if extra:gain[-extra:]*=weight
        score=gain.sum(axis=0)
        score[~remaining]=-np.inf
        j=int(score.argmax())
        assert remaining[j]
        out.append(j)
        remaining[j]=False
        z=np.minimum(z,d[:,j])
    return np.array(out)

def reference(x,q,gate,b,balanced=False):
    assert len(x)>0 and b<=sum(gate)
    d=cdist(np.vstack((q,x)),q)
    init=np.full(len(d),d.max()+1.)
    return greedy(d,gate,b,init,len(x),len(q)/len(x) if balanced else 1.)

def select(x,q,q_pool,gate,b):
    assert len(x)>0 and 0<b<=sum(gate) and gate.dtype==bool
    d=cdist(q,q)
    u=cdist(q,x).min(axis=1)
    init=np.full(len(q),d.max()+1.)
    h=cdist(q_pool,q_pool)
    return {
        "fixed":greedy(d,gate,b,u),
        "reference":reference(x,q,gate,b),
        "balanced":reference(x,q,gate,b,True),
        "synthetic":greedy(d,gate,b,init),
        "pool_map":greedy(h,gate,b,np.full(len(q),h.max()+1.))}

def self_test():
    for seed in range(40):
        rng=np.random.default_rng(seed)
        x=rng.normal(size=(5,3))
        q=rng.normal(size=(17,3))
        h=rng.normal(size=(17,3))
        gate=rng.random(17)>.25
        gate[:5]=True
        actual=select(x,q,h,gate,5)
        for method in NAMES:
            isref=method in ("reference","balanced")
            cand=h if method=="pool_map" else q
            requests=np.vstack((cand,x)) if isref else cand
            weights=np.ones(len(requests))
            if method=="balanced":weights[-len(x):]=len(q)/len(x)
            chosen=[]
            for _ in range(5):
                costs=[]
                for j in range(len(cand)):
                    if not gate[j] or j in chosen:costs.append(np.inf);continue
                    centres=cand[chosen+[j]]
                    if method=='fixed':centres=np.vstack((centres,x))
                    dist=np.linalg.norm(requests[:,None]-centres[None,:],axis=2)
                    costs.append(weights@dist.min(1))
                j0=int(actual[method][len(chosen)])
                assert np.isfinite(costs[j0]) and abs(costs[j0]-min(costs))<1e-12,(method,seed)
                chosen.append(j0)
    tie=select(np.zeros((5,3)),np.zeros((6,3)),np.zeros((6,3)),np.arange(6)>0,5)
    for z in tie.values():assert z.tolist()==list(range(1,6))
    print("Five rules verified against direct minimisation on 40 instances, including prefix checks. Tie test passed.")
if __name__=="__main__":self_test()
