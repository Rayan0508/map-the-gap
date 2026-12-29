from pathlib import Path
s = (Path(__file__).resolve().parent / "diagnostic.py").read_text(encoding="utf-8")
s = s[:s.index("   for gap,mask,key")].replace("(d + '.jsonl')", "('matched_' + d + '.jsonl')") + """
   for gated in [False,True]:
    valid=np.flatnonzero(gate) if gated else np.arange(len(yc))
    view=dict(yc=yc[valid],yr=yr)
    for m in ['kmeans','herding']:
     idx=BL.sel_kmeans(view,5,ec[valid],seed) if m=='kmeans' else BL.sel_herding(view,5,ec[valid])
     s=valid[idx]
     assert len(set(s))==5*C and (np.bincount(yc[s])==5).all() and (not gated or gate[s].all())
     model=fit(np.vstack([F[r],fg[s]]),np.r_[yr,yc[s]],C,wd=.01)
     score=accuracy(model,a['Xe'],a['ye'])
     print(json.dumps(dict(seed=seed,pool=v,method=m+('_gate' if gated else ''),acc=score)),file=out,flush=True)
  print(seed,flush=True)
print('done')
"""
exec(compile(s, "matched_runtime", "exec"))
