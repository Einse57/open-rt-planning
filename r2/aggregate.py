import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import json, numpy as np, collections, os
rows=[json.loads(l) for l in open(f'{ROOT}/r2/plan.jsonl') if l.strip().startswith('{')]
G=collections.defaultdict(list)
for r in rows: G[(str(r['res']),r['solver'],r['mode'])].append(r)
O=f'{ROOT}/r2/out'
L=["| grid mm | solver | mode | n | t_opt median s (min–max) | t_e2e median s (min–max) | iters | f evals | ms/eval | objective | rel obj diff vs base | dose max|Δ|/Dmax | dose RMS Δ/Dmax | speed-up t_opt vs base |","|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
def key(r): return float(r)
for res in sorted({k[0] for k in G},key=key,reverse=True):
  for s in ['scipy','ipax']:
    b=G.get((res,s,'base'),[])
    tb=np.median([r['t_opt'] for r in b]) if b else np.nan
    for m in ['base','mkl8','mkl1']:
      g=G.get((res,s,m));
      if not g: continue
      to=[r['t_opt'] for r in g]; te=[r['t_e2e'] for r in g]
      obj=np.median([r['obj'] for r in g]); ob=np.median([r['obj'] for r in b]) if b else np.nan
      ddm=ddr='–'
      if m!='base':
        mx=[];rm=[]
        for r in g:
          rs=res[:-2] if res.endswith(".0") else res
          fb=f"{O}/d_{rs}_{s}_base_{r['rep']}.npy"; fm=f"{O}/d_{rs}_{s}_{m}_{r['rep']}.npy"
          if os.path.exists(fb) and os.path.exists(fm):
            db=np.load(fb).ravel(); dm=np.load(fm).ravel(); D=db.max()
            mx.append(np.abs(dm-db).max()/D); rm.append(np.sqrt(np.mean((dm-db)**2))/D)
        if mx: ddm=f"{max(mx):.1e}"; ddr=f"{max(rm):.1e}"
      L.append(f"| {res} | {s} | {m} | {len(g)} | {np.median(to):.2f} ({min(to):.2f}–{max(to):.2f}) | {np.median(te):.2f} ({min(te):.2f}–{max(te):.2f}) | {int(np.median([r['iters'] for r in g]))} | {int(np.median([r['nevals'] for r in g]))} | {np.median([1e3*r['t_opt']/r['nevals'] for r in g]):.2f} | {obj:.5g} | {'–' if m=='base' else f'{abs(obj-ob)/abs(ob):.1e}'} | {ddm} | {ddr} | {'–' if m=='base' else f'{tb/np.median(to):.2f}×'} |")
print("\n".join(L))
