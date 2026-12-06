import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import json,glob
def rows(f):
    out=[]
    for l in open(f):
        l=l.strip()
        if l.startswith('{'):
            try: out.append(json.loads(l))
            except: pass
    return out
q=rows(f'{ROOT}/results/qp.jsonl'); q+=rows(f'{ROOT}/results/qp_extra.jsonl') if glob.glob(f'{ROOT}/results/qp_extra.jsonl') else []
p=rows(f'{ROOT}/results/pyrad.jsonl')
dij={r:json.load(open(f'{ROOT}/rt/dij_{r}.json')) for r in ['10','7.5','5']}
L=[]
L.append('### pyRadPlan dose calculation (SVD pencil beam, 7 photon beams, 5 mm bixels, TG119 phantom)')
L.append('| dose grid | voxels (dose grid) | influence matrix (rows x bixels) | nnz | stf s | dij s |'); L.append('|---|---|---|---|---|---|')
for r in ['10','7.5','5']:
    d=dij[r]; L.append(f"| {r} mm | {d['dose_grid']} | {d['shape'][0]} x {d['shape'][1]} | {d['nnz']:,} | {d['t_stf']:.2f} | {d['t_dij']:.2f} |")
L.append('')
L.append('### pyRadPlan built-in solvers (its own nonlinear fluence problem; objective = its own `_objective_function`)')
L.append('| grid | solver | solve s | pre (stf+dij) s | end-to-end s | iterations | obj evals | final objective | status |'); L.append('|---|---|---|---|---|---|---|---|---|')
for r in p:
    st=r['info'].get('status',r['info'].get('message',''))
    L.append(f"| {r['res']:g} mm | {r['solver']} | {r['t_opt']:.1f} | {r['t_pre']:.1f} | {r['t_end2end']:.1f} | {r['num_iter']} | {r['n_eval']} | {r['obj_final']:.5g} | {str(st)[:40]} |")
L.append('')
L.append('### Open QP solvers on the same objective (re-formulated as sparse QP; objective re-evaluated on returned x with the pyRadPlan objective)')
L.append('| grid | solver | QP vars | QP rows | QP nnz | setup s | solve s | iterations | objective (pyRadPlan fn) | status |'); L.append('|---|---|---|---|---|---|---|---|---|---|')
for r in sorted(q,key=lambda r:(-r['res'],r['solver'])):
    if 't_solve' not in r: L.append(f"| {r['res']:g} mm | {r['solver']} | | | | | | | | {r['status']} |"); continue
    L.append(f"| {r['res']:g} mm | {r['solver']} | {r['nz']:,} | {r['rows_eq']+r['rows_in']:,} | {r['nnz_constraints']:,} | {r['t_setup']:.1f} | {r['t_solve']:.1f} | {r['iters']} | {r['obj_pyrad']:.5g} | {r['status']} |")
open(f'{ROOT}/results/tables.md','w').write('\n'.join(L))
print('\n'.join(L))
