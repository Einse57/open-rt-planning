"""Export the TG119 fluence problem (influence matrix + objective terms) to a portable .npz
so ipax_xpu.py needs no pyRadPlan. Usage: python export_problem.py 10 7.5 5"""
import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, scipy.sparse as sp
sys.path.insert(0, f'{ROOT}/rt')
from common import *
for r in sys.argv[1:]:
    res = float(r)
    ct, cst, pln = make_case(res)
    stf = generate_stf(ct, cst, pln); dij = calc_dose_influence(ct, cst, stf, pln)
    prob = init_problem(pln, ct, cst, stf, dij)
    terms = extract_terms(prob)
    A = sp.csr_matrix(sp.load_npz(f'{ROOT}/rt/A_{res:g}.npz')).astype(np.float32)
    # reference: pyRadPlan objective at a fixed random x (lets ipax_xpu.py check its objective implementation)
    x = np.random.default_rng(0).random(A.shape[1]) * 0.02
    f_ref = float(prob._objective_function(xp_utils.from_numpy(prob._array_backend, x)))
    f_mine = my_objective(A.astype(np.float64), terms, x); print('pyRadPlan vs own objective rel', abs(f_mine-f_ref)/abs(f_ref))
    out = dict(A_data=A.data, A_indices=A.indices.astype(np.int64), A_indptr=A.indptr.astype(np.int64),
               A_shape=np.array(A.shape), x_check=x, f_check=np.array(f_ref),
               term_kind=np.array([t[0] for t in terms]), term_priority=np.array([t[1] for t in terms]),
               term_param=np.array([t[2] for t in terms]))
    for i, t in enumerate(terms): out[f'term_idx_{i}'] = t[3].astype(np.int64)
    np.savez_compressed(f'{ROOT}/xpu/tg119_{r}mm.npz', **out)
    print(r, A.shape, A.nnz, 'f_check', f_ref)
