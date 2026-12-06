import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
# Same-x fidelity: dose A@x and backprojection A^T g with oneMKL vs scipy, using each base run's final x.
import numpy as np, scipy.sparse as sp, sparse_dot_mkl as sdm, glob
for res in ['10','7.5','5']:
    z=np.load(f'{ROOT}/rt/A_{res}.npz',allow_pickle=True)
    A=sp.load_npz(f'{ROOT}/rt/A_{res}.npz').tocsr().astype(np.float64)
    A.indices=A.indices.astype(np.int32);A.indptr=A.indptr.astype(np.int32); At=A.T.tocsr()
    for f in sorted(glob.glob(f'{ROOT}/r2/out/x_{res}_*_base_1.npy')):
        x=np.load(f).ravel(); d0=A@x; d1=sdm.dot_product_mkl(A,x)
        g=np.random.default_rng(1).standard_normal(A.shape[0]); b0=At@g; b1=sdm.dot_product_mkl(At,g)
        print(f"| {res} | {f.split('_')[-3]} | {np.abs(d1-d0).max()/np.abs(d0).max():.1e} | {np.abs(b1-b0).max()/np.abs(b0).max():.1e} |")
