import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys,time,json,numpy as np,scipy.sparse as sp
res=sys.argv[1]
A=sp.load_npz(f'{ROOT}/rt/A_{res}.npz')   # csc float32 voxels x bixels
Ac=sp.csc_matrix(A); Ar=sp.csr_matrix(A)
x=np.random.default_rng(0).random(A.shape[1]).astype(np.float32); g=np.random.default_rng(1).random(A.shape[0]).astype(np.float32)
import sparse_dot_mkl as sdm
def bench(f,n=30):
    f(); t=time.perf_counter()
    for _ in range(n): r=f()
    return (time.perf_counter()-t)/n*1e3, r
out={'grid_mm':res,'shape':A.shape,'nnz':int(A.nnz),'dtype':'float32'}
import os; out['threads_env']=os.environ.get('OMP_NUM_THREADS','default(8)')
for name,f in [('scipy_csc_A@x',lambda:Ac@x),('scipy_csr_A@x',lambda:Ar@x),('scipy_csc_At@g',lambda:Ac.T@g),('scipy_csr_At@g',lambda:Ar.T@g)]:
    out[name+'_ms'],r=bench(f)
    if name=='scipy_csr_A@x': ref1=r
    if name=='scipy_csc_At@g': ref2=r
for name,f in [('mkl_csr_A@x',lambda:sdm.dot_product_mkl(Ar,x)),('mkl_csc_A@x',lambda:sdm.dot_product_mkl(Ac,x)),('mkl_csr_At@g',lambda:sdm.dot_product_mkl(Ar.T,g)),('mkl_csc_At@g',lambda:sdm.dot_product_mkl(Ac.T,g))]:
    out[name+'_ms'],r=bench(f)
    if name=='mkl_csr_A@x': out['maxrelerr_Ax']=float(np.max(np.abs(r-ref1))/np.max(np.abs(ref1)))
    if name=='mkl_csc_At@g': out['maxrelerr_Atg']=float(np.max(np.abs(r-ref2))/np.max(np.abs(ref2)))
print(json.dumps(out))
