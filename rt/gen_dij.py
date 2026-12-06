import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys,time,json,numpy as np
sys.path.insert(0,f'{ROOT}/rt')
from common import *
res=float(sys.argv[1])
t0=time.perf_counter()
ct,cst,pln=make_case(res)
t=time.perf_counter(); stf=generate_stf(ct,cst,pln); t_stf=time.perf_counter()-t
t=time.perf_counter(); dij=calc_dose_influence(ct,cst,stf,pln); t_dij=time.perf_counter()-t
A=dij.physical_dose.flat[0]
info=dict(res=res,t_stf=t_stf,t_dij=t_dij,shape=list(A.shape),nnz=int(A.nnz),dose_grid=list(map(int,dij.dose_grid.dimensions)),bixels=int(dij.total_num_of_bixels))
print(json.dumps(info))
sp.save_npz(f'{ROOT}/rt/A_{res:g}.npz',sp.csc_matrix(A))
json.dump(info,open(f'{ROOT}/rt/dij_{res:g}.json','w'))
