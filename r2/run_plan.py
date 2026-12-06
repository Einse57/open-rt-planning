import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys,os,time,json,numpy as np
sys.path.insert(0,f'{ROOT}/rt'); sys.path.insert(0,f'{ROOT}/r2')
res=float(sys.argv[1]); solver=sys.argv[2]; mode=sys.argv[3]; rep=sys.argv[4]
t_all=time.perf_counter()
from common import *
if mode!='base':
    import mkl_shim; mkl_shim.enable()
ct,cst,pln=make_case(res)
stf=generate_stf(ct,cst,pln); dij=calc_dose_influence(ct,cst,stf,pln)
t_pre=time.perf_counter()-t_all
pln.prop_opt={"solver":{"name":solver,"allow_keyboard_cancel":False,"allow_esc_cancel":False}}
info={}
t=time.perf_counter(); r=fluence_optimization(ct,cst,stf,dij,pln,opt_info=info); t_opt=time.perf_counter()-t
oh=info.get('obj_history',[])
x=np.asarray(r.fluence); A=dij.physical_dose.flat[0]
d=np.asarray(sp.csr_matrix(A,dtype=np.float64)@x.astype(np.float64))
tag=f'{res:g}_{solver}_{mode}_{rep}'
np.save(f'{ROOT}/r2/out/x_{tag}.npy',x); np.save(f'{ROOT}/r2/out/d_{tag}.npy',d.astype(np.float32))
print(json.dumps(dict(res=res,solver=solver,mode=mode,rep=rep,t_pre=t_pre,t_opt=t_opt,t_e2e=time.perf_counter()-t_all,iters=info.get('num_iter'),nevals=len(oh),obj=oh[-1] if oh else None,status=str(info.get('result_info',{}).get('status',info.get('result_info',{}).get('message')))[:50])))
