import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys,time,json,numpy as np
sys.path.insert(0,f'{ROOT}/rt')
from common import *
from pyRadPlan.optimization.solvers import get_available_solvers
res=float(sys.argv[1]); solver=sys.argv[2] if len(sys.argv)>2 else None
print('available solvers',list(get_available_solvers()),file=sys.stderr)
ct,cst,pln=make_case(res)
t_all=time.perf_counter()
stf=generate_stf(ct,cst,pln); dij=calc_dose_influence(ct,cst,stf,pln)
t_pre=time.perf_counter()-t_all
if solver: pln.prop_opt={"solver":solver}
info={}
t=time.perf_counter(); result=fluence_optimization(ct,cst,stf,dij,pln,opt_info=info); t_opt=time.perf_counter()-t
oh=info.get('obj_history',[])
x=np.asarray(result.w if hasattr(result,'w') else result.__dict__.get('w'))
A=dij.physical_dose.flat[0]
ri=info.get('result_info',{})
out=dict(res=res,solver=solver or 'default',t_pre=t_pre,t_opt=t_opt,t_end2end=time.perf_counter()-t_all,num_iter=info.get('num_iter'),n_eval=len(oh),obj_final=oh[-1] if oh else None,used=getattr(result,'used_optimizer',None),info={k:(v if isinstance(v,(int,float,str,bool)) else str(v)) for k,v in ri.items() if k not in('x','grad')})
print(json.dumps(out,default=str))
np.save(f'{ROOT}/rt/x_pyrad_{res:g}_{solver or "default"}.npy',x)
