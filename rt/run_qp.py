import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys,time,json,numpy as np
sys.path.insert(0,f'{ROOT}/rt')
from common import *
res=float(sys.argv[1]); solver=sys.argv[2]; opts=sys.argv[3] if len(sys.argv)>3 else ''
tag=f'{solver}{opts}'
ct,cst,pln=make_case(res)
stf=generate_stf(ct,cst,pln)
dij=calc_dose_influence(ct,cst,stf,pln) if False else None
A=sp.load_npz(f'{ROOT}/rt/A_{res:g}.npz')
# need dij for problem init (masks): recompute dij quickly once (cached A used for solves)
dij=calc_dose_influence(ct,cst,stf,pln)
prob=init_problem(pln,ct,cst,stf,dij)
terms=extract_terms(prob)
A64=sp.csr_array(A).astype(np.float64)
# equivalence check of objective
rng=np.random.default_rng(0); x=rng.random(A.shape[1])*0.02
xp=prob._array_backend
f_p=float(prob._objective_function(xp_utils.from_numpy(xp,x.astype(np.float64))))
f_m=my_objective(A64,terms,x)
print('objective check pyRadPlan %.6e mine %.6e rel %.2e'%(f_p,f_m,abs(f_p-f_m)/abs(f_p)),file=sys.stderr)
t=time.perf_counter(); qp=build_qp(A,terms); t_build=time.perf_counter()-t
nz=qp['nz']; nb=qp['nb']
P=qp['P']; q=qp['q']
Aeq,beq,Ain,bin_=qp['Aeq'],qp['beq'],qp['Ain'],qp['bin']
nnzA=Aeq.nnz+Ain.nnz
res_d=dict(res=res,solver=tag,nz=nz,rows_eq=Aeq.shape[0],rows_in=Ain.shape[0],nnz_constraints=int(nnzA),t_build_qp=t_build)
lb=qp['lb']
def finish(z,t_setup,t_solve,iters,status,reported=None):
    xs=np.clip(z[:nb],0,None)
    res_d.update(t_setup=t_setup,t_solve=t_solve,iters=iters,status=str(status),obj=my_objective(A64,terms,xs),obj_pyrad=float(prob._objective_function(xp_utils.from_numpy(xp,xs.astype(np.float64)))),reported=reported)
    print(json.dumps(res_d,default=str)); np.save(f'{ROOT}/rt/x_{tag}_{res:g}.npy',xs)
TL=float(450)
if solver=='clarabel':
    import clarabel
    t=time.perf_counter()
    # cones: eq rows -> Zero ; ineq rows -> NonNeg (b - A z >= 0 => Ain z + slack = bin) ; bounds as NonNeg rows
    nbx=np.where(np.isfinite(lb))[0]
    Bd=sp.csr_array((-np.ones(len(nbx)),(np.arange(len(nbx)),nbx)),shape=(len(nbx),nz))  # -z <= -lb
    Amat=sp.vstack([Aeq,Ain,Bd],format='csc'); b=np.concatenate([beq,bin_,-lb[nbx]])
    cones=[clarabel.ZeroConeT(Aeq.shape[0]),clarabel.NonnegativeConeT(Ain.shape[0]+len(nbx))]
    s=clarabel.DefaultSettings(); s.verbose=False; s.time_limit=TL
    if opts=='_loose': s.tol_gap_abs=s.tol_gap_rel=s.tol_feas=1e-5
    sol=clarabel.DefaultSolver(sp.triu(P,format='csc'),q,Amat,b,cones,s); t_setup=time.perf_counter()-t
    t=time.perf_counter(); r=sol.solve(); t_solve=time.perf_counter()-t
    finish(np.array(r.x),t_setup,t_solve,r.iterations,r.status,float(r.obj_val))
elif solver=='scs':
    import scs
    t=time.perf_counter()
    nbx=np.where(np.isfinite(lb))[0]
    Bd=sp.csr_array((-np.ones(len(nbx)),(np.arange(len(nbx)),nbx)),shape=(len(nbx),nz))
    Amat=sp.vstack([Aeq,Ain,Bd],format='csc'); b=np.concatenate([beq,bin_,-lb[nbx]])
    data=dict(P=sp.triu(P,format='csc'),A=Amat,b=b,c=q)
    cone=dict(z=Aeq.shape[0],l=Ain.shape[0]+len(nbx))
    eps=1e-4 if opts!='_tight' else 1e-6
    sv=scs.SCS(data,cone,verbose=False,max_iters=int(2e4),eps_abs=eps,eps_rel=eps,time_limit_secs=TL,acceleration_lookback=10)
    t_setup=time.perf_counter()-t
    t=time.perf_counter(); r=sv.solve(); t_solve=time.perf_counter()-t
    finish(np.array(r['x']),t_setup,t_solve,r['info']['iter'],r['info']['status'],float(r['info']['pobj']))
elif solver=='osqp':
    import osqp
    t=time.perf_counter()
    nbx=np.where(np.isfinite(lb))[0]
    Bd=sp.csr_array((np.ones(len(nbx)),(np.arange(len(nbx)),nbx)),shape=(len(nbx),nz))
    Amat=sp.vstack([Aeq,Ain,Bd],format='csc')
    l=np.concatenate([beq,np.full(Ain.shape[0],-np.inf),lb[nbx]]); u=np.concatenate([beq,bin_,np.full(len(nbx),np.inf)])
    def i32(M):
        M=sp.csc_matrix(M); M.indices=M.indices.astype(np.int32); M.indptr=M.indptr.astype(np.int32); return M
    Amat=i32(Amat); Pq=i32(sp.triu(P,format='csc'))
    m=osqp.OSQP(); eps=1e-4 if opts!='_tight' else 1e-6
    m.setup(Pq,q,Amat,l,u,verbose=False,eps_abs=eps,eps_rel=eps,max_iter=20000,time_limit=TL,polishing=False)
    t_setup=time.perf_counter()-t
    t=time.perf_counter(); r=m.solve(); t_solve=time.perf_counter()-t
    finish(np.array(r.x),t_setup,t_solve,r.info.iter,r.info.status,float(r.info.obj_val))
elif solver=='highs':
    import highspy
    t=time.perf_counter()
    h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('time_limit',TL)
    inf=highspy.kHighsInf
    lp=highspy.HighsLp(); lp.num_col_=nz; lp.num_row_=Aeq.shape[0]+Ain.shape[0]
    lp.col_cost_=q; lp.col_lower_=np.where(np.isfinite(lb),lb,-inf); lp.col_upper_=np.full(nz,inf)
    Amat=sp.vstack([Aeq,Ain],format='csc')
    lp.row_lower_=np.concatenate([beq,np.full(Ain.shape[0],-inf)]); lp.row_upper_=np.concatenate([beq,bin_])
    lp.a_matrix_.format_=highspy.MatrixFormat.kColwise; lp.a_matrix_.start_=Amat.indptr; lp.a_matrix_.index_=Amat.indices; lp.a_matrix_.value_=Amat.data
    h.passModel(lp)
    hs=highspy.HighsHessian(); hs.dim_=nz; hs.format_=highspy.HessianFormat.kTriangular
    Pt=sp.tril(P,format='csc'); hs.start_=Pt.indptr; hs.index_=Pt.indices; hs.value_=Pt.data
    h.passHessian(hs)
    if opts=='_ipm': pass
    t_setup=time.perf_counter()-t
    t=time.perf_counter(); h.run(); t_solve=time.perf_counter()-t
    sol=h.getSolution(); info=h.getInfo()
    finish(np.array(sol.col_value),t_setup,t_solve,info.qp_iteration_count,h.modelStatusToString(h.getModelStatus()),float(info.objective_function_value))
