import numpy as np, time, json, os, sys, logging, warnings
import scipy.sparse as sp
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
os.environ.setdefault("TQDM_DISABLE","1")
from pyRadPlan import load_tg119, PhotonPlan, generate_stf, calc_dose_influence, fluence_optimization
from pyRadPlan.optimization.problems import get_problem_from_pln
from pyRadPlan.ct import validate_ct
from pyRadPlan.cst import validate_cst
from pyRadPlan.stf import validate_stf
from pyRadPlan.dij import validate_dij
from pyRadPlan.core import xp_utils

NB=7
def make_case(res):
    ct,cst=load_tg119()
    pln=PhotonPlan()
    pln.prop_stf={"gantry_angles":np.linspace(0,360,NB,endpoint=False),"couch_angles":np.zeros(NB)}
    pln.prop_dose_calc={"dose_grid":{"resolution":{"x":res,"y":res,"z":res}}} if res!=5.0 else {}
    return ct,cst,pln

def init_problem(pln,ct,cst,stf,dij,solver=None):
    prob=get_problem_from_pln(pln)
    prob._ct=validate_ct(ct); prob._cst=validate_cst(cst); prob._stf=validate_stf(stf); prob._dij=validate_dij(dij)
    prob.obj_history=[]
    prob._initialize()
    return prob

def extract_terms(prob):
    """list of (kind, priority, param, voxel_idx)"""
    out=[]
    for term in prob._terms:
        assert len(term.items)==1
        e=term.entries[0].objective
        m=np.flatnonzero(np.asarray(term.scenario_masks[0][0]))
        out.append((type(e).__name__, float(e.priority), float(e.parameters[0]) if len(e.parameters) else 0.0, m))
    return out

def my_objective(A,terms,x):
    d=A@x   # dose per fraction in Gy (float64)
    f=0.0
    for kind,pr,par,idx in terms:
        v=d[idx]; n=v.size
        if kind=='SquaredDeviation': f+=pr*np.sum((v-par)**2)/n
        elif kind=='SquaredOverdosing': f+=pr*np.sum(np.maximum(v-par,0)**2)/n
        else: raise NotImplementedError(kind)
    return f

def build_qp(A,terms):
    """z=[x; r_dev; s_over]; min 1/2 z'Pz + q'z + const ; s.t. rows. returns dict"""
    A=sp.csr_array(A).astype(np.float64)
    nb=A.shape[1]
    blocks_eq=[];beq=[];blocks_in=[];bin_=[]
    pdiag=[];qvec=[];const=0.0
    ndev=sum(len(t[3]) for t in terms if t[0]=='SquaredDeviation')
    nov=sum(len(t[3]) for t in terms if t[0]=='SquaredOverdosing')
    nz=nb+ndev+nov
    pd=np.zeros(nz); q=np.zeros(nz)
    # Eq: A_v x - r = ref ; Ineq: A_v x - s <= dmax
    eqr=[];eqc=[];eqv=[]; 
    Aeq=[];Ain=[]
    o_r=nb;o_s=nb+ndev;req=[];rin=[]
    for kind,pr,par,idx in terms:
        n=len(idx); Av=A[idx,:]
        if kind=='SquaredDeviation':
            w=pr/n
            pd[o_r:o_r+n]=2*w
            const+=0.0  # objective is w*||r||^2 exactly (r=Ax-ref)
            I=sp.diags_array(-np.ones(n)); 
            pad_l=sp.csr_array((n,o_r-nb)) if o_r-nb>0 else None
            blk=sp.hstack([Av]+([pad_l] if pad_l is not None else [])+[I,sp.csr_array((n,nz-o_r-n))],format='csr')
            Aeq.append(blk); req.append(np.full(n,par)); o_r+=n
        else:
            w=pr/n
            pd[o_s:o_s+n]=2*w
            I=sp.diags_array(-np.ones(n))
            blk=sp.hstack([Av,sp.csr_array((n,o_s-nb)),I,sp.csr_array((n,nz-o_s-n))],format='csr')
            Ain.append(blk); rin.append(np.full(n,par)); o_s+=n
    Aeq=sp.vstack(Aeq,format='csr') if Aeq else sp.csr_array((0,nz)); beq=np.concatenate(req) if req else np.zeros(0)
    Ain=sp.vstack(Ain,format='csr') if Ain else sp.csr_array((0,nz)); bin_=np.concatenate(rin) if rin else np.zeros(0)
    # bounds: x>=0, s>=0 ; r free
    lb=np.full(nz,-np.inf); lb[:nb]=0; lb[nb+ndev:]=0
    return dict(P=sp.diags_array(pd,format='csc'),q=q,Aeq=Aeq,beq=beq,Ain=Ain,bin=bin_,lb=lb,nb=nb,nz=nz,ndev=ndev,nov=nov,const=const)
