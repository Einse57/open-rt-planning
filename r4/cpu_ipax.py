#!/usr/bin/env python3
"""CPU-only ipax solve of the exported TG119 fluence problem with numpy/scipy sparse products ('stock')
or oneMKL sparse (sparse_dot_mkl, 'mkl'). Same objective, bounds, x0 and ipax options as ipax_xpu.py.
Set OPENBLAS_NUM_THREADS=1 before starting (this script sets it if unset). Needs numpy, scipy, ipax, psutil;
mode mkl also needs `pip install mkl sparse_dot_mkl`.
Usage: python cpu_ipax.py --data-dir . --grids 10 --modes stock mkl mkl1 --reps 3
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse, json, platform, sys, time
from datetime import datetime

def idle_check(cpu_max=15.0, seconds=8):
    import psutil
    c = psutil.cpu_percent(interval=seconds)
    return c <= cpu_max, {'cpu_percent_avg': c}

def ipax_options(ipax):
    return ipax.Options(
        acceptable=ipax.AcceptableStoppingOptions(constr_viol_tol=1e-3, dual_inf_tol=1e-2, compl_inf_tol=1e-3, f_rel_change_tol=1e-4, n_iter=5),
        hessian='lbfgs', mu_schedule='adaptive', globalization='filter', linsolve='auto',
        corrections=ipax.CorrectionsOptions(method='gondzio'),
        krylov=ipax.KrylovOptions(method='cg', preconditioner='auto'),
        lbfgs=ipax.LBFGSOptions(memory=10, seed_formula='scalar1'),
        line_search=ipax.LineSearchOptions(backtrack_interpolation=True),
        max_iter=500, max_time=1800.0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='.'); ap.add_argument('--grids', nargs='+', default=['10', '7.5', '5'])
    ap.add_argument('--modes', nargs='+', default=['stock', 'mkl', 'mkl1']); ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--skip-idle-check', action='store_true'); ap.add_argument('--tag', default='')
    a = ap.parse_args()
    if 'mkl1' in a.modes:
        if len(a.modes) > 1 or os.environ.get('MKL_NUM_THREADS') != '1':
            sys.exit("mode mkl1 must run alone, in a process started with MKL_NUM_THREADS=1 (MKL reads it once at load)")
    if 'mkl' in a.modes and os.environ.get('MKL_NUM_THREADS'):
        sys.exit("mode mkl expects MKL_NUM_THREADS unset (MKL default threads)")
    if not a.skip_idle_check:
        ok, rep = idle_check(); print('idle check:', json.dumps(rep), flush=True)
        if not ok: print('Machine not idle; stopping.'); sys.exit(3)
    import numpy as np, scipy, scipy.sparse as sp, ipax
    env = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__, ipax=getattr(ipax, '__version__', '?'),
               platform=platform.platform(), cpus=os.cpu_count(), openblas_threads=os.environ.get('OPENBLAS_NUM_THREADS'), mkl_threads_env=os.environ.get('MKL_NUM_THREADS'))
    sdm = None
    if any(m.startswith('mkl') for m in a.modes):
        import sparse_dot_mkl as sdm
        env['sparse_dot_mkl'] = getattr(sdm, '__version__', '?')
        try:
            import importlib.metadata as md; env['mkl'] = md.version('mkl')
        except Exception: pass
    print('env:', json.dumps(env), flush=True)
    outp = f'results_cpu_{a.tag}{datetime.now():%Y%m%d_%H%M%S}.jsonl'
    for g in a.grids:
        z = np.load(os.path.join(a.data_dir, f'tg119_{g}mm.npz'))
        shape = tuple(int(s) for s in z['A_shape'])
        A = sp.csr_matrix((z['A_data'].astype(np.float32), z['A_indices'].astype(np.int32), z['A_indptr'].astype(np.int32)), shape=shape)
        AT = A.T.tocsr()
        terms = [(str(z['term_kind'][i]), float(z['term_priority'][i]), float(z['term_param'][i]), z[f'term_idx_{i}']) for i in range(len(z['term_kind']))]
        n = shape[1]
        for mode in a.modes:
            if mode.startswith('mkl'):
                mv = lambda M, v: sdm.dot_product_mkl(M, v)
            else:
                mv = lambda M, v: M @ v
            def dose(x): return mv(A, x.astype(np.float32)).astype(np.float64)
            def terms_res(d):
                for kind, pr, par, ix in terms:
                    v = d[ix]; r = (v - par) if kind == 'SquaredDeviation' else np.maximum(v - par, 0.0)
                    yield pr, r, ix
            def objective(x):
                d = dose(x); return float(sum(pr * (r @ r) / r.size for pr, r, _ in terms_res(d)))
            def gradient(x):
                d = dose(x); gv = np.zeros_like(d)
                for pr, r, ix in terms_res(d): np.add.at(gv, ix, 2.0 * pr * r / r.size)
                return mv(AT, gv.astype(np.float32)).astype(np.float64)
            xc = z['x_check']; t = time.perf_counter(); fchk = objective(xc); gradient(xc); t_first = time.perf_counter() - t
            ts = []
            for _ in range(20):
                t = time.perf_counter(); objective(xc); gradient(xc); ts.append(time.perf_counter() - t)
            steady = float(np.median(ts)); rel = abs(fchk - float(z['f_check'])) / abs(float(z['f_check']))
            calls = {'f': 0}
            def f(x): calls['f'] += 1; return objective(x)
            for rep in range(1, a.reps + 1):
                prob = ipax.FunctionProblem(n, f, gradient=gradient, bounds=(np.zeros(n), np.full(n, np.inf)))
                calls['f'] = 0; t = time.perf_counter()
                res = ipax.solve(prob, np.full(n, 1e-3), options=ipax_options(ipax)); t_solve = time.perf_counter() - t
                row = dict(grid_mm=g, mode=mode, rep=rep, t_first_fg_call=t_first, t_steady_fg_call_median=steady, t_solve=t_solve,
                           n_f=calls['f'], iters=int(res.n_iter), status=str(res.status.value), objective=float(res.objective),
                           obj_check_rel_err=rel, env=env)
                print(json.dumps(row), flush=True); open(outp, 'a').write(json.dumps(row) + '\n')
                np.save(f'xcpu_{g}mm_{mode}_r{rep}.npy', res.x)
    print('results in', outp)

if __name__ == '__main__':
    main()
