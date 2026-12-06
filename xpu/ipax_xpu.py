#!/usr/bin/env python3
"""
Intel Arc iGPU (e.g. Arc 140T, Arrow Lake) measurement script: ipax interior-point fluence optimisation of the
TG119 photon IMRT problem, PyTorch on Intel CPU vs PyTorch XPU.  Self-contained: needs only
numpy, torch (XPU build), ipax and the tg119_*mm.npz files made by export_problem.py.

SAFETY: read-only idle check at start; if the machine is busy it STOPS (exit code 3).
It never kills, suspends or re-prioritises any process.

Usage:
  python ipax_xpu.py --data-dir . --grids 10 7.5 5 --devices cpu xpu --reps 3 [--force-dense]
Outputs: results_xpu_<timestamp>.jsonl + console summary.
"""
import argparse, json, os, platform, subprocess, sys, time
from datetime import datetime

def idle_check(cpu_max=15.0, gpu_max=10.0, seconds=10):
    """Return (ok, report). CPU via psutil; GPU best-effort (Windows perf counters / Linux sysfs or intel_gpu_top)."""
    rep = {}
    try:
        import psutil
        rep['cpu_percent_avg'] = psutil.cpu_percent(interval=seconds)
        top = sorted(psutil.process_iter(['name', 'cpu_percent']), key=lambda p: p.info['cpu_percent'] or 0, reverse=True)[:5]
        rep['top_processes'] = [(p.info['name'], p.info['cpu_percent']) for p in top]  # informational only
    except ImportError:
        rep['cpu_percent_avg'] = None; rep['note'] = 'pip install psutil for CPU idle check'
    gpu = None
    try:
        if platform.system() == 'Windows':
            out = subprocess.run(['typeperf', r'\GPU Engine(*engtype_3D)\Utilization Percentage',
                                  r'\GPU Engine(*engtype_Compute)\Utilization Percentage', '-sc', '5'],
                                 capture_output=True, text=True, timeout=60).stdout
            vals = []
            for line in out.splitlines()[2:]:
                parts = [p.strip('"') for p in line.split(',')[1:]]
                vals += [float(v) for v in parts if v.replace('.', '', 1).isdigit()]
            # per-engine instantaneous values: sum per sample is noisy; take max over engines/samples
            gpu = max(vals) if vals else None
        else:
            for card in sorted(os.listdir('/sys/class/drm')):
                p = f'/sys/class/drm/{card}/device/gpu_busy_percent'
                if os.path.exists(p): gpu = float(open(p).read()); break
    except Exception as e:
        rep['gpu_check_error'] = str(e)
    rep['gpu_util_percent_max'] = gpu
    ok = (rep['cpu_percent_avg'] is None or rep['cpu_percent_avg'] <= cpu_max) and (gpu is None or gpu <= gpu_max)
    if gpu is None: rep['gpu_note'] = 'GPU utilisation not readable; check Task Manager / intel_gpu_top manually'
    return ok, rep

def load_problem(path):
    import numpy as np
    z = np.load(path, allow_pickle=False)
    nterm = len(z['term_kind'])
    terms = [(str(z['term_kind'][i]), float(z['term_priority'][i]), float(z['term_param'][i]), z[f'term_idx_{i}']) for i in range(nterm)]
    return z, terms

def build(z, terms, device, force_dense=False):
    # returns (A, AT, idx, mode); transfer + setup is timed by the caller
    import numpy as np, torch
    shape = tuple(int(s) for s in z['A_shape'])
    crow = torch.as_tensor(z['A_indptr']); col = torch.as_tensor(z['A_indices']); val = torch.as_tensor(z['A_data'], dtype=torch.float32)
    A_cpu = torch.sparse_csr_tensor(crow, col, val, size=shape)
    mode = 'sparse_csr'
    A = AT = None
    if not force_dense:
        try:
            A = A_cpu.to(device)
            AT = A_cpu.to_sparse_coo().t().coalesce().to_sparse_csr().to(device)
            v = torch.ones(shape[1], dtype=torch.float32, device=device)
            _ = (A @ v); _ = (AT @ torch.ones(shape[0], dtype=torch.float32, device=device))
        except Exception as e:
            print(f'  sparse CSR matmul not usable on {device}: {e!r}; trying dense', flush=True); A = None
    if A is None:
        # Dense row blocks (each <= ~1 GiB so no single device allocation is huge). The XPU 'sparse CSR'
        # matmul densifies internally (one allocation of the full dense size), which fails for the 5 mm grid.
        gb = shape[0] * shape[1] * 4 / 1e9
        print(f'  dense A needs {gb:.1f} GB on {device}; using row blocks', flush=True)
        rows_per = max(1, int(1.0e9 // (shape[1] * 4)))
        A = []
        for r0 in range(0, shape[0], rows_per):
            r1 = min(shape[0], r0 + rows_per)
            ip = crow[r0:r1 + 1] - crow[r0]
            blk = torch.sparse_csr_tensor(ip, col[crow[r0]:crow[r1]], val[crow[r0]:crow[r1]], size=(r1 - r0, shape[1]))
            A.append(blk.to_dense().to(device))
        AT = None; mode = f'dense_blocks({len(A)})'
    idx = [torch.as_tensor(t[3], device=device) for t in terms]
    return A, AT, idx, mode

def make_fg(A, AT, idx, terms, torch):
    blocked = isinstance(A, list)
    def dose(x):  # float32 products, float64 objective accumulation
        x32 = x.to(torch.float32)
        d = torch.cat([B @ x32 for B in A]) if blocked else (A @ x32)
        return d.to(torch.float64)
    def backproject(g32):
        if blocked:
            out = None; r0 = 0
            for B in A:
                p = g32[r0:r0 + B.shape[0]] @ B; r0 += B.shape[0]
                out = p if out is None else out + p
            return out
        return (AT @ g32) if AT is not None else (g32 @ A)
    def objective(x):
        d = dose(x); f = torch.zeros((), dtype=torch.float64, device=x.device)
        for (kind, pr, par, _), ix in zip(terms, idx):
            v = torch.index_select(d, 0, ix); n = v.numel()
            r = (v - par) if kind == 'SquaredDeviation' else torch.clamp(v - par, min=0.0)
            f = f + pr * (r @ r) / n
        return f
    def gradient(x):
        d = dose(x); g_vox = torch.zeros_like(d)
        for (kind, pr, par, _), ix in zip(terms, idx):
            v = torch.index_select(d, 0, ix); n = v.numel()
            r = (v - par) if kind == 'SquaredDeviation' else torch.clamp(v - par, min=0.0)
            g_vox.index_add_(0, ix, 2.0 * pr * r / n)
        g32 = g_vox.to(torch.float32)
        g = backproject(g32)
        return g.to(torch.float64)
    return objective, gradient

def ipax_options(ipax):
    # Same settings pyRadPlan 0.10.1 uses for its ipax solver (OptimizerIpax.__init__)
    return ipax.Options(
        acceptable=ipax.AcceptableStoppingOptions(constr_viol_tol=1e-3, dual_inf_tol=1e-2, compl_inf_tol=1e-3, f_rel_change_tol=1e-4, n_iter=5),
        hessian='lbfgs', mu_schedule='adaptive', globalization='filter', linsolve='auto',
        corrections=ipax.CorrectionsOptions(method='gondzio'),
        krylov=ipax.KrylovOptions(method='cg', preconditioner='auto'),
        lbfgs=ipax.LBFGSOptions(memory=10, seed_formula='scalar1'),
        line_search=ipax.LineSearchOptions(backtrack_interpolation=True),
        max_iter=500, max_time=1800.0)

def sync(torch, device):
    if device.startswith('xpu'): torch.xpu.synchronize()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='.'); ap.add_argument('--grids', nargs='+', default=['10', '7.5', '5'])
    ap.add_argument('--devices', nargs='+', default=['cpu', 'xpu']); ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--force-dense', action='store_true'); ap.add_argument('--skip-idle-check', action='store_true')
    ap.add_argument('--cpu-threads', type=int, default=0, help='torch.set_num_threads for the CPU device (0 = torch default)')
    a = ap.parse_args()
    if not a.skip_idle_check:
        ok, rep = idle_check()
        print('idle check:', json.dumps(rep), flush=True)
        if not ok:
            print('Machine is not idle (CPU > 15 % or GPU > 10 %). Stopping without changing anything. Close workloads yourself and re-run.')
            sys.exit(3)
    import numpy as np, torch, ipax
    env = dict(python=sys.version.split()[0], torch=torch.__version__, ipax=getattr(ipax, '__version__', '?'), platform=platform.platform(),
               xpu_available=bool(getattr(torch, 'xpu', None) and torch.xpu.is_available()),
               xpu_name=(torch.xpu.get_device_name(0) if getattr(torch, 'xpu', None) and torch.xpu.is_available() else None),
               cpu_threads=torch.get_num_threads())
    print('env:', json.dumps(env), flush=True)
    if a.cpu_threads: torch.set_num_threads(a.cpu_threads)
    outp = f'results_xpu_{datetime.now():%Y%m%d_%H%M%S}.jsonl'
    for gi, g in enumerate(a.grids):
        if gi > 0 and not a.skip_idle_check:
            ok, rep_ = idle_check(seconds=5)
            print('idle recheck:', json.dumps(rep_), flush=True)
            if not ok:
                print('Machine became busy; stopping without changing anything.'); sys.exit(3)
        z, terms = load_problem(os.path.join(a.data_dir, f'tg119_{g}mm.npz'))
        for dev in a.devices:
            if dev.startswith('xpu') and not env['xpu_available']:
                print('  xpu requested but torch.xpu.is_available() is False; skipping'); continue
            t = time.perf_counter()
            try:
                A, AT, idx, mode = build(z, terms, dev, a.force_dense)
            except MemoryError as e:
                print('  ', e); continue
            t_build = time.perf_counter() - t
            f0, gr0 = make_fg(A, AT, idx, terms, torch)
            calls = {'f': 0, 'g': 0}
            def f(x, _f=f0): calls['f'] += 1; return _f(x)
            def gr(x, _g=gr0): calls['g'] += 1; return _g(x)
            xc = torch.as_tensor(z['x_check'], dtype=torch.float64, device=dev)
            # first-call warmup (kernel compile/JIT, allocator): time first f+g call, then steady-state f+g calls
            sync(torch, dev); t = time.perf_counter(); fchk = float(f0(xc)); _ = gr0(xc); sync(torch, dev); t_first_call = time.perf_counter() - t
            ts = []
            for _ in range(20):
                sync(torch, dev); t = time.perf_counter(); _ = float(f0(xc)); _ = gr0(xc); sync(torch, dev); ts.append(time.perf_counter() - t)
            t_steady_fg = sorted(ts)[len(ts) // 2]
            rel = abs(fchk - float(z['f_check'])) / abs(float(z['f_check']))
            n = int(z['A_shape'][1])
            lower = torch.zeros(n, dtype=torch.float64, device=dev); upper = torch.full((n,), float('inf'), dtype=torch.float64, device=dev)
            for rep in range(1, a.reps + 1):
                x0 = torch.full((n,), 1e-3, dtype=torch.float64, device=dev)  # NOTE: not pyRadPlan's x0 heuristic
                prob = ipax.FunctionProblem(n, f, gradient=gr, bounds=(lower, upper))
                calls['f'] = calls['g'] = 0
                sync(torch, dev); t = time.perf_counter()
                res = ipax.solve(prob, x0, options=ipax_options(ipax)); sync(torch, dev)
                t_solve = time.perf_counter() - t
                x = res.x
                row = dict(grid_mm=g, device=dev, rep=rep, A_mode=mode, t_build_transfer=t_build, t_first_fg_call=t_first_call, t_steady_fg_call_median=t_steady_fg,
                           t_solve=t_solve, n_f=calls['f'], n_g=calls['g'],
                           t_end_to_end_incl_setup=(t_build + t_first_call + t_solve) if rep == 1 else None, iters=int(res.n_iter),
                           status=str(res.status.value), objective=float(res.objective), obj_check_rel_err=rel, env=env)
                print(json.dumps(row), flush=True)
                open(outp, 'a').write(json.dumps(row) + '\n')
                np.save(f'x_{g}mm_{dev.replace(":", "")}_r{rep}.npy', x.detach().cpu().numpy())
            del A, AT
            if dev.startswith('xpu'): torch.xpu.empty_cache()
    print('results in', outp)

if __name__ == '__main__':
    main()
