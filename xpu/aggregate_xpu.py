"""Summarise ipax_xpu.py results: medians per grid/device/mode, objective and dose agreement of XPU vs CPU.
Usage: python aggregate_xpu.py <results_dir> <data_dir>
  results_dir has sparse_csr/ and dense_blocks/, each with results_xpu_*.jsonl and x_<grid>mm_<device>_r<rep>.npy
  (CPU rows live in sparse_csr/); data_dir has tg119_*mm.npz."""
import sys, glob, json, collections, numpy as np, scipy.sparse as sp
rd, dd = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for f in sorted(glob.glob(f'{rd}/*/results_xpu_*.jsonl')) for l in open(f)]
G = collections.defaultdict(list)
for r in rows: G[(r['grid_mm'], r['device'], r['A_mode'].split('(')[0])].append(r)
med = lambda v: float(np.median(v))
print('| grid mm | device | A mode | solve s median (min–max) | iters | f calls | solve ms per f-call | first f+g call s | steady f+g call ms | setup+transfer s | end-to-end rep 1 s | objective |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|')
for g in ['10', '7.5', '5']:
    for (gg, dev, mode), v in sorted(G.items(), key=lambda kv: (kv[0][1], kv[0][2])):
        if gg != g: continue
        ts = [r['t_solve'] for r in v]
        print(f"| {g} | {dev} | {mode} | {med(ts):.1f} ({min(ts):.1f}–{max(ts):.1f}) | {v[0]['iters']} | {v[0]['n_f']} | {1e3*med(ts)/v[0]['n_f']:.1f} | {v[0]['t_first_fg_call']:.3f} | {1e3*v[0]['t_steady_fg_call_median']:.1f} | {v[0]['t_build_transfer']:.2f} | {v[0]['t_end_to_end_incl_setup']:.1f} | {v[0]['objective']:.6g} |")
print()
print('| grid mm | XPU mode | objective CPU | objective XPU | rel diff | dose max abs diff / Dmax | dose RMS diff / Dmax | fluence rel L2 diff |')
print('|---|---|---|---|---|---|---|---|')
for g in ['10', '7.5', '5']:
    z = np.load(f'{dd}/tg119_{g}mm.npz')
    A = sp.csr_matrix((z['A_data'].astype(np.float64), z['A_indices'], z['A_indptr']), shape=tuple(z['A_shape']))
    xc = np.load(f'{rd}/sparse_csr/x_{g}mm_cpu_r1.npy'); dc = A @ xc
    cpu_obj = G[(g, 'cpu', 'sparse_csr')][0]['objective']
    for (gg, dev, mode), v in sorted(G.items()):
        if gg != g or dev != 'xpu': continue
        xx = np.load(f'{rd}/{mode}/x_{g}mm_xpu_r1.npy')
        dx = A @ xx; D = dc.max()
        print(f"| {g} | {mode} | {cpu_obj:.6g} | {v[0]['objective']:.6g} | {abs(v[0]['objective']-cpu_obj)/abs(cpu_obj):.1e} | {np.abs(dx-dc).max()/D:.1e} | {np.sqrt(np.mean((dx-dc)**2))/D:.1e} | {np.linalg.norm(xx-xc)/np.linalg.norm(xc):.1e} |")
