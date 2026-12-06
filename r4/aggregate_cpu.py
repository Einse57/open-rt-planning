"""Summarise cpu_ipax.py output. Usage: python aggregate_cpu.py <results.jsonl> [<dir with xcpu_*.npy and tg119_*mm.npz>]
With the directory given, also prints dose agreement of mkl modes vs stock (A·x in float64, relative to max stock dose)."""
import sys, json, collections, numpy as np
rows = [json.loads(l) for l in open(sys.argv[1])]
G = collections.defaultdict(list)
for r in rows: G[(r['grid_mm'], r['mode'])].append(r)
print('| grid mm | mode | solve s median (min–max) | iters | f calls | steady f+g ms | solve speed-up vs stock | objective | rel obj diff vs stock |')
print('|---|---|---|---|---|---|---|---|---|')
for g in ['10', '7.5', '5']:
    b = G.get((g, 'stock'))
    for m in ['stock', 'mkl', 'mkl1']:
        v = G.get((g, m))
        if not v: continue
        t = [r['t_solve'] for r in v]; o = v[0]['objective']; ob = b[0]['objective']
        sp_ = '–' if m == 'stock' else f"{np.median([r['t_solve'] for r in b]) / np.median(t):.1f}×"
        print(f"| {g} | {m} | {np.median(t):.2f} ({min(t):.2f}–{max(t):.2f}) | {v[0]['iters']} | {v[0]['n_f']} | {1e3*v[0]['t_steady_fg_call_median']:.1f} | {sp_} | {o:.6g} | {'–' if m == 'stock' else '%.1e' % (abs(o - ob) / abs(ob))} |")
if len(sys.argv) > 2:
    import scipy.sparse as sp
    d = sys.argv[2]; print('\n| grid mm | mode | dose max abs diff / Dmax | dose RMS diff / Dmax |\n|---|---|---|---|')
    for g in ['10', '7.5', '5']:
        z = np.load(f'{d}/tg119_{g}mm.npz'); A = sp.csr_matrix((z['A_data'].astype(np.float64), z['A_indices'], z['A_indptr']), shape=tuple(z['A_shape']))
        d0 = A @ np.load(f'{d}/xcpu_{g}mm_stock_r1.npy'); D = d0.max()
        for m in ['mkl', 'mkl1']:
            dx = A @ np.load(f'{d}/xcpu_{g}mm_{m}_r1.npy'); print(f"| {g} | {m} | {np.abs(dx-d0).max()/D:.1e} | {np.sqrt(np.mean((dx-d0)**2))/D:.1e} |")
