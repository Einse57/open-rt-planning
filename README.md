# open-rt-planning-onemkl

These are CPU measurements (Intel Xeon and Core Ultra) of open, commercially licensed radiotherapy planning tools: the MCsquare proton Monte Carlo engine, pyRadPlan photon IMRT fluence optimisation, open QP solvers, and Intel oneMKL sparse products inside pyRadPlan. I wanted to know whether an all-open stack is usable at research scale on one CPU, and where the time goes.

> **Research only. This is not a medical device.** Nothing here is validated for clinical use, so don't use it to plan or check any patient treatment.

## What was tested

- **Hardware:** three setups, listed by chip. Rounds 1–2: one shared KVM VM with 8 vCPUs of a Sapphire-Rapids-class Intel Xeon (AVX-512, AMX), 1 thread per core, 15 GB RAM, 320 MB L3 reported, Debian, Linux 6.12; other jobs were running on the host at times, so expect noise, and two runs hit ~200 s stalls, noted below. Round 3: Intel Core Ultra 9 285H with an Arc 140T iGPU, 64 GB RAM, Windows 11. Round 4: two Intel Core Ultra 7 265F desktops (20 cores, no SMT), Windows 11, one with 64 GB RAM and one with 32 GB RAM.
- **Software:** Python 3.12.15, gcc 14.2.0, Intel oneAPI DPC++/C++ (icx) 2025.3.1, pip oneMKL 2026.2.2. The Python package versions are in `requirements.txt`. The full hardware dump is in `results/hardware.txt`.
- **Case:** the TG119 C-shape phantom bundled with pyRadPlan, with 7 equispaced photon beams and 5 mm bixels (2,226 bixels). Objectives: target squared deviation 50 Gy (p=1000), core overdose >25 Gy (p=300), body overdose >30 Gy (p=100). Dose grids are 10, 7.5 and 5 mm.

## Layout

```
port/cilk2c.py           Cilk Plus array notation -> plain C converter (for MCsquare)
scripts/build_mcsquare.sh  fetch MCsquare @ pinned commit, convert, compile (gcc or icx)
scripts/run_mc.sh        run the bundled MCsquare sample case
rt/                      round 1: dose influence matrices, pyRadPlan solvers, QP solvers, MKL product timing
r2/                      round 2: oneMKL monkeypatch inside pyRadPlan, runner, aggregation, fidelity checks
xpu/                     round 3: ipax on PyTorch, Intel CPU vs Arc iGPU (script, exporter, aggregation)
r4/                      round 4: CPU-only scipy vs oneMKL on a second machine
results/                 small summary results (jsonl/txt), incl. r3_*.jsonl (round 3) and r4_*.jsonl (round 4)
```

## Reproduce

```bash
uv venv venv-rt --python 3.12 && . venv-rt/bin/activate
uv pip install -r requirements.txt
# round 1: influence matrices (rt/A_*.npz, not committed), then the solvers
for r in 10 7.5 5; do python rt/gen_dij.py $r; done
python rt/run_pyrad.py 5 ipax            # pyRadPlan solvers (res, solver)
bash rt/run_all_qp.sh                    # Clarabel/SCS/OSQP/HiGHS, 450 s limit each
bash rt/run_mkl.sh                       # oneMKL vs scipy sparse product timing
python rt/gen_results.py                 # -> results/tables.md
# round 2: pyRadPlan with/without the oneMKL shim, 3 runs each
bash r2/run_all.sh && python r2/aggregate.py && python r2/product_check.py
# MCsquare (needs mkl-devel headers/static libs: uv pip install mkl-devel; set MKLROOT to that prefix)
MKLROOT=$PWD/venv-rt bash scripts/build_mcsquare.sh gcc   # or icx, with oneAPI sourced
bash scripts/run_mc.sh MCsquare_gcc gcc_r1 0
```

The round 2 runs need `OPENBLAS_NUM_THREADS=1`; `r2/run_all.sh` sets it (see below for why). The `.npz`/`.npy` files and `r2/out/` are generated outputs and are git-ignored.

## Round 1

### MCsquare (bundled `Sample_input_data`: 256×256×100 CT, 3 proton fields, 1e7 primaries, 8 threads)

Upstream MCsquare (commit 85bf291, 2024-09-18) won't build with current compilers. It needs the classic `icc` and Intel Cilk Plus array notation (~350 uses), and both gcc and icx reject that. `port/cilk2c.py` mechanically rewrites those statements into plain C loops, and one `SEC_ADD` macro is added. oneMKL VSL provides the RNG.

| build | run 1 | run 2 | run 3 | mean total (init+sim+output) |
|---|---|---|---|---|
| gcc 14.2 | 67.97 s | 70.78 s | 69.83 s | **69.5 s** |
| icx 2025.3.1 | 50.14 s | 49.13 s | 50.12 s | **49.8 s** |

The icx build is ~1.4× faster than gcc on this VM (same source, same flags apart from the compiler). Across all runs the total dose agrees within 0.06 % (statistical noise at 1e7 primaries) and the Bragg peak lands on the same slices. That shows the port is self-consistent. It doesn't show that the port matches the original icc build or a commissioned beam.

### pyRadPlan dose influence (SVD pencil beam)

| dose grid | voxels (dose grid) | influence matrix (rows x bixels) | nnz | stf s | dij s |
|---|---|---|---|---|---|
| 10 mm | [51, 51, 33] | 85833 x 2226 | 2,543,668 | 0.58 | 3.79 |
| 7.5 mm | [67, 67, 43] | 193027 x 2226 | 6,003,132 | 0.58 | 4.99 |
| 5 mm | [101, 101, 65] | 663065 x 2226 | 19,776,766 | 0.52 | 8.80 |

### pyRadPlan's own solvers

| grid | solver | solve s | pre (stf+dij) s | end-to-end s | iterations | obj evals | final objective | status |
|---|---|---|---|---|---|---|---|---|
| 10 mm | ipax | 2.9 | 4.4 | 7.3 | 326 | 891 | 0.043285 | acceptable |
| 10 mm | scipy | 1.9 | 4.3 | 6.3 | 361 | 369 | 0.0075093 | 0 |
| 7.5 mm | ipax | 8.3 | 5.5 | 13.8 | 500 | 1240 | 71.546 | max_iter |
| 7.5 mm | scipy | 5.3 | 5.4 | 10.7 | 500 | 505 | 71.527 | 1 |
| 5 mm | ipax | 31.6 | 9.1 | 40.7 | 446 | 1073 | 1011.4 | acceptable |
| 5 mm | scipy | 16.1 | 9.2 | 25.3 | 327 | 340 | 1013.8 | 0 |

### Open QP solvers on the same objective (sparse QP reformulation; objective re-evaluated with pyRadPlan's function)

| grid | solver | QP vars | QP rows | QP nnz | setup s | solve s | iterations | objective (pyRadPlan fn) | status |
|---|---|---|---|---|---|---|---|---|---|
| 10 mm | clarabel | 15,555 | 13,329 | 2,556,997 | 8.0 | 61.7 | 28 | 5.6901e-07 | Solved |
| 10 mm | highs | 15,555 | 13,329 | 2,556,997 | 0.4 | 523.0 | 244143 | 3.2413 | Time limit reached |
| 10 mm | osqp | 15,555 | 13,329 | 2,556,997 | 5.7 | 5.6 | 125 | 8.9836e-07 | solved |
| 10 mm | scs | 15,555 | 13,329 | 2,556,997 | 4.8 | 12.6 | 450 | 1.0217e-06 | solved |
| 7.5 mm | clarabel | 34,655 | 32,429 | 6,035,561 | 38.7 | 100.8 | 21 | 67.947 | Solved |
| 7.5 mm | highs | 34,655 | 32,429 | 6,035,561 | 1.0 | 450.4 | 123605 | 71.193 | Time limit reached |
| 7.5 mm | osqp | 34,655 | 32,429 | 6,035,561 | 16.0 | 18.6 | 425 | 67.977 | solved |
| 7.5 mm | scs | 34,655 | 32,429 | 6,035,561 | 12.8 | 358.6 | 3625 | 67.947 | solved |
| 5 mm | clarabel | 111,140 | 108,914 | 19,885,680 | 162.8 | 337.6 | 15 | 1009.9 | MaxTime |
| 5 mm | highs | 111,140 | 108,914 | 19,885,680 | 3.4 | 451.1 | 52522 | 6.2788e+06 | Time limit reached |
| 5 mm | osqp | 111,140 | 108,914 | 19,885,680 | 31.0 | 191.4 | 900 | 1009.9 | solved |
| 5 mm | scs | 111,140 | 108,914 | 19,885,680 | 79.1 | 454.3 | 1100 | 1024.8 | solved (inaccurate - reached time_limit_secs) |

My objective matches pyRadPlan's `_objective_function` to within 2e-8 (relative). The 10 mm grid is degenerate: its optimum is ~0, and the solvers that converged reach ~1e-6.

Plan quality versus pyRadPlan reference (lower is better; same objective function):
| grid | best open QP | pyRadPlan ipax | pyRadPlan L-BFGS-B |
|---|---|---|---|
| 10 mm | ~1e-6 (Clarabel 62 s, OSQP 5.6 s, SCS 12.6 s) | 0.0433 (2.9 s) | 0.0075 (1.9 s) |
| 7.5 mm | 67.947 (Clarabel 101 s); OSQP 67.977 in 18.6 s | 71.55 (8.3 s, hit 500-iter cap) | 71.53 (5.3 s, hit 500-iter cap) |
| 5 mm | 1009.92 (Clarabel, hit time limit at 15 it); OSQP 1009.94 in 191 s | 1011.38 (31.6 s) | 1013.76 (16.1 s) |

### oneMKL sparse vs scipy (float32 influence matrix, 30 repetitions, standalone)

| grid | nnz | scipy A@x | MKL A@x (CSR) | scipy Aᵀg | MKL Aᵀg (CSC→CSR view) |
|---|---|---|---|---|---|
| 10 mm | 2.5 M | 1.45 ms | 0.32 ms | 1.51 ms | 0.27 ms |
| 7.5 mm | 6.0 M | 3.54 ms | 0.79 ms | 3.72 ms | 0.84 ms |
| 5 mm | 19.8 M | 18.9 ms | 3.9 ms | 19.3 ms | 2.3 ms |

The max relative difference is ≤7e-6. scipy's sparse matvec is single-threaded here and MKL used 8 threads, so most of that ratio comes from threading.

## Round 2: oneMKL inside pyRadPlan

`r2/mkl_shim.py` monkeypatches pyRadPlan's dose product (`A@w`) and backprojection (`gᵀA`) at runtime. It routes both through `sparse_dot_mkl`, with cached float64 CSR copies of A and Aᵀ. Nothing in pyRadPlan is edited. Modes: **base** is scipy sparse, **mkl8** is `MKL_NUM_THREADS=8`, **mkl1** is `MKL_NUM_THREADS=1`.

At first the shim made things slower (10 mm L-BFGS took 15 s vs 2 s). OpenBLAS worker threads were spinning and fighting MKL for the 8 vCPUs. With `OPENBLAS_NUM_THREADS=1` it took 1.2–1.3 s, so every round 2 run uses that setting, base included.

Medians over 3 runs (min–max). t_opt is the solver only. t_e2e is dose calc + setup + solve. ms/eval is t_opt per objective evaluation; iteration counts differ between modes, so this is the cleaner comparison.

| grid mm | solver | mode | n | t_opt median s (min–max) | t_e2e median s (min–max) | iters | f evals | ms/eval | objective | rel obj diff vs base | dose max|Δ|/Dmax | dose RMS Δ/Dmax | speed-up t_opt vs base |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | scipy | base | 3 | 1.63 (1.58–1.81) | 7.94 (7.67–8.37) | 361 | 369 | 4.42 | 0.0075093 | – | – | – | – |
| 10 | scipy | mkl8 | 3 | 1.38 (1.13–207.81) | 215.22 (7.81–239.37) | 305 | 318 | 4.33 | 0.023627 | 2.1e+00 | 4.8e-02 | 1.3e-03 | 1.18× |
| 10 | scipy | mkl1 | 3 | 1.38 (1.26–1.46) | 8.30 (7.80–9.36) | 305 | 318 | 4.35 | 0.023627 | 2.1e+00 | 4.8e-02 | 1.3e-03 | 1.18× |
| 10 | ipax | base | 3 | 2.85 (2.85–3.91) | 9.73 (9.09–10.71) | 326 | 891 | 3.20 | 0.043285 | – | – | – | – |
| 10 | ipax | mkl8 | 3 | 3.35 (3.10–4.00) | 9.70 (9.37–10.65) | 443 | 1249 | 2.68 | 0.0065384 | 8.5e-01 | 7.9e-02 | 2.0e-03 | 0.85× |
| 10 | ipax | mkl1 | 3 | 3.90 (3.88–4.89) | 11.07 (10.02–11.96) | 443 | 1249 | 3.12 | 0.0065384 | 8.5e-01 | 7.9e-02 | 2.0e-03 | 0.73× |
| 7.5 | scipy | base | 3 | 5.22 (5.00–5.30) | 13.54 (12.72–21.00) | 500 | 505 | 10.35 | 71.527 | – | – | – | – |
| 7.5 | scipy | mkl8 | 3 | 3.23 (2.40–3.77) | 11.02 (10.49–11.67) | 500 | 509 | 6.35 | 71.511 | 2.3e-04 | 7.1e-03 | 1.4e-04 | 1.62× |
| 7.5 | scipy | mkl1 | 3 | 9.99 (7.52–18.96) | 18.51 (14.92–26.15) | 500 | 509 | 19.62 | 71.511 | 2.3e-04 | 7.1e-03 | 1.4e-04 | 0.52× |
| 7.5 | ipax | base | 3 | 9.35 (8.78–9.81) | 17.47 (16.48–18.02) | 500 | 1240 | 7.54 | 71.546 | – | – | – | – |
| 7.5 | ipax | mkl8 | 3 | 5.34 (5.21–6.10) | 13.59 (13.56–13.90) | 500 | 1237 | 4.32 | 71.854 | 4.3e-03 | 2.0e-02 | 6.2e-04 | 1.75× |
| 7.5 | ipax | mkl1 | 3 | 14.56 (12.18–14.91) | 22.83 (20.85–23.11) | 500 | 1237 | 11.77 | 71.854 | 4.3e-03 | 2.0e-02 | 6.2e-04 | 0.64× |
| 5 | scipy | base | 3 | 19.26 (17.04–19.38) | 31.88 (28.87–32.73) | 327 | 340 | 56.66 | 1013.8 | – | – | – | – |
| 5 | scipy | mkl8 | 3 | 10.39 (9.75–19.17) | 23.16 (22.71–31.98) | 394 | 409 | 25.40 | 1012.1 | 1.7e-03 | 8.3e-02 | 1.3e-03 | 1.85× |
| 5 | scipy | mkl1 | 3 | 26.85 (24.20–27.50) | 40.01 (35.83–40.72) | 394 | 409 | 65.65 | 1012.1 | 1.7e-03 | 8.3e-02 | 1.3e-03 | 0.72× |
| 5 | ipax | base | 3 | 34.68 (34.59–40.54) | 47.38 (46.48–53.43) | 446 | 1073 | 32.32 | 1011.4 | – | – | – | – |
| 5 | ipax | mkl8 | 3 | 18.30 (18.07–19.97) | 31.04 (29.70–33.57) | 428 | 1008 | 18.15 | 1011.6 | 2.1e-04 | 2.0e-02 | 2.7e-04 | 1.90× |
| 5 | ipax | mkl1 | 3 | 40.20 (40.03–41.68) | 52.55 (52.16–54.68) | 428 | 1008 | 39.88 | 1011.6 | 2.1e-04 | 2.0e-02 | 2.7e-04 | 0.86× |

The 10 mm scipy/mkl8 cell has two runs caught in host stalls (238 s in setup, 208 s in the solve). Three extra runs (`r2/rerun.jsonl`) gave t_opt 1.25 / 1.36 / 0.91 s and t_e2e 9.5 / 7.9 / 7.4 s.

### Fidelity

Product level, same x (the final x of each base run; random g for the backprojection), max relative difference of MKL vs scipy:

| grid | x from | A·x | Aᵀ·g |
|---|---|---|---|
| 10 | ipax | 2.6e-15 | 2.1e-15 |
| 10 | scipy | 2.3e-15 | 2.1e-15 |
| 7.5 | ipax | 3.0e-15 | 4.4e-15 |
| 7.5 | scipy | 2.3e-15 | 4.4e-15 |
| 5 | ipax | 2.9e-15 | 6.8e-15 |
| 5 | scipy | 2.0e-15 | 6.8e-15 |

- The products agree to round-off. Plan-level differences come from the optimiser taking a different path.
- At 7.5 and 5 mm the final objective is within 2e-4 to 4e-3 of base, and the dose RMS difference is ≤1.3e-3 of Dmax. The max single-voxel difference is 0.7–8 % of Dmax in a few voxels, because the solver stops at a different point on a flat optimum (at 7.5 mm both solvers hit the 500-iteration cap).
- At 10 mm the objective is ~0, so relative objective differences are large but don't mean much (scipy 0.0075 vs 0.0236; ipax 0.043 vs 0.0065, where MKL ends lower).
- mkl8 and mkl1 give identical objectives.

### Take

With 8 threads, oneMKL cut the optimiser time 1.6–1.9× at 7.5 and 5 mm on this VM, and end-to-end time by 15–35 %. At 10 mm there was no consistent gain. With 1 thread, MKL was slower than base, because the base path already uses several threads elsewhere.

## Round 3: ipax on an Intel Core Ultra 9 285H laptop-class system (CPU vs Arc 140T iGPU)

`xpu/ipax_xpu.py` runs ipax with the same options pyRadPlan uses on PyTorch tensors, once on the CPU and once on the Arc 140T (`xpu`). Its input is the problem exported by `xpu/export_problem.py` (`tg119_{10,7.5,5}mm.npz`, regenerated locally and not committed). Raw rows are in `results/r3_core_ultra9_285h_sparse_csr.jsonl` and `results/r3_core_ultra9_285h_dense_blocks.jsonl`; `xpu/aggregate_xpu.py` makes the tables below.

**Machine:** Intel Core Ultra 9 285H laptop-class system, Arc 140T iGPU (32 GB shared memory shown), 64 GB RAM, Windows 11. Intel graphics driver 32.0.101.9033; Level Zero driver 1.17.39500. Python 3.12.10, torch 2.15.0+xpu, ipax 0.13.0, numpy 2.5.5. PyTorch used its default 16 CPU threads. I checked before each grid that the machine was idle (CPU ≤ 15 %, GPU engines ~0 %, no games running) and the script repeats that check at the start of every run. It's a general-purpose machine that someone else may log into, so there's some noise.

Setup is `pip install torch --index-url https://download.pytorch.org/whl/xpu` plus `pip install ipax numpy psutil`. Run `python ipax_xpu.py --data-dir . --grids 10 --devices cpu xpu --reps 3` (add `--force-dense` for the dense-block mode below).

### Solve times (median of 3, min–max)

- **sparse_csr:** the matrix is a torch sparse CSR tensor on the device.
- **dense_blocks:** the matrix is stored as dense row blocks of ≤ ~1 GB each, because the XPU sparse-CSR matmul failed at 5 mm (see problems below). CPU rows always use sparse CSR.
- The solver iterations are the same for sparse_csr and dense_blocks on XPU.
- **Warmup columns:** "first f+g call" is the first objective + gradient call on the device (kernel compile and allocation). "steady" is the median of 20 later calls. "end-to-end rep 1" is setup/transfer + first call + the whole first solve.

| grid mm | device | A mode | solve s median (min–max) | iters | f calls | solve ms per f-call | first f+g call s | steady f+g call ms | setup+transfer s | end-to-end rep 1 s | objective |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | cpu | sparse_csr | 16.5 (15.7–16.7) | 486 | 1373 | 12.0 | 0.007 | 5.5 | 1.06 | 17.8 | 0.00415123 |
| 10 | xpu | dense_blocks | 39.5 (39.3–42.5) | 427 | 1167 | 33.9 | 0.338 | 34.7 | 0.58 | 43.4 | 0.0113591 |
| 10 | xpu | sparse_csr | 87.8 (87.2–89.5) | 427 | 1167 | 75.2 | 0.227 | 88.7 | 1.99 | 91.7 | 0.0113591 |
| 7.5 | cpu | sparse_csr | 22.2 (21.8–22.3) | 501 | 1209 | 18.4 | 0.014 | 13.0 | 2.65 | 24.5 | 71.4962 |
| 7.5 | xpu | dense_blocks | 78.7 (78.1–80.8) | 501 | 1204 | 65.4 | 0.612 | 79.9 | 1.11 | 82.6 | 71.6902 |
| 7.5 | xpu | sparse_csr | 189.4 (180.0–196.5) | 501 | 1229 | 154.1 | 0.737 | 221.6 | 3.68 | 201.0 | 71.9577 |
| 5 | cpu | sparse_csr | 39.7 (39.6–39.8) | 399 | 939 | 42.3 | 0.047 | 46.6 | 8.99 | 48.8 | 1011.83 |
| 5 | xpu | dense_blocks | 201.5 (195.4–206.2) | 445 | 1068 | 188.7 | 0.723 | 271.3 | 3.86 | 210.8 | 1011.54 |

Warmup and setup are small next to the solve: the first f+g call cost 0.2–0.7 s on XPU against 0.007–0.05 s on CPU, and setup with transfer took 0.6–4 s on XPU against 1–9 s on CPU. In this setup the CPU solves were faster than the XPU solves at all three grids.

### Agreement between CPU and XPU

Objective is pyRadPlan's function at the final fluence of run 1. Dose is `A·x` in float64 from each run's final fluence. At the same x, the XPU objective matches pyRadPlan's to 2e-8 (`obj_check_rel_err` in the jsonl).

| grid mm | XPU mode | objective CPU | objective XPU | rel diff | dose max abs diff / Dmax | dose RMS diff / Dmax | fluence rel L2 diff |
|---|---|---|---|---|---|---|---|
| 10 | dense_blocks | 0.00415123 | 0.0113591 | 1.7e+00 | 6.7e-02 | 2.7e-03 | 7.7e-02 |
| 10 | sparse_csr | 0.00415123 | 0.0113591 | 1.7e+00 | 6.7e-02 | 2.7e-03 | 7.7e-02 |
| 7.5 | dense_blocks | 71.4962 | 71.6902 | 2.7e-03 | 2.2e-02 | 7.2e-04 | 2.1e-02 |
| 7.5 | sparse_csr | 71.4962 | 71.9577 | 6.5e-03 | 3.0e-02 | 1.1e-03 | 3.4e-02 |
| 5 | dense_blocks | 1011.83 | 1011.54 | 2.8e-04 | 7.6e-02 | 9.4e-04 | 4.4e-02 |

The CPU and XPU runs follow different optimiser paths (float32 products and different rounding), so they stop at different points on a flat optimum, as in round 2. At 7.5 and 5 mm the objectives agree to 0.03–0.7 %. At 10 mm the objective is ~0, so the relative difference is large but doesn't mean much.

### Problems I hit

- **Advanced indexing crashed the device.** `d[ix]` with an index tensor gave `UR_RESULT_ERROR_DEVICE_LOST` on this driver and torch build. `torch.index_select` worked, so the script uses that.
- **XPU sparse-CSR matmul densifies.** At 5 mm it tried one 5.5 GiB allocation and failed with out-of-memory. At 10 and 7.5 mm it ran, but 2–2.5× slower than the dense-block mode. That's why the 5 mm XPU number is dense-block only.
- Both are observations from this one driver/torch combination. I didn't investigate further or try other versions.

## Round 4: CPU-only, stock scipy vs oneMKL sparse, on a second machine

Same TG119 problem, objective, bounds, start point and ipax options as round 3, but on plain numpy/scipy arrays with no pyRadPlan involved (`r4/cpu_ipax.py`, raw rows in `results/r4_cpu_core_ultra7_265f.jsonl` (64 GB machine) and `results/r4_cpu_core_ultra7_265f_32gb.jsonl` (32 GB machine), tables from `r4/aggregate_cpu.py`).

**Machine:** Intel Core Ultra 7 265F desktop (20 cores, no SMT), 64 GB RAM, Windows 11. Python 3.12.10, numpy 2.5.5, scipy 1.18.1, ipax 0.13.0, sparse_dot_mkl 0.9.10, pip mkl 2026.2.2. `OPENBLAS_NUM_THREADS=1` throughout. I checked that the machine was idle (CPU ≈ 2–3 %) before every run. It's a normal desktop that someone may be logged into, so expect some noise.

Modes: **stock** is scipy CSR float32 products. **mkl** is `sparse_dot_mkl` with MKL's default threads. **mkl1** is the same with `MKL_NUM_THREADS=1`, set before the process starts. MKL reads that variable once at load, so the script refuses to run mkl1 together with other modes. (My first pass set it from inside a loop and it had no effect, so I threw those rows away and reran them. The numbers below are the reruns.)

Median of 3 runs (min–max):

| grid mm | mode | solve s median (min–max) | iters | f calls | steady f+g ms | solve speed-up vs stock | objective | rel obj diff vs stock |
|---|---|---|---|---|---|---|---|---|
| 10 | stock | 4.10 (4.09–4.11) | 408 | 1140 | 5.2 | – | 0.0129114 | – |
| 10 | mkl | 1.22 (1.19–1.29) | 359 | 987 | 1.4 | 3.4× | 0.0300255 | 1.3e+00 |
| 10 | mkl1 | 2.99 (2.97–3.03) | 359 | 987 | 4.3 | 1.4× | 0.0300255 | 1.3e+00 |
| 7.5 | stock | 8.91 (8.91–8.97) | 501 | 1244 | 10.3 | – | 71.3634 | – |
| 7.5 | mkl | 3.82 (3.78–3.88) | 501 | 1241 | 3.7 | 2.3× | 71.9578 | 8.3e-03 |
| 7.5 | mkl1 | 7.80 (7.75–7.86) | 501 | 1241 | 8.8 | 1.1× | 71.9578 | 8.3e-03 |
| 5 | stock | 19.54 (19.50–19.58) | 365 | 838 | 34.8 | – | 1012.4 | – |
| 5 | mkl | 12.50 (11.94–12.54) | 477 | 1138 | 15.1 | 1.6× | 1011.3 | 1.1e-03 |
| 5 | mkl1 | 21.23 (21.19–21.26) | 477 | 1138 | 28.3 | 0.9× | 1011.3 | 1.1e-03 |

Dose agreement of the final fluence vs the stock run (A·x in float64, relative to the max stock dose):

| grid mm | mode | dose max abs diff / Dmax | dose RMS diff / Dmax |
|---|---|---|---|
| 10 | mkl | 4.5e-02 | 1.7e-03 |
| 10 | mkl1 | 4.5e-02 | 1.7e-03 |
| 7.5 | mkl | 6.3e-02 | 1.7e-03 |
| 7.5 | mkl1 | 6.3e-02 | 1.7e-03 |
| 5 | mkl | 1.2e-01 | 1.5e-03 |
| 5 | mkl1 | 1.2e-01 | 1.5e-03 |

The products themselves agree to round-off (see round 2). The plans differ because the solver takes a different path after tiny rounding differences. At 10 mm the optimum is ~0, so the relative objective difference is large and not meaningful. Stock takes the same number of iterations every run, and so does MKL, regardless of thread count. So the mkl vs mkl1 gap is pure product time.

Short version: with many MKL threads the solve was 3.4× / 2.3× / 1.6× faster than stock at 10 / 7.5 / 5 mm. With one MKL thread it was 1.4× / 1.1× / 0.9×, i.e. most of the gain here comes from threading. The final objective at 5 mm is within 1.1e-3 of stock.

A second machine, also a Core Ultra 7 265F desktop (20 cores, no SMT) but with 32 GB RAM, same Windows 11, same package versions except Python 3.12.16 (the first machine was 3.12.10). Idle checks before each run were CPU ≈ 2–7 %. Raw rows: `results/r4_cpu_core_ultra7_265f_32gb.jsonl`.

| grid mm | mode | solve s median (min–max) | iters | f calls | steady f+g ms | solve speed-up vs stock | objective | rel obj diff vs stock |
|---|---|---|---|---|---|---|---|---|
| 10 | stock | 5.27 (4.47–5.61) | 408 | 1140 | 5.1 | – | 0.0129114 | – |
| 10 | mkl | 1.35 (1.33–1.38) | 359 | 987 | 1.6 | 3.9× | 0.0300255 | 1.3e+00 |
| 10 | mkl1 | 5.20 (4.34–5.21) | 359 | 987 | 4.4 | 1.0× | 0.0300255 | 1.3e+00 |
| 7.5 | stock | 11.13 (9.87–11.51) | 501 | 1244 | 10.8 | – | 71.3634 | – |
| 7.5 | mkl | 3.98 (3.96–4.09) | 501 | 1241 | 4.0 | 2.8× | 71.9578 | 8.3e-03 |
| 7.5 | mkl1 | 11.25 (9.66–11.60) | 501 | 1241 | 8.7 | 1.0× | 71.9578 | 8.3e-03 |
| 5 | stock | 25.88 (22.23–26.00) | 365 | 838 | 37.4 | – | 1012.4 | – |
| 5 | mkl | 11.64 (11.58–11.79) | 477 | 1138 | 15.4 | 2.2× | 1011.3 | 1.1e-03 |
| 5 | mkl1 | 24.96 (24.71–26.03) | 477 | 1138 | 28.5 | 1.0× | 1011.3 | 1.1e-03 |

Dose agreement vs stock (same method):

| grid mm | mode | dose max abs diff / Dmax | dose RMS diff / Dmax |
|---|---|---|---|
| 10 | mkl | 4.5e-02 | 1.7e-03 |
| 10 | mkl1 | 4.5e-02 | 1.7e-03 |
| 7.5 | mkl | 6.3e-02 | 1.7e-03 |
| 7.5 | mkl1 | 6.3e-02 | 1.7e-03 |
| 5 | mkl | 1.2e-01 | 1.5e-03 |
| 5 | mkl1 | 1.2e-01 | 1.5e-03 |

CPU objectives on this machine match the 64 GB machine bit for bit (same solver path). Stock and single-thread MKL were slower here (about 25–30 % on stock; single-thread MKL is only even with stock). Default-thread MKL is close to the 64 GB machine and a little ahead at 5 mm (11.64 s vs 12.50 s), so 3.9× / 2.8× / 2.2× vs this machine's own stock. I didn't change thread pinning or power settings; the 32 GB machine also had a display in use, and the stock times have more spread (e.g. 22.2–26.0 s at 5 mm).

## Caveats

- TG119 is a simple phantom. I didn't use CORT or any patient data.
- I only compare objective values. There are no DVH or clinical plan-quality metrics.
- The MCsquare port matches its own gcc/icx builds. It isn't validated against the original icc build or measured beam data.
- MCsquare upstream has a 1-element out-of-bounds read in `Interp_Nuclear_Cross_section` (`data_nuclear.c:618`, `Energy_List[index+1]`), found with ASan. It was harmless in these runs, but it's there.
- Rounds 1–2 ran on one shared VM, so the timings are noisy. Round 3 ran on one laptop-class machine. These numbers describe those setups only, and the round 3 CPU and XPU numbers aren't comparable with the rounds 1–2 timings (different solver stack, hardware and threading).
- Round 3 used my own float32-product torch objective, not pyRadPlan's code path, and a different starting point (x0 = 1e-3).
- QP solvers had a 450 s time limit with mostly default tolerances. HiGHS hit the limit at every size, and SCS and Clarabel hit it at 5 mm.

## Licence

Apache-2.0 for the code in this repository. Copyright 2026 Andrew F. Lamkin. See `LICENSE` and `NOTICE`. Third-party tools (MCsquare, pyRadPlan, ipax, the solvers, oneMKL, PyTorch) are fetched or installed separately and keep their own licences. MCsquare use must be attributed to UCLouvain.
