#!/bin/bash
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"; . "${VENV:-venv-rt}/bin/activate"
( ulimit -v 11000000; timeout 700 python rt/run_qp.py 10 osqp 2>>results/qp_err.log | tail -1 ) >> results/qp_extra.jsonl 2>&1
for r in 10 7.5 5; do python rt/mkl_timing.py $r 2>>results/mkl_err.log | tail -1 >> results/mkl.jsonl; done
echo DONE >> results/extra.log
