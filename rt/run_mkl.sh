#!/bin/bash
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"; . "${VENV:-venv-rt}/bin/activate"
export MKL_RT=$VIRTUAL_ENV/lib/libmkl_rt.so.3 LD_LIBRARY_PATH=$VIRTUAL_ENV/lib
rm -f results/mkl.jsonl
for r in 10 7.5 5; do timeout 600 python rt/mkl_timing.py $r 2>>results/mkl_err.log | tail -1 >> results/mkl.jsonl; done
echo DONE > results/mkl.done
