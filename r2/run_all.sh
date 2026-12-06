#!/bin/bash
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"; . "${VENV:-venv-rt}/bin/activate"
mkdir -p r2/out
export OPENBLAS_NUM_THREADS=1 MKL_RT=$VIRTUAL_ENV/lib/libmkl_rt.so.3 LD_LIBRARY_PATH=$VIRTUAL_ENV/lib TQDM_DISABLE=1
for rep in 1 2 3; do for r in 10 7.5 5; do for s in scipy ipax; do for m in base mkl8 mkl1; do
  key="$r $s $m $rep"; grep -q "\"res\": $r.0\?, \"solver\": \"$s\", \"mode\": \"$m\", \"rep\": \"$rep\"" r2/plan.jsonl 2>/dev/null && continue
  case $m in mkl8) export MKL_NUM_THREADS=8;; mkl1) export MKL_NUM_THREADS=1;; base) unset MKL_NUM_THREADS;; esac
  echo "$(date +%T) $key load $(cut -d' ' -f1 /proc/loadavg)" >> r2/progress.log
  timeout 900 python r2/run_plan.py $r $s $m $rep 2>>r2/err.log | tail -1 >> r2/plan.jsonl
done; done; done; done
echo DONE >> r2/progress.log
