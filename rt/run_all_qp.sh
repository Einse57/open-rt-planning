#!/bin/bash
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"; . "${VENV:-venv-rt}/bin/activate"
for r in 10 7.5 5; do for s in scs osqp highs clarabel; do
  echo "== $r $s $(date +%T)" >> results/qp.log
  ( ulimit -v 11000000; timeout 700 python rt/run_qp.py $r $s 2>>results/qp_err.log | tail -1 ) >> results/qp.jsonl 2>&1 || echo "{\"res\": $r, \"solver\": \"$s\", \"status\": \"FAILED/timeout (exit $?)\"}" >> results/qp.jsonl
done; done
echo DONE >> results/qp.log
