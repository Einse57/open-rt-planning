#!/usr/bin/env bash
# Fetch MCsquare at a pinned commit, port Cilk Plus array notation to plain C, and compile.
# Usage: MKLROOT=<prefix with include/ and lib/ of mkl-devel> ./scripts/build_mcsquare.sh [gcc|icx]
# MKLROOT can be a venv after `pip install mkl-devel` (headers in include/, libs in lib/).
set -euo pipefail
CCNAME=${1:-gcc}
COMMIT=85bf2911ddadbb40bd41b1a18b4b247536bb33ab   # 2024-09-18
HERE=$(cd "$(dirname "$0")/.." && pwd)
WORK=${WORK:-$HERE/third_party}
mkdir -p "$WORK"
if [ ! -d "$WORK/MCsquare/.git" ]; then
  git clone https://gitlab.com/openmcsquare/MCsquare.git "$WORK/MCsquare"
fi
git -C "$WORK/MCsquare" checkout -q "$COMMIT"
rm -rf "$WORK/MCsquare_src_c"
python3 "$HERE/port/cilk2c.py" "$WORK/MCsquare/src" "$WORK/MCsquare_src_c"
# SEC_ADD replaces __sec_reduce_add (hand-added macro; the only non-mechanical change)
cat >> "$WORK/MCsquare_src_c/include/define.h" <<'H'

#ifndef SEC_ADD
#define SEC_ADD(x) ({ int _s=0; for(int _k=0;_k<VLENGTH;_k++) _s+=(int)((x)[_k]); _s; })
#endif
H
: "${MKLROOT:?set MKLROOT to an mkl-devel prefix}"
case $CCNAME in
  gcc) CC=gcc; OMP=-fopenmp ;;
  icx) CC=icx; OMP=-qopenmp ;;
  *) echo "gcc or icx"; exit 1 ;;
esac
mkdir -p "$HERE/bin"
$CC -O3 -march=native $OMP -std=gnu99 -w -D_GNU_SOURCE -DVERSION="\"ported $COMMIT\"" \
  -I"$WORK/MCsquare_src_c/include" -I"$MKLROOT/include" "$WORK/MCsquare_src_c"/*.c \
  -Wl,--start-group "$MKLROOT/lib/libmkl_intel_lp64.a" "$MKLROOT/lib/libmkl_sequential.a" "$MKLROOT/lib/libmkl_core.a" -Wl,--end-group -lpthread -ldl -lm \
  -o "$HERE/bin/MCsquare_$CCNAME"
echo "built bin/MCsquare_$CCNAME (run it from $WORK/MCsquare so Materials/ resolve)"
