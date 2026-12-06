#!/bin/bash
# usage: run_mc.sh <bin> <tag> [threads]
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT/third_party/MCsquare"
export MCsquare_Materials_Dir=$PWD/Materials
source "${ONEAPI_ROOT:-/opt/intel/oneapi}/setvars.sh" --force >/dev/null 2>&1
bin=$1; tag=$2; thr=${3:-0}
od=$ROOT/runs/out_$tag; rm -rf $od; mkdir -p $od
sed -e "s#^Output_Directory.*#Output_Directory $od#" -e "s#^Num_Threads.*#Num_Threads $thr#" Sample_input_data/config.txt > $ROOT/runs/config_$tag.txt
s=$(date +%s.%N)
"$ROOT/bin/$bin" $ROOT/runs/config_$tag.txt > $ROOT/runs/log_$tag.txt 2>&1
e=$(date +%s.%N)
echo "$tag wall $(awk "BEGIN{print $e - $s}") s | $(grep 'MC computation time' $ROOT/runs/log_$tag.txt) | load $(cut -d' ' -f1 /proc/loadavg)"
