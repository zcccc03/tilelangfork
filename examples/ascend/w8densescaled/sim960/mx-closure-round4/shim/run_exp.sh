#!/bin/bash
# Round-4 experiment runner. EXP in env: E8FULL | E16FULL | BASE
set -u
EXP="${EXP:?set EXP}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DIR=${DIR:?set DIR to the experiment output dir (results/caches are written there)}
W=/home/z00957486/workspace; R=$W/tilelang_w8; EX=$R/examples/ascend/w8densescaled
source $W/env_a6.sh >/dev/null 2>&1
export ASCEND_NPU_ARCH=dav-9201
export TILELANG_CACHE_DIR=$DIR/$EXP/cache
export PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$HERE:$EX${PYTHONPATH:+:$PYTHONPATH}
export W8_EXAMPLE_DIR=$EX W8_REPO_DIR=$R W8_USE_REPO_TILELANG=1
export W8_CAPTURE_DIR=$DIR/$EXP/src
export PATH=$W/venv_a6/bin:$PATH
PY=$W/venv_a6/bin/python

E=$DIR/$EXP; mkdir -p $E/src $E/runs; chmod +x $HERE/*.py 2>/dev/null || true
case $EXP in
  E8FULL|E16FULL) PATCH=$EXP;;
  BASE)           PATCH="";;
  *) echo "unknown EXP $EXP"; exit 2;;
esac
echo "[$(date +%T)] $EXP: precompile patch='${PATCH:-none}'"
( export SIM92_960_HACKS=bridge92 W8_CODE_PATCH="$PATCH"
  "$PY" -B $EX/sim960/sim_precompile.py --kind group --cases SG05 --g 2 --seed 1214 \
        --m-min 1 --m-max 128 --cores 64 --tilelang-from-repo ) > $E/precompile.log 2>&1
PRE_RC=$?
grep -E "round2|round4|^OK|^FAIL|precompile " $E/precompile.log | grep -v "plan replaced" | tee $E/precompile.summary
touch $E/.precompiled
{ bisheng --version | head -1; echo "CANN=$ASCEND_HOME_PATH"; echo "shim=$DIR/shim"; } > $E/toolchain.txt
find $TILELANG_CACHE_DIR -type f \( -name "*.aibin" -o -name "*.so" \) -exec sha256sum {} \; > $E/binary_sha256.txt
cut -c1-16,65- $E/binary_sha256.txt
[ $PRE_RC = 0 ] || { echo "[$(date +%T)] $EXP: PRECOMPILE FAILED rc=$PRE_RC"; tail -25 $E/precompile.log; echo EXP_DONE; exit 1; }
[ "${SKIP_RUNS:-0}" = 1 ] && { echo EXP_DONE; exit 0; }

cd $E/runs
echo "[$(date +%T)] $EXP: diag (int,kA,kdiag period 7)"
( DIAG_PATTERNS=int,kA,kdiag DIAG_PERIOD=7 DIAG_JSON=$E/diag.json \
  npusim record "$PY -B $DIR/shim/diag.py" -o $E/runs/npusim-diag -s Ascend960 ) > $E/diag.txt 2>&1
echo "  diag rc=$?"

echo "[$(date +%T)] $EXP: random-FP8 bench"
( npusim record "$PY -B $EX/bench_group.py --device 0 --case SG05 --g 2 --seed 1214 \
    --m-min 1 --m-max 128 --results $E/runs" -o $E/runs/npusim-bench -s Ascend960 ) > $E/bench.txt 2>&1
echo "  bench rc=$?"

echo "[$(date +%T)] $EXP: npusim report -> trace_core0.json"
AD=$(ls -dt $E/runs/npusim-bench/npusim_* 2>/dev/null | head -1)
npusim report -e "$AD" > $E/report.log 2>&1
echo "  report rc=$?"
TR=$AD/report/results/kernel_0000_kernel_reports/core_0/trace_core0.json
if [ -f "$TR" ]; then
  "$PY" -B $DIR/shim/trace_overlap.py "$TR" > $E/trace_overlap.txt 2>&1
  echo "  trace_overlap rc=$?"
else
  echo "  no trace_core0.json"
fi

echo "files_modified_after_precompile=$(find $TILELANG_CACHE_DIR -type f -newer $E/.precompiled | wc -l)" > $E/cache_integrity.txt
echo "compile_in_diag=$(grep -c 'begins to compile' $E/diag.txt) compile_in_bench=$(grep -c 'begins to compile' $E/bench.txt)" >> $E/cache_integrity.txt
cat $E/cache_integrity.txt
echo "[$(date +%T)] $EXP: EXP_DONE"
