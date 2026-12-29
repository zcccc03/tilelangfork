# Round-2 experiment runner (runs inside zccA6; EXP in env).
# Phase 1: precompile into the experiment's own cache (sources, bisheng command, binaries recorded).
# Phase 2: diag (int / kA / kdiag, period 7) and the repo's random-FP8 bench, both under npusim.
set -u
EXP="${EXP:?set EXP}"
R2=/home/z00957486/workspace/a6-demo/l0-diagnosis-round2-20261229-1050
export R2EXP=$EXP; source $R2/_env.sh
E=$R2/$EXP; mkdir -p $E/src $E/runs; chmod +x $R2/shim/*.py 2>/dev/null || true
case $EXP in
  B2)            PRE="W8_PLAN_OVERRIDE=bm=128,bn=128,mad_m=128,mad_n=128,num_l0_stages=2"; PATCH="";;
  A1)            PRE="W8_PLAN_OVERRIDE=num_l0_stages=1"; PATCH="A1";;
  S2)            PRE="X=1"; PATCH="S2";;
  M8)            PRE="X=1"; PATCH="M8";;
  W0)            PRE="X=1"; PATCH="W0";;
  baseline-L0-2) PRE="X=1"; PATCH="";;
  baseline-L0-1) PRE="W8_PLAN_OVERRIDE=num_l0_stages=1"; PATCH="";;
  *) echo "unknown EXP $EXP"; exit 2;;
esac
echo "[$(date +%T)] $EXP: precompile  plan='${PRE#W8_PLAN_OVERRIDE=}' patch='${PATCH:-none}'"
( export SIM92_960_HACKS=bridge92 W8_CODE_PATCH="$PATCH"; export "${PRE%%=*}=${PRE#*=}"
  "$PY" -B $EX/sim960/sim_precompile.py --kind group --cases SG05 --g 2 --seed 1214 --m-min 1 --m-max 128 --cores 64 --tilelang-from-repo ) > $E/precompile.log 2>&1
PRE_RC=$?; grep -E "round2|^OK|^FAIL|precompile " $E/precompile.log | grep -v "plan replaced" | tee $E/precompile.summary
touch $E/.precompiled
{ bisheng --version | head -1; echo "CANN=$ASCEND_HOME_PATH"; echo "headers: $(ls -d $ASCEND_HOME_PATH/x86_64-linux/asc/include | head -1), shim/inc first"; } > $E/toolchain.txt
find $TILELANG_CACHE_DIR -type f \( -name "*.aibin" -o -name "*.so" \) -exec sha256sum {} \; | tee $E/binary_sha256.txt | cut -c1-16,65-
# Re-run bisheng on the captured sources with the recorded command (same flags; outputs redirected) to keep warnings.
for c in $E/src/*.cmd; do n=$(basename $c .cmd); a=$E/src/$n.asc
  sed -E "s#-o [^ ]+#-o $E/src/$n.rerun.aibin#; s#[^ ]*/tl_kernel\.asc#$a#" $c > $c.rerun
  bash -c "$(cat $c.rerun)" > $E/src/$n.rerun.log 2>&1; echo "rerun_rc=$? $n" >> $E/src/$n.rerun.log
  sha256sum $E/src/$n.rerun.aibin 2>/dev/null | cut -c1-16,65- | sed "s/^/rerun-aibin $n: /" >> $E/binary_sha256.txt
done
[ $PRE_RC = 0 ] || { echo "[$(date +%T)] $EXP: PRECOMPILE FAILED rc=$PRE_RC (see $E/precompile.log)"; echo EXP_DONE; exit 1; }
if [ "${SKIP_RUNS:-0}" = 1 ]; then echo EXP_DONE; exit 0; fi
echo "[$(date +%T)] $EXP: diag (int,kA,kdiag period 7)"
cd $E/runs
( export "${PRE%%=*}=${PRE#*=}"; DIAG_PATTERNS=int,kA,kdiag DIAG_PERIOD=7 DIAG_JSON=$E/diag.json \
  npusim record "$PY -B $R2/shim/diag.py" -o $E/runs/npusim-diag -s Ascend960 ) > $E/diag.txt 2>&1
if [ "${SKIP_BENCH:-0}" = 1 ]; then echo "[$(date +%T)] $EXP: bench skipped (SKIP_BENCH=1)"; echo EXP_DONE; exit 0; fi
echo "[$(date +%T)] $EXP: random-FP8 bench (repo bench_group.py)"
( export "${PRE%%=*}=${PRE#*=}"; npusim record "$PY -B $EX/bench_group.py --device 0 --case SG05 --g 2 --seed 1214 --m-min 1 --m-max 128 --results $E/runs" -o $E/runs/npusim-bench -s Ascend960 ) > $E/bench.txt 2>&1
# cache-integrity: nothing rebuilt during the runs
echo "files_modified_after_precompile=$(find $TILELANG_CACHE_DIR -type f -newer $E/.precompiled | wc -l)" > $E/cache_integrity.txt
echo "compile_in_diag=$(grep -c 'begins to compile' $E/diag.txt) compile_in_bench=$(grep -c 'begins to compile' $E/bench.txt)" >> $E/cache_integrity.txt
for d in $(ls -dt $E/runs/npusim-*/npusim_* 2>/dev/null); do npusim report -e "$d" > "$d/report.txt" 2>&1; done
cat $E/cache_integrity.txt
echo "[$(date +%T)] $EXP: EXP_DONE"
