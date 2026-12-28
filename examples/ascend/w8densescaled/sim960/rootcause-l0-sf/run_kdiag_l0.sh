#!/bin/bash
# 判决性实验 v3：正确 source CANN 环境（npusim 需要它的 site-packages）
set -u
W=/home/z00957486/workspace
EX=$W/tilelang_w8/examples/ascend/w8densescaled
S=$W/a6-demo/shim_l0
L0S="${L0_STAGES:-1}"
TAG="kdiagL0$L0S"
OUT=$W/a6-demo/$TAG
CACHE=$W/.tilelang-cache-a6-hybrid-$TAG
mkdir -p "$OUT"

# CANN env first: npusim lives there and needs its own site-packages on PYTHONPATH
source $W/Ascend_a6/cann/set_env.sh >/dev/null 2>&1 || true
PY=$W/venv_a6/bin/python

export ASCEND_NPU_ARCH=dav-9201
export TILELANG_CACHE_DIR="$CACHE"
export PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1
export SIM92_960_HACKS=bridge92
# append our shim + example, preserve CANN paths
export PYTHONPATH=$S:$EX${PYTHONPATH:+:$PYTHONPATH}
export W8_EXAMPLE_DIR=$EX W8_REPO_DIR=$W/tilelang_w8 W8_USE_REPO_TILELANG=1
export W8_L0_STAGES="$L0S"
export PATH=$W/venv_a6/bin:$PATH

echo "=== W8_L0_STAGES=$L0S ==="
echo "npusim=$(command -v npusim)"
echo "python=$(command -v $PY)"

echo "[phase1] precompile"
$PY -B $S/sim_precompile.py --kind group --cases SG05 --g 2 --m-min 1 --m-max 128 \
    --cores 64 --tilelang-from-repo 2>&1 | grep -E "planpatch|^OK    |^FAIL|precompile |tilelang=" | head -12

echo "[phase2] npusim kdiag"
cd "$OUT"
DIAG_PATTERNS=kdiag KDIAG_PERIOD=8 \
  npusim record "$PY -B $S/sim_scale_diag.py" -o "$OUT/npusim" -s Ascend960 \
  2>&1 | tee "$OUT/npusim.txt" | grep -E "\[diag\]|kdiag:|WRONG block|planpatch|passed|FAILED" \
  | sed -E 's/^\[npusim [0-9:.]+\] \[user\] » //'
echo "artifacts: $OUT"
