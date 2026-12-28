#!/bin/bash
# 最终验证：L0=1 下跑完整 group SG05 精度用例（不只是 kdiag）
set -u
W=/home/z00957486/workspace
EX=$W/tilelang_w8/examples/ascend/w8densescaled
S=$W/a6-demo/shim_l0
TAG="fullL01"
OUT=$W/a6-demo/$TAG
CACHE=$W/.tilelang-cache-a6-hybrid-kdiagL01   # 复用已编译好的 L0=1 内核
mkdir -p "$OUT"

source $W/Ascend_a6/cann/set_env.sh >/dev/null 2>&1 || true
PY=$W/venv_a6/bin/python

export ASCEND_NPU_ARCH=dav-9201
export TILELANG_CACHE_DIR="$CACHE"
export PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1
export SIM92_960_HACKS=bridge92
export PYTHONPATH=$S:$EX${PYTHONPATH:+:$PYTHONPATH}
export W8_EXAMPLE_DIR=$EX W8_REPO_DIR=$W/tilelang_w8 W8_USE_REPO_TILELANG=1
export W8_L0_STAGES=1
export PATH=$W/venv_a6/bin:$PATH

cd "$OUT"
echo "=== L0=1 full accuracy: group SG05 G=2 M in [1,128] ==="
npusim record "$PY -B $EX/bench_group.py --device 0 --case SG05 --g 2 --seed 1214 \
    --m-min 1 --m-max 128 --results $OUT" -o "$OUT/npusim" -s Ascend960 \
  2>&1 | tee "$OUT/npusim.txt" | grep -E "passed|Simulation (SUCCESS|FAILED)|planpatch" \
  | sed -E 's/^\[npusim [0-9:.]+\] \[user\] » //'
echo
echo "--- summary.csv ---"
cat "$OUT"/group-G2-*/summary.csv 2>/dev/null
