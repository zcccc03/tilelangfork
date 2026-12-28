#!/bin/bash
# Ascend 960 仿真器精度测试驱动（无 960 真机时的替代方案）：w8densescaled A8W8 Scaled GEMM。
# 详见同目录 README.md（排查报告）。不修改仓库其他文件，不改 CANN。
#
# ── 两阶段，全程使用 CANN 9.2.0-A6（960 仿真器 npusim -s Ascend960 的唯一来源）─────────────────
# tilelang 为 dav-9201 生成的代码比 9.2.0-A6 的 C-API 新一点，且本模板缺少 tilelang-asc PR#47 的两处
# A6 兼容修复；全部通过编译选项注入解决（simshim/sitecustomize.py，SIM92_960_HACKS=bridge92）：
#   1) -include simshim/cube_capi_bridge_9201.h：补 4 个新版 Cube C-API 符号，函数体逐字取自
#      CANN 9.3.0 的实现，仅按 9.2.0-A6 的内建参数约定转发，不改任何算术或数据布局；
#   2) -I simshim/inc：从仓库原件生成的 common.h / debug.h 影子头（PR#47 等价），由 sim_precompile.py 生成；
#   3) -D__BISHENG_CCEC__；并删除 9.2.0 bisheng 不支持的 --cce-disable-device-cvlink-mmap。
# 阶段 1：预编译内核到共享缓存（无设备、不执行）。阶段 2：npusim 仿真运行仓库自带 bench 并判定精度。
#
# 入口：  sim_precision.sh 960 dense SGxx [SGxx...]        M=3584 的 dense 精度
#         sim_precision.sh 960 batch SGxx G                 batch 精度（G 组）
#         sim_precision.sh 960 group SGxx G MMIN MMAX       grouped 精度（每组 M ∈ [MIN,MAX]）
#         sim_precision.sh 960 diag                         Scale 路径诊断（精确整数数据）
# 环境变量（均可省略）：
#   W8_WORKSPACE  工作区根目录，默认 /home/z00957486/workspace（需含 venv_a6、env_a6.sh）
#   W8_PYTHON     venv 的 python；W8_ENV_SCRIPT  CANN 9.2.0-A6 环境脚本
#   CACHE / OUT / SEED / DEVICE / CORES / TIMEOUT / PRECOMPILE_ONLY / SKIP_PRECOMPILE
#   DIAG_PATTERNS / KDIAG_PERIOD / DIAG_PRECOMPILED（diag 模式）
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EXAMPLE=$(cd "$HERE/.." && pwd)                       # examples/ascend/w8densescaled
W="${W8_WORKSPACE:-/home/z00957486/workspace}"
SHIM=$HERE/simshim
PY="${W8_PYTHON:-$W/venv_a6/bin/python}"
ENV_SCRIPT="${W8_ENV_SCRIPT:-$W/env_a6.sh}"
export CACHE="${CACHE:-$W/.tilelang-cache-a6-hybrid}"
export OUT="${OUT:-$W/sim960-out-$(date +%Y%m%d-%H%M%S)}"
export DEVICE="${DEVICE:-0}" SEED="${SEED:-1214}" CORES="${CORES:-64}" TIMEOUT="${TIMEOUT:-86400}"
export PYTHONSAFEPATH=1                       # 不把脚本目录放到 sys.path 首位，让 shim 优先生效
export PYTHONPATH="$SHIM:$EXAMPLE${PYTHONPATH:+:$PYTHONPATH}"
export W8_EXAMPLE_DIR="$EXAMPLE" W8_REPO_DIR="$(cd "$EXAMPLE/../../.." && pwd)" W8_USE_REPO_TILELANG=1 PYTHONDONTWRITEBYTECODE=1

[ "${1:-}" = 960 ] || { echo "usage: $0 960 dense|batch|group|diag ..." >&2; exit 2; }
kind="${2:?kind: dense|batch|group|diag}"
if [ "$kind" = diag ]; then
  # diag 复用 SG05/G=2/M<=128 的已编译内核（N=512,K=5120,G=2,cores=4），需先完成对应 group 的预编译
  export SKIP_PRECOMPILE=1
  first=SG05; g=2; mmin=1; mmax=128
else
  first="${3:?case, e.g. SG05}"; g="${4:-28}"; mmin="${5:-1}"; mmax="${6:-3584}"
fi
mkdir -p "$OUT"; cd "$EXAMPLE" || exit 2
tag="960-$kind-$first-$(date +%H%M%S)"

if [ "${SKIP_PRECOMPILE:-0}" != 1 ]; then
  echo "[$(date +%T)] PHASE1 precompile ($tag): CANN 9.2.0-A6 bisheng, dav-9201 (+bridge/PR#47 shim) -> $CACHE"
  pre=(--kind "$kind" --cases "$first" --g "$g" --seed "$SEED" --m-min "$mmin" --m-max "$mmax" --cores "$CORES" --tilelang-from-repo)
  [ "$kind" = dense ] && for c in "${@:4}"; do pre+=(--cases "$c"); done
  t0=$(date +%s)
  ( source "$ENV_SCRIPT" >/dev/null 2>&1
    export ASCEND_NPU_ARCH=dav-9201 TILELANG_CACHE_DIR="$CACHE" SIM92_960_HACKS=bridge92 W8_SHIM_VERBOSE=1
    command -v bisheng >/dev/null || { echo "PATH broken after $ENV_SCRIPT (bisheng missing)" >&2; exit 90; }
    "$PY" -B "$HERE/sim_precompile.py" "${pre[@]}" ) > "$OUT/$tag.precompile.txt" 2>&1
  prc=$?
  grep -E "^tilelang=|^OK|^FAIL|precompile |simshim|error:" "$OUT/$tag.precompile.txt" | grep -v "^FAIL" | tail -n 12
  grep -A3 "^FAIL" "$OUT/$tag.precompile.txt" | head -n 24
  echo "[$(date +%T)] PHASE1 rc=$prc elapsed=$(( $(date +%s)-t0 ))s  (log: $OUT/$tag.precompile.txt)"
  [ "$prc" = 0 ] || exit "$prc"
  [ "${PRECOMPILE_ONLY:-0}" = 1 ] && { echo "PRECOMPILE_ONLY=1, stop"; exit 0; }
fi

if [ "$kind" = diag ]; then
  cmd=("$PY" -B "$SHIM/sim_scale_diag.py")
elif [ "$kind" = dense ]; then
  cmd=("$PY" -B "$EXAMPLE/bench_nk.py"    --device "$DEVICE" --cases "${@:3}" --accuracy-only --seed "$SEED" --results "$OUT")
else
  case "$kind" in
    batch) cmd=("$PY" -B "$EXAMPLE/bench_batch.py" --device "$DEVICE" --case "$first" --g "$g" --seed "$SEED" --results "$OUT") ;;
    group) cmd=("$PY" -B "$EXAMPLE/bench_group.py" --device "$DEVICE" --case "$first" --g "$g" --seed "$SEED" --m-min "$mmin" --m-max "$mmax" --results "$OUT") ;;
  esac
fi
echo "[$(date +%T)] PHASE2 simulate ($tag): CANN 9.2.0-A6 npusim -s Ascend960"
printf '  %s\n' "${cmd[@]}"
t0=$(date +%s)
( source "$ENV_SCRIPT" >/dev/null 2>&1
  export ASCEND_NPU_ARCH=dav-9201 TILELANG_CACHE_DIR="$CACHE"
  command -v npusim >/dev/null || { echo "PATH broken after $ENV_SCRIPT (npusim missing)" >&2; exit 91; }
  cd "$OUT" && timeout "$TIMEOUT" npusim record "${cmd[*]}" -o "$OUT/npusim-$tag" -s Ascend960 ) > "$OUT/$tag.npusim.txt" 2>&1
rc=$?
echo "$rc" > "$OUT/$tag.exit"
echo "[$(date +%T)] PHASE2 rc=$rc elapsed=$(( $(date +%s)-t0 ))s"
grep -E "Simulation (SUCCESS|FAILED)" "$OUT/$tag.npusim.txt" | tail -1
if grep -q "TileLang begins to compile kernel" "$OUT/$tag.npusim.txt"; then
  echo "WARNING: phase 2 started a tilelang compile (cache miss) — it would use CANN 9.2.0 and fail; check kernels list."
fi
grep -E "\[diag\]|expert[0-9]:|WRONG block|kdiag:" "$OUT/$tag.npusim.txt" | sed -E 's/^\[npusim [0-9:.]+\] \[user\] » //' | head -n 60
grep -E "passed /|Simulation (SUCCESS|FAILED)" "$OUT/$tag.npusim.txt" | tail -n 2
echo "results under $OUT"
exit "$rc"
