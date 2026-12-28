#!/bin/bash
# 手动复现（不依赖 sim_precision.sh）：Ascend 960 仿真器上 w8densescaled A8W8 Scaled GEMM 的精度失败用例。
# 前提：内核已预编译到 $CACHE（运行一次 `sim_precision.sh 960 group SG05 2 1 128` 即可）。
# 用法：bash manual_repro.sh [case|diag|all]
#   case  失败用例（仓库自带 bench，随机数据）：约 6 分钟
#   diag  定位诊断（精确整数法）：int/rowA 逐位精确，kA/scaleA/scaleB 失败，
#         kdiag(周期 8) 显示各 K 块实际施加的 Scale 指数 = j mod 4；约 11 分钟
# 环境变量：W8_WORKSPACE（默认 /home/z00957486/workspace，需含 venv_a6、env_a6.sh）、W8_PYTHON、W8_ENV_SCRIPT、
#           CACHE、OUT、DIAG_PATTERNS（缺省 int,rowA,kA,scaleA,scaleB,kdiag）、KDIAG_PERIOD（缺省 8）
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EX=$(cd "$HERE/.." && pwd)
W="${W8_WORKSPACE:-/home/z00957486/workspace}"
PY="${W8_PYTHON:-$W/venv_a6/bin/python}"
ENV_SCRIPT="${W8_ENV_SCRIPT:-$W/env_a6.sh}"
CACHE="${CACHE:-$W/.tilelang-cache-a6-hybrid}"
export OUT="${OUT:-$W/sim960-manual-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$OUT"; cd "$OUT"

# ---- 环境：CANN 9.2.0-A6（960 仿真器来源）+ venv + 本仓库 tilelang ----
source "$ENV_SCRIPT" >/dev/null 2>&1
export ASCEND_NPU_ARCH=dav-9201
export TILELANG_CACHE_DIR="$CACHE"
export PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1
# 注意必须“追加”：npusim 自身是 Python 入口，依赖 set_env.sh 设置的 CANN site-packages
export PYTHONPATH=$HERE/simshim:$EX${PYTHONPATH:+:$PYTHONPATH}
export W8_EXAMPLE_DIR=$EX W8_REPO_DIR=$(cd "$EX/../../.." && pwd) W8_USE_REPO_TILELANG=1
echo "npusim=$(command -v npusim) bisheng=$(command -v bisheng) OUT=$OUT"

what="${1:-all}"
if [ "$what" = case ] || [ "$what" = all ]; then
  # ---- 失败用例：grouped SG05, G=2, 每组 M∈[1,128]；预期 Simulation FAILED / 0/1 passed；
  #      result.json 中 full/cached/main 六项 calc_diff≈0.20，nonfinite=0，scale_bytes=pass ----
  npusim record "$PY -B $EX/bench_group.py --device 0 --case SG05 --g 2 --seed 1214 --m-min 1 --m-max 128 --results $OUT" \
      -o $OUT/npusim-case -s Ascend960 2>&1 | tee $OUT/npusim-case.txt | grep -E "passed|Simulation (SUCCESS|FAILED)"
  echo "--- summary.csv ---"; cat $OUT/group-G2-*/summary.csv
  echo "--- per-group metrics ---"
  "$PY" - <<'PYEOF'
import json, glob
r = json.load(open(glob.glob("group-G2-*/SG05/result.json")[0]))
print("device=%s cores=%s arch=%s scale_bytes=%s status=%s" % (r.get("device"), r.get("cores"), r.get("arch"), r.get("scale_bytes"), r.get("status")))
for key in ("errors", "cached_errors", "main_errors"):
    for e in r.get(key, []):
        print("  %-14s index=%s calc_diff=%.5f max_abs=%s rel_l2=%.4f mismatches=%s nonfinite=%s" % (
            key, e["index"], e["calc_diff"], e["max_abs"], e["rel_l2"], e["mismatches"], e["nonfinite"]))
PYEOF
fi

if [ "$what" = diag ] || [ "$what" = all ]; then
  DIAG_PATTERNS="${DIAG_PATTERNS:-int,rowA,kA,scaleA,scaleB,kdiag}" KDIAG_PERIOD="${KDIAG_PERIOD:-8}" \
  npusim record "$PY -B $HERE/simshim/sim_scale_diag.py" -o $OUT/npusim-diag -s Ascend960 2>&1 | tee $OUT/npusim-diag.txt \
      | grep -E "\[diag\]|expert[0-9]:|WRONG block|kdiag:" | sed -E 's/^\[npusim [0-9:.]+\] \[user\] » //'
fi
echo "artifacts: $OUT"
