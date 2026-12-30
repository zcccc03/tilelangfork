#!/bin/bash
# A5 (Ascend950PR, dav-3510) native MX-scale probe.
# Run inside the CANN 9.3.0 container that owns the 950PR cards (zccmlir).
#
#   DIR=/tmp/a5probe bash a5_probe.sh
#
# Builds the probe from src/mx_probe_a5.asc with src/mx_host.cpp and runs the six cases.
# NOTE the two A5-specific constraints (REPORT.md 2.1):
#   * L0A is 64 KiB, so DATA_ADDR=32768 + a 32 KiB tile overflows -> DATA_ADDR=8192 is used.
#   * asc_copy_l0c2gm uses the 14-arg form, identical to the tl-generated A5 kernel.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DIR=${DIR:?set DIR to an output directory}
source /home/CANN/9.3.0.weekly.20260930/cann/set_env.sh >/dev/null 2>&1
mkdir -p "$DIR/bin" "$DIR/logs" "$DIR/runs"
cd "$DIR"

build() {  # build <name> <defines...>
  local n=$1; shift
  rm -f "bin/$n.o" "bin/$n.aibin"
  bisheng -D__BISHENG_CCEC__ -O2 -fPIC -std=c++20 -w \
    -mllvm -cce-aicore-dcpreload-args=false --npu-arch=dav-3510 \
    -c --cce-aicore-only "$@" "$HERE/../src/mx_probe_a5.asc" -o "bin/$n.o" > "logs/compile_$n.txt" 2>&1
  [ -f "bin/$n.o" ] || { echo "  COMPILE FAIL $n"; head -3 "logs/compile_$n.txt"; return 1; }
  "$ASCEND_HOME_PATH/tools/ccec_compiler/bin/ld.lld" -static -m aicorelinux -Ttext 0 \
    --no-mmap-output-file "bin/$n.o" -o "bin/$n.aibin" >> "logs/compile_$n.txt" 2>&1
  [ -f "bin/$n.aibin" ] && echo "  built $n ($(stat -c%s "bin/$n.aibin") B)"
}

echo "=== host ==="
g++ -O2 -std=c++17 -I"$ASCEND_HOME_PATH/x86_64-linux/include" "$HERE/../src/mx_host.cpp" \
    -L"$ASCEND_HOME_PATH/x86_64-linux/lib64" -lascendcl -o bin/mx_host 2> logs/compile_host.txt \
  && echo "  host ok" || { echo "  HOST FAIL"; cat logs/compile_host.txt; exit 1; }

D="-DDATA_ADDR=8192"
echo "=== kernels ==="
build A5N    -DFORM10 -DDATA_ADDR=0 -DWA_0 -DWB_0 -DDST0=0
build A5T1   -DFORM10 $D -DWA_0 -DWB_0 -DWA_N -DWB_N -DDST0=0 -DDSTN=256
build A5T2   -DFORM10 $D -DWA_0 -DWB_0 -DWA_N -DWB_N -DDST0=0 -DDSTN=256
build A5T3   -DFORM10 $D -DWA_0 -DWB_0 -DWA_N -DWB_N -DDST0=0 -DDSTN=256 -DORDER_REVERSED=1
build A5CN   -DFORM10 $D -DWA_N -DWB_N -DDSTN=256
build A5M8   -DFORM10 $D -DWA_0 -DWB_0 -DWA_N -DWB_N -DDST0=0 -DDSTN=512
build ONLY_BASE   -DFORM10 $D -DWA_0 -DWB_0 -DDST0=0
build ONLY_N      -DFORM10 $D -DWA_N -DWB_N -DDSTN=256
build ONLY_0_ADDR -DFORM10 -DDATA_ADDR=0 -DWA_0 -DWB_0 -DDST0=0

cd runs
O="$DIR/a5_probe.txt"
{
echo "=== A5 (Ascend950PR real hardware) native MX-scale probe ==="
echo "10-arg asc_mmad_mx; scale writes at DATA_ADDR/16 + offset; M=256 K=128 N=256 FP8 e4m3 all-1.0"
echo
echo "--- CLEAN single-write tests (decisive) ---"
r() { printf '%-14s %s\n' "$1" "$2"; shift 2; printf '   %s\n' "$("$DIR/bin/mx_host" "$DIR/bin/$N.aibin" /dev/null "$@" 2>&1 | grep -E 'MXPROBE|FAIL')"; }
N=ONLY_BASE;    r ONLY_BASE    "only base slot written e=1, data@8192" 1 9 1
N=ONLY_N;       r ONLY_N       "only base+256 written e=1, data@8192"  9 1 9
N=ONLY_0_ADDR;  r ONLY_0_ADDR  "only base slot written e=1, data@0"    1 9 1
echo
echo "--- discrimination group ---"
N=A5N;  r A5N  "data@0,    only base e=0         " 0 9 0
N=A5T1; r A5T1 "data@8192, base=e0 DSTN=+256 e1 " 0 1 0
N=A5T2; r A5T2 "data@8192, base=e1 DSTN=+256 e0 " 1 0 0
N=A5T3; r A5T3 "as T1 but DSTN written FIRST    " 0 1 0
N=A5CN; r A5CN "data@8192, base unwritten DSTN e1" 9 1 0
N=A5M8; r A5M8 "data@8192, base=e0 DSTN=+512 e1 " 0 1 0
echo
echo "--- disassembly of A5T1 (where the MMAD operands come from) ---"
llvm-objdump -D "$DIR/bin/A5T1.aibin" 2>/dev/null | grep -E "MOVI.*X10|LOAD_L1_TO_L0|MMAD_MX"
} > "$O" 2>&1
echo "saved $O ($(wc -l < "$O") lines)"
