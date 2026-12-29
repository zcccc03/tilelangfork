set -u
W=/home/z00957486/workspace; R2=$W/a6-demo/l0-diagnosis-round2-20261229-1050
export R2EXP=baseline-L0-2; source $R2/_env.sh >/dev/null 2>&1
R3=$W/a6-demo/mx-native-round3-20261229-1610; SRC=$R3/src/mx_probe.asc; BR=$R2/shim/cube_capi_bridge_9201.h
build() { local n=$1; shift
  bisheng -D__BISHENG_CCEC__ -O2 -fPIC -std=c++20 -mllvm -cce-aicore-dcpreload-args=false --npu-arch=dav-9201 -include $BR "$@" --cce-aicore-only $SRC -o $R3/bin/$n.o > $R3/logs/compile_$n.txt 2>&1 && $ASCEND_HOME_PATH/tools/ccec_compiler/bin/ld.lld -static -m aicorelinux -Ttext 0 --no-mmap-output-file $R3/bin/$n.o -o $R3/bin/$n.aibin 2>/dev/null && echo "built $n" || { echo "BUILD FAIL $n"; return 1; }; }
run() { local bin=$1 a=$2 an=$3 b=$4 tag="${1}_${2}_${3}_${4}"
  rm -rf "$R3/runs/$tag"; cd $R3/runs
  timeout 300 npusim record "$R3/bin/mx_host $R3/bin/$bin.aibin /dev/null $a $an $b" -o "$R3/runs/$tag" -s Ascend960 > "$R3/logs/run_$tag.txt" 2>&1
  printf "%-6s eA0=%-2s eAN=%-2s eB=%-2s -> C/128 = 2^%s\n" "$bin" "$a" "$an" "$b" "$(grep -oE 'mean=[0-9.e+-]+' "$R3/logs/run_$tag.txt" | head -1 | cut -c6- | python3 -c 'import sys,math
try:
  v=float(sys.stdin.read()); print(f"{math.log2(v/128):.3f}" if v>0 else "-inf")
except Exception: print("n/a")')"; }
F="-DDATA_ADDR=32768 -DDST0=0 -DDSTN=2048 -DWA_0=0 -DWA_N=0 -DWB_0=0 -DWB_N=0 -DORDER_REVERSED=0"
build E16 -DFORM12 -DSCALE_A_START=2048 -DSCALE_B_START=2048 $F -DWA_N=1 -DWB_N=1 || exit 1     # MMAD told data/16, scales written to data/16
build E32 -DFORM12 -DSCALE_A_START=32768 -DSCALE_B_START=32768 $F -DDSTN=32768 -DWA_N=1 -DWB_N=1 || exit 1   # told the byte address, scales written to byte address
echo "--- E16: explicit start = data/16 (2048), scales at 2048 ---"; run E16 9 0 0; run E16 9 1 0; run E16 9 0 2
echo "--- E32: explicit start = byte address (32768), scales at 32768 ---"; run E32 9 0 0; run E32 9 1 0; run E32 9 0 2
