set -u
W=/home/z00957486/workspace
R2=$W/a6-demo/l0-diagnosis-round2-20261229-1050
export R2EXP=baseline-L0-2; source $R2/_env.sh >/dev/null 2>&1
R3=$W/a6-demo/mx-native-round3-20261229-1610
mkdir -p $R3/src $R3/bin $R3/runs $R3/logs; cp $R2/_host/mx_probe.asc $R2/_host/mx_host.cpp $R3/src/; sed -i "s/\r$//" $R3/src/*
SRC=$R3/src/mx_probe.asc
BR=$R2/shim/cube_capi_bridge_9201.h

build() {  # build <name> <defines...>
  local n=$1; shift
  bisheng -D__BISHENG_CCEC__ -O2 -fPIC -std=c++20 -mllvm -cce-aicore-dcpreload-args=false --npu-arch=dav-9201 \
      -include $BR "$@" --cce-aicore-only $SRC -o $R3/bin/$n.o > $R3/logs/compile_$n.txt 2>&1 || { echo "COMPILE FAIL $n"; tail -5 $R3/logs/compile_$n.txt; return 1; }
  $ASCEND_HOME_PATH/tools/ccec_compiler/bin/ld.lld -static -m aicorelinux -Ttext 0 --no-mmap-output-file $R3/bin/$n.o -o $R3/bin/$n.aibin >> $R3/logs/compile_$n.txt 2>&1 || { echo "LINK FAIL $n"; tail -5 $R3/logs/compile_$n.txt; return 1; }
  echo "built $n: $(stat -c%s $R3/bin/$n.aibin) bytes  defines: $*"
}
echo "=== host ==="
g++ -O2 -std=c++17 -I$ASCEND_HOME_PATH/x86_64-linux/include $R3/src/mx_host.cpp -L$ASCEND_HOME_PATH/x86_64-linux/lib64 -lascendcl -o $R3/bin/mx_host 2> $R3/logs/compile_host.txt && echo "host ok" || { echo "HOST COMPILE FAIL"; cat $R3/logs/compile_host.txt; exit 1; }

echo "=== kernels ==="
build N0 -DFORM10 -DDATA_ADDR=0   -UWRITE_A_ATN -UWRITE_B_ATN || true
build T1 -DFORM10 -DDATA_ADDR=32768 -DDST_NONZERO=2048 || true
echo; echo "=== sanity run N0 (data@0, scales at base only; expect all = 128*2^(sA0+sB)) ==="
cd $R3/runs
timeout 600 npusim record "$R3/bin/mx_host $R3/bin/N0.aibin /dev/null 1 2 1" -o $R3/runs/N0 -s Ascend960 > $R3/logs/run_N0.txt 2>&1
echo "rc=$?"; grep -E "MXPROBE|FAIL|Simulation (SUCCESS|FAILED)|Error|error" $R3/logs/run_N0.txt | grep -v DRVSTUB | sed -E 's/^\[npusim [0-9:.]+\] \[user\] ? //' | head -8
