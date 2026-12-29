set -u
W=/home/z00957486/workspace; R2=$W/a6-demo/l0-diagnosis-round2-20261229-1050
export R2EXP=baseline-L0-2; source $R2/_env.sh >/dev/null 2>&1
R3=$W/a6-demo/mx-native-round3-20261229-1610; BR=$R2/shim/cube_capi_bridge_9201.h
cp $R2/_host/mx_probe.asc $R3/src/mx_probe.asc; sed -i "s/\r$//" $R3/src/mx_probe.asc; SRC=$R3/src/mx_probe.asc
python3 - "$SRC" <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
s = s.replace("asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(256), 0);\n    asc_copy_gm2l1_nd2nz((__cbuf__ int16_t*)(l1 + L1_SFB), sB, 512, static_cast<asc_load_l2_cache_mode>(0), 16, 256, 0, 0);",
              "asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(16), 0);\n    asc_copy_gm2l1_nd2nz((__cbuf__ int16_t*)(l1 + L1_SFB), sB, 1024, static_cast<asc_load_l2_cache_mode>(0), 16, 256, 0, 0);")
s = s.replace("asc_copy_gm2l1_nd2nz((__cbuf__ int16_t*)(l1 + L1_SFA), sA_##label, 512, static_cast<asc_load_l2_cache_mode>(0), 16, 256, 0, 0);",
              "asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(16), 0);\n            asc_copy_gm2l1_nd2nz((__cbuf__ int16_t*)(l1 + L1_SFA), sA_##label, 512, static_cast<asc_load_l2_cache_mode>(0), 16, 256, 0, 0);")
open(p, "w").write(s)
print("nz_para16:", s.count("static_cast<uint16_t>(16)"), " nz_para256:", s.count("static_cast<uint16_t>(256)"))
PY
build() { local n=$1; shift
  bisheng -D__BISHENG_CCEC__ -O2 -fPIC -std=c++20 -mllvm -cce-aicore-dcpreload-args=false --npu-arch=dav-9201 -include $BR "$@" --cce-aicore-only $SRC -o $R3/bin/$n.o > $R3/logs/compile_$n.txt 2>&1 || { echo "COMPILE FAIL $n"; grep -E "error" $R3/logs/compile_$n.txt | head -3 | cut -c1-200; return 1; }
  $ASCEND_HOME_PATH/tools/ccec_compiler/bin/ld.lld -static -m aicorelinux -Ttext 0 --no-mmap-output-file $R3/bin/$n.o -o $R3/bin/$n.aibin >> $R3/logs/compile_$n.txt 2>&1 || { echo "LINK FAIL $n"; return 1; }; }
run() { local bin=$1 a=$2 an=$3 b=$4 tag="${1}_${2}_${3}_${4}"
  rm -rf "$R3/runs/$tag"; cd $R3/runs
  timeout 300 npusim record "$R3/bin/mx_host $R3/bin/$bin.aibin /dev/null $a $an $b" -o "$R3/runs/$tag" -s Ascend960 > "$R3/logs/run_$tag.txt" 2>&1
  printf "%-4s eA0=%-2s eAN=%-2s eB=%-2s -> C/128 = 2^%s   (min %g max %g)\n" "$bin" "$a" "$an" "$b" "$(grep -oE 'mean=[0-9.e+-]+' "$R3/logs/run_$tag.txt" | head -1 | cut -c6- | python3 -c 'import sys,math
try:
  v=float(sys.stdin.read()); print(f"{math.log2(v/128):.3f}" if v>0 else "-inf(0)")
except Exception: print("n/a")')" "$(grep -oE 'min=[0-9.e+-]+' "$R3/logs/run_$tag.txt" | head -1 | cut -c5-)" "$(grep -oE 'max=[0-9.e+-]+' "$R3/logs/run_$tag.txt" | head -1 | cut -c5-)"; }
F="-DDST0=0 -DWA_0=0 -DWA_N=0 -DWB_0=0 -DWB_N=0 -DORDER_REVERSED=0"
build N   -DFORM10 -DDATA_ADDR=0    -DDSTN=2048 $F -DWA_0=1 -DWB_0=1 || exit 1
build T1a -DFORM10 -DDATA_ADDR=32768 -DDSTN=2048 $F -DWA_0=1 -DWA_N=1 -DWB_0=1 -DWB_N=1 || exit 1
build T1b -DFORM10 -DDATA_ADDR=32768 -DDSTN=4096 $F -DWA_0=1 -DWA_N=1 -DWB_0=1 -DWB_N=1 || exit 1
build T3b -DFORM10 -DDATA_ADDR=32768 -DDSTN=4096 $F -DWA_0=1 -DWA_N=1 -DWB_0=1 -DWB_N=1 -DORDER_REVERSED=1 || exit 1
build C0  -DFORM10 -DDATA_ADDR=32768 -DDSTN=4096 $F -DWA_0=1 -DWB_0=1 -DWB_N=1 || exit 1
build CN  -DFORM10 -DDATA_ADDR=32768 -DDSTN=4096 $F -DWA_N=1 -DWB_0=1 -DWB_N=1 || exit 1
build EB  -DFORM12 -DDATA_ADDR=0    -DSCALE_A_START=0    -DSCALE_B_START=0    -DDSTN=2048 $F -DWA_0=1 -DWB_0=1 || exit 1
build E88 -DFORM12 -DDATA_ADDR=32768 -DSCALE_A_START=4096 -DSCALE_B_START=4096 -DDSTN=4096 $F -DWA_N=1 -DWB_N=1 || exit 1
build E80 -DFORM12 -DDATA_ADDR=32768 -DSCALE_A_START=4096 -DSCALE_B_START=4096 -DDSTN=4096 $F -DWA_0=1 -DWA_N=1 -DWB_0=1 -DWB_N=1 || exit 1
echo "--- N (control, 10-arg, data@0, scales at base): expect 2^(eA0+eB) ---"; run N 0 9 0; run N 1 9 0; run N 0 9 2; run N 1 9 1
echo "--- T (10-arg, data@32768, B=1 at both): T1 base<-1 N<-2 ---"; run T1a 0 1 0; run T1b 0 1 0
echo "--- T2 base<-2 N<-1 ---"; run T1a 1 0 0; run T1b 1 0 0
echo "--- T3 = T1, write order reversed ---"; run T3b 0 1 0
echo "--- C0 A only at base=2 / CN A only at N=2 (10-arg) ---"; run C0 1 9 0; run CN 9 1 0
echo "--- EB (12-arg start0/0, data@0) ---"; run EB 0 9 0; run EB 1 9 2
echo "--- E88 (12-arg start 4096/4096, data@32768, only N written) ---"; run E88 9 0 0; run E88 9 1 0; run E88 9 0 2
echo "--- E80 (12-arg start 4096/4096, base written with a DIFFERENT marker) ---"; run E80 0 1 0; run E80 2 1 0; run E80 0 1 2
